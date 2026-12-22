# payload_manager.py

from collections import deque
from time import time
from typing import Set, Dict, List

class Packet:
    counter = 0

    def __init__(self, source, destination, size, time_to_live, gen_step, origin_x, origin_y):
        self.packet_id = f"P_{Packet.counter}"
        Packet.counter += 1
        self.size = size
        self.gen_step = gen_step
        self.time_to_live = time_to_live
        self.source = source
        self.destination = destination
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.touched = {source}
        self.copies = 1  # spray-and-wait token count; 1 = wait mode (no further spraying)


class PayloadManager:
    def __init__(self, id, buffer_size=1000):
        self.id = id
        self.buffer = deque()
        self._ids = set()
        self.num_packets_generated = 0
        self.num_expired = 0
        self.num_evicted_overflow = 0   # oldest-packet FIFO eviction to make room (buffer full)
        self.buffer_size = buffer_size
        self.payload_size = 0

    def send_packet(self, targets, current_step: int):
        """Returns the sent packet's id, or None if the buffer was empty."""
        if len(self.buffer) > 0:
            packet = self.buffer.popleft()
            self._ids.discard(packet.packet_id)
            self.payload_size -= packet.size
            for target in targets:
                target.receive_packet(packet, current_step)
            return packet.packet_id
        return None

    def send_packets_rate_aware(self, target_agent, target_known_packets: Set[str],
                                data_rate_mbps: float, step_duration: float, current_step: int) -> list:
        """
        Iterates through buffer, sends what the target doesn't have, up to the
        bandwidth limit. Returns the list of packet ids actually sent.
        """
        # calculate capacity in bits
        # Mbps * 1e6 * seconds = bits allowed
        limit_bits = data_rate_mbps * 1e6 * step_duration

        bits_sent = 0
        packets_to_deliver = []

        # iterate without popping
        for packet in self.buffer:
            if bits_sent >= limit_bits:
                break

            # check if target already has packet
            if packet.packet_id in target_known_packets:
                continue

            # check bw
            if (bits_sent + packet.size) <= limit_bits:
                packets_to_deliver.append(packet)
                bits_sent += packet.size
            else:
                break

        # send / copy to target
        for p in packets_to_deliver:
            target_agent.receive_packet(p, current_step)

        return [p.packet_id for p in packets_to_deliver]

    def cleanup_acked_packets(self, global_acked_ids: Set[str]):
        """
        Removes packets from the buffer that are known to be at the BS.
        """
        new_buffer = deque()
        new_ids = set()
        new_payload_size = 0

        for packet in self.buffer:
            if packet.packet_id in global_acked_ids:
                continue
            else:
                new_buffer.append(packet)
                new_ids.add(packet.packet_id)
                new_payload_size += packet.size

        self.buffer = new_buffer
        self._ids = new_ids
        self.payload_size = new_payload_size
                
    # we may not need this and can instead just call send packet to self
    def send_and_duplicate_packet(self, targets):
        if len(self.buffer) > 0:
            packet = self.buffer.popleft()
            self.buffer.appendleft(packet)  
            for target in targets:
                target.receive_packet(packet)
                
    def drop_expired_packets(self, current_step):
        """Drop every expired packet, wherever it sits in the buffer (FIFO order kept).
        The buffer is NOT sorted by gen_step: relayed copies are appended behind newer
        local packets, so stopping at the first unexpired head (the old behaviour) let
        old copies outlive their TTL and be delivered up to ~30 steps late at TTL 5."""
        if not any(current_step - p.gen_step > p.time_to_live for p in self.buffer):
            return
        keep = deque()
        for packet in self.buffer:
            if current_step - packet.gen_step > packet.time_to_live:
                self._ids.discard(packet.packet_id)
                self.payload_size -= packet.size
                self.num_expired += 1
            else:
                keep.append(packet)
        self.buffer = keep

    def receive_packet(self, packet:Packet):
        # don't accept duplicates
        if packet.packet_id in self._ids:
            return

        while packet.size + self.payload_size > self.buffer_size:
            old_packet = self.buffer.popleft()
            self._ids.discard(old_packet.packet_id)
            self.payload_size -= old_packet.size
            self.num_evicted_overflow += 1

        packet.touched.add(self.id)
        self.buffer.append(packet)
        self._ids.add(packet.packet_id)
        self.payload_size += packet.size

    def generate_packet(self, size, time_to_live, destination, current_step, origin_x, origin_y,
                        spray_copies: int = 1):
        while size + self.payload_size > self.buffer_size:
            packet = self.buffer.popleft()
            self._ids.discard(packet.packet_id)
            self.payload_size -= packet.size
            self.num_evicted_overflow += 1

        packet = Packet(source=self.id, destination=destination, size=size,
                        time_to_live=time_to_live, gen_step=current_step,
                        origin_x=origin_x, origin_y=origin_y)
        packet.copies = spray_copies
        self.buffer.append(packet)
        self._ids.add(packet.packet_id)
        self.payload_size += size
        self.num_packets_generated += 1
    
    def get_state(self):
        return {
            "buffer_size": self.buffer_size,
            "payload_size": self.payload_size,
            "num_packets": len(self.buffer),
            "num_packets_generated": self.num_packets_generated,
            "num_evicted_overflow": self.num_evicted_overflow,
        }

    def reset(self):
        self.buffer.clear()
        self._ids.clear()
        self.payload_size = 0
        self.num_packets_generated = 0
        self.num_expired = 0
        self.num_evicted_overflow = 0

    def epidemic_forward(self, target: 'PayloadManager') -> list:
        """Copy all held packets to target that it does not already have.

        The sender keeps its own copy (true epidemic replication).
        Returns the list of packet ids forwarded.
        """
        forwarded = []
        for packet in self.buffer:
            if packet.packet_id not in target._ids:
                target.receive_packet(packet)
                forwarded.append(packet.packet_id)
        return forwarded

    def spray_forward(self, target: 'PayloadManager') -> list:
        """Spray-and-wait: split token copies with target for packets with copies > 1.

        Packets with copies == 1 are in wait mode and are not forwarded here.
        Returns the list of packet ids forwarded.
        """
        import copy as _copy
        forwarded = []
        for packet in self.buffer:
            if packet.copies <= 1:
                continue
            if packet.packet_id not in target._ids:
                give = packet.copies // 2
                packet.copies -= give
                new_pkt = _copy.copy(packet)
                new_pkt.copies = give
                target.receive_packet(new_pkt)
                forwarded.append(packet.packet_id)
        return forwarded

    def spray_forward_rate_aware(self, target: 'PayloadManager',
                                  data_rate_mbps: float, step_duration: float) -> list:
        """Bandwidth-capped spray-and-wait: same half-split token logic as
        spray_forward, under the same per-step bit budget send_packets_rate_aware
        enforces for epidemic. Packets with copies == 1 are in wait mode and are
        not forwarded here. Returns the list of packet ids forwarded.
        """
        import copy as _copy
        limit_bits = data_rate_mbps * 1e6 * step_duration
        bits_sent = 0
        forwarded = []
        for packet in self.buffer:
            if bits_sent >= limit_bits:
                break
            if packet.copies <= 1:
                continue
            if packet.packet_id in target._ids:
                continue
            if (bits_sent + packet.size) > limit_bits:
                break
            give = packet.copies // 2
            packet.copies -= give
            new_pkt = _copy.copy(packet)
            new_pkt.copies = give
            target.receive_packet(new_pkt)
            bits_sent += packet.size
            forwarded.append(packet.packet_id)
        return forwarded