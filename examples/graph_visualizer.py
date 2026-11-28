"""
Abstract network-graph packet-flow visualizer.

Unlike debug_visualizer.py (spatial: real terrain, real rover positions),
this draws the mesh as an abstract graph -- rovers + base station on a fixed
circular layout, independent of where they physically are on the map -- and
scrubs through an episode showing which links are in range (gray, dashed),
which links actually carried a packet transfer that step (colored, with an
arrow and a packet count), and each node's current buffer fill. Works with
any policy/baseline build_run() supports (A*, A* tuned, MPC, any trained
checkpoint), since it reuses debug_visualizer.py's build_run() + the shared
episode_recorder.py snapshot format -- no new env instrumentation needed,
packet_tx_log already records every hop (RL-driven, epidemic/spray, and BS
delivery) each step.

Usage
-----
    # A* + epidemic baseline, no checkpoint needed
    python examples/graph_visualizer.py --astar --routing epidemic --ttl 100 --steps 250

    # Lozano single-edge DQN comm policy (sparse, easy to read hop-by-hop)
    python examples/graph_visualizer.py --model lozano_dqn --checkpoint /path/to/checkpoint \\
        --routing none --ttl 100 --steps 100

    # MPPI planner
    python examples/graph_visualizer.py --mpc --routing epidemic --ttl 100 --steps 250
"""

import argparse
import math
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lunar_mesh_env.algorithms import (
    DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG, DEFAULT_NUM_AGENTS,
    MODEL_CHOICES, load_config, hm_path, lookup_maps_path, build_radio_model,
    read_latest_checkpoint, LATEST_CHECKPOINT_FILE,
)
from lunar_mesh_env.episode_recorder import record_episode
from lunar_mesh_env.marl_env import PACKET_SIZE_BITS
from examples.debug_visualizer import build_run

_module_config = load_config(DEFAULT_CONFIG_PATH)
_DEFAULT_MAP = _module_config.get("map_name", "hm_18")
_DEFAULT_EVAL_SEEDS = _module_config.get("seeds", {}).get("eval", [199])

_ROVER_COLORS = {"rover_0": "blue", "rover_1": "purple", "rover_2": "green"}
_LINK_COLOR = {"green": "#2ca02c", "cyan": "#17becf"}  # matches marl_env.py's render_simulation


def _rover_color(aid):
    return _ROVER_COLORS.get(aid, "gray")


class GraphScrubber:
    """Fixed circular layout (base station at center, rovers evenly spaced on a
    unit circle, in possible_agents order) -- node identity, not position, is
    what matters for an abstract graph view. Click a node to see its sent/
    received packet history in the side panel."""

    _TX_LOG_MAX_SHOWN = 30

    def __init__(self, env, snapshots, label=""):
        self.env = env
        self.snapshots = snapshots
        self.label = label
        self.bs_id = env.base_station.id
        self.agent_ids = list(env.possible_agents)
        self.labels = {aid: chr(ord('A') + i) for i, aid in enumerate(self.agent_ids)}
        self.selected = self.bs_id
        self.playing = False

        n = len(self.agent_ids)
        self.pos = {self.bs_id: (0.0, 0.0)}
        for i, aid in enumerate(self.agent_ids):
            angle = 2 * math.pi * i / max(n, 1)
            self.pos[aid] = (math.cos(angle), math.sin(angle))

        self.fig = plt.figure(figsize=(14, 8))
        gs = self.fig.add_gridspec(nrows=2, ncols=2, width_ratios=[3, 1.3], height_ratios=[4, 1],
                                   hspace=0.35, wspace=0.25, top=0.93, bottom=0.17)
        self.graph_ax = self.fig.add_subplot(gs[0, 0])
        self.buffer_ax = self.fig.add_subplot(gs[1, 0])
        self.log_ax = self.fig.add_subplot(gs[:, 1])
        self.log_ax.axis('off')

        slider_ax = self.fig.add_axes([0.12, 0.06, 0.55, 0.03])
        prev_ax = self.fig.add_axes([0.70, 0.06, 0.04, 0.03])
        play_ax = self.fig.add_axes([0.75, 0.06, 0.08, 0.03])
        next_ax = self.fig.add_axes([0.84, 0.06, 0.04, 0.03])

        self.slider = Slider(slider_ax, "Step", 0, len(snapshots) - 1, valinit=0, valstep=1)
        self.slider.on_changed(lambda v: self._goto(int(v)))
        self.prev_btn = Button(prev_ax, "<")
        self.prev_btn.on_clicked(lambda evt: self.slider.set_val(max(0, int(self.slider.val) - 1)))
        self.next_btn = Button(next_ax, ">")
        self.next_btn.on_clicked(
            lambda evt: self.slider.set_val(min(len(snapshots) - 1, int(self.slider.val) + 1)))
        self.play_btn = Button(play_ax, "Play")
        self.play_btn.on_clicked(self._toggle_play)

        self.timer = self.fig.canvas.new_timer(interval=200)
        self.timer.add_callback(self._on_timer)
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)

        self._goto(0)

    # -- interaction ---------------------------------------------------

    def _toggle_play(self, evt):
        self.playing = not self.playing
        if self.playing:
            self.play_btn.label.set_text("Pause")
            self.timer.start()
        else:
            self.play_btn.label.set_text("Play")
            self.timer.stop()

    def _on_timer(self):
        i = int(self.slider.val)
        if i >= len(self.snapshots) - 1:
            self._toggle_play(None)
            return
        self.slider.set_val(i + 1)

    def _on_click(self, event):
        if event.inaxes != self.graph_ax or event.xdata is None:
            return
        closest = min(self.pos, key=lambda nid: (self.pos[nid][0] - event.xdata) ** 2
                                                + (self.pos[nid][1] - event.ydata) ** 2)
        (nx_, ny_) = self.pos[closest]
        if (nx_ - event.xdata) ** 2 + (ny_ - event.ydata) ** 2 > 0.08 ** 2:
            return  # click too far from any node to count as selecting it
        self.selected = closest
        self._goto(int(self.slider.val))

    # -- rendering ------------------------------------------------------

    def _display_name(self, node_id):
        if node_id == self.bs_id:
            return "Base Station"
        return f"Rover {self.labels[node_id]}"

    def _edge_utilization(self, packets):
        """Fraction of this edge's per-step channel capacity that `packets`
        (this step's tx_log entries for one sender/target pair) actually used,
        or None if unknown. Reads datarate_mbps straight off the tx_log entries
        themselves (marl_env.py now records the exact value used at transfer
        time for every tx_log entry) rather than reconstructing it from a
        snapshot's "connections" list: communication runs BEFORE movement each
        step, but a snapshot is captured AFTER env.step() finishes, so an
        agent's live datarate_mbps there reflects its POST-movement position --
        a different, often-wrong link quality than whatever the cap actually
        used. That mismatch is exactly what let the displayed ratio drift past
        100% even on a correctly-capped transfer (confirmed directly: an
        MPC+epidemic run showed 97 edges over 100% purely from this timing
        gap). Every active transfer path in marl_env.py now stamps its own
        datarate_mbps, so this no longer depends on snapshot timing at all.
        Capacity for one step is datarate_mbps * 1e6 * STEP_LENGTH (seconds);
        bits actually sent is len(packets) * the fixed per-mode packet size
        (PACKET_SIZE_BITS in "rate" mode -- the mode build_env always uses --
        or a hardcoded 10 bits in "boolean" mode). Only send_packets_to_target/
        send_packets_rate_aware enforce this cap when routing_bw_limit is on
        (the default); with it off, or for plain epidemic_forward/
        spray_forward, a ratio over 1.0 is a real, meaningful signal ("this
        transfer ignored the link's nominal capacity"), not a bug -- shown
        as-is rather than clipped."""
        if not packets:
            return None
        dr = packets[0].get("datarate_mbps")
        if not dr or dr <= 0:
            return None
        bits_per_packet = 10 if self.env.packet_mode == 'boolean' else PACKET_SIZE_BITS
        capacity_bits = dr * 1e6 * self.env.STEP_LENGTH
        return (len(packets) * bits_per_packet) / capacity_bits

    def _draw_graph(self, snap):
        ax = self.graph_ax
        ax.clear()
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.4, 1.4)
        ax.set_aspect('equal')
        ax.axis('off')

        for (u, v) in snap["all_visible_links"]:
            if u not in self.pos or v not in self.pos:
                continue
            (x0, y0), (x1, y1) = self.pos[u], self.pos[v]
            ax.plot([x0, x1], [y0, y1], color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=0.5)

        tx_this_step = snap["tx_log"]
        for (u, v), color in snap["custom_links"].items():
            if u not in self.pos or v not in self.pos:
                continue
            (x0, y0), (x1, y1) = self.pos[u], self.pos[v]
            edge_color = _LINK_COLOR.get(color, color)
            packets = [tx for tx in tx_this_step if tx["sender"] == u and tx["target"] == v]
            util = self._edge_utilization(packets)
            # Line gets thicker as the channel fills up, capped at a 3x visual
            # growth so an over-capacity epidemic burst (util >> 1) doesn't blow
            # out the drawing; over-capacity is instead flagged by switching the
            # label to red (see below), not by further widening the arrow.
            lw = 3 + 3 * min(util, 1.0) if util is not None else 3
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                       arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5",
                                       color=edge_color, linewidth=lw, alpha=0.85,
                                       shrinkA=12, shrinkB=12))
            if packets:
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                ids = ", ".join(p["packet_id"] for p in packets[:3])
                suffix = f" (+{len(packets) - 3})" if len(packets) > 3 else ""
                bw_line = f"\n{util * 100:.0f}% BW" if util is not None else ""
                label_color = 'red' if (util is not None and util > 1.0) else edge_color
                ax.text(mx, my, f"{len(packets)} pkt{bw_line}\n{ids}{suffix}", fontsize=7,
                       color=label_color, ha='center', va='center', zorder=2.5, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8,
                                edgecolor=label_color, linewidth=0.5))

        for aid in self.agent_ids:
            buf = snap["agents"][aid]["dtn"]["num_packets"]
            x, y = self.pos[aid]
            size = 350 + 50 * math.sqrt(buf)
            edge_lw = 3 if aid == self.selected else 1
            ax.scatter([x], [y], s=size, color=_rover_color(aid), edgecolor='black',
                      linewidth=edge_lw, zorder=3)
            ax.annotate(self.labels[aid], xy=(x, y), ha='center', va='center',
                       color='white', fontweight='bold', zorder=3.5)
            ax.text(x, y - 0.17, f"buf={buf}", ha='center', va='top', fontsize=7, zorder=3.5)

        bx, by = self.pos[self.bs_id]
        edge_lw = 3 if self.selected == self.bs_id else 1
        ax.scatter([bx], [by], s=500, color='black', marker='s', edgecolor='black',
                  linewidth=edge_lw, zorder=3)
        ax.annotate("BS", xy=(bx, by), ha='center', va='center', color='white',
                   fontweight='bold', zorder=3.5)

        received = snap["bs"]["num_packets_received"]
        dup = snap["bs"]["num_duplicates_received"]
        ax.text(bx, by - 0.2, f"recv={received} dup={dup}", ha='center', va='top',
               fontsize=7, zorder=3.5)

        ax.set_title(f"{self.label} -- Step {snap['step']}  |  "
                    f"red dashed = in range, green = peer tx, cyan = BS tx", fontsize=10)

    def _update_buffer_chart(self, snap):
        ax = self.buffer_ax
        ax.clear()
        aids = self.agent_ids
        values = [snap["agents"][aid]["dtn"]["num_packets"] for aid in aids]
        colors = [_rover_color(aid) for aid in aids]
        labels = [f"Rover {self.labels[aid]}" for aid in aids]
        edge_widths = [3 if aid == self.selected else 1 for aid in aids]
        bars = ax.bar(labels, values, color=colors, edgecolor='black')
        for bar, lw in zip(bars, edge_widths):
            bar.set_linewidth(lw)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(v),
                   ha='center', va='bottom', fontsize=7)
        ax.set_title("Buffer state", fontsize=9, fontweight='bold', pad=2)
        ax.set_ylim(0, max(values + [1]) * 1.3)
        ax.tick_params(axis='both', labelsize=7, length=2, pad=1)
        ax.spines[['top', 'right']].set_visible(False)

    def _update_log(self, upto_step):
        ax = self.log_ax
        ax.clear()
        ax.axis('off')
        is_bs = self.selected == self.bs_id
        node_key = "target" if is_bs else "sender"
        who = self._display_name(self.selected)
        verb = "Packets Received" if is_bs else "Packets Sent"
        ax.set_title(f"{who}\n{verb}", fontsize=10, fontweight='bold')

        entries = []
        for step_i in range(upto_step + 1):
            for tx in self.snapshots[step_i]["tx_log"]:
                if tx[node_key] == self.selected:
                    entries.append((step_i, tx))

        if not entries:
            ax.text(0.02, 0.97, "(none yet -- click a node to inspect it)",
                   transform=ax.transAxes, va='top', ha='left', fontsize=9, family='monospace')
            return

        other_key = "sender" if is_bs else "target"
        col_label = "Source" if is_bs else "Target"
        shown = entries[-self._TX_LOG_MAX_SHOWN:][::-1]
        lines = [f"{'Step':>5}  {col_label:<12}  Packet ID", f"{'-'*5}  {'-'*12}  {'-'*10}"]
        if len(entries) > self._TX_LOG_MAX_SHOWN:
            lines.append(f"({len(entries) - self._TX_LOG_MAX_SHOWN} earlier not shown)")
        for step_i, tx in shown:
            dup = " (dup)" if tx.get("duplicate") else ""
            lines.append(f"{step_i:>5}  {self._display_name(tx[other_key]):<12}  {tx['packet_id']}{dup}")
        lines.append("")
        lines.append(f"Total {'received' if is_bs else 'sent'}: {len(entries)}")
        ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes,
               va='top', ha='left', fontsize=8, family='monospace')

    def _goto(self, i):
        snap = self.snapshots[i]
        self._draw_graph(snap)
        self._update_buffer_chart(snap)
        self._update_log(i)
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CHOICES, default="mlp")
    parser.add_argument("--checkpoint", type=str, default=None)
    primary_mode = parser.add_mutually_exclusive_group()
    primary_mode.add_argument("--astar", action="store_true")
    primary_mode.add_argument("--astar-tuned", action="store_true")
    primary_mode.add_argument("--mpc", action="store_true")
    parser.add_argument("--lozano-routing", action="store_true")
    parser.add_argument("--routing", default="none", choices=["none", "epidemic", "spray_and_wait"])
    parser.add_argument("--ttl", type=int, default=None)
    parser.add_argument("--seed", type=int, default=_DEFAULT_EVAL_SEEDS[0])
    parser.add_argument("--map", type=str, default=_DEFAULT_MAP)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lookup-maps", type=str, default=None)
    parser.add_argument("--num-agents", type=int, default=None)
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--mpc-params", type=str, default=None)
    parser.add_argument("--astar-params", type=str,
                        default="results/optuna_astar/run1/pareto/trial_15.yaml")
    parser.add_argument("--sector-restricted", action="store_true")
    parser.add_argument("--agent-sectors", type=str, default=None)
    parser.add_argument("--bs-pos", type=str, default=None)
    args = parser.parse_args()
    if args.agent_sectors:
        import json
        args.agent_sectors = {k: tuple(v) for k, v in json.loads(args.agent_sectors).items()}
    if args.bs_pos:
        args.bs_pos = tuple(float(v) for v in args.bs_pos.split(","))
    if args.lozano_routing and not args.mpc:
        parser.error("--lozano-routing requires --mpc")

    if not args.astar and not args.mpc and not args.checkpoint:
        latest = read_latest_checkpoint()
        if latest:
            args.checkpoint = latest
            print(f"No --checkpoint given -- using latest recorded checkpoint: {latest}")
        else:
            print(f"No --checkpoint given and {LATEST_CHECKPOINT_FILE} not found -- using random actions.")

    config = load_config(args.config)
    astar_cfg = {**DEFAULT_ASTAR_CFG, **config.get("astar", {})}
    num_agents = args.num_agents if args.num_agents is not None else config.get("num_agents", DEFAULT_NUM_AGENTS)
    mpc_cfg = dict(config.get("mpc", {}))
    if args.mpc_params:
        import yaml
        with open(args.mpc_params) as f:
            override = yaml.safe_load(f) or {}
        mpc_cfg.update(override.get("mpc", override))
    astar_tuned_cfg = dict(astar_cfg)
    if args.astar_params:
        import yaml
        with open(args.astar_params) as f:
            override = yaml.safe_load(f) or {}
        astar_tuned_cfg.update(override.get("astar", override))

    if args.lookup_maps is None:
        args.lookup_maps = lookup_maps_path(args.map)

    print(f"Map: {args.map}  num_agents: {num_agents}")
    import numpy as np
    hm = np.load(hm_path(args.map))
    radio_model = build_radio_model(hm, args.lookup_maps)

    env, action_fn, label = build_run(args, radio_model, astar_cfg, num_agents, mpc_cfg,
                                      astar_tuned_cfg=astar_tuned_cfg,
                                      sector_restricted=args.sector_restricted,
                                      agent_sectors=args.agent_sectors, bs_pos=args.bs_pos)
    print(f"Recording {args.steps} steps ({label})...")
    snapshots = record_episode(env, action_fn, args.steps)
    print(f"Captured {len(snapshots)} snapshots. Launching graph scrubber...")
    GraphScrubber(env, snapshots, label=label).show()


if __name__ == "__main__":
    main()
