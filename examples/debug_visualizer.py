"""
Interactive step-through debug visualizer.

Unlike eval_ppo_checkpoint.py's GIF export (fixed-speed, forward-only), this
records one episode then lets you scrub back and forth through it, or play it
like an animation. Left panel: heightmap + agents (reuses
LunarRoverMeshEnv.render_simulation). Right panel: the radio map of ONE
selected agent (reuses LunarRoverMeshEnv.render_radio_map), switchable via
radio buttons. Bottom panel: the selected agent's state — position, buffer,
and RSSI/bandwidth per active connection.

Usage
-----
    # A* + epidemic baseline, no checkpoint needed
    python examples/debug_visualizer.py --astar --routing epidemic --ttl 100 --steps 250

    # Any heightmap that has a precomputed lookup radio map (default: conf map_name)
    python examples/debug_visualizer.py --astar --map hm_12 --routing epidemic --ttl 100

    # RL policy
    python examples/debug_visualizer.py --model nav_only_epidemic --checkpoint /path/to/checkpoint --steps 250

    # MPPI planner (weights/horizon in conf/config.yaml's `mpc:` section)
    python examples/debug_visualizer.py --mpc --routing epidemic --ttl 100 --steps 250

    # MPPI planner vs an A* baseline, same seed/scenario
    python examples/debug_visualizer.py --mpc --compare-astar --routing epidemic --ttl 100

    # Quick UI smoke test — random actions, no checkpoint
    python examples/debug_visualizer.py --steps 100

    # Compare a policy's trail against an A* baseline (same seed/scenario)
    python examples/debug_visualizer.py --model nav_only_epidemic --checkpoint /path/to/checkpoint \
        --compare-astar --routing epidemic --ttl 100 --steps 250

    # Compare two policies
    python examples/debug_visualizer.py --model nav_only_epidemic --checkpoint /path/to/ckpt_a \
        --compare-checkpoint /path/to/ckpt_b --compare-model lozano_rl_nav --steps 250
"""

import argparse
import copy
import math
import os
import sys

import numpy as np
import yaml
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider, Button, RadioButtons, TextBox

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lunar_mesh_env import LunarRoverMeshEnv
from lunar_mesh_env.marl_env import PACKET_SIZE_BITS
from lunar_mesh_env.algorithms import (
    DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG, DEFAULT_NUM_AGENTS, MODEL_CHOICES,
    load_config, hm_path, lookup_maps_path, build_radio_model, build_env,
    get_algorithm, make_probe_env_fn, model_is_radio_aware, obs_extra_for_model, read_latest_checkpoint,
    LATEST_CHECKPOINT_FILE,
)
from lunar_mesh_env.episode_recorder import record_episode

# Loaded once at import time so the default map/seeds can come from it. --config only
# affects the astar/mpc/num_agents settings read fresh inside main().
_module_config = load_config(DEFAULT_CONFIG_PATH)
_DEFAULT_MAP = _module_config.get("map_name", "hm_18")
_DEFAULT_EVAL_SEEDS = _module_config.get("seeds", {}).get("eval", [199])


def build_run(args, radio_model, astar_cfg=DEFAULT_ASTAR_CFG, num_agents=DEFAULT_NUM_AGENTS,
              mpc_cfg=None, astar_tuned_cfg=None, sector_restricted=False, agent_sectors=None, bs_pos=None):
    """Build (env, action_fn, label) for one recorded run, based on
    args.astar / args.mpc / args.model / args.checkpoint. Used for both
    the primary run and (with a field-overridden copy of args) the --compare-* run.
    sector_restricted/agent_sectors/bs_pos all use the same args.seed for both runs
    (compare_args is a copy of args), so the primary and compare envs get identical
    per-agent sectors/start positions/goal sequences/BS placement — a true
    side-by-side comparison under confinement. agent_sectors (explicit per-rover
    boxes, e.g. "confine rover_0 to a named crater") takes precedence over
    sector_restricted's auto equal-strip computation, same convention as build_env."""
    # lozano_dqn_noradio/lozano_rl_nav_noradio policies were trained on the paper-faithful
    # observation (TTL/region-distance, no radio info) — radio_aware must match the
    # checkpoint's model, or the env would hand it the wrong observation composition.
    # Same reasoning for obs_extra ("_linkaware"/"_lookahead" models).
    radio_aware = model_is_radio_aware(getattr(args, "model", None))
    obs_extra = obs_extra_for_model(getattr(args, "model", None))

    def make_env(env_cls):
        return build_env(args.map, radio_model, env_cls, num_agents, seed=args.seed,
                         routing=args.routing, ttl=args.ttl, steps=args.steps,
                         sector_restricted=sector_restricted, agent_sectors=agent_sectors,
                         bs_pos=bs_pos, radio_aware=radio_aware, obs_extra=obs_extra,
                         scripted_paths=getattr(args, "scripted_paths", None),
                         free_mask=getattr(args, "free_mask", None),
                         relay_agents=getattr(args, "relay_agents", None),
                         min_dbm_threshold=getattr(args, "min_dbm_threshold", None))

    if args.astar:
        spec = "astar"
    elif getattr(args, "astar_tuned", False):
        spec = "astar_tuned"
    elif getattr(args, "relay", None):
        spec = args.relay
    elif args.mpc:
        if getattr(args, "lozano_routing", False):
            # --model picks which comm checkpoint/feature-layout the MPC-driven comm
            # decision uses. "mlp" (the flag's default, unrelated to --mpc) and
            # "lozano_dqn" both mean the plain position-aware checkpoint, matching
            # this flag's original behavior before --model mattered here.
            comm_model = getattr(args, "model", None)
            if comm_model in (None, "mlp"):
                comm_model = "lozano_dqn"
            if comm_model == "lozano_dqn":
                spec = "mpc_lozano"
            elif comm_model == "lozano_dqn_linkaware":
                spec = "mpc_linkaware_7agents" if num_agents == 7 else "mpc_linkaware"
            else:
                raise ValueError(
                    f"--mpc --lozano-routing --model {comm_model}: no mpc_* comm spec "
                    "exists for this model (only lozano_dqn and lozano_dqn_linkaware "
                    "are wired to an MPC comm-decision spec)")
        else:
            spec = "mpc"
    elif args.checkpoint:
        spec = {"type": "ppo", "model": args.model, "checkpoint": args.checkpoint}
    else:
        spec = "random"
    probe_env_fn = make_probe_env_fn(args.map, args.lookup_maps, num_agents, seed=args.seed,
                                     routing=args.routing, ttl=args.ttl, steps=args.steps,
                                     radio_aware=radio_aware, obs_extra=obs_extra)
    alg = get_algorithm(spec, astar_cfg=astar_cfg, astar_tuned_cfg=astar_tuned_cfg,
                        mpc_cfg=mpc_cfg, probe_env_fn=probe_env_fn)
    return make_env(alg.env_cls), alg.make_action_fn(), alg.label




# ---------------------------------------------------------------------------
# Interactive scrubber
# ---------------------------------------------------------------------------

class EpisodeScrubber:
    _TRAIL_MODES = ["bs", "network", "all"]
    _TRAIL_RSSI_KEY = {"bs": "bs_rssi", "network": "network_rssi", "all": "all_rssi"}
    _TRAIL_LABEL = {"bs": "BS Signal", "network": "Network Signal", "all": "All Signal"}
    _COMPARE_DASH = (0, (10, 8))  # wide dash-gap pattern for the compare-run trail

    def __init__(self, env, snapshots, action_fn=None, max_steps=None,
                compare_env=None, compare_snapshots=None, compare_action_fn=None,
                primary_label="Primary", compare_label=None):
        self.env = env
        self.snapshots = snapshots
        self.action_fn = action_fn
        self.max_steps = max_steps if max_steps is not None else len(snapshots) - 1
        self.compare_env = compare_env
        self.compare_snapshots = compare_snapshots
        self.compare_action_fn = compare_action_fn
        self.primary_label = primary_label
        self.compare_label = compare_label
        self.bs_id = env.base_station.id
        self.labels = {aid: chr(ord('A') + i) for i, aid in enumerate(env.possible_agents)}
        self.full_label_to_aid = {f"Rover {self.labels[aid]}": aid for aid in env.possible_agents}
        self.full_label_to_aid["Base Station"] = self.bs_id
        self.uplink_id = "__uplink__"  # sentinel for self.selected, not a real agent/BS id
        self.full_label_to_aid["Uplink (BS)"] = self.uplink_id
        self.selected = env.possible_agents[0]
        self.playing = False

        # Fixed circular layout for the abstract packet-graph panel (identity-based,
        # not spatial -- unlike sim_ax's real terrain positions): BS at center,
        # rovers evenly spaced on a unit circle in possible_agents order.
        n = len(env.possible_agents)
        self.graph_pos = {self.bs_id: (0.0, 0.0)}
        for i, aid in enumerate(env.possible_agents):
            angle = 2 * math.pi * i / max(n, 1)
            self.graph_pos[aid] = (math.cos(angle), math.sin(angle))
        self.trail_mode = "bs"  # "bs" or "network"
        self.trails_all = True  # if False, only the selected rover's trail is drawn
        self.radio_map_mode = "signal"  # "signal" (continuous dBm) or "mask" (thresholded)
        # Planner rollouts exist only when a recorded run's action_fn published them
        # (currently the MPPI planner); the toggle is created only in that case.
        self.has_rollouts = any("debug" in s for s in snapshots) or (
            compare_snapshots is not None and any("debug" in s for s in compare_snapshots))
        self.show_rollouts = self.has_rollouts

        self.fig = plt.figure(figsize=(24, 9))
        # Widen the gap between the image row and the text row when a compare
        # run is loaded, so the trail legend fits below the images instead of
        # overlapping either the map or the state panel.
        hspace = 0.45 if compare_snapshots is not None else 0.25
        # 4th column (graph_ax) holds the abstract packet-graph view, same row as
        # sim_ax/radio_ax -- "next to the radio maps". tx_ax moves out to the new
        # last column; everything else keeps its original column span.
        gs = self.fig.add_gridspec(nrows=3, ncols=4, width_ratios=[3, 3, 3, 2], height_ratios=[4.2, 0.9, 0.4],
                                    hspace=hspace, wspace=0.3, top=0.93, bottom=0.24)
        self.sim_ax = self.fig.add_subplot(gs[0, 0])
        self.radio_ax = self.fig.add_subplot(gs[0, 1])
        self.graph_ax = self.fig.add_subplot(gs[0, 2])
        # Live cursor-position readout over both maps (sim_ax and radio_ax share the
        # same [0,width]x[0,height] coordinate system), for reading off sector-box
        # corners to pass to --agent-sectors -- figure-level text, not an axes child,
        # so it survives sim_ax.clear()/radio_ax.clear() every _goto.
        sim_pos0 = self.sim_ax.get_position()
        self.coord_text = self.fig.text(sim_pos0.x0, sim_pos0.y1 + 0.035, "",
                                        fontsize=9, family='monospace', va='bottom', ha='left')
        radio_pos0 = self.radio_ax.get_position()
        self.radio_coord_text = self.fig.text(radio_pos0.x0, radio_pos0.y1 + 0.035, "",
                                              fontsize=9, family='monospace', va='bottom', ha='left')
        self.clicked_points = []
        self.text_ax = self.fig.add_subplot(gs[1, 0:2])
        self.text_ax.axis('off')
        self.buffer_ax = self.fig.add_subplot(gs[2, 0])
        self.tx_ax = self.fig.add_subplot(gs[:, 3])
        self.tx_ax.axis('off')

        if compare_snapshots is not None:
            handles = [
                Line2D([0], [0], color='gray', linestyle='solid', label=primary_label),
                Line2D([0], [0], color='gray', linestyle='None', marker='o', markersize=5,
                      label=compare_label),
            ]
            sim_pos = self.sim_ax.get_position()
            radio_pos = self.radio_ax.get_position()
            legend_x = (sim_pos.x0 + radio_pos.x1) / 2
            legend_y = sim_pos.y0 - 0.02
            self.fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(legend_x, legend_y),
                            ncol=2, fontsize=9, framealpha=0.9, handlelength=4)

        slider_ax = self.fig.add_axes([0.15, 0.11, 0.55, 0.03])
        prev_ax = self.fig.add_axes([0.73, 0.11, 0.04, 0.03])
        play_ax = self.fig.add_axes([0.78, 0.11, 0.08, 0.03])
        next_ax = self.fig.add_axes([0.87, 0.11, 0.04, 0.03])
        select_ax = self.fig.add_axes([0.15, 0.02, 0.2, 0.08])
        trail_ax = self.fig.add_axes([0.40, 0.03, 0.2, 0.04])
        trail_scope_ax = self.fig.add_axes([0.62, 0.03, 0.2, 0.04])
        seed_ax = self.fig.add_axes([0.87, 0.045, 0.09, 0.04])

        self.slider = Slider(slider_ax, "Step", 0, len(snapshots) - 1, valinit=0, valstep=1)
        self.slider.on_changed(lambda v: self._goto(int(v)))

        self.prev_btn = Button(prev_ax, "<")
        self.prev_btn.on_clicked(lambda evt: self.slider.set_val(max(0, int(self.slider.val) - 1)))
        self.next_btn = Button(next_ax, ">")
        self.next_btn.on_clicked(lambda evt: self.slider.set_val(min(len(snapshots) - 1, int(self.slider.val) + 1)))
        self.play_btn = Button(play_ax, "Play")
        self.play_btn.on_clicked(self._toggle_play)

        select_ax.set_title("Select", fontsize=10, fontweight='bold')
        select_options = [f"Rover {self.labels[aid]}" for aid in env.possible_agents] + ["Base Station", "Uplink (BS)"]
        self.radio_select = RadioButtons(select_ax, select_options)
        self.radio_select.on_clicked(self._on_select)

        self.trail_btn = Button(trail_ax, "Trail: BS Signal")
        self.trail_btn.on_clicked(self._toggle_trail_mode)

        self.trail_scope_btn = Button(trail_scope_ax, "Trails: All Rovers")
        self.trail_scope_btn.on_clicked(self._toggle_trail_scope)

        radio_mode_ax = self.fig.add_axes([0.15, 0.16, 0.2, 0.04])
        self.radio_mode_btn = Button(radio_mode_ax, "Map: Signal (dBm)")
        self.radio_mode_btn.on_clicked(self._toggle_radio_map_mode)

        self.seed_box = TextBox(seed_ax, "Seed  ", initial=str(env.seed))
        self.seed_box.on_submit(self._set_seed)

        if self.has_rollouts:
            rollout_ax = self.fig.add_axes([0.73, 0.16, 0.18, 0.04])
            self.rollout_btn = Button(rollout_ax, "Rollouts: On")
            self.rollout_btn.on_clicked(self._toggle_rollouts)

        self.timer = self.fig.canvas.new_timer(interval=200)
        self.timer.add_callback(self._on_timer)

        self.fig.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        self.fig.canvas.mpl_connect('button_press_event', self._on_mouse_click)

        self._goto(0)

    def _on_mouse_move(self, event):
        have_pos = event.xdata is not None and event.ydata is not None
        self.coord_text.set_text(f"cursor: x={event.xdata:6.1f}  y={event.ydata:6.1f}"
                                 if event.inaxes == self.sim_ax and have_pos else "")
        self.radio_coord_text.set_text(f"cursor: x={event.xdata:6.1f}  y={event.ydata:6.1f}"
                                       if event.inaxes == self.radio_ax and have_pos else "")
        self.fig.canvas.draw_idle()

    def _on_mouse_click(self, event):
        """Left-click on either map (they share one coordinate system) to log a
        point -- click two opposite corners of a sector box and read the printed
        (x_min,x_max,y_min,y_max) off the console, ready to paste into
        --agent-sectors."""
        if event.inaxes not in (self.sim_ax, self.radio_ax) or event.xdata is None or event.button != 1:
            return
        self.clicked_points.append((event.xdata, event.ydata))
        print(f"clicked: ({event.xdata:.1f}, {event.ydata:.1f})")
        if len(self.clicked_points) >= 2:
            (x1, y1), (x2, y2) = self.clicked_points[-2:]
            x_min, x_max = sorted((x1, x2))
            y_min, y_max = sorted((y1, y2))
            print(f"  -> box from last 2 clicks: [{x_min:.1f}, {x_max:.1f}, {y_min:.1f}, {y_max:.1f}]")

    def _resolve(self, node_id):
        if node_id == self.env.base_station.id:
            return self.env.base_station
        return self.env.agent_map[node_id]

    def _display_name(self, node_id):
        if node_id in self.labels:
            return f"Rover {self.labels[node_id]}"
        if node_id == self.env.base_station.id:
            return "Base Station"
        return node_id

    @staticmethod
    def _rover_color(aid):
        """Matches LunarRoverMeshEnv.render_simulation's dot-color scheme exactly."""
        if aid == "rover_0":
            return 'blue'
        if aid == "rover_1":
            return 'purple'
        if aid == "rover_2":
            return 'green'
        return 'gray'

    def _draw_sectors(self, ax):
        """Outline each rover's confined region (sector_restricted's auto-strips or
        an --agent-sectors override), color-matched to _rover_color, so a custom
        scenario's geometry is visible at a glance instead of only inferable from
        where trails happen to cluster."""
        for aid, (x_min, x_max, y_min, y_max) in self.env.agent_sectors.items():
            color = self._rover_color(aid)
            ax.add_patch(Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                   linewidth=1.5, edgecolor=color, facecolor=color,
                                   alpha=0.12, zorder=0.5))
            ax.text(x_min + 2, y_max - 2, f"Rover {self.labels[aid]}", color=color,
                   fontsize=8, fontweight='bold', va='top', ha='left', zorder=0.6,
                   path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])

    def _update_buffer_chart(self, snap):
        self.buffer_ax.clear()
        aids = self.env.possible_agents
        values = [snap["agents"][aid]["dtn"]["num_packets"] for aid in aids]
        colors = [self._rover_color(aid) for aid in aids]
        labels = [f"Rover {self.labels[aid]}" for aid in aids]
        edge_widths = [3 if aid == self.selected else 1 for aid in aids]

        bars = self.buffer_ax.bar(labels, values, color=colors, edgecolor='black')
        for bar, lw in zip(bars, edge_widths):
            bar.set_linewidth(lw)
        for bar, v in zip(bars, values):
            self.buffer_ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(v),
                                ha='center', va='bottom', fontsize=6)

        self.buffer_ax.set_title("Buffer State", fontsize=8, fontweight='bold', pad=2)
        self.buffer_ax.set_ylim(0, max(values + [1]) * 1.3)
        self.buffer_ax.tick_params(axis='both', labelsize=6, length=2, pad=1)
        self.buffer_ax.spines[['top', 'right']].set_visible(False)

    _GRAPH_LINK_COLOR = {"green": "#2ca02c", "cyan": "#17becf"}  # matches marl_env.py's render_simulation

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
        """Abstract network-graph view: fixed circular layout (self.graph_pos --
        identity-based, not spatial, unlike sim_ax's real terrain positions),
        edges from the same snapshot fields render_simulation uses (red dashed =
        in range, colored = actually carried a transfer this step, with the
        packet count/ids), node size by current buffer fill. Highlights whichever
        node is selected via the Select radio buttons, same selection driving
        radio_ax/text_ax/buffer_ax/tx_ax -- no separate click handling needed."""
        ax = self.graph_ax
        ax.clear()
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.4, 1.4)
        ax.set_aspect('equal')
        ax.axis('off')
        pos = self.graph_pos
        # "Uplink (BS)" is a radio-map display option, not a distinct graph node --
        # fold it onto bs_id for highlighting, same pattern as _draw_trajectories.
        hl_id = self.bs_id if self.selected == self.uplink_id else self.selected

        for (u, v) in snap["all_visible_links"]:
            if u not in pos or v not in pos:
                continue
            (x0, y0), (x1, y1) = pos[u], pos[v]
            ax.plot([x0, x1], [y0, y1], color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=0.5)

        tx_this_step = snap["tx_log"]
        for (u, v), color in snap["custom_links"].items():
            if u not in pos or v not in pos:
                continue
            (x0, y0), (x1, y1) = pos[u], pos[v]
            edge_color = self._GRAPH_LINK_COLOR.get(color, color)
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
                ids = ", ".join(p["packet_id"] for p in packets[:2])
                suffix = f" (+{len(packets) - 2})" if len(packets) > 2 else ""
                bw_line = f"\n{util * 100:.0f}% BW" if util is not None else ""
                label_color = 'red' if (util is not None and util > 1.0) else edge_color
                ax.text(mx, my, f"{len(packets)} pkt{bw_line}\n{ids}{suffix}", fontsize=6,
                       color=label_color, ha='center', va='center', zorder=2.5, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.8,
                                edgecolor=label_color, linewidth=0.5))

        for aid in self.env.possible_agents:
            buf = snap["agents"][aid]["dtn"]["num_packets"]
            x, y = pos[aid]
            size = 300 + 40 * math.sqrt(buf)
            ax.scatter([x], [y], s=size, color=self._rover_color(aid), edgecolor='black',
                      linewidth=3 if aid == hl_id else 1, zorder=3)
            ax.annotate(self.labels[aid], xy=(x, y), ha='center', va='center',
                       color='white', fontweight='bold', fontsize=8, zorder=3.5)
            ax.text(x, y - 0.17, f"buf={buf}", ha='center', va='top', fontsize=6, zorder=3.5)

        bx, by = pos[self.bs_id]
        ax.scatter([bx], [by], s=450, color='black', marker='s', edgecolor='black',
                  linewidth=3 if hl_id == self.bs_id else 1, zorder=3)
        ax.annotate("BS", xy=(bx, by), ha='center', va='center', color='white',
                   fontweight='bold', fontsize=8, zorder=3.5)
        ax.text(bx, by - 0.2, f"recv={snap['bs']['num_packets_received']} "
                              f"dup={snap['bs']['num_duplicates_received']}",
               ha='center', va='top', fontsize=6, zorder=3.5)
        ax.set_title("Packet Graph", fontsize=9, fontweight='bold', pad=2)

    def _draw_trail_set(self, ax, snapshots, upto_step, rovers, linestyle, as_dots=False):
        """as_dots=True (the compare run) renders discrete scatter points instead of
        a connected line — unambiguous at a glance which trail is which even where
        the two trajectories overlap or cross, unlike a dashed line (which still
        reads as "a line" next to the primary's solid one)."""
        rssi_key = self._TRAIL_RSSI_KEY[self.trail_mode]
        norm = mcolors.Normalize(vmin=-130, vmax=0)
        cmap = cm.get_cmap('viridis')
        upto_step = min(upto_step, len(snapshots) - 1)
        for aid in rovers:
            positions = [snapshots[i]["agents"][aid]["pos"] for i in range(upto_step + 1)]
            rssi_vals = [snapshots[i]["agents"][aid][rssi_key] for i in range(upto_step + 1)]
            if len(positions) < 2:
                continue
            if as_dots:
                xs, ys = zip(*positions)
                ax.scatter(xs, ys, c=rssi_vals, cmap=cmap, norm=norm, s=18, alpha=0.85,
                          zorder=1.5, edgecolors='none')
                continue
            points = np.array(positions).reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            seg_colors = [cmap(norm(v)) for v in rssi_vals[:-1]]
            lc = LineCollection(segments, colors=seg_colors, linewidths=2.5, alpha=0.85,
                                linestyles=linestyle, zorder=1.5)
            ax.add_collection(lc)

    def _rollout_for(self, i):
        """The selected rover's planner rollout at step i, from whichever
        recorded run has one (primary first), or None."""
        for snaps in (self.snapshots, self.compare_snapshots):
            if snaps is not None and i < len(snaps):
                rollout = snaps[i].get("debug", {}).get(self.selected)
                if rollout is not None:
                    return rollout
        return None

    def _draw_rollouts(self, ax, rollout):
        """All sampled trajectories, coloured by cost rank (green = lowest cost),
        with the weight-averaged trajectory MPPI actually steers by on top."""
        if "positions" not in rollout:
            return
        pos, costs, w = rollout["positions"], rollout["costs"], rollout["weights"]
        # Rank, not raw cost: infeasible samples carry +1000 penalties that would
        # otherwise flatten the colour scale for everything else.
        rank = costs.argsort().argsort()
        order = np.argsort(-rank)                       # worst first, best drawn on top
        colors = cm.get_cmap('RdYlGn_r')(rank[order] / max(len(rank) - 1, 1))
        ax.add_collection(LineCollection(list(pos[order]), colors=colors, linewidths=0.9,
                                         alpha=0.45, zorder=1.6))

        plan = (w.astype(np.float64)[:, None, None] * pos).sum(axis=0)   # (H+1, 2)
        halo = [pe.withStroke(linewidth=4.5, foreground='white')]
        ax.plot(plan[:, 0], plan[:, 1], color='black', linewidth=2, zorder=1.8, path_effects=halo)
        ax.scatter(plan[0, 0], plan[0, 1], s=30, color='black', zorder=1.9)

    def _draw_trajectories(self, ax, upto_step):
        """Traveled path for every rover (or just the selected one, per
        self.trails_all), up to and including the current step, colored along
        its length by signal strength (dBm), per self.trail_mode: connection
        to the BS, to the other rovers, or the best of either. If a compare
        run is loaded, its trail is overlaid as scatter dots (not a line) for
        the same rovers, so it's unambiguous at a glance even where the two
        trajectories overlap or cross."""
        # Uplink (BS) is a radio-map display option, not a distinct trail-able node —
        # fold it onto bs_id here so it behaves exactly like "Base Station" selected,
        # not a new, unhandled id.
        trail_sel = self.bs_id if self.selected == self.uplink_id else self.selected
        rovers = self.env.possible_agents if self.trails_all else [trail_sel]
        self._draw_trail_set(ax, self.snapshots, upto_step, rovers, linestyle='solid')
        if self.compare_snapshots is not None:
            self._draw_trail_set(ax, self.compare_snapshots, upto_step, rovers,
                                 linestyle='solid', as_dots=True)

    def _goto(self, i):
        snap = self.snapshots[i]
        for aid, adata in snap["agents"].items():
            agent = self.env.agent_map[aid]
            agent.x, agent.y = adata["pos"]
            agent.goal_x, agent.goal_y = adata["goal"]
            agent.nav_path = adata["nav_path"]
            agent.energy = adata["energy"]
        self.env.base_station.x, self.env.base_station.y = snap["bs_pos"]
        self.env.custom_links = {
            (self._resolve(u), self._resolve(v)): c for (u, v), c in snap["custom_links"].items()
        }
        self.env.all_visible_links = [
            (self._resolve(u), self._resolve(v)) for u, v in snap["all_visible_links"]
        ]

        self.sim_ax.clear()
        self.env.render_simulation(self.sim_ax)
        self._draw_sectors(self.sim_ax)
        self._draw_trajectories(self.sim_ax, i)
        rollout = self._rollout_for(i) if self.show_rollouts else None
        if rollout is not None:
            self._draw_rollouts(self.sim_ax, rollout)
        title = f"Step {snap['step']}  |  Trail: {self._TRAIL_LABEL[self.trail_mode]}"
        if rollout is not None:
            title += f"  |  Rollouts: Rover {self.labels[self.selected]} (green = low cost)"
        self.sim_ax.set_title(title)

        self.radio_ax.clear()
        threshold = self.env.MIN_DBM_THRESHOLD if self.radio_map_mode == "mask" else None
        if self.selected == self.uplink_id:
            # bs_radio_map_uplink: fixed BS-as-RX, scanning TX -- the direction
            # bs_connected/bs_connected_frac actually measure, unlike bs_radio_map
            # (BS-as-TX). Genuinely noisier than every other option here (one pixel
            # from each of 65536 independently generated slabs, not one coherent
            # render) -- see lunar_mesh_env/marl_env.py's _compute_bs_radio_map_uplink.
            self.env.render_radio_map(self.radio_ax, self.env.bs_radio_map_uplink,
                                      "Radio Map (Uplink to BS)", threshold=threshold)
            self._update_text_bs(snap["bs"])
        elif self.selected == self.bs_id:
            self.env.render_radio_map(self.radio_ax, self.env.bs_radio_map,
                                      "Radio Map (Base Station)", threshold=threshold)
            self._update_text_bs(snap["bs"])
        else:
            adata = snap["agents"][self.selected]
            label = self.labels[self.selected]
            self.env.render_radio_map(self.radio_ax, adata["radio_map"],
                                      f"Radio Map (Rover {label})", threshold=threshold)
            self._update_text(adata, rollout)

        self._update_tx_log(i)
        self._update_buffer_chart(snap)
        self._draw_graph(snap)
        self.fig.canvas.draw_idle()

    _TX_LOG_MAX_SHOWN = 40

    def _update_tx_log(self, upto_step):
        """History of packets sent BY the selected rover (or, for the Base
        Station, RECEIVED BY it), from step 0 up to and including upto_step,
        newest first."""
        # "Uplink (BS)" is a radio-map display option (see self.uplink_id), not a
        # distinct loggable node -- treat it as the Base Station here too, resolving
        # to the real bs_id for the tx_log's own sender/target comparisons (self.selected
        # itself is the "__uplink__" sentinel string, which never matches a real id).
        is_bs = self.selected in (self.bs_id, self.uplink_id)
        log_id = self.bs_id if is_bs else self.selected
        self.tx_ax.clear()
        self.tx_ax.axis('off')
        who = "Base Station" if is_bs else f"Rover {self.labels[self.selected]}"
        verb = "Packets Received" if is_bs else "Packets Sent"
        self.tx_ax.set_title(f"{who} — {verb}", fontsize=10, fontweight='bold')

        entries = []
        for step_i in range(upto_step + 1):
            for tx in self.snapshots[step_i]["tx_log"]:
                node_key = "target" if is_bs else "sender"
                if tx[node_key] == log_id:
                    entries.append((step_i, tx))

        empty_msg = "(no packets received yet)" if is_bs else "(no packets sent yet)"
        if not entries:
            self.tx_ax.text(0.02, 0.97, empty_msg, transform=self.tx_ax.transAxes,
                            va='top', ha='left', fontsize=9, family='monospace')
            return

        col_label = "Source" if is_bs else "Target"
        other_key = "sender" if is_bs else "target"
        shown = entries[-self._TX_LOG_MAX_SHOWN:][::-1]
        lines = [
            f"{'Step':>5}  {col_label:<12}  {'Packet ID'}",
            f"{'-'*5}  {'-'*12}  {'-'*10}",
        ]
        if len(entries) > self._TX_LOG_MAX_SHOWN:
            lines.append(f"({len(entries) - self._TX_LOG_MAX_SHOWN} earlier not shown)")
        for step_i, tx in shown:
            other_name = self._display_name(tx[other_key])
            dup = " (dup)" if tx.get("duplicate") else ""
            lines.append(f"{step_i:>5}  {other_name:<12}  {tx['packet_id']}{dup}")

        lines.append("")
        lines.append(f"Total {'received' if is_bs else 'sent'}: {len(entries)}")

        self.tx_ax.text(0.02, 0.97, "\n".join(lines), transform=self.tx_ax.transAxes,
                        va='top', ha='left', fontsize=8, family='monospace')

    def _update_text(self, adata, rollout=None):
        self.text_ax.clear()
        self.text_ax.axis('off')
        dtn = adata["dtn"]
        lines = [
            f"Rover {self.labels[self.selected]}",
            f"  pos=({adata['pos'][0]:.1f}, {adata['pos'][1]:.1f})  "
            f"energy={adata['energy']:.0f}  "
            f"buffer={dtn['num_packets']} pkts ({dtn['payload_size']}/{dtn['buffer_size']} bits)  "
            f"bs_connected={adata['bs_connected']}",
            "  connections:",
        ]
        if rollout is not None and "weights" in rollout:
            # Effective sample size 1/sum(w^2): ~1 means the weighting has
            # collapsed onto a single sample; ~N means the samples count equally.
            w = rollout["weights"].astype(np.float64)
            lines.insert(2, f"  mppi: action={rollout['chosen_action']}  "
                            f"best cost={rollout['costs'].min():.1f}  "
                            f"effective samples={1.0 / np.sum(w ** 2):.1f}/{len(w)}")
        if adata["connections"]:
            for c in adata["connections"]:
                target_name = self._display_name(c["target"])
                lines.append(f"    -> {target_name:<12s} rssi={c['rssi']:7.2f} dBm  "
                             f"bandwidth={c['datarate_mbps']:7.2f} Mbps")
        else:
            lines.append("    (none)")
        self.text_ax.text(0.01, 0.95, "\n".join(lines), transform=self.text_ax.transAxes,
                          va='top', ha='left', fontsize=10, family='monospace')

    def _update_text_bs(self, bs_data):
        self.text_ax.clear()
        self.text_ax.axis('off')
        lines = [
            "Base Station",
            f"  pos=({bs_data['pos'][0]:.1f}, {bs_data['pos'][1]:.1f})  "
            f"received={bs_data['num_packets_received']}  "
            f"duplicates={bs_data['num_duplicates_received']}",
            "  connections:",
        ]
        if bs_data["connections"]:
            for c in bs_data["connections"]:
                target_name = self._display_name(c["target"])
                lines.append(f"    -> {target_name:<12s} rssi={c['rssi']:7.2f} dBm  "
                             f"bandwidth={c['datarate_mbps']:7.2f} Mbps")
        else:
            lines.append("    (none)")
        self.text_ax.text(0.01, 0.95, "\n".join(lines), transform=self.text_ax.transAxes,
                          va='top', ha='left', fontsize=10, family='monospace')

    def _on_select(self, label):
        self.selected = self.full_label_to_aid[label]
        self._goto(int(self.slider.val))

    def _toggle_trail_mode(self, evt):
        idx = self._TRAIL_MODES.index(self.trail_mode)
        self.trail_mode = self._TRAIL_MODES[(idx + 1) % len(self._TRAIL_MODES)]
        self.trail_btn.label.set_text(f"Trail: {self._TRAIL_LABEL[self.trail_mode]}")
        self._goto(int(self.slider.val))

    def _toggle_rollouts(self, evt):
        self.show_rollouts = not self.show_rollouts
        self.rollout_btn.label.set_text("Rollouts: On" if self.show_rollouts else "Rollouts: Off")
        self._goto(int(self.slider.val))

    def _toggle_trail_scope(self, evt):
        self.trails_all = not self.trails_all
        self.trail_scope_btn.label.set_text(
            "Trails: All Rovers" if self.trails_all else "Trails: Selected Only"
        )
        self._goto(int(self.slider.val))

    def _toggle_radio_map_mode(self, evt):
        self.radio_map_mode = "mask" if self.radio_map_mode == "signal" else "signal"
        label = "Map: Threshold Mask" if self.radio_map_mode == "mask" else "Map: Signal (dBm)"
        self.radio_mode_btn.label.set_text(label)
        self._goto(int(self.slider.val))

    def _set_seed(self, text):
        """Re-record the episode(s) at a new seed and reload the scrubber."""
        try:
            new_seed = int(text)
        except ValueError:
            print(f"Invalid seed: {text!r} — must be an integer.")
            self.seed_box.set_val(str(self.env.seed))
            return

        if self.action_fn is None:
            print("No action_fn available — can't re-record (this scrubber was built from pre-recorded snapshots only).")
            return

        was_playing = self.playing
        if was_playing:
            self._toggle_play(None)

        print(f"Reloading episode at seed={new_seed}...")
        self.env.seed = new_seed
        self.snapshots = record_episode(self.env, self.action_fn, self.max_steps)
        if self.compare_env is not None and self.compare_action_fn is not None:
            self.compare_env.seed = new_seed
            self.compare_snapshots = record_episode(self.compare_env, self.compare_action_fn, self.max_steps)
        print(f"Reloaded {len(self.snapshots)} snapshots at seed={new_seed}.")

        self.slider.valmax = len(self.snapshots) - 1
        self.slider.ax.set_xlim(self.slider.valmin, self.slider.valmax)
        self.slider.set_val(0)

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

    def show(self):
        plt.show()


# ---------------------------------------------------------------------------
# Episode metrics (second, static figure — not tied to the step scrubber)
# ---------------------------------------------------------------------------

def plot_episode_metrics(env, snapshots, compare_snapshots=None,
                         primary_label="Primary", compare_label=None):
    """Full-episode overview: BS packets received over time, and each rover's
    RSSI-to-BS trajectory. If a compare run was recorded, both metrics overlay
    it dashed, matching the main figure's solid/dashed convention."""
    labels = {aid: chr(ord('A') + i) for i, aid in enumerate(env.possible_agents)}
    has_compare = compare_snapshots is not None

    fig, (bs_ax, rssi_ax) = plt.subplots(2, 1, figsize=(10, 8))
    fig.suptitle("Episode Metrics", fontsize=13, fontweight='bold')

    # --- Packets received at Base Station ---
    steps = [s["step"] for s in snapshots]
    received = [s["bs"]["num_packets_received"] for s in snapshots]
    bs_ax.plot(steps, received, color='black', linewidth=2, label=primary_label)
    if has_compare:
        c_steps = [s["step"] for s in compare_snapshots]
        c_received = [s["bs"]["num_packets_received"] for s in compare_snapshots]
        bs_ax.plot(c_steps, c_received, color='black', linewidth=2,
                  linestyle=EpisodeScrubber._COMPARE_DASH, label=compare_label)
    bs_ax.set_title("Packets Received at Base Station")
    bs_ax.set_xlabel("Step")
    bs_ax.set_ylabel("Cumulative packets received")
    bs_ax.grid(alpha=0.3)
    if has_compare:
        bs_ax.legend(fontsize=8, handlelength=4)

    # --- RSSI to BS per rover ---
    for aid in env.possible_agents:
        color = EpisodeScrubber._rover_color(aid)
        rssi = [s["agents"][aid]["bs_rssi"] for s in snapshots]
        rssi_ax.plot(steps, rssi, color=color, linewidth=1.5)
        if has_compare:
            c_rssi = [s["agents"][aid]["bs_rssi"] for s in compare_snapshots]
            rssi_ax.plot(c_steps, c_rssi, color=color, linewidth=1.5,
                        linestyle=EpisodeScrubber._COMPARE_DASH)
    rssi_ax.set_title("RSSI to Base Station per Rover")
    rssi_ax.set_xlabel("Step")
    rssi_ax.set_ylabel("Signal (dBm)")
    rssi_ax.grid(alpha=0.3)

    rover_handles = [
        Line2D([0], [0], color=EpisodeScrubber._rover_color(aid), lw=2, label=f"Rover {labels[aid]}")
        for aid in env.possible_agents
    ]
    rover_legend = rssi_ax.legend(handles=rover_handles, loc='lower left', fontsize=8, title="Rover")
    if has_compare:
        rssi_ax.add_artist(rover_legend)
        style_handles = [
            Line2D([0], [0], color='gray', linestyle='solid', label=primary_label),
            Line2D([0], [0], color='gray', linestyle=EpisodeScrubber._COMPARE_DASH, label=compare_label),
        ]
        rssi_ax.legend(handles=style_handles, loc='lower right', fontsize=8, title="Run", handlelength=4)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CHOICES, default="mlp",
                        help="Env/model to use when --checkpoint is given (default: mlp)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="RLlib checkpoint dir. Omit to use the latest checkpoint recorded in "
                             f"{LATEST_CHECKPOINT_FILE} (written by train_ppo_nav_only_epidemic.py "
                             "after training); falls back to random actions if that file is missing.")
    primary_mode = parser.add_mutually_exclusive_group()
    primary_mode.add_argument("--astar", action="store_true",
                              help="A* navigation baseline instead of an RL policy")
    primary_mode.add_argument("--astar-tuned", action="store_true",
                              help="A* with radio-weighted pathing (lunar_mesh_env/pathfinding.py's "
                                   "radio_weight term, biased toward env.bs_radio_map) instead of "
                                   "plain --astar's untuned radio_weight=0.0 -- tune via --astar-params")
    primary_mode.add_argument("--relay", nargs="?", const="relay", default=None, metavar="SPEC",
                              help="Goal-free relay planner for the scenario's relay_agents "
                                   "(see conf/scenarios/gasworks_relay.yaml). Optional SPEC: 'relay' "
                                   "(default), 'relay:<horizon_steps>:<margin_db>' for a more mobile "
                                   "relay, e.g. relay:24:2, or 'relay_fixed:<x>:<y>' to park it.")
    primary_mode.add_argument("--mpc", action="store_true",
                              help="MPPI planner (lunar_mesh_env/mpc_planner.py); tune it via the "
                                   "`mpc:` section of conf/config.yaml")
    parser.add_argument("--lozano-routing", action="store_true",
                        help="With --mpc: route packets via the trained Lozano single-edge DQN "
                             "instead of --routing's protocol (mirrors examples/benchmark.py's "
                             "mpc_lozano spec — resolves the DQN checkpoint via the \"latest\" "
                             "pointer, same as mpc_lozano/astar_tuned_dqn). The DQN's own internal "
                             "routing_protocol='none' override takes precedence regardless of "
                             "--routing's value. Requires --mpc.")
    parser.add_argument("--routing", default="none", choices=["none", "epidemic", "spray_and_wait"])
    parser.add_argument("--ttl", type=int, default=None)
    parser.add_argument("--seed", type=int, default=_DEFAULT_EVAL_SEEDS[0],
                        help=f"Held-out eval seed (default: {_DEFAULT_EVAL_SEEDS[0]}, "
                             f"from conf/config.yaml's seeds.eval: {_DEFAULT_EVAL_SEEDS})")
    parser.add_argument("--map", type=str, default=_DEFAULT_MAP,
                        help=f"Heightmap name (default: {_DEFAULT_MAP}, from conf/config.yaml's map_name)")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--lookup-maps", type=str, default=None)
    parser.add_argument("--num-agents", type=int, default=None,
                        help="Override config num_agents (default: config.yaml's num_agents, 2) -- "
                             "needed to visualize a custom scenario built for a different agent "
                             "count, e.g. a 3-rover --agent-sectors layout.")
    compare_mode = parser.add_mutually_exclusive_group()
    compare_mode.add_argument("--compare-astar", action="store_true",
                              help="Overlay an A* baseline's trail for comparison")
    compare_mode.add_argument("--compare-astar-tuned", action="store_true",
                              help="Overlay A* radio-tuned pathing's trail for comparison "
                                   "(uses the same --astar-params as primary --astar-tuned)")
    compare_mode.add_argument("--compare-relay", nargs="?", const="relay", default=None, metavar="SPEC",
                              help="Record a second run with the goal-free relay planner (same SPEC "
                                   "forms as --relay, e.g. relay:geo or relay:static) and show it side "
                                   "by side with the primary run.")
    compare_mode.add_argument("--compare-mpc", action="store_true",
                              help="Overlay the MPPI planner's trail for comparison")
    parser.add_argument("--compare-checkpoint", type=str, default=None,
                        help="Overlay a second RL policy's trail for comparison")
    parser.add_argument("--compare-model", choices=MODEL_CHOICES, default="mlp",
                        help="Env/model for --compare-checkpoint (default: mlp)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH,
                        help=f"YAML config path (default: {DEFAULT_CONFIG_PATH})")
    parser.add_argument("--mpc-params", type=str, default=None,
                        help="YAML file (e.g. an Optuna results/optuna/<study>/pareto/trial_N.yaml) "
                             "whose `mpc:` values override conf/planner/mpc.yaml for this run — "
                             "mirrors examples/benchmark.py's --mpc-params. Needed because "
                             "load_config() always re-merges conf/planner/mpc.yaml over any inline "
                             "mpc: section in --config, so --config alone can't apply a tuned trial.")
    parser.add_argument("--astar-params", type=str, default="results/optuna_astar/run1/pareto/trial_15.yaml",
                        help="YAML file whose `astar:` values override conf/planner/astar.yaml's "
                             "defaults for --astar-tuned — mirrors the same flag in "
                             "examples/experiment_general_baseline.py etc. (default: the radio_weight="
                             "0.354 value used throughout that benchmark series). Ignored unless "
                             "--astar-tuned is set.")
    parser.add_argument("--sector-restricted", action="store_true",
                        help="CADRE-style: confine each rover's start position and every goal it's "
                             "ever assigned to its own vertical map strip — see examples/benchmark.py's "
                             "--sector-restricted. Primary and --compare-* runs share args.seed, so "
                             "both get identical sectors/positions for a true side-by-side comparison.")
    parser.add_argument("--agent-sectors", type=str, default=None,
                        help='JSON dict mapping rover id -> [x_min,x_max,y_min,y_max], e.g. '
                             '\'{"rover_0": [81,141,77,137], "rover_1": [90,250,60,250]}\'. Explicit '
                             "per-rover boxes (e.g. \"confine rover_0 to a named crater\") -- takes "
                             "precedence over --sector-restricted's auto equal-strip computation.")
    parser.add_argument("--bs-pos", type=str, default=None,
                        help='Fixed base-station position as "x,y", e.g. "250,250" -- skips reset()\'s '
                             "random uniform placement (e.g. \"place the BS far from a specific rover's "
                             "confined region\").")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Scenario YAML (e.g. conf/scenarios/gasworks.yaml): sets the map, rover "
                             "count, BS position and scripted rover routes (drawn dotted on the map). "
                             "Explicit --map/--num-agents/--bs-pos still win over what it sets "
                             "for rover count and BS; the map always comes from the scenario.")
    args = parser.parse_args()
    args.scripted_paths = args.free_mask = args.relay_agents = args.min_dbm_threshold = None
    if args.scenario:
        from lunar_mesh_env.scenario import load_scenario
        scn = load_scenario(args.scenario)
        args.map = scn["map"]
        args.scripted_paths, args.free_mask = scn["scripted_paths"], scn["free_mask"]
        args.relay_agents = scn["relay_agents"]
        args.min_dbm_threshold = scn["min_dbm_threshold"]
        if args.ttl is None and scn["ttl"] is not None:
            args.ttl = scn["ttl"]
        if args.num_agents is None:
            args.num_agents = scn["num_agents"]
        if not args.bs_pos:
            args.bs_pos = ",".join(str(v) for v in scn["bs_pos"]) if scn["bs_pos"] else None
    if args.agent_sectors:
        import json
        args.agent_sectors = {k: tuple(v) for k, v in json.loads(args.agent_sectors).items()}
    if args.scenario and not args.agent_sectors and scn["agent_sectors"]:
        args.agent_sectors = scn["agent_sectors"]
    if args.bs_pos:
        args.bs_pos = tuple(float(v) for v in args.bs_pos.split(","))

    if args.lozano_routing and not args.mpc:
        parser.error("--lozano-routing requires --mpc")

    if not args.astar and not args.mpc and not args.relay and not args.checkpoint:
        latest = read_latest_checkpoint()
        if latest:
            args.checkpoint = latest
            print(f"No --checkpoint given — using latest recorded checkpoint: {latest}")
        else:
            print(f"No --checkpoint given and {LATEST_CHECKPOINT_FILE} not found — using random actions.")

    config = load_config(args.config)
    astar_cfg = {**DEFAULT_ASTAR_CFG, **config.get("astar", {})}
    num_agents = args.num_agents if args.num_agents is not None else config.get("num_agents", DEFAULT_NUM_AGENTS)
    mpc_cfg = dict(config.get("mpc", {}))
    if args.mpc_params:
        import yaml
        with open(args.mpc_params) as f:
            override = yaml.safe_load(f) or {}
        mpc_cfg.update(override.get("mpc", override))
        print(f"MPC overrides from {args.mpc_params}: {override.get('mpc', override)}")
    astar_tuned_cfg = dict(astar_cfg)
    if args.astar_params:
        import yaml
        with open(args.astar_params) as f:
            override = yaml.safe_load(f) or {}
        astar_tuned_cfg.update(override.get("astar", override))
        if args.astar_tuned:
            print(f"A* tuned overrides from {args.astar_params}: {override.get('astar', override)}")
    print(f"A* config: {astar_cfg}")
    if args.mpc or args.compare_mpc:
        print(f"MPC config: {mpc_cfg}")
    if args.lozano_routing:
        print("Routing: Lozano single-edge DQN (--routing ignored; resolving checkpoint via \"latest\")")
    print(f"num_agents: {num_agents}")

    if args.lookup_maps is None:
        args.lookup_maps = lookup_maps_path(args.map)
        if args.lookup_maps:
            print(f"Using precomputed radio maps: {args.lookup_maps}")

    print(f"Map: {args.map}")
    hm = np.load(hm_path(args.map))
    radio_model = build_radio_model(hm, args.lookup_maps)
    if args.scenario and scn["low_rate_mbps"]:
        radio_model.set_low_rate(scn["low_rate_mbps"], args.min_dbm_threshold or -82.0)

    env, action_fn, primary_label = build_run(args, radio_model, astar_cfg, num_agents, mpc_cfg,
                                              astar_tuned_cfg=astar_tuned_cfg,
                                              sector_restricted=args.sector_restricted,
                                              agent_sectors=args.agent_sectors, bs_pos=args.bs_pos)
    print(f"Recording {args.steps} steps for primary run ({primary_label})...")
    snapshots = record_episode(env, action_fn, args.steps)
    print(f"Captured {len(snapshots)} snapshots.")

    compare_env, compare_action_fn = None, None
    compare_snapshots, compare_label = None, None
    if args.compare_astar or args.compare_astar_tuned or args.compare_mpc or args.compare_relay or args.compare_checkpoint:
        compare_args = copy.copy(args)
        compare_args.astar = args.compare_astar
        compare_args.astar_tuned = args.compare_astar_tuned
        compare_args.mpc = args.compare_mpc
        compare_args.relay = args.compare_relay   # not the primary's --relay: the compare run picks its own
        compare_args.model = args.compare_model
        compare_args.checkpoint = args.compare_checkpoint
        compare_env, compare_action_fn, compare_label = build_run(
            compare_args, radio_model, astar_cfg, num_agents, mpc_cfg,
            astar_tuned_cfg=astar_tuned_cfg,
            sector_restricted=args.sector_restricted,
            agent_sectors=args.agent_sectors, bs_pos=args.bs_pos)
        print(f"Recording {args.steps} steps for compare run ({compare_label})...")
        compare_snapshots = record_episode(compare_env, compare_action_fn, args.steps)
        print(f"Captured {len(compare_snapshots)} compare snapshots.")

    plot_episode_metrics(env, snapshots, compare_snapshots=compare_snapshots,
                        primary_label=primary_label, compare_label=compare_label)

    print("Launching scrubber...")
    EpisodeScrubber(env, snapshots, action_fn=action_fn, max_steps=args.steps,
                    compare_env=compare_env, compare_snapshots=compare_snapshots,
                    compare_action_fn=compare_action_fn,
                    primary_label=primary_label, compare_label=compare_label).show()


if __name__ == "__main__":
    main()
