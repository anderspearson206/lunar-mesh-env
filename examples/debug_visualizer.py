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

    # RL policy
    python examples/debug_visualizer.py --model nav_only_epidemic --checkpoint /path/to/checkpoint --steps 250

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
import os
import pickle
import sys

import numpy as np
import yaml
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider, Button, RadioButtons, TextBox

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lunar_mesh_env import LunarRoverMeshEnv, RadioMapModelNN
from lunar_mesh_env.marl_env_nav_only_epidemic import LunarRoverMeshNavOnlyEpidemicEnv
from lunar_mesh_env.marl_env_lozano_rl_nav import LunarRoverMeshLozanoRLNavEnv
from lunar_mesh_env.radio_model_lookup import RadioMapModelLookup
from lunar_mesh_env.pathfinding import a_star_search, a_star_search_rm
from lunar_mesh_env.episode_recorder import record_episode
from models.action_mask_model import TorchActionMaskModel
from models.mlp_nav_only_model import TorchMLPNavOnlyModel
from models.mlp_gat_lozano_model import TorchMLPGATLozanoModel

DEFAULT_CONFIG_PATH = os.path.join(_REPO_ROOT, "conf", "config.yaml")


def load_config(path):
    if not os.path.exists(path):
        print(f"Config file not found at {path} — using defaults.")
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


# Loaded once at import time (mirrors lunar_mesh_env.marl_env's pattern) so
# HM_PATH/DEFAULT_MAPS below can be built from it. --config only affects the
# astar/num_agents settings read fresh inside main(); to point this whole
# script at a different config file's map_name, edit DEFAULT_CONFIG_PATH's
# target file directly rather than relying on --config for this one value.
_module_config = load_config(DEFAULT_CONFIG_PATH)
_MAP_NAME = _module_config.get("map_name", "hm_18")
_DEFAULT_EVAL_SEEDS = _module_config.get("seeds", {}).get("eval", [199])

DATA_ROOT = "/home/paolo/Documents/lunar-mesh-env/DATA/radio_data_2/radio_data_2"
HM_PATH = f"{DATA_ROOT}/hm/{_MAP_NAME}.npy"
DEFAULT_MAPS = f"/home/paolo/Documents/lunar-mesh-env/DATA_MAPS/radio_maps_{_MAP_NAME}.npy"
_PRETRAINED = os.path.join(_REPO_ROOT, "RadioLunaDiff/pretrained_models_network")
MODEL_PATHS = {
    "k2_model":        os.path.join(_PRETRAINED, "k2unet/best_k2_model.pth"),
    "pmnet_model":     os.path.join(_PRETRAINED, "pmnet/best_pm_model.pt"),
    "diffusion_model": os.path.join(_PRETRAINED, "diffusion"),
}
_DEFAULT_NUM_AGENTS = 3
LATEST_CHECKPOINT_FILE = os.path.join(_REPO_ROOT, "conf", "latest_checkpoint.txt")


def read_latest_checkpoint(path=LATEST_CHECKPOINT_FILE):
    """Path written by train_ppo_nav_only_epidemic.py after training finishes,
    or None if that file doesn't exist yet (no training run has completed)."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        ckpt = f.read().strip()
    return ckpt or None


# model choice -> (env class, custom_model name, model class, custom_model_config)
_MODEL_REGISTRY = {
    "mlp": (LunarRoverMeshEnv, "action_mask_model", TorchActionMaskModel, {}),
    "nav_only_epidemic": (LunarRoverMeshNavOnlyEpidemicEnv, "mlp_nav_only_model", TorchMLPNavOnlyModel, {}),
    "lozano_rl_nav": (LunarRoverMeshLozanoRLNavEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"move_dirs": 9}),
}

_DEFAULT_ASTAR_CFG = {"algorithm": "4dir", "radio_weight": 0.0}


# ---------------------------------------------------------------------------
# A* baseline helpers (mirrors examples/diagnose_packet_fate.py)
# ---------------------------------------------------------------------------

def compute_path(env, agent_id, astar_cfg=_DEFAULT_ASTAR_CFG):
    agent = env.agent_map[agent_id]
    start = (int(agent.x), int(agent.y))
    goal = (int(agent.goal_x), int(agent.goal_y))
    if astar_cfg.get("algorithm", "4dir") == "8dir":
        path = a_star_search_rm(
            env.heightmap, env.bs_radio_map, start, goal,
            max_incline=env.MAX_INCLINE_PER_STEP,
            radio_weight=astar_cfg.get("radio_weight", 0.0),
        )
    else:
        path = a_star_search(
            env.heightmap, start, goal,
            max_incline=env.MAX_INCLINE_PER_STEP,
        )
    return path if path else []


def astar_action(env, agent_id):
    move = env.heuristic_move_action(agent_id)
    num_rovers = len(env.possible_agents)
    return [move] + [0] * (num_rovers + 1)


def make_astar_action_fn(astar_cfg=_DEFAULT_ASTAR_CFG):
    prev_goals = {}

    def action_fn(env, aid):
        agent = env.agent_map[aid]
        goal = (agent.goal_x, agent.goal_y)
        if prev_goals.get(aid) != goal or not agent.nav_path:
            agent.nav_path = compute_path(env, aid, astar_cfg)
            prev_goals[aid] = goal
        return astar_action(env, aid)

    return action_fn


def make_random_action_fn():
    def action_fn(env, aid):
        return env.action_space(aid).sample()
    return action_fn


def make_policy_action_fn(policy):
    def action_fn(env, aid):
        obs = env._get_obs(aid)
        action, _, _ = policy.compute_single_action(obs, policy_id="shared_policy", explore=False)
        return action
    return action_fn


# ---------------------------------------------------------------------------
# Env / policy construction
# ---------------------------------------------------------------------------

def build_radio_model(hm, maps_path):
    if maps_path:
        return RadioMapModelLookup(maps_path=maps_path, heightmap=hm, env_width=256, env_height=256)
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return RadioMapModelNN(model_paths=MODEL_PATHS, heightmap=hm, env_width=256, env_height=256,
                           dummy_mode=True, device=device)


def build_env(args, hm, radio_model, env_cls, num_agents=_DEFAULT_NUM_AGENTS):
    kwargs = dict(hm_path=HM_PATH, radio_model=radio_model, num_agents=num_agents,
                  render_mode=None, seed=args.seed, routing_protocol=args.routing)
    if env_cls is not LunarRoverMeshEnv:
        kwargs["packet_mode"] = "rate"
    env = env_cls(**kwargs)
    if args.ttl is not None:
        env.PACKET_TTL = args.ttl
    env.EP_MAX_TIME = args.steps
    if env_cls is LunarRoverMeshLozanoRLNavEnv:
        env.eps_nav = 0.0
    return env


def load_policy(args, obs_space, act_space, custom_model, model_cls, extra_cfg,
                num_agents=_DEFAULT_NUM_AGENTS):
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.models import ModelCatalog
    from ray.tune.registry import register_env
    from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

    env_cls, _, _, _ = _MODEL_REGISTRY[args.model]
    ModelCatalog.register_custom_model(custom_model, model_cls)

    def _probe_env_creator(config):
        hm = np.load(HM_PATH)
        radio_model = build_radio_model(hm, args.lookup_maps)
        raw_env = build_env(args, hm, radio_model, env_cls, num_agents)
        env = ParallelPettingZooEnv(raw_env)
        env.observation_space = raw_env.observation_spaces[raw_env.possible_agents[0]]
        env.action_space = raw_env.action_space(raw_env.possible_agents[0])
        return env

    register_env("lunar_mesh_debug_v1", _probe_env_creator)
    ray.init(ignore_reinit_error=True, num_gpus=0)

    cfg = (
        PPOConfig()
        .environment("lunar_mesh_debug_v1")
        .framework("torch")
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        .multi_agent(
            policies={"shared_policy": (None, obs_space, act_space, {})},
            policy_mapping_fn=lambda agent_id, *a, **k: "shared_policy",
        )
        .env_runners(num_env_runners=0)
        .resources(num_gpus=0)
        .training(model={
            "custom_model": custom_model,
            "_disable_preprocessor_api": True,
            "custom_model_config": extra_cfg,
        })
    )
    algo = cfg.build()
    try:
        algo.restore(args.checkpoint)
    except (ValueError, RuntimeError) as e:
        if "optimizer" in str(e).lower() or "parameter group" in str(e).lower():
            policy_pkl = os.path.join(args.checkpoint, "policies", "shared_policy", "policy_state.pkl")
            with open(policy_pkl, "rb") as f:
                policy_state = pickle.load(f)
            algo.get_policy("shared_policy").set_weights(policy_state["weights"])
            print(f"Warning: optimizer state skipped ({e})")
        else:
            raise
    return algo.get_policy("shared_policy")


def build_run(args, hm, radio_model, astar_cfg=_DEFAULT_ASTAR_CFG, num_agents=_DEFAULT_NUM_AGENTS):
    """Build (env, action_fn, label) for one recorded run, based on
    args.astar / args.model / args.checkpoint. Used for both the primary run
    and (with a field-overridden copy of args) the --compare-* run."""
    if args.astar:
        env = build_env(args, hm, radio_model, LunarRoverMeshEnv, num_agents)
        label = "A* (8dir)" if astar_cfg.get("algorithm") == "8dir" else "A* (4dir)"
        return env, make_astar_action_fn(astar_cfg), label

    env_cls, custom_model, model_cls, extra_cfg = _MODEL_REGISTRY[args.model]
    env = build_env(args, hm, radio_model, env_cls, num_agents)
    if args.checkpoint:
        obs_space = env.observation_space(env.possible_agents[0])
        act_space = env.action_space(env.possible_agents[0])
        policy = load_policy(args, obs_space, act_space, custom_model, model_cls, extra_cfg, num_agents)
        ckpt_name = os.path.basename(os.path.normpath(args.checkpoint))
        return env, make_policy_action_fn(policy), f"{args.model} [{ckpt_name}]"

    return env, make_random_action_fn(), "Random"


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
        self.selected = env.possible_agents[0]
        self.playing = False
        self.trail_mode = "bs"  # "bs" or "network"
        self.trails_all = True  # if False, only the selected rover's trail is drawn

        self.fig = plt.figure(figsize=(18, 9))
        # Widen the gap between the image row and the text row when a compare
        # run is loaded, so the trail legend fits below the images instead of
        # overlapping either the map or the state panel.
        hspace = 0.45 if compare_snapshots is not None else 0.25
        gs = self.fig.add_gridspec(nrows=3, ncols=3, width_ratios=[3, 3, 2], height_ratios=[4.2, 0.9, 0.4],
                                    hspace=hspace, wspace=0.3, top=0.93, bottom=0.24)
        self.sim_ax = self.fig.add_subplot(gs[0, 0])
        self.radio_ax = self.fig.add_subplot(gs[0, 1])
        self.text_ax = self.fig.add_subplot(gs[1, 0:2])
        self.text_ax.axis('off')
        self.buffer_ax = self.fig.add_subplot(gs[2, 0])
        self.tx_ax = self.fig.add_subplot(gs[:, 2])
        self.tx_ax.axis('off')

        if compare_snapshots is not None:
            handles = [
                Line2D([0], [0], color='gray', linestyle='solid', label=primary_label),
                Line2D([0], [0], color='gray', linestyle=self._COMPARE_DASH, label=compare_label),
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
        select_options = [f"Rover {self.labels[aid]}" for aid in env.possible_agents] + ["Base Station"]
        self.radio_select = RadioButtons(select_ax, select_options)
        self.radio_select.on_clicked(self._on_select)

        self.trail_btn = Button(trail_ax, "Trail: BS Signal")
        self.trail_btn.on_clicked(self._toggle_trail_mode)

        self.trail_scope_btn = Button(trail_scope_ax, "Trails: All Rovers")
        self.trail_scope_btn.on_clicked(self._toggle_trail_scope)

        self.seed_box = TextBox(seed_ax, "Seed  ", initial=str(env.seed))
        self.seed_box.on_submit(self._set_seed)

        self.timer = self.fig.canvas.new_timer(interval=200)
        self.timer.add_callback(self._on_timer)

        self._goto(0)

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

    def _draw_trail_set(self, ax, snapshots, upto_step, rovers, linestyle):
        rssi_key = self._TRAIL_RSSI_KEY[self.trail_mode]
        norm = mcolors.Normalize(vmin=-130, vmax=0)
        cmap = cm.get_cmap('viridis')
        upto_step = min(upto_step, len(snapshots) - 1)
        for aid in rovers:
            positions = [snapshots[i]["agents"][aid]["pos"] for i in range(upto_step + 1)]
            rssi_vals = [snapshots[i]["agents"][aid][rssi_key] for i in range(upto_step + 1)]
            if len(positions) < 2:
                continue
            points = np.array(positions).reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            seg_colors = [cmap(norm(v)) for v in rssi_vals[:-1]]
            lc = LineCollection(segments, colors=seg_colors, linewidths=2.5, alpha=0.85,
                                linestyles=linestyle, zorder=1.5)
            ax.add_collection(lc)

    def _draw_trajectories(self, ax, upto_step):
        """Traveled path for every rover (or just the selected one, per
        self.trails_all), up to and including the current step, colored along
        its length by signal strength (dBm), per self.trail_mode: connection
        to the BS, to the other rovers, or the best of either. If a compare
        run is loaded, its trail is overlaid dashed for the same rovers."""
        rovers = self.env.possible_agents if self.trails_all else [self.selected]
        self._draw_trail_set(ax, self.snapshots, upto_step, rovers, linestyle='solid')
        if self.compare_snapshots is not None:
            self._draw_trail_set(ax, self.compare_snapshots, upto_step, rovers,
                                 linestyle=self._COMPARE_DASH)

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
        self._draw_trajectories(self.sim_ax, i)
        self.sim_ax.set_title(f"Step {snap['step']}  |  Trail: {self._TRAIL_LABEL[self.trail_mode]}")

        self.radio_ax.clear()
        if self.selected == self.bs_id:
            self.env.render_radio_map(self.radio_ax, self.env.bs_radio_map, "Radio Map (Base Station)")
            self._update_text_bs(snap["bs"])
        else:
            adata = snap["agents"][self.selected]
            label = self.labels[self.selected]
            self.env.render_radio_map(self.radio_ax, adata["radio_map"], f"Radio Map (Rover {label})")
            self._update_text(adata)

        self._update_tx_log(i)
        self._update_buffer_chart(snap)
        self.fig.canvas.draw_idle()

    _TX_LOG_MAX_SHOWN = 40

    def _update_tx_log(self, upto_step):
        """History of packets sent BY the selected rover (or, for the Base
        Station, RECEIVED BY it), from step 0 up to and including upto_step,
        newest first."""
        is_bs = self.selected == self.bs_id
        self.tx_ax.clear()
        self.tx_ax.axis('off')
        who = "Base Station" if is_bs else f"Rover {self.labels[self.selected]}"
        verb = "Packets Received" if is_bs else "Packets Sent"
        self.tx_ax.set_title(f"{who} — {verb}", fontsize=10, fontweight='bold')

        entries = []
        for step_i in range(upto_step + 1):
            for tx in self.snapshots[step_i]["tx_log"]:
                node_key = "target" if is_bs else "sender"
                if tx[node_key] == self.selected:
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

    def _update_text(self, adata):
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

    def _toggle_trail_scope(self, evt):
        self.trails_all = not self.trails_all
        self.trail_scope_btn.label.set_text(
            "Trails: All Rovers" if self.trails_all else "Trails: Selected Only"
        )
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
    parser.add_argument("--model", choices=list(_MODEL_REGISTRY), default="mlp",
                        help="Env/model to use when --checkpoint is given (default: mlp)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="RLlib checkpoint dir. Omit to use the latest checkpoint recorded in "
                             f"{LATEST_CHECKPOINT_FILE} (written by train_ppo_nav_only_epidemic.py "
                             "after training); falls back to random actions if that file is missing.")
    parser.add_argument("--astar", action="store_true",
                        help="A* navigation baseline instead of an RL policy")
    parser.add_argument("--routing", default="none", choices=["none", "epidemic", "spray_and_wait"])
    parser.add_argument("--ttl", type=int, default=None)
    parser.add_argument("--seed", type=int, default=_DEFAULT_EVAL_SEEDS[0],
                        help=f"Held-out eval seed (default: {_DEFAULT_EVAL_SEEDS[0]}, "
                             f"from conf/config.yaml's seeds.eval: {_DEFAULT_EVAL_SEEDS})")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--lookup-maps", type=str, default=None)
    parser.add_argument("--compare-astar", action="store_true",
                        help="Overlay an A* baseline's trail for comparison")
    parser.add_argument("--compare-checkpoint", type=str, default=None,
                        help="Overlay a second RL policy's trail for comparison")
    parser.add_argument("--compare-model", choices=list(_MODEL_REGISTRY), default="mlp",
                        help="Env/model for --compare-checkpoint (default: mlp)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH,
                        help=f"YAML config path (default: {DEFAULT_CONFIG_PATH})")
    args = parser.parse_args()

    if not args.astar and not args.checkpoint:
        latest = read_latest_checkpoint()
        if latest:
            args.checkpoint = latest
            print(f"No --checkpoint given — using latest recorded checkpoint: {latest}")
        else:
            print(f"No --checkpoint given and {LATEST_CHECKPOINT_FILE} not found — using random actions.")

    config = load_config(args.config)
    astar_cfg = {**_DEFAULT_ASTAR_CFG, **config.get("astar", {})}
    num_agents = config.get("num_agents", _DEFAULT_NUM_AGENTS)
    print(f"A* config: {astar_cfg}")
    print(f"num_agents: {num_agents}")

    if args.lookup_maps is None and os.path.exists(DEFAULT_MAPS):
        args.lookup_maps = DEFAULT_MAPS
        print(f"Using precomputed radio maps: {args.lookup_maps}")

    hm = np.load(HM_PATH)
    radio_model = build_radio_model(hm, args.lookup_maps)

    env, action_fn, primary_label = build_run(args, hm, radio_model, astar_cfg, num_agents)
    print(f"Recording {args.steps} steps for primary run ({primary_label})...")
    snapshots = record_episode(env, action_fn, args.steps)
    print(f"Captured {len(snapshots)} snapshots.")

    compare_env, compare_action_fn = None, None
    compare_snapshots, compare_label = None, None
    if args.compare_astar or args.compare_checkpoint:
        compare_args = copy.copy(args)
        compare_args.astar = args.compare_astar
        compare_args.model = args.compare_model
        compare_args.checkpoint = args.compare_checkpoint
        compare_env, compare_action_fn, compare_label = build_run(
            compare_args, hm, radio_model, astar_cfg, num_agents)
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
