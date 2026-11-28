# Interesting scenarios log (for paper writing)

Running log of designed scenarios, what they test, the numbers, and where the full
data lives. Add a new `##` entry per scenario as we find/build more. Each entry is
meant to be self-contained enough to turn directly into a paper subsection.

All experiments use the formalized 9/12-method benchmark infrastructure
(`lunar_mesh_env/benchmark.py`, `examples/benchmark.py`) on the 35-map pool
(`hm_0`-`hm_34`), train/test split hm_0-25 / hm_26-34, unless noted otherwise.
MPC always refers to the tuned MPPI planner (Optuna trial 57,
`results/optuna/train0_25/pareto/trial_57.yaml`); "A* tuned" refers to tuned
`radio_weight` (Optuna trial 15, `results/optuna_astar/run1/pareto/trial_15.yaml`,
radio_weight=0.354).

---

## 1. Baseline formalized comparison (9/12 methods, 2/3/4 agents)

**What it tests:** head-to-head comparison of every method (A* variants, MPC
variants, Lozano DQN comm-only RL, Joint PPO nav+comm) on the held-out test split,
at increasing agent counts.

**Setup:** standard scenario, no sector restriction, no bursts. 9 test maps x 2
seeds x 250 steps.

**Key finding:** A* (plain and tuned) leads goals_completed outright at every
agent count once execution-layer bugs were fixed (see Bugs Found, below) — this
matches theoretical expectation for a complete/admissible planner. Lozano DQN
(comm-only RL on top of A* nav) is the efficiency standout: ties A*'s nav exactly
(by construction — same navigation), cuts duplicate packets ~100x vs epidemic
flooding, and runs ~10-17x faster per step than any search/MPC planner. Joint PPO
(RL nav + RL comm) is the consistent underperformer on goals_completed and
delivery_ratio at 2-3 agents, closing much of the gap by 4 agents.

**Full data:** `results/benchmark/formalized_12method_2_3_4agents_summary.csv`
(tidy CSV, 216 rows: 12 methods x 6 metrics x 3 agent counts). Source runs:
- 2 agents: `results/benchmark/20261005_171732_formalized_12method_2agents/`
- 3 agents: `results/benchmark/20261005_103523_formalized_12method_3agents_v2/`
- 4 agents: `results/benchmark/20261005_011619_formalized_12method_4agents/`

**Sanity check used throughout:** `dqn`/`astar_tuned_dqn`'s goals_completed and
bs_connected_frac match plain `astar`/`astar_tuned` *exactly* at every agent count
— proof their navigation is byte-for-byte shared, isolating the "what does
comm-only RL contribute" question cleanly.

---

## 2. CADRE-style sector restriction (A* vs MPC, 2/3 agents)

**What it tests:** whether MPC's live peer/BS-position awareness (its cost
function scores throughput at the *current* rollout position, every replanning
step) produces a measurable comms advantage over A* (zero peer-awareness,
BS-awareness only via a static `radio_weight` bias) when rovers are confined to
non-overlapping zones (a real NASA CADRE mission structure).

**Setup:** `LunarRoverMeshEnv(sector_restricted=True)` — each rover confined to
its own equal-width vertical map strip (start position + every goal it's ever
assigned) for the whole episode. 2 or 3 agents, standard 9-map test split.

**Key finding (2 agents, plain A* vs MPC):** MPC wins decisively and
significantly on every comm metric while giving up a small, partly-significant
amount of path efficiency:

| Metric | astar | mpc | mean diff | Wilcoxon p |
|---|---|---|---|---|
| path_efficiency_first_goal | 1.110 | 1.065 | −0.045 | 0.0078 |
| unique_packets | 7149 | 7476 | +327 | 0.0195 |
| delivery_ratio | 0.715 | 0.748 | +0.033 | 0.0195 |
| bs_connected_frac | 0.578 | 0.613 | +0.035 | 0.0078 |
| mean_rssi_bs (dB) | −76.8 | −75.5 | +1.37 | 0.0078 |

**Important nuance — A* tuned closes most of the gap:** re-running with
`radio_weight=0.354` instead of 0.0 (still zero peer-awareness, only a static
BS-signal bias) makes the comm-metric gap vanish statistically (unique_packets
p: 0.0195→0.945; delivery_ratio p: 0.0195→0.945; bs_connected_frac p:
0.0078→0.203) — BS-signal-strong terrain and peer-signal-strong terrain are
apparently correlated (likely both favor high ground/open sightlines), so a
BS-tuned A* incidentally recovers much of MPC's peer-connectivity advantage
*without ever having a peer-position mechanism*. MPC's genuine edge here is
closer to "gets this automatically, no per-scenario tuning needed" than "can do
something A* fundamentally cannot." **Caveat for any `radio_weight` sensitivity
claim: verify empirically before asserting a tuning-independent conclusion** —
an earlier blanket claim ("structurally cannot, regardless of tuning") was
wrong and had to be corrected after checking the tuned value.

**3-agent re-run:** same direction on every comm metric (MPC wins 8/9 maps on
unique_packets/delivery_ratio/bs_connected_frac/mean_rssi_bs) but weaker
significance (p: 0.09-0.13 vs 0.008-0.02 at 2 agents) — A*'s raw goals_completed
lead also grew (−2.22 mean diff vs −0.56 at 2 agents). MPC's compute-time
advantage also shrank sharply (its per-step cost scales with the number of other
agents evaluated in the comm cost loop; A*'s doesn't).

**Full data:**
- 2 agents, plain A*: `results/benchmark/20261005_113617_sector_astar_vs_mpc/`
- 2 agents, A* tuned: `results/benchmark/20261005_124215_sector_astartuned_vs_mpc_2agents/`
- 3 agents, plain A*: `results/benchmark/20261005_125920_sector_astar_vs_mpc_3agents/`

**Reproduce visually:**
```
python examples/debug_visualizer.py --astar --compare-mpc \
  --mpc-params results/optuna/train0_25/pareto/trial_57.yaml \
  --sector-restricted --map hm_26 --seed 99 --routing epidemic --ttl 5 --steps 250
```

---

## 3. min_dbm_threshold sensitivity (sector-restricted, 2 agents)

**What it tests:** whether the MPC-vs-A* comm-metric gap (scenario 2) depends on
how permissive the "connected" RSSI threshold is.

**Setup:** same as scenario 2 (plain A*), rerun with `min_dbm_threshold=-100`
instead of the default −82 dBm.

**Key finding:** navigation metrics (goals_completed, path_efficiency,
mean_rssi_bs, energy_used, distance_travelled) are *exactly* identical between
the two threshold settings — correct, since the threshold only gates boolean
connectivity bookkeeping, never A*'s path cost or MPC's throughput terms (both
work off continuous RSSI). The MPC-vs-A* gap **shrinks** at the looser threshold
(unique_packets/delivery_ratio p: 0.0195→0.078) because both planners approach a
delivery ceiling (median delivery_ratio jumps from ~0.80-0.87 to ~0.91-0.92) —
less room left for MPC's reactivity to matter when connectivity is already
abundant for everyone. **Takeaway for the paper: MPC's reactive advantage is
largest when connectivity is the scarce, binding constraint** — this threshold
sweep is a clean way to show that directly.

**Full data:** `results/benchmark/20261005_142433_sector_astar_vs_mpc_mindbm-100/`

---

## 4. Radio shadow / global-planning advantage for A* (single agent)

**What it tests:** the reverse question — where does A*'s *global* search beat
MPC's rolling horizon (`horizon=3` ≈ 12 pixels of lookahead per replanning step)?
Hypothesis: a long-range, static detour around a BS signal shadow that only pays
off beyond MPC's effective horizon.

**Method:** searched all 35 maps for craters/depressions with
`depression_index(pixel) = local_max_height_in_25px_radius - height(pixel)`
correlated against `residual(pixel) = actual_RSSI - distance-only-path-loss-model_RSSI`
(regression residual, so pure distance effects are factored out), averaged over 5
different random BS placements per map. Negative correlation = terrain reliably
makes signal worse than distance alone predicts, for multiple independent BS
positions — i.e. a *real*, BS-position-independent terrain shadow, not a
one-placement coincidence.

**Result — maps with the strongest confirmed crater shadows** (ranked by most
negative correlation, i.e. strongest terrain-shadow evidence):

| Map | Correlation | Worst cell (x,y) | Depression depth | Residual there |
|---|---|---|---|---|
| hm_5 | −0.653 | (83,147) | 5.2 | −33.6 dB |
| hm_2 | −0.647 | (17,102) | 6.2 | −28.0 dB |
| hm_19 | −0.644 | (173,222) | 3.6 | −17.2 dB |
| hm_11 | −0.618 | (111,107) | 8.9 | −26.8 dB |
| hm_24 | −0.613 | (201,177) | 3.9 | −31.7 dB |
| hm_13 | −0.610 | (119,106) | 3.6 | −20.3 dB |
| hm_27 | −0.580 | (26,195) | 3.4 | −28.8 dB |
| hm_26 | −0.570 | (189,4) | 8.4 | −23.1 dB |

`hm_26`/`hm_27` are in the official held-out test split — used throughout this
project's whole benchmark suite — so the detour demo below landing on `hm_27`
wasn't a cherry-picked fluke; the map independently confirmed real shadowing.

**Verified single-episode demo** (map=hm_27, seed=211, single rover,
start=(173.8,235.2), goal=(0.1,250.1)) — a genuine, costed trade-off, not a free
lunch:

| Method | Steps to goal | Mean RSSI | Frac. connected (>−82 dBm) |
|---|---|---|---|
| A* untuned (radio_weight=0) | 41 | −97.47 | 0.220 |
| **A* tuned (radio_weight=3.0)** | 53 (+12, ~29% longer) | **−78.51** (+18.96 dB) | **0.566** (2.6x) |
| MPC (tuned, horizon=3) | 42 | −96.99 | 0.238 |

MPC ends up statistically indistinguishable from the naive/direct path — its
horizon simply can't see the detour's payoff. **Methodology note:** the first
candidate search (idealized A*-path-cost proxy, comparing radio_weight=0 vs 3.0
Pareto-front paths) found a scenario that did *not* hold up under full
simulation — the discrete pursuit controller's lookahead smoothing (radius=12,
needed to fix the oscillation bug, see Bugs Found) cuts corners on a fine-grained
weave, defeating a detour that looked good on paper. Had to re-search using real
simulated RSSI (not idealized path cost) to find a candidate that actually holds
up end-to-end.

**Script:** `/tmp/.../scratchpad/find_shadow_real.py`-style search (not currently
checked into `examples/` — ask if this should become a permanent script).

---

## 5. Peer-encounter: MPC exploits live peer position, A* cannot

**What it tests:** the "knowledge of other rovers" half of MPC's reactivity, on
the open (non-sector-restricted) map — does MPC's `w_comm` term (scores peer
throughput at the live rollout position) produce better peer-to-peer connectivity
than A* (zero peer-position input anywhere in its cost function, at any
`radio_weight` tuning — confirmed structurally, not just empirically, for the
peer case specifically) when two rovers' paths pass near each other?

**Best verified example** (map=hm_26, seed=1019, 2 rovers, both homogeneous
A* or both MPC):

| Method (both rovers) | mean peer RSSI | frac. peer-connected | min distance reached |
|---|---|---|---|
| A* | −68.97 | 0.653 | 9.90 |
| **MPC** | **−52.87** (+16.1 dB) | **0.920** | 14.12 |

**Non-obvious mechanism:** MPC's *closest approach* is actually farther than
A*'s (14.1 vs 9.9) — so the advantage isn't "MPC seeks proximity," it's that
`w_comm` scores throughput at every rollout step accumulated over the whole
trajectory, so MPC finds a sustained, moderately-good-signal relationship with
the peer rather than A*'s brief, incidental, close-but-fleeting crossing (A*'s
rovers aren't steering toward each other at all).

**Honesty check — not universal:** the full 25-seed/map search had real negative
cases too (e.g. hm_33 seed=99: MPC gap=−28.1 dB *worse* than A*; hm_33 seed=1019:
gap=−20.7 dB worse). This is a genuine best-case illustrative scenario, not a
guarantee — same epistemic status as scenario 4's A* example.

**Script:** `find_peer_encounter.py`-style search (scratchpad, not checked in).

---

## 6. Crater relay necessity (the strongest, most dramatic result)

**What it tests:** a deliberately constructed worst case for A* — one rover
*structurally* unable to reach the BS directly (confined inside a crater, BS
placed at the map's farthest corner), with a second rover whose own goals are
irrelevant to the first rover's plight unless it actively chooses to relay. This
directly tests "does MPC's peer-awareness let it discover and exploit a
relay-necessity structure A* has no way to represent at all."

**Setup (new engine features built for this):** `LunarRoverMeshEnv` gained
`agent_sectors` (explicit per-rover `(x_min,x_max,y_min,y_max)` override, not
just equal auto-strips) and `bs_pos` (fixed BS placement, skip random reset
placement). Map `hm_11` (crater at (111,107), depth 8.9, see scenario 4's table).
`rover_0` confined to `(81,141,77,137)` (the crater); BS fixed at `(250,250)`
(the farthest corner, dist=206.5); `rover_1` confined to `(90,250,60,250)` (a
large corridor box spanning from the crater's vicinity to the BS corner — large
enough that rover_1's *own* randomly-assigned goals rarely land near the crater
by chance, so only active comm-seeking brings it close).

**Verified before the full run:** a peer link IS physically achievable near the
crater rim (−40 to −48 dBm at 30-40 units from crater center, well above the
−82 dBm threshold) — this is a real, exploitable opportunity, not a geometric
impossibility. rover_0's direct BS link is structurally poor regardless of
planner (~17-19% connected in every configuration tested) — confirms the crater
itself is the bottleneck, not route inefficiency.

**Full 12-method result** (`results/benchmark/20261005_214314_crater_relay/`,
3 seeds averaged):

| Method | goals_completed | unique_packets | delivery_ratio | bs_connected_frac | mean_rssi_bs |
|---|---|---|---|---|---|
| astar | 53.0 | 7867 | 0.787 | 0.518 | −77.4 |
| astar_tuned | 52.3 | 8153 | 0.815 | 0.565 | −75.9 |
| **mpc** | **31.0** | **9433** | **0.943** | **0.695** | **−72.2** |
| mpc_trial34 | 26.0 | 9493 | 0.949 | 0.765 | −69.7 |
| mpc_trial51 | 34.7 | 9080 | 0.908 | 0.701 | −72.5 |
| astar_tuned_dqn | 52.3 (= astar_tuned exactly) | 7657 | 0.766 | 0.565 | −75.9 |
| dqn | 53.0 (= astar exactly) | 7175 | 0.717 | 0.518 | −77.4 |
| ppo (joint, OOD) | 11.3 | 3261 | 0.326 | 0.531 | −77.8 |

Every MPC-family method roughly **halves** goals_completed (53→26-35) while
substantially improving every comm metric (delivery_ratio +0.08 to +0.29,
bs_connected_frac +0.10 to +0.25, mean_rssi_bs +5 to +8 dB) — by far the largest,
cleanest effect size of any scenario in this log. A* has zero mechanism to make
this trade at all; it just optimizes pure navigation and leaves rover_0 badly
isolated most of the time. Sanity checks hold (`astar_tuned_dqn`/`dqn` match
their non-RL counterparts' goals_completed exactly). Joint PPO collapses — OOD,
trained only on normal (non-confined) scenarios.

**Reproduce visually:**
```
python examples/debug_visualizer.py --astar --compare-mpc \
  --mpc-params results/optuna/train0_25/pareto/trial_57.yaml \
  --map hm_11 --seed 99 --routing epidemic --ttl 5 --steps 250 \
  --agent-sectors '{"rover_0": [81,141,77,137], "rover_1": [90,250,60,250]}' \
  --bs-pos "250,250"
```
(compare trail renders as scatter dots, not a dashed line — unambiguous even
where trajectories overlap.)

**Script:** `examples/experiment_crater_relay.py` (checked in, reusable).

---

## 7. Buffer urgency under bursty traffic (a dose-response curve, not a single result)

**What it tests:** "MPC should monitor its own buffer and the cost of *not*
seeking connectivity should increase once the buffer gets too full."

**Setup (new engine features built for this):** `MPPIPlanner` gained
`w_buffer_urgency`/`buffer_urgency_threshold` — scales the BS-seeking reward
(`w_bs_effective`) by `1 + w_buffer_urgency * ramp(self_buffer_fill)`, ramping
linearly from 1x at the threshold (default 0.7) to `(1+w_buffer_urgency)x` at a
full buffer. Zero overhead/behavior change when `w_buffer_urgency=0.0` (default).
`LunarRoverMeshEnv` gained `burst_probability`, `burst_size_mbits`,
`buffer_capacity_bits` overrides (all were previously bare module-level
constants, not per-instance configurable). `PayloadManager` gained
`num_evicted_overflow` (exposed env-wide as `env.packets_evicted_overflow`, and
as the new `packets_evicted_overflow` benchmark metric, lower=better) — counts
packets silently FIFO-evicted to make room in a full buffer, distinct from TTL
expiry (`num_expired`); added specifically to give this scenario a direct,
legible "how much data did this method actually lose" number.

**Important calibration finding:** under the project's *default* dtn settings,
buffer fill never exceeds ~3% regardless of burst settings — TTL=5 expiry caps
backlog far below the default ~13GB capacity before bursts can matter at all.
**Any buffer-urgency claim needs a calibration check first** — the feature can
look totally inert if the buffer/burst scale doesn't make fill a real
constraint. `examples/experiment_buffer_urgency.py --severity {moderate,severe}`
has two calibrated presets:

| | buffer_capacity_bits | burst_probability | burst_size_mbits | resulting fill |
|---|---|---|---|---|
| moderate | 1.5 Gbit | 0.5 | 300 | mean ~0.54-0.70, crosses 0.7 threshold 43-51% of the time |
| severe | 400 Mbit | 0.7 | 500 | mean ~0.95-1.0, **chronically saturated** (~9,000+ overflow evictions/episode under epidemic routing, unmanaged) |

### Moderate severity: modest, real, positive effect

**Full 12-method result:** `results/benchmark/20261005_223704_buffer_urgency/`
— MPC-family methods only modestly beat A*-family on comm metrics, nowhere near
scenario 6's crater effect size.

**Isolated ablation** (`mpc` only, `w_buffer_urgency=0.0` vs `3.0`, 9 maps x 2
seeds, moderate severity):

| Metric | urgency=0.0 | urgency=3.0 | Δ |
|---|---|---|---|
| goals_completed | 13.333 | 13.556 | +0.22 (no cost) |
| unique_packets | 11741.1 | 12087.8 | +346.7 (+3.0%) |
| delivery_ratio | 0.732 | 0.747 | +0.015 (+2.0%) |
| bs_connected_frac | 0.576 | 0.594 | +0.018 (+3.1%) |
| mean_rssi_bs | −76.73 | −75.80 | +0.93 dB |

Every metric moves the correct direction, at no cost to goals_completed.

### Severe severity: the effect *shrinks*, not grows — the opposite of scenario 6

Tried a sharper constraint expecting a crater-like dramatic win. Got a genuinely
useful negative/boundary result instead.

**Full 12-method result:** `results/benchmark/20261006_125848_buffer_urgency_severe/`.
Raw `mpc` vs `astar` on `packets_evicted_overflow` is *confounded* and
misleading at face value — `mpc`=9454, `astar`=9160 (MPC looks *worse*), and
`mpc_lozano`=10277 is the worst of all methods. The real driver of overflow
turned out to be **routing protocol, not navigation planner**: spray-and-wait
(bounded copy count, `spray_copies=4`) roughly halves overflow regardless of
A*-vs-MPC (`astar_spray`=4281, `mpc_spray`=4094, `astar_tuned_spray`=3713) —
a bigger, cleaner lever than anything navigation-side, and worth its own
paper note.

**Isolated ablation** (`mpc` only, `w_buffer_urgency=0.0` vs `3.0`, 9 maps x 2
seeds, severe severity, epidemic routing held fixed to remove the routing
confound above):

| Metric | urgency=0.0 | urgency=3.0 | Δ |
|---|---|---|---|
| goals_completed | 13.333 | 13.333 | 0.00 |
| unique_packets | 7328.9 | 7453.3 | +124.4 (+1.7%) |
| delivery_ratio | 0.481 | 0.487 | +0.006 (+1.2%) |
| bs_connected_frac | 0.576 | 0.582 | +0.006 (+1.0%) |
| mean_rssi_bs | −76.73 | −76.49 | +0.24 dB |
| packets_evicted_overflow | 9542.2 | **9444.4** | **−97.8 (−1.0%, correct direction)** |

The mechanism still works (every metric moves correctly, including the new
overflow metric), so the full-run comparison above was the confound, not a
broken mechanism. But **every effect size is smaller than at moderate
severity** (unique_packets +1.7% vs +3.0%; delivery_ratio +1.2% vs +2.0%;
bs_connected_frac +1.0% vs +3.1%).

### Takeaway for the paper

This is the opposite pattern from scenario 6 (crater), where *more* severe/
structural bottlenecks produced a *bigger* reactivity benefit. For buffer
management specifically, there appears to be a **sweet spot of severity**:
too mild (default settings) and fill never binds at all, so there's nothing to
react to; too severe (chronic ~100% saturation) and the bottleneck becomes "too
much data is being generated/duplicated system-wide for any single-rover
response to keep pace," leaving little headroom for prioritization to matter —
diminishing returns, not zero, but smaller than at moderate stress. Suggested
framing: present moderate/severe as two points on a dose-response curve
alongside the (near-zero-effect) default-settings baseline, rather than picking
one "the" result — the shape of that curve, and contrasting it with scenario
6's monotonic "more severe → bigger win" pattern, is itself a paper-worthy
finding about *when* reactive agent behavior helps and when it stops helping.
A third, intermediate severity point would firm up the curve's shape if useful.

**Scripts:** `examples/experiment_buffer_urgency.py --severity moderate|severe`
(checked in, reusable, defaults to `severe`). Isolating ablations were ad hoc
scratch scripts (not checked in) — same pattern as scenario 4/5's searches:
`build_env(..., burst_probability=..., burst_size_mbits=..., buffer_capacity_bits=...)`,
`make_mpc_action_fn({**base_cfg, "w_buffer_urgency": ..., "buffer_urgency_threshold": 0.7})`,
loop over `episode_seed(base_seed, map_index)` for the 9 test maps x 2 seeds,
average `run_episode(...)`'s returned metrics dict (now includes
`packets_evicted_overflow`).

---

## 8. CADRE-style 4-quadrant sector restriction, 3 agents, BS in the reserved 4th quadrant's far corner

**What it tests:** a richer generalization of scenario 2's vertical-strip
CADRE restriction — the map is split into a 2x2 grid of 4 equal quadrants (not
N vertical strips, since "far corner" needs an actual corner). 3 rovers are
each confined to one quadrant (start + every goal ever assigned, same
mechanism as `sector_restricted`); the 4th quadrant has **no rover at all** and
is reserved exclusively for the base station, placed at its far outer corner.
Full 12-method suite, standard 9-map test split, 3 agents.

**Setup:** generalized the existing `sector_restricted` auto-strip mechanism
with explicit `agent_sectors: dict` (arbitrary per-rover boxes) and `bs_pos:
tuple` (fixed BS placement) overrides on `LunarRoverMeshEnv`, threaded through
`build_env`/`run_benchmark`/the debug visualizer. Quadrants (width=height=256):

| Rover | Quadrant | Box |
|---|---|---|
| rover_0 | Q1 top-left | (0,128)x(0,128) |
| rover_1 | Q2 top-right | (128,256)x(0,128) |
| rover_2 | Q3 bottom-left | (0,128)x(128,256) |
| *(BS only)* | Q4 bottom-right | (128,256)x(128,256), BS at far corner (254,254) |

**Caveat — the geometric isolation hypothesis didn't hold:** Q2/Q3 each share
a direct edge with Q4 while Q1 only shares a corner, a plausible a priori
reason to expect rover_0 (Q1) to be the most BS-isolated. A quick empirical
check (plain A*, 3 maps x 2 seeds, per-rover `bs_connected_frac`/`mean_rssi_bs`)
did **not** bear this out — rover_0 was frequently the *best*-connected rover,
not the worst. Real terrain/radio propagation dominates over quadrant
adjacency, consistent with this project's other radio-shadow/terrain-
correlation findings (scenario 2's tuned-A* nuance, scenario 4). This run is
reported as "4 quadrants, BS reserved at its far corner," not as a validated
relay-necessity structure like scenario 6's crater.

**Checkpoint gotcha:** `dqn:latest`/`lozano_rl_nav:latest` and
`astar_tuned_dqn`/`mpc_lozano`'s hardcoded DQN checkpoint are all 2-agent
models (config default `num_agents=2`) and fail to load at `num_agents=3`
(observation/action-space size mismatch). Used the same 3-agent checkpoints
the formalized 3-agent baseline (scenario 1) used instead: `lozano_dqn_..._
navfix2_3agents` for DQN, `lozano_rl_nav_..._3agents_retry2` (not the non-retry
`_3agents`) for the joint PPO — found by cross-referencing that baseline run's
`meta.json`.

**Sanity check:** `astar_tuned_dqn` vs `astar_tuned` — goals_completed and
bs_connected_frac matched exactly on all 18 map/seed combinations (shared A*
navigation by construction); `dqn:latest`'s underlying nav likewise matched
plain `astar` exactly on all 18. Execution-layer bug fixes holding up at this
agent count/geometry too.

**Key finding — reactive comm advantage replicates, spray confound replicates:**

| Metric | astar | mpc | mpc_trial34 | mpc_trial51 |
|---|---|---|---|---|
| goals_completed | 46.4 | 42.3 | 33.9 | 36.4 |
| delivery_ratio | 0.701 | 0.746 | 0.767 | 0.759 |
| bs_connected_frac | 0.441 | 0.478 | 0.531 | 0.492 |
| mean_rssi_bs (dB) | −88.8 | −87.2 | −85.2 | −86.6 |

MPC beats A* on every comm metric, significantly (delivery_ratio diff +0.045,
p=0.031; bs_connected_frac diff +0.037, p=0.008; mean_rssi_bs diff +1.56dB,
p=0.004) — the same live-peer/BS-reactivity mechanism from scenarios 2/5/6,
replicating in a 3-rover/4-quadrant geometry. Trades off goals_completed
(−4.2 mean diff, p=0.008), the same efficiency-vs-comms tension seen
everywhere else in this project.

Spray-and-wait again dominates delivery-side metrics regardless of planner
(same confound as scenario 7): `astar_spray`/`mpc_spray` both lose ~0.12-0.17
delivery_ratio vs their epidemic counterparts, a far bigger swing than any
A*-vs-MPC difference. `mpc_lozano` (MPC nav + Lozano DQN routing) actually
underperforms plain `mpc` here (delivery_ratio 0.682 vs 0.746, goals 40.0 vs
42.3) — the single-edge routing policy trained for 3 agents doesn't recover
epidemic-flooding's raw volume in this geometry. `astar_tuned_dqn`/`dqn:latest`
(A* nav + Lozano DQN comm) trade a real delivery_ratio loss (−0.046/−0.049 vs
plain astar, p=0.04/0.008) for a ~10x wall-clock speedup (3.7ms/step vs
~39ms/step for tuned A*) — a genuine efficiency/volume tradeoff, not a strict
win or loss. `lozano_rl_nav` (joint PPO nav+comm) is worst on goals_completed
(32.7) and delivery_ratio (0.491) of all 12 methods, consistent with this
project's existing joint-PPO-underperforms finding from the formalized
baseline (scenario 1).

**Honesty note — one map is a complete BS blackout for every method:** hm_32
had `unique_packets=0` and `bs_connected_frac=0.0` (mean_rssi_bs ≈ −110dBm, far
below the −82dBm threshold) across **all 12 methods** — the far-corner BS
placement combined with hm_32's terrain makes the BS entirely unreachable from
every quadrant for the whole episode, regardless of planner or routing. This
affects all methods equally (doesn't bias the comparison) but means hm_32
contributes zero signal to the comm-quality metrics; worth a follow-up
terrain/LOS check if this scenario is written up in detail.

**Full data:** `results/benchmark/20261006_140700_cadre_4sector/`

**Script:** `examples/experiment_cadre_4sector.py` (checked in, reusable).

**Reproduce visually:** the visualizer had no way to run at a non-default
agent count (always read `num_agents` from `conf/config.yaml`, default 2) —
added a `--num-agents` override flag to `examples/debug_visualizer.py` for
this.
```
python examples/debug_visualizer.py --astar --compare-mpc \
  --mpc-params results/optuna/train0_25/pareto/trial_57.yaml \
  --num-agents 3 \
  --agent-sectors '{"rover_0": [0,128,0,128], "rover_1": [128,256,0,128], "rover_2": [0,128,128,256]}' \
  --bs-pos "254,254" \
  --map hm_26 --seed 99 --routing epidemic --ttl 5 --steps 250
```

---

## 9. Shadowed B/C sub-sectors within CADRE quadrants (relay-through-A, 3 agents)

**What it tests:** a sharper version of scenario 8 — instead of giving rover_1/
rover_2 their *whole* quadrant, confine them to a specific BS-shadowed
sub-region within it (found by eye in the debug visualizer's sector overlay
and cursor-coordinate readout, then confirmed against the real radio map),
while rover_0 stays well-connected as the relay hub. Tests whether MPC's
live-peer-awareness advantage gets *bigger* when the "wander to the good part
of your own quadrant" lever scenario 8's rovers had is taken away, leaving
relay-through-A as the only route to the BS.

**Methodology:** `examples/debug_visualizer.py --agent-sectors ...` renders
each rover's confined box as a color-matched translucent rectangle
(`EpisodeScrubber._draw_sectors`), and a live cursor-position readout plus
click-to-log corner-picking (`_on_mouse_move`/`_on_mouse_click`) over both the
terrain and radio-map panels makes it fast to read off exact box coordinates
for a visually-identified shadow region. Candidate boxes are then verified
against the real precomputed radio map (mean/min BS RSSI inside the box,
best-case peer RSSI from the box to anywhere in rover_0's zone) before
committing to a full run — same discipline as every other scenario here.
Script: `examples/experiment_cadre_shadowed_bc.py` (repointed at a new
map/sectors/BS each time this experiment is repeated — see its docstring).

### hm_26, two severities

| | rover_1 box | rover_1 BS RSSI mean | rover_2 box | rover_2 BS RSSI mean | peer-to-A (both) |
|---|---|---|---|---|---|
| v1 (moderate) | (128,256,0,64) | −109.3 dBm | (0,128,192,256) | −102.3 dBm | −66.4 / −73.6 dBm |
| v2 (severe) | (128,256,0,50) | −110.1 dBm (0% above −82) | (64,128,192,256) | −105.5 dBm (8% above −82) | −67.7 / −69.6 dBm |

Both rover_0 boxes shrank between v1 (full quadrant) and v2 ((0,100,0,100)) —
v2 is a strictly harder scenario on every axis, not just a bigger shadow.

**Apples-to-apples MPC−astar gap, hm_26 only** (pulled from scenario 8's
hm_26-specific rows vs these runs, since hm_26's full-quadrant numbers are
already in the scenario-8 dataset):

| Algorithm | bs_connected_frac gap: full quadrant (scen. 8) | → v1 (moderate) | → v2 (severe) |
|---|---|---|---|
| mpc (moderate tuning) | +0.111 | +0.033 | **+0.009** (shrinks to ~nothing) |
| mpc_trial34 (aggressive BS-weighting) | +0.174 | +0.214 | +0.153 |

Plain `mpc`'s advantage **shrinks toward zero** as the shadow sub-region
tightens — losing the "wander to the good half" lever costs it more than
relay-through-A gives back. The aggressively BS-weighted `mpc_trial34` keeps
a large, real advantage throughout. This result was initially read as "severe
shadow suppresses moderate-MPC's edge" — section below shows that reading
doesn't generalize.

**Full data:** `results/benchmark/20261007_090711_cadre_shadowed_bc` (v1),
`results/benchmark/20261007_111033_cadre_shadowed_bc_v2` (v2).

### MPC Pareto tuning for hm_26 v2, and held-out-seed validation

Tuned MPC specifically for the v2 scenario (`examples/tune_mppi_cadre_shadowed_bc.py`,
40 trials × 6 workers, 2 tuning seeds [99, 211], objectives
[goals_completed, unique_packets]). Best Pareto points used `horizon=3-4`
(vs. the general-purpose trials' 15) and near-greedy temperature — short,
decisive re-planning matters more here than in the general case. Trial 35:
goals=63.0, unique_packets=13630 (baseline trial 0: goals=23.5,
packets=13720) — a large, real improvement on the tuning seeds.

**This is scenario-specific tuning, not a fair held-out comparison** — hm_26
is itself a *test*-split map, and the tuner saw exactly this map/sectors/BS,
so "best achievable for this one scenario" is the honest framing, not a
general MPC-vs-A* result. Checked the one genuinely unseen data point: seed
19 (used in the v2 benchmark run, never shown to the tuner). Also caught a
real bug before trusting this — `trial_35.yaml` only saves the raw search-
space params, not `comm_info_checkpoint` (not part of the tunable space;
during tuning the loaded model was passed in directly), so a naive reload
left `w_comm_info=0.94` silently inert. Fixed by wiring in the 3-agent DQN
checkpoint explicitly before reloading trial 35's params.

| Algorithm | goals_completed | unique_packets | delivery_ratio | bs_connected_frac |
|---|---|---|---|---|
| astar | 80 | 12580 | 0.839 | 0.288 |
| astar_tuned | 83 | 12420 | 0.828 | 0.281 |
| mpc (trial 35) | 61 | 13700 | 0.913 | 0.329 |

The comm advantage holds on the held-out seed (+8.9% unique_packets, +0.074-
0.085 delivery_ratio vs the two A* variants — comparable to, even slightly
larger than, the tuning-time estimate), trading off 19-22 goals_completed.
One held-out seed is weak evidence on its own, but it's a real, non-circular
check, and it came back positive — the gain isn't pure overfitting to the two
tuning seeds. It does **not** check held-out *geometry*: the tuned
hyperparameters were never tested on a different map or different sector
boxes (see below — it turns out that matters a lot).

**Pareto front:** `results/optuna/cadre_shadowed_bc_mpc/pareto/trial_{3,9,12,13,14,25,26,30,33,35}.yaml`.

### hm_29: the "severity shrinks moderate-MPC's edge" pattern does NOT replicate

Searched the other 8 test maps for the same structural pattern (genuine
within-quadrant BS-shadow split, surviving peer-relay to rover_0). Most don't
have it (uniformly connected, uniformly dead everywhere, or too shallow a
split); hm_29 and hm_33 did. hm_29: rover_1 (0,85,150,255), rover_2
(215,245,25,80), BS at (250,250) — rover_1 severely shadowed (9% of sampled
points above −82dBm), rover_2 moderately shadowed (17%), peer-relay to
rover_0 viable for both (−68.7 / −73.1 dBm mean).

| Run | plain mpc: Δbs_connected | plain mpc: Δdelivery | mpc_trial34: Δbs_connected | mpc_trial34: Δdelivery |
|---|---|---|---|---|
| hm_26 v1 (moderate) | +0.033 | +0.019 | +0.214 | +0.095 |
| hm_26 v2 (severe) | +0.009 | −0.001 | +0.153 | +0.126 |
| **hm_29** | **+0.037** | **+0.074** | **+0.193** | **+0.196** |

Despite rover_1 being similarly severely shadowed to hm_26 v2, **plain MPC's
advantage is the largest of all three runs here**, not suppressed.
**Honest correction:** the "severity suppresses moderate-MPC's edge" story
from hm_26 was not a general law — it was specific to hm_26's terrain (most
likely something about where hm_26's "good zone within the quadrant" was,
that v1's rover_1 could still reach but v2's couldn't). Map-specific terrain
structure matters as much as shadow severity; don't generalize a dose-response
claim from one map, same lesson as scenario 7 but now cross-map instead of
cross-severity.

**Full data:** `results/benchmark/20261007_132239_cadre_shadowed_bc_hm29`.

### hm_33: a structurally different failure mode — one rover with no viable relay at all

hm_33: rover_1 (205,230,50,90, heavily shadowed, 5% above −82dBm, viable
relay to rover_0 at −73.3 dBm mean), rover_2 (50,90,200,250, heavily
shadowed, 6% above −82dBm, but **weak relay to rover_0: −97.8 dBm mean,
below the connectivity threshold**) — flagged as likely to leave rover_2
effectively isolated from both the BS and the only relay path, before running.

| Map | astar delivery_ratio | astar bs_connected_frac |
|---|---|---|
| hm_26 v1 | 0.857 | 0.355 |
| hm_26 v2 | 0.800 | 0.292 |
| hm_29 | 0.735 | 0.336 |
| **hm_33** | **0.407** | 0.333 |

Confirmed: `bs_connected_frac` is in line with the other maps (rover_0 and
rover_1 still connect fine), but `delivery_ratio` collapses to under half any
prior run — rover_2's packets are largely stranded with no viable path out.
The relative MPC-vs-astar direction still holds (plain mpc: +0.068 delivery,
~flat bs_connected; mpc_trial34: +0.205 delivery, +0.070 bs_connected — the
largest relative delivery gains of any run here), but on top of a
structurally crippled baseline. This is a qualitatively different scenario
("one rover with no viable relay") from "shadowed but relayable"
(hm_26/hm_29), not just a severity variant, and should be presented as such.

**Full data:** `results/benchmark/20261007_140334_cadre_shadowed_bc_hm33`.

### Takeaway

Across 4 runs on 3 maps: MPC's comm advantage over A* replicates directionally
every time (always the right sign), but its *magnitude*, and even whether
moderate-vs-aggressive MPC tuning matters, depends on map-specific terrain
structure in ways that don't reduce to "how severe is the shadow." A single
map's dose-response curve (like hm_26 v1→v2) is not safe to generalize without
checking a second map — exactly what happened here. The one clean, robust
finding across every run: a genuinely isolated rover (no viable relay, as in
hm_33) tanks system-wide delivery_ratio regardless of planner, which no
amount of MPC reactivity can fully route around — MPC still helps at the
margin, but can't manufacture a relay path that doesn't physically exist.

---

## Methodology note: BS placed at the map's extreme corner breaks the precomputed radio-map lookup

Found while debugging "the visualizer isn't properly displaying the base
station radio map" for a `bs_pos` at `(254,254)`. Root cause is in the
precomputed data, not the visualizer: `DATA_MAPS/radio_maps_*.npy` stores a
256×256×256×256 lookup (`maps[tx_y,tx_x,:,:]` = dBm map for a transmitter at
that pixel). For a transmitter positioned within ~1-2 pixels of the absolute
corner `(255,255)` — confirmed on every map checked (hm_11, hm_26, hm_27,
hm_30) — the stored map is degenerate: nearly flat −108 to −112 dBm
everywhere, even at zero distance from the transmitter itself (should be
≈−20 to −25 dBm). Four pixels inward, at `(250,250)`, everything is
completely normal. Looks like an edge-of-training-domain artifact in
whatever model generated these lookup files (`examples/precompute_radio_maps.py`).

**Only the BS-as-transmitter direction is affected.** Every benchmark metric
(`mean_rssi_bs`, `bs_connected_frac`, `delivery_ratio`, ...) reads the
opposite direction — rover transmits, BS receives
(`_update_connectivity_batch`'s `maps[ay,ax,by,bx]`) — which is NOT
degenerate at the corner (checked directly: varies normally with transmitter
position). So scenario 8's `(254,254)` BS placement did not corrupt any
reported result; the bug only shows up in the visualizer's "Base Station"
radio-map panel (and `env.coverage_map`, unused by these benchmark runs).

**Practical takeaway:** use `(250,250)`, not `(254,254)`/`(255,255)`, for a
"far corner" BS placement — still the far corner in spirit, outside the
broken ~2-pixel band. `experiment_crater_relay.py` already happened to use
`(250,250)`; scenario 8 and the early shadowed-bc runs used `(254,254)` and
got lucky (only the display was affected, not the data they reported on).

---

## Methodology note: A*'s `wall_ms_per_step` is amortized, not its real cost — running it every step would be *slower* than MPC, not cheaper

Prompted by a question about whether A*+Lozano-DQN's cheap benchmark cost
(`astar_tuned_dqn`: ~3.7ms/step, see scenario 8) means it could be made more
"reactive" by simply re-running A* every timestep instead of MPC's live
per-step replanning.

**The 3.7ms figure is amortized over many free steps, not A*'s real search
cost.** `make_astar_action_fn` (`algorithms.py:174-183`) only calls the actual
`a_star_search_rm` grid search once per goal assignment or after a 10-step
stagnation timeout (`STAGNATION_REPLAN_STEPS`) — every other step just does
cheap pursuit-following along the cached path, no search at all. Timed a
single full search directly: **mean 120.8ms** (min 119.8, max 122.8, 20 calls,
hm_26) — slower than every MPC variant benchmarked in this project, including
`mpc_trial51` (~48ms/step, the priciest). Running A* fresh every timestep
would make it the slowest method in the suite (~121ms/step), not the
cheapest — roughly 33x its current amortized cost and 2.5-3x slower than MPC.

**Even ignoring cost, it wouldn't close the comm gap with MPC.**
`a_star_search_rm`'s cost function (`pathfinding.py`) only ever takes the
static heightmap, a fixed per-episode BS-bias radio map (computed once at
`reset()`), and a constant `radio_weight` — no peer position, no buffer
state, no time-varying input of any kind, unlike MPC's `w_comm`/`w_bs`/
`w_buffer_urgency` terms which read live state every rollout (see scenario 5
for the only place in this project any planner reads another rover's live
position). Re-running the identical search more often just recomputes the
same route from a marginally-moved start position — call frequency alone
cannot make a planner reactive to something its cost function never reads.
The only way to actually give A* MPC-like reactivity would be adding a live
peer/BS-position term to the search's cost function itself, a new feature,
not a scheduling change.

---

## Bugs found and fixed along the way (methodology section material)

All three were in A*'s path-*execution* layer, not in A*'s search or MPPI's
optimization — relevant to any paper claim comparing "A* vs MPC" results from
before vs after 2026-10-04:

1. **Incline-threshold mismatch**: `marl_env_astar_comm.py`'s internal A* (the
   `dqn`/`astar_tuned_dqn` nav) used a ~4.4x stricter incline limit than the
   plain `astar` entry. Found because `dqn`'s goals_completed didn't match the
   A* baseline when it should have been identical by construction.
2. **Pure-pursuit lookahead-target oscillation**: fixed-radius lookahead
   (6.0 units ≈ 1.5x step size) could flip which path node was targeted between
   consecutive steps when the agent's position straddled the radius boundary,
   producing a stable ~180°-reversal limit cycle. Fixed with a monotonic path
   cursor (never re-targets an already-passed node) + a stagnation-triggered
   replan safety net (10 non-improving steps forces a fresh A* search).
3. **Validity-fallback reversal**: the sector-search fallback (when the ideal
   heading is incline-blocked) could resolve to literally the opposite heading
   at two adjacent positions, producing a second, independent oscillation
   mechanism. Fixed by forbidding the fallback from picking the exact reverse of
   the last real move unless nothing else validates.

**Net effect on results:** A* went from *losing* to MPC on goals_completed
(pre-fix) to *leading* MPC at every agent count (post-fix) — confirms A*'s
theoretical admissibility advantage was being masked by execution bugs, not a
real MPC superiority. Full results from `results/benchmark/..._navfix2` onward
are post-all-three-fixes; anything from `..._comparison`/`..._fixed`/`..._stagfix`
is stale/superseded (kept only for the bug-fix narrative, not as a result to
cite).

4. **Silent (0,0) spawn for a too-small custom sector** (found 2026-10-07,
   unrelated to the three above): `reset()`'s start/goal rejection-sampling
   requires a candidate pair more than 50.0 units apart within the rover's
   sector; if the sector's own diagonal is under 50.0 (e.g. a 25×230 box,
   diagonal≈47.2, from an `--agent-sectors` experiment), every one of the 100
   retries fails and `agent.x`/`agent.y` were simply never written — silently
   leaving the rover at its `__init__` default of `(0.0, 0.0)`, nowhere near
   its assigned sector. Same unguarded pattern existed in the goal-reassignment
   code (25.0-unit threshold). Fixed in both places: track the best (largest-
   separation) candidate across all retries and fall back to it with a printed
   warning, instead of leaving the position unset. Any `--agent-sectors` box
   smaller than ~50 units across should be treated with this in mind — the
   fallback keeps the rover inside its sector, but start/goal pairs for that
   rover will cluster near the box's own diagonal rather than the usual 50.0.
