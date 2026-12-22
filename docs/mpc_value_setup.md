# MPC + learned terminal value: benchmark setup

This is the setup used for every `mpc_value` result in the lunar-mesh paper runs (2026-11-07 to 11-09).
Paths are relative to the repo root (`/home/paolo/Documents/lunar-mesh-env`).

## Number of agents

- The main result uses **5 agents**.
- The scaling runs also used **7 and 10 agents** with the same value function, which was trained at 5 agents.
- Value functions refit on 7-agent, 10-agent and pooled data performed no better (see "Other value functions" below).

## Algorithm spec and MPC parameters

- **Spec:** `mpc_value:<w>:<value_fn path>[:<tag>]`. The optional tag only keeps algorithm names distinct when one suite compares several value functions.
- **Value function:** `results/value_fn/mpc_5agents_round0/value_fn.npz`.
  - Fit on tuned-MPC epidemic data from the 26 train maps, 4 seeds each, 5 agents.
  - Validation R² is 0.55.
- **Weights used:** w = 25 (main) and w = 50.
- **MPC parameters:** `--mpc-params results/optuna/train0_25/pareto/trial_57.yaml`, the tuned MPPI from Pareto trial 57. The same file is used for the plain `mpc` baseline.
- **Control baseline:** plain `mpc` with w_bs × 8, using `--mpc-params docs/mpc_value_trial57_wbs_x8.yaml`.
  - This file is a copy of the original, which lived in a session scratchpad.
  - It is trial_57 with `w_bs` = 25.44 instead of 3.18.
  - x12 and x16 variants were also run. w_bs saturates: going from ×8 to ×16 adds only about 30–100 packets.

Example command (5 agents, test split, −82 dBm):

```bash
VF=results/value_fn/mpc_5agents_round0/value_fn.npz
python examples/benchmark.py --num-agents 5 \
  --suite "mpc,mpc_value:25:$VF,mpc_value:50:$VF" \
  --mpc-params results/optuna/train0_25/pareto/trial_57.yaml \
  --name vf_round0_test_thresh82_5agents
```

For −100 dBm, add `--min-dbm-threshold -100`; −82 dBm is the default.

## Split, maps, seeds, steps

These are the defaults in the `benchmark:` block of `conf/config.yaml`. No flags override them.

- **Split:** test, the default `--split`. The test maps are **hm_26–hm_34** (9 maps).
  - Train maps hm_0–hm_25 were used only to collect value-function data and for the w sweep.
- **Seeds per map:** **2**, the eval seeds `[99, 211]`.
  - The episode seed is base seed + 1000 × map index.
  - The seed fixes the BS position, spawns and goals.
- **Steps:** **250** per episode.
- **Statistics:** CIs are paired bootstraps over the per-map means of the 9 test maps.

## spray_copies

Not set. `--spray-copies` was not passed, so the env default of 4 applies. It is unused anyway, because routing is epidemic.

## Scenario file

None. `--scenario` was not used.

## Routing and TTL

Both come from `conf/config.yaml`; neither is set per run.

- **Routing:** `benchmark.routing: epidemic`. Neither `mpc` nor `mpc_value` overrides routing.
  - Epidemic uses the bandwidth-limited version: every link at full datarate.
- **TTL:** `benchmark.ttl: 5`.
  - This overrides the env default `PACKET_TTL = 50`.
  - All value-function results are at TTL 5.
  - To run at another TTL, pass a copy of the config with `--config <copy.yaml>`, changing only `benchmark.ttl`.
  - The scripted relay and DQN comparisons from 2026-12 used this method.

## Other value functions

Refit variants exist but don't change the conclusions:

- `results/value_fn/mpc_5agents_round1/` (round 1, collected with MPC + V0);
- `mpc_7agents_round0`, `mpc_10agents_round0`, `mpc_5_7_10agents_round0` (matched-N and pooled);
- `mpc_5agents_round0_seed{1,2}` (fit-seed check).
