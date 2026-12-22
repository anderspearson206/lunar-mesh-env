# Routing oracle: max-flow over the time-expanded contact graph

Code: `lunar_mesh_env/flow_oracle.py`. Benchmark hook: `examples/benchmark.py --oracle`. Offline re-solve: `examples/flow_oracle.py`. Tests: `tests/test_flow_oracle.py`.

## What it bounds, and what it does not

For a fixed set of trajectories (every rover's position at every step of an episode), the oracle computes the most unique packets **any** routing policy could deliver to BS_0. That covers centralised policies, clairvoyant ones that know the future positions, and multi-copy ones.

It is an upper bound on the **routing side, conditional on the trajectories**: UB(routing | trajectories).

The joint optimum over trajectories and routing together is **not** bounded here, because it is intractable:

- It is a mixed-integer control problem over N rovers × T steps × 9 move choices: 9^(N·T) joint move sequences, which is 9^1750 at 7 rovers × 250 steps.
- Link capacities depend on position through the precomputed radio maps. That dependence is non-convex and piecewise constant (MCS steps), with terrain shadowing.
- It is coupled to the goal-reaching objective.

No relaxation of that problem gives a bound tight enough to be informative. The flow oracle is the tractable, defensible ceiling. Run it on each method's **own** trajectories and the result splits into two parts:

- **navigation quality**: the oracle value. It measures how much throughput the method's trajectories make possible at all.
- **routing quality**: `routing_efficiency = unique_packets / oracle`. It measures how much of that possibility the method's router actually extracted.

## Time-expanded contact graph

There is one layer per env step t. Each layer uses the positions at the **start** of step t: the post-`reset()` positions for t = 1, then the positions after the move in step t−1. These are the positions from which the env's `neighbors`, `bs_connected` and every datarate used in step t are computed (see the `step()` order in `marl_env.py`).

| edge | exists when | capacity (packets/step) |
|---|---|---|
| source → (t, i) | always | packets rover i generated in step t (20 in rate mode; relay rovers 0) |
| (t, i) → (t, j) | RSSI i→j **or** j→i clears `MIN_DBM_THRESHOLD`, both rovers alive | ⌊max(rate_ij, rate_ji) · 10⁶ · 20 s / 10⁷ bit⌋ |
| (t, i) → BS | RSSI i→BS clears the threshold | ⌊rate(i→BS) · 10⁶ · 20 / 10⁷⌋ |
| (t, i) → (t+1, i) | always | ∞ (buffers hold about 10.7k packets and never fill) |

Notes on the edges:

- Rates come from the env's own MCS table (`get_throughput_rss`: 6 to 54 Mbps, so 12 to 108 packets/step). Links between −100 and −82 dBm are "connected" but carry 0 packets.
- Epidemic routing links a pair if either rover lists the other as a neighbour, and it applies one direction's rate to both ways. Using the max of the two directions is therefore safe.
- Packets may take any number of hops within a layer. The env can relay A→B→BS inside one step.

`tests/test_flow_oracle.py::test_link_capacities_match_env` checks that these capacities match the live env exactly: `neighbors`, `bs_connected` and the per-link packet budgets, on a real map.

## Max-flow / min-cut

All traffic goes from many sources to one sink. With a super-source, that is a single-source, single-sink unicast flow. Two consequences:

- **Max-flow = min-cut** (Ford–Fulkerson). The delivered total can never exceed the capacity of any cut separating the sources from the BS, and the best routing attains the smallest such cut.
- **Routing suffices.** For unicast, the cut-set bound is achievable by store-and-forward routing alone, so network coding cannot raise throughput here (multicast is the case where coding helps). Under the env's link abstraction, the bound is therefore both **valid and achievable** by a clairvoyant router.

The bound is **not** the Shannon capacity of the physical broadcast/interference channel. It inherits the env's abstraction: fixed MCS rates per link and, in `fd` mode, orthogonal links with no interference. That is the right ceiling for comparing routing policies inside this simulator.

## Variants

| column | constraint set | bounds |
|---|---|---|
| `oracle_ub_nottl` | single commodity, TTL ignored. Exact integral max-flow (`scipy.sparse.csgraph.maximum_flow`). The min cut comes from residual reachability. | every method, unconditionally |
| `oracle_ub_fd` | TTL enforced, full duplex (every link at full rate simultaneously, as epidemic does) | every method, if the TTL is enforced (see the caveat below) |
| `oracle_ub_airtime` | `fd` plus one radio per rover: Σ over a rover's outgoing links of flow/capacity ≤ 1 per step | single-edge methods: Lozano DQN, `lozano_scripted:*`, `astar_airtime*`, `mpc_lozano`. Not epidemic. |
| `oracle_min_mean_delay` (mode `delay`) | second LP stage: among max flows, minimise total delivery delay (the min-cost-flow refinement) | lower bound on mean delay at maximum throughput |

How the TTL is enforced:

- It is a multi-commodity LP with one commodity per generation step g. Packets from all rovers generated in step g share the sink and the deadline, so they merge.
- Commodity g lives in layers g … g+TTL. In the env, a packet generated at g survives `drop_expired_packets` while `sim_time − g ≤ TTL`.
- Capacity (or airtime) rows are shared across commodities.
- The model is solved with HiGHS (`scipy.optimize.linprog`). The LP relaxation is ≥ the integer optimum, so the fractional value is still a valid upper bound.
- Size: at TTL 5 with 7 rovers and 250 steps, about 85k variables, solved in seconds. At TTL 100, about 1.4M variables.

Diagnostics:

- `oracle_cut_bs_frac` and `oracle_cut_supply_frac` give the share of the TTL-free min cut made of BS uplink edges or of generation edges. A value near 1 for the BS share means the uplink is the binding bottleneck, and no relaying scheme can beat it.
- `oracle_bs_cap` is the trivial cut: all uplinks summed over the whole episode.

Ordering checks, enforced in the tests: `airtime ≤ fd ≤ nottl ≤ generated`, and `fd = nottl` when TTL ≥ T.

## Caveat: the env lets some packets outlive their TTL

`PayloadManager.drop_expired_packets` pops expired packets only from the **head** of the FIFO. A relayed old copy appended behind newer packets escapes expiry until it reaches the head, so it can be delivered after `gen_step + TTL`. The benchmark records how often this happens:

- `late_deliveries`: unique packets delivered late;
- `max_delay_steps`: the largest delivery delay.

If these are nonzero, `oracle_ub_fd` bounds the env **as specified** (strict TTL), not as implemented. `oracle_ub_nottl` remains an unconditional bound either way. The report's last column counts episodes where `unique_packets > oracle_ub_fd`.

## Usage

```bash
# per-episode oracle columns + a "Routing oracle" section in summary.md; traces saved
python examples/benchmark.py --oracle --num-agents 7 --suite astar,lozano_scripted:relay_connected --name oracle_x

# re-solve saved traces at another TTL / with the min-delay stage, no episodes rerun
python examples/flow_oracle.py --run-dir results/benchmark/<run> --ttl 25 --modes nottl,fd,airtime,delay
```
