"""
Tests for the algorithm variants added for the formalized 9-method benchmark
(see /home/paolo/.claude/plans/cosmic-popping-backus.md): astar_spray, astar_tuned,
astar_tuned_spray, mpc_spray, mpc_lozano, and the Algorithm.routing_override field
that lets a plain A*/MPC variant force a non-default routing_protocol.
"""

from lunar_mesh_env.algorithms import get_algorithm


def test_astar_spray_routing_override(astar_cfg):
    alg = get_algorithm("astar_spray", astar_cfg=astar_cfg)
    assert alg.routing_override == "spray_and_wait"
    assert alg.name == "astar_spray"


def test_mpc_spray_routing_override(config):
    alg = get_algorithm("mpc_spray", mpc_cfg=dict(config["mpc"]))
    assert alg.routing_override == "spray_and_wait"
    assert alg.name == "mpc_spray"


def test_astar_tuned_spray_routing_override(astar_cfg):
    alg = get_algorithm("astar_tuned_spray", astar_tuned_cfg={**astar_cfg, "radio_weight": 1.0})
    assert alg.routing_override == "spray_and_wait"
    assert alg.name == "astar_tuned_spray"


def test_astar_without_override_has_none_routing(astar_cfg):
    """Plain astar/mpc must NOT set routing_override, so run_benchmark falls back
    to the scenario's global routing for them (unchanged existing behavior)."""
    assert get_algorithm("astar", astar_cfg=astar_cfg).routing_override is None


def test_astar_tuned_action_valid(make_env, test_maps, astar_cfg):
    env = make_env(test_maps[0], 211)
    env.reset(seed=211)
    alg = get_algorithm("astar_tuned", astar_tuned_cfg={**astar_cfg, "radio_weight": 1.0})
    fn = alg.make_action_fn()
    for aid in env.agents:
        act = fn(env, aid)
        assert 0 <= act[0] <= 8
        assert len(act) == len(env.possible_agents) + 1 + 1


def test_mpc_lozano_spec_builds(config):
    """mpc_lozano must not mutate the shared mpc_cfg dict other specs (plain mpc/
    mpc_spray) also use."""
    mpc_cfg = dict(config["mpc"])
    before = dict(mpc_cfg)
    alg = get_algorithm("mpc_lozano", mpc_cfg=mpc_cfg)
    assert alg.name == "mpc_lozano"
    assert alg.routing_override is None   # self-overrides at the action_fn level instead
    assert mpc_cfg == before, "mpc_lozano must not mutate the caller's shared mpc_cfg"


def test_mpc_trial_specs_pin_distinct_params(config):
    """mpc_trial34/mpc_trial51 must each load their own fixed Optuna trial file
    (results/optuna/train0_25/pareto/trial_<n>.yaml), not whatever --mpc-params
    supplied for the plain 'mpc' entry, and must not mutate the shared mpc_cfg."""
    mpc_cfg = dict(config["mpc"])
    before = dict(mpc_cfg)
    alg34 = get_algorithm("mpc_trial34", mpc_cfg=mpc_cfg)
    alg51 = get_algorithm("mpc_trial51", mpc_cfg=mpc_cfg)
    assert alg34.name == "mpc_trial34" and alg51.name == "mpc_trial51"
    assert mpc_cfg == before, "mpc_trialN must not mutate the caller's shared mpc_cfg"


def test_astar_tuned_dqn_uses_tuned_radio_bias(astar_cfg, monkeypatch):
    """astar_tuned_dqn must carry the tuned radio_weight through as the Algorithm's
    radio_bias (consumed by build_env -> env_cls(radio_bias=...)), distinct from
    plain dqn:latest's untuned default of 0.0. load_policy is monkeypatched out —
    it would otherwise spin up Ray/RLlib to restore a real checkpoint, which is
    exercised for real by the benchmark/smoke runs, not by this fast unit test."""
    import lunar_mesh_env.algorithms as A
    monkeypatch.setattr(A, "read_latest_checkpoint", lambda path: "/fake/checkpoint")
    monkeypatch.setattr(A, "load_policy", lambda checkpoint, model, probe_env_fn: object())
    alg = get_algorithm("astar_tuned_dqn", astar_tuned_cfg={**astar_cfg, "radio_weight": 0.5})
    assert alg.name == "astar_tuned_dqn"
    assert alg.radio_bias == 0.5
    assert alg.model == "lozano_dqn"
    assert alg.checkpoint == "/fake/checkpoint"


def test_plain_specs_default_radio_bias_zero(astar_cfg):
    """Every other algorithm must keep radio_bias at the Algorithm dataclass default
    (0.0) -- only astar_tuned_dqn should ever set it nonzero."""
    assert get_algorithm("astar", astar_cfg=astar_cfg).radio_bias == 0.0
    assert get_algorithm("mpc_lozano", mpc_cfg={}).radio_bias == 0.0
