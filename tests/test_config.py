def test_top_level_keys(config):
    for k in ("num_agents", "map_name", "history_len", "seeds", "dtn", "astar", "mpc", "benchmark",
             "min_dbm_threshold"):
        assert k in config, k


def test_seed_sections(config):
    assert config["seeds"]["train"] and config["seeds"]["eval"]


def test_benchmark_section(config):
    b = config["benchmark"]
    for k in ("steps", "routing", "ttl", "algorithms", "seeds_per_map", "maps", "ppo_trained_on", "results_dir"):
        assert k in b, k
    assert set(b["maps"]) >= {"train", "test"}


def test_benchmark_map_split(config):
    """35-map pool (DATA_MAPS/radio_maps_hm_0..34), sequential split hm_0-25 train
    (26 maps) / hm_26-34 test (9 maps) — supersedes the earlier 20-map/10-10 split."""
    train = config["benchmark"]["maps"]["train"]
    test = config["benchmark"]["maps"]["test"]
    assert len(train) == 26, train
    assert len(test) == 9, test
    assert not set(train) & set(test), "train/test maps must be disjoint"
    assert set(train) | set(test) == {f"hm_{i}" for i in range(35)}


def test_astar_keys_match_cfg(config):
    """astar: has no dedicated planner class (unlike mpc) — just the two keys
    DEFAULT_ASTAR_CFG/compute_path actually read."""
    for k in config["astar"]:
        assert k in ("algorithm", "radio_weight"), f"astar.{k} is not a recognized A* config key"


def test_astar_tuning_split_out_of_astar(config):
    assert "tuning" not in config["astar"]
    assert "astar_tuning" in config and "space" in config["astar_tuning"]
    assert "radio_weight" in config["astar_tuning"]["space"]


def test_astar_tuning_maps_are_train_maps(config):
    unknown = set(config["astar_tuning"]["maps"]) - set(config["benchmark"]["maps"]["train"])
    assert not unknown, f"astar_tuning.maps must be train maps (not test): {sorted(unknown)}"


def test_mpc_tuning_maps_are_train_maps(config):
    unknown = set(config["mpc_tuning"]["maps"]) - set(config["benchmark"]["maps"]["train"])
    assert not unknown, f"mpc_tuning.maps must be train maps (not test): {sorted(unknown)}"


def test_mpc_keys_match_planner(config):
    import inspect
    from lunar_mesh_env.mpc_planner import MPPIPlanner
    params = set(inspect.signature(MPPIPlanner.__init__).parameters)
    EXTRA_LOADER_KEYS = {"use_agent_energy", "comm_info_checkpoint", "use_lozano_routing"}
    for k in config["mpc"]:
        assert k in EXTRA_LOADER_KEYS or k in params, f"mpc.{k} is not a planner argument"


def test_planner_configs_loaded_from_conf_planner(config):
    import os
    import yaml
    from lunar_mesh_env.algorithms import PLANNER_CONFIG_DIR
    assert os.path.exists(os.path.join(PLANNER_CONFIG_DIR, "astar.yaml"))
    assert os.path.exists(os.path.join(PLANNER_CONFIG_DIR, "mpc.yaml"))
    assert os.path.exists(os.path.join(PLANNER_CONFIG_DIR, "ppo.yaml"))
    main_config_path = os.path.join(os.path.dirname(PLANNER_CONFIG_DIR), "config.yaml")
    raw = yaml.safe_load(open(main_config_path)) or {}
    assert "astar" not in raw, "astar: should live only in conf/planner/astar.yaml, not inline"
    assert "astar_tuning" not in raw, "astar_tuning: should live in conf/planner/astar.yaml's tuning: key"
    assert "mpc" not in raw, "mpc: should live only in conf/planner/mpc.yaml, not inline"
    assert "mpc_tuning" not in raw, "mpc_tuning: should live in conf/planner/mpc.yaml's tuning: key"
    assert "ppo" in config and "total_iterations" in config["ppo"]


def test_mpc_tuning_split_out_of_mpc(config):
    assert "tuning" not in config["mpc"]
    assert "mpc_tuning" in config and "space" in config["mpc_tuning"]


def test_ppo_rewards_section(config):
    assert "rewards" in config["ppo"]
    for k in ("reward_bs_link", "reward_dist_scale", "reward_goal_arrival",
             "penalty_invalid_move", "reward_packet_delivery"):
        assert k in config["ppo"]["rewards"], k


def test_ppo_reward_tuning_split_out_of_ppo(config):
    assert "reward_tuning" not in config["ppo"]
    assert "ppo_reward_tuning" in config and "space" in config["ppo_reward_tuning"]


def test_dtn_section(config):
    d = config["dtn"]
    for k in ("packet_size_bits", "burst_size_mbits", "telemetry_rate_mbps",
             "burst_probability", "packet_ttl", "buffer_capacity_bits"):
        assert k in d, k
    # Large enough to hold at least one packet; catches an accidental units mixup
    # (e.g. bytes vs bits) that would silently make every rover's buffer near-empty.
    assert d["buffer_capacity_bits"] >= d["packet_size_bits"]


def test_buffer_capacity_reaches_env(make_env, test_maps, config):
    env = make_env(test_maps[0], seed=211)
    assert env.buffer_capacity_bits == config["dtn"]["buffer_capacity_bits"]
    assert env.agent_map["rover_0"].payload_manager.buffer_size == config["dtn"]["buffer_capacity_bits"]


def test_min_dbm_threshold_reaches_env(make_env, test_maps, config):
    env = make_env(test_maps[0], seed=211)
    assert env.MIN_DBM_THRESHOLD == config["min_dbm_threshold"]


def test_min_dbm_threshold_override(radio_models, test_maps):
    from lunar_mesh_env import LunarRoverMeshEnv
    from lunar_mesh_env.algorithms import build_env
    env = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 2,
                    seed=211, routing="epidemic", ttl=100, steps=30, min_dbm_threshold=-100.0)
    assert env.MIN_DBM_THRESHOLD == -100.0


def test_dqn_section(config):
    assert "dqn" in config
    for k in ("lr", "train_batch_size", "double_q", "replay_buffer_size",
             "target_update_freq", "n_step", "epsilon_start", "epsilon_end",
             "epsilon_timesteps", "total_iterations", "checkpoint_freq"):
        assert k in config["dqn"], k


def test_lozano_dqn_registered(config):
    from lunar_mesh_env.algorithms import MODEL_CHOICES, _model_registry
    from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoEnv
    assert "lozano_dqn" in MODEL_CHOICES
    env_cls, custom_model, model_cls, extra_cfg, rllib_algo = _model_registry()["lozano_dqn"]
    assert env_cls is LunarRoverMeshLozanoEnv
    assert rllib_algo == "dqn"


def test_lozano_dqn_linkaware_registered(config):
    from lunar_mesh_env.algorithms import MODEL_CHOICES, _model_registry, obs_extra_for_model
    from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoEnv
    assert "lozano_dqn_linkaware" in MODEL_CHOICES
    env_cls, custom_model, model_cls, extra_cfg, rllib_algo = _model_registry()["lozano_dqn_linkaware"]
    assert env_cls is LunarRoverMeshLozanoEnv
    assert rllib_algo == "dqn"
    assert obs_extra_for_model("lozano_dqn_linkaware") == "linkaware"


def test_lozano_dqn_lookahead_registered(config):
    from lunar_mesh_env.algorithms import MODEL_CHOICES, _model_registry, obs_extra_for_model
    from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoEnv
    assert "lozano_dqn_lookahead" in MODEL_CHOICES
    env_cls, custom_model, model_cls, extra_cfg, rllib_algo = _model_registry()["lozano_dqn_lookahead"]
    assert env_cls is LunarRoverMeshLozanoEnv
    assert rllib_algo == "dqn"
    assert obs_extra_for_model("lozano_dqn_lookahead") == "lookahead"
