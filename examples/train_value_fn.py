"""
Fit the learned terminal value (lunar_mesh_env/value_fn.py) on transitions from
examples/collect_value_data.py.

Targets are discounted Monte Carlo returns per (episode, rover), G_t = r_t + gamma *
G_{t+1}, G_T = 0 at the step budget (t_frac is a feature, so the value can learn that
less time remains near the end). Validation holds out whole train-split maps, never
test maps.

Usage
-----
    python examples/train_value_fn.py --data results/value_fn/data/mpc_5agents_round0.npz \
        --out results/value_fn/mpc_5agents_round0/value_fn.npz
"""

import argparse
import json
import os
import sys

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn

from lunar_mesh_env.value_fn import FEATURE_NAMES, ValueFunction


def discounted_returns(rewards, episode, agent, step, gamma):
    """Per-(episode, agent) reverse cumulative discounted sum, in the input's row order."""
    G = np.zeros_like(rewards, dtype=np.float64)
    keys = episode.astype(np.int64) * 1000 + agent.astype(np.int64)
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        idx = idx[np.argsort(step[idx])]
        g = 0.0
        for i in idx[::-1]:
            g = rewards[i] + gamma * g
            G[i] = g
    return G.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="One or more collect_value_data .npz files")
    p.add_argument("--out", required=True, help="Output value_fn .npz path")
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-maps", type=int, default=4, help="Hold out the last N train-split maps")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    feats, targets, map_idx = [], [], []
    for i, path in enumerate(args.data):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        assert meta["feature_names"] == FEATURE_NAMES, f"{path}: feature layout mismatch"
        # Episode ids are per-file; offset so files never collide.
        ep = d["episode"].astype(np.int64) + i * 1_000_000
        feats.append(d["feats"])
        targets.append(discounted_returns(d["rewards"], ep, d["agent"], d["step"], args.gamma))
        map_idx.append(d["map_idx"])
    X, y, m = np.concatenate(feats), np.concatenate(targets), np.concatenate(map_idx)

    maps = np.unique(m)
    val_maps = maps[-args.val_maps:] if args.val_maps > 0 else np.array([], dtype=maps.dtype)
    val = np.isin(m, val_maps)
    Xtr, ytr, Xva, yva = X[~val], y[~val], X[val], y[val]
    print(f"{len(X)} transitions; train {len(Xtr)} / val {len(Xva)} (val map idx {val_maps.tolist()})")
    print(f"target mean {y.mean():.3f} std {y.std():.3f} max {y.max():.3f}")

    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-6
    layers, d_in = [], X.shape[1]
    for h in args.hidden:
        layers += [nn.Linear(d_in, h), nn.ReLU()]
        d_in = h
    layers.append(nn.Linear(d_in, 1))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    def t(a):
        return torch.as_tensor(a, dtype=torch.float32)
    Xtr_t, ytr_t = t((Xtr - mean) / std), t(ytr)
    Xva_t, yva_t = t((Xva - mean) / std), t(yva)

    def r2(pred, target):
        return 1.0 - float(((pred - target) ** 2).mean() / max(float(target.var()), 1e-12))

    best = (-np.inf, None)
    for epoch in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t))
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            loss = ((net(Xtr_t[b]).squeeze(-1) - ytr_t[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tr_r2 = r2(net(Xtr_t).squeeze(-1), ytr_t)
            va_r2 = r2(net(Xva_t).squeeze(-1), yva_t) if len(Xva_t) else tr_r2
        if va_r2 > best[0]:
            best = (va_r2, {k: v.clone() for k, v in net.state_dict().items()})
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}  train R2 {tr_r2:.3f}  val R2 {va_r2:.3f}")
    net.load_state_dict(best[1])
    print(f"best val R2 {best[0]:.3f}")

    linears = [mod for mod in net if isinstance(mod, nn.Linear)]
    vf = ValueFunction(
        [lin.weight.detach().numpy().T for lin in linears],
        [lin.bias.detach().numpy() for lin in linears],
        mean, std,
        meta={"feature_names": FEATURE_NAMES, "gamma": args.gamma, "hidden": args.hidden,
              "data": args.data, "val_r2": best[0], "target_mean": float(y.mean()),
              "target_std": float(y.std())},
    )
    # Sanity: numpy forward matches torch on the validation set.
    with torch.no_grad():
        ref = net(Xva_t if len(Xva_t) else Xtr_t).squeeze(-1).numpy()
    assert np.allclose(vf(Xva if len(Xva) else Xtr), ref, atol=1e-4)
    vf.save(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
