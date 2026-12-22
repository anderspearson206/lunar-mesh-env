"""Train the GNN-LSTM router (lunar_mesh_env/gnn_router.py) by imitation of LP labels.

Data: per-episode .npz files written by GNNRouter collect mode (examples/collect_gnn_router.py).
Episodes are padded to MAXM nodes and trained with full-episode BPTT. Loss = soft cross-entropy of
the per-(rover, age) outlet distribution against the LP's shares, weighted by packets available.
Validation is on held-out maps. Reports:
  tv    packet-weighted total-variation distance (fraction of packets allocated differently)
  sendr fraction of the LP's sent packets that the policy also sends on the same outlet
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lunar_mesh_env.gnn_router import build_model, MAXM, NF, EF  # noqa: E402


def load_episode(path, full=False):
    d = dict(np.load(path, allow_pickle=True))
    if full:                                   # full-information diagnostic: all pairs + future links
        d["edge"], d["adj"] = d["edge_full"], d["adj_full"]
    meta = d["meta"]
    T, M = d["node"].shape[:2]
    N = M - 1
    A = d["tgt"].shape[2]
    node = np.zeros((T, MAXM, NF), np.float16); node[:, :M] = d["node"]
    edge = np.zeros((T, MAXM, MAXM, EF), np.float16); edge[:, :M, :M] = d["edge"]
    adj = np.zeros((T, MAXM, MAXM), bool); adj[:, :M, :M] = d["adj"]
    om = np.zeros((T, MAXM, MAXM), bool); om[:, :M, :M] = d["omask"]
    tgt = np.zeros((T, MAXM, A, MAXM + 1), np.float16)
    tgt[:, :N, :, :M] = d["tgt"][..., :M]
    tgt[:, :N, :, MAXM] = d["tgt"][..., M]
    w = np.zeros((T, MAXM, A), np.float32); w[:, :N] = d["w"]
    return dict(map=str(meta[0]), N=N, node=node, edge=edge, adj=adj, omask=om, tgt=tgt, w=w)


def to_dev(eps, dev):
    out = {}
    for k in ("node", "edge", "adj", "omask", "tgt", "w"):
        out[k] = torch.from_numpy(np.stack([e[k] for e in eps])).to(dev)
    return out


def run_batch(model, b, train=True, send_w=1.0):
    B, T = b["node"].shape[:2]
    hc = model.init_state(B, MAXM, b["node"].device)
    loss_sum, w_sum, tv_sum, snd_hit, snd_tot = 0.0, 0.0, 0.0, 0.0, 0.0
    for t in range(T):
        lg, hc = model(b["node"][:, t].float(), b["edge"][:, t].float(), b["adj"][:, t], b["omask"][:, t], hc)
        logp = torch.log_softmax(lg, -1)
        tgt, w = b["tgt"][:, t].float(), b["w"][:, t]
        cw = torch.ones_like(tgt); cw[..., :-1] = send_w          # upweight send outlets vs keep
        ce = -(cw * tgt * logp).sum(-1)
        loss_sum = loss_sum + (ce * w).sum()
        w_sum += float(w.sum())
        with torch.no_grad():
            p = logp.exp()
            tv_sum += float((0.5 * (p - tgt).abs().sum(-1) * w).sum())
            snd_hit += float((torch.minimum(p, tgt)[..., :-1].sum(-1) * w).sum())
            snd_tot += float((tgt[..., :-1].sum(-1) * w).sum())
    loss = loss_sum / max(w_sum, 1.0)
    return loss, tv_sum / max(w_sum, 1.0), snd_hit / max(snd_tot, 1e-9)


def run_batch_cap(model, b, train=True, send_w=1.0):
    """Capacity-format loss. Per valid link (out-link with capacity > 0): BCE of the use fraction
    u = sigmoid(logit) against min(1, LP flow / capacity), weighted by capacity; plus CE of the age
    distribution against the LP flow's age mix, weighted by flow. Metrics: recall = sum min(u*cap, f)
    / sum f; over = sum relu(u*cap - f) / sum f."""
    B, T = b["node"].shape[:2]
    hc = model.init_state(B, MAXM, b["node"].device)
    loss_sum, cnt, rec, over, ftot = 0.0, 0, 0.0, 0.0, 0.0
    for t in range(T):
        out, hc = model(b["node"][:, t].float(), b["edge"][:, t].float(), b["adj"][:, t], b["omask"][:, t], hc)
        Fa = (b["tgt"][:, t, :, :, :MAXM].float() * b["w"][:, t, :, :, None]).permute(0, 1, 3, 2)   # (B,M,M,A)
        f = Fa.sum(-1)
        cap = torch.round(b["edge"][:, t, :, :, 0].float() * 100.0) * b["omask"][:, t]
        valid = cap > 0
        us = torch.clamp(f / cap.clamp(min=1.0), 0.0, 1.0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(out[..., 0], us, reduction="none")
        wc = cap * valid
        l_u = (bce * wc).sum() / wc.sum().clamp(min=1.0)
        has = (f > 1e-6) & valid
        ce = -(Fa / f.clamp(min=1e-9)[..., None] * torch.log_softmax(out[..., 1:], -1)).sum(-1)
        l_a = (ce * f * has).sum() / (f * has).sum().clamp(min=1.0)
        loss_sum = loss_sum + l_u + l_a
        cnt += 1
        with torch.no_grad():
            amt = torch.sigmoid(out[..., 0]) * cap
            rec += float((torch.minimum(amt, f) * valid).sum())
            over += float((torch.relu(amt - f) * valid).sum())
            ftot += float((f * valid).sum())
    return loss_sum / cnt, over / max(ftot, 1e-9), rec / max(ftot, 1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="comma list of dirs with .npz episodes")
    p.add_argument("--val-maps", default="hm_23,hm_24,hm_25")
    p.add_argument("--out", required=True)
    p.add_argument("--init", default=None)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--H", type=int, default=64)
    p.add_argument("--L", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-lstm", action="store_true")
    p.add_argument("--no-lookahead", action="store_true")
    p.add_argument("--out-mode", default="share", choices=["share", "cap"])
    p.add_argument("--full", action="store_true", help="full-information graph (needs edge_full in data)")
    p.add_argument("--send-w", type=float, default=1.0, help="loss weight of send outlets relative to keep")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(f for d in a.data.split(",") for f in glob.glob(os.path.join(d, "*.npz")))
    eps = [load_episode(f, a.full) for f in files]
    val_maps = set(a.val_maps.split(","))
    tr = [e for e in eps if e["map"] not in val_maps]
    va = [e for e in eps if e["map"] in val_maps]
    print(f"{len(files)} episodes: train {len(tr)}, val {len(va)} (maps {sorted(val_maps)}); "
          f"N counts {dict(zip(*np.unique([e['N'] for e in eps], return_counts=True)))}", flush=True)
    arch = {"H": a.H, "L": a.L, "lstm": not a.no_lstm, "lookahead": not a.no_lookahead, "full": a.full, "out": a.out_mode}
    model = build_model(**arch).to(dev)
    rb = run_batch_cap if a.out_mode == "cap" else run_batch
    m1, m2 = ("over", "flowrecall") if a.out_mode == "cap" else ("tv", "sendrecall")
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["model"])
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    nb = max(1, int(np.ceil(len(tr) / a.batch)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * nb)
    vb = [to_dev(va[i:i + a.batch], dev) for i in range(0, len(va), a.batch)]
    best = float("inf")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for ep in range(a.epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(tr))
        tl = []
        for bi in range(nb):
            b = to_dev([tr[i] for i in perm[bi * a.batch:(bi + 1) * a.batch]], dev)
            loss, _, _ = rb(model, b, send_w=a.send_w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(float(loss))
        model.eval()
        with torch.no_grad():
            r = [rb(model, b, False, a.send_w) for b in vb]
        vl = float(np.mean([float(x[0]) for x in r])) if r else float("nan")
        vtv = float(np.mean([x[1] for x in r])) if r else float("nan")
        vsr = float(np.mean([x[2] for x in r])) if r else float("nan")
        tag = ""
        if vl < best or not r:
            best = vl if r else best
            torch.save({"model": model.state_dict(), "arch": arch, "epoch": ep, "val_loss": vl}, a.out)
            tag = " *"
        print(f"ep {ep:3d} train {np.mean(tl):.4f} val {vl:.4f} {m1} {vtv:.4f} {m2} {vsr:.3f} "
              f"({time.time() - t0:.0f}s){tag}", flush=True)
    print(f"best val {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
