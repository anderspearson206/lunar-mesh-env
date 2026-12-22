"""
GAT-only Q-network for Lozano single-edge routing, written out standalone for reading.

This is the part of models/mlp_gat_lozano_model.py that DQN actually uses (in DQN mode the
MLP branch and value head are computed but never reach the Q-values), with the
state-dependent hold head (custom_model_config hold_head=True). Same shapes and math, no
RLlib wrapper, no dropout, plus prints so you can follow one forward pass.

Run:
    python examples/gat_q_network_explained.py

What it does:
  1. Builds one hand-made observation: the agent, 6 other rovers, the base station (BS).
  2. Runs the untrained network on it and prints attention weights and Q-values.
  3. Fits the network (supervised, NOT DQN) to the scripted rule "send to the BS if you
     can, else to an in-range rover that can reach the BS, else hold" on random graphs,
     to show the GAT can represent that rule from its inputs.

Observation (one per agent per step), as built by
marl_env_lozano_common._build_graph_obs_linkaware for 7 agents:

  node_feats (N=8, 7)   one row per node, the observing agent is always row 0:
                          row 0      = self
                          rows 1..6  = the other rovers, sorted by ue_id
                          row 7      = base station
  adj        (N=8,)     adj[0] = 1 (self-loop)
                        adj[k] = 1 if rover k is in radio range (rows 1..6)
                        adj[7] = 1 if the agent itself can reach the BS

Action (Discrete(N)): 0 = hold, k = send to node k (1..6 a rover, 7 the BS).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Feature columns of node_feats (linkaware layout).
FEATS = ["is_self", "is_lander", "bs_connected", "buffer_fill",
         "dist_to_bs", "datarate_to_bs", "best_peer_datarate"]
IS_SELF, IS_LANDER, BS_CONN, BUF, DIST, DR_BS, DR_PEER = range(7)
NUM_AGENTS = 7
N = NUM_AGENTS + 1   # nodes: self + 6 others + BS


# ---------------------------------------------------------------------------
# 1. Graph attention layer (same as models/mlp_gat_model.GATLayer, minus dropout)
# ---------------------------------------------------------------------------

class GATLayer(nn.Module):
    """One graph-attention layer.

    For every node i, the new embedding is a weighted average of its neighbours'
    projected features:
        h_i' = sum_j alpha_ij * W x_j      (over j with an edge i-j, incl. i itself)
    where the weights come from a learned score
        e_ij = LeakyReLU(a_src . W x_i + a_dst . W x_j)
        alpha_ij = softmax_j(e_ij)
    With several heads, each head has its own W/a and the results are concatenated
    (concat=True) or averaged (concat=False).
    """

    def __init__(self, in_feats, out_feats, num_heads, concat):
        super().__init__()
        self.H, self.F, self.concat = num_heads, out_feats, concat
        self.W = nn.Linear(in_feats, num_heads * out_feats, bias=False)
        self.a_src = nn.Parameter(torch.empty(num_heads, out_feats))
        self.a_dst = nn.Parameter(torch.empty(num_heads, out_feats))
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))
        self.last_alpha = None   # kept for printing

    def forward(self, x, adj):
        B, Nn, _ = x.shape
        Wh = self.W(x).view(B, Nn, self.H, self.F)                   # project each node
        e = F.leaky_relu((Wh * self.a_src).sum(-1).unsqueeze(2)      # score of i ...
                         + (Wh * self.a_dst).sum(-1).unsqueeze(1),   # ... attending to j
                         0.2)                                        # (B, N, N, H)
        e = e.masked_fill((adj == 0).unsqueeze(-1), float("-inf"))   # only along edges
        alpha = torch.nan_to_num(F.softmax(e, dim=2), nan=0.0)       # (B, N, N, H)
        self.last_alpha = alpha
        out = torch.einsum("bijh,bjhf->bihf", alpha, Wh)             # weighted sum
        return out.reshape(B, Nn, -1) if self.concat else out.mean(2)


# ---------------------------------------------------------------------------
# 2. The Q-network
# ---------------------------------------------------------------------------

def star_adjacency(adj_1d):
    """The model's graph is a star around the agent: edges self<->k for every
    reachable node k, plus self-loops. Rovers are NOT connected to each other here,
    so information about rover k reaches the agent only through edge 0-k."""
    B, Nn = adj_1d.shape
    adj = torch.zeros(B, Nn, Nn)
    adj[:, 0, :] = adj_1d
    adj[:, :, 0] = adj_1d
    return torch.clamp(adj + torch.eye(Nn), max=1.0)


class GATQNetwork(nn.Module):
    """Q(s, a) for a in {hold, node 1, ..., node N-1}.

        node_feats --GAT(7->32 x4 heads, concat)--> 128 --ELU
                   --GAT(128->64, 1 head)--------->  64 --ELU   = h (one row per node)
        Q(send to k) = comm_score(h_k)        same small linear layer for every k
        Q(hold)      = hold_head(h_0)         from the agent's own embedding
        unreachable targets -> -inf
    """

    def __init__(self):
        super().__init__()
        self.gat1 = GATLayer(len(FEATS), 32, num_heads=4, concat=True)
        self.gat2 = GATLayer(128, 64, num_heads=1, concat=False)
        self.comm_score = nn.Linear(64, 1)
        self.hold_head = nn.Linear(64, 1)
        nn.init.zeros_(self.hold_head.weight)
        nn.init.zeros_(self.hold_head.bias)

    def forward(self, node_feats, adj_1d):
        adj = star_adjacency(adj_1d)
        h = F.elu(self.gat1(node_feats, adj))
        h = F.elu(self.gat2(h, adj))                       # (B, N, 64)
        q_send = self.comm_score(h[:, 1:]).squeeze(-1)     # (B, N-1)
        q_hold = self.hold_head(h[:, 0])                   # (B, 1)
        q = torch.cat([q_hold, q_send], dim=1)             # (B, N)
        reachable = torch.cat([torch.ones_like(adj_1d[:, :1]), adj_1d[:, 1:]], dim=1)
        return q.masked_fill(reachable == 0, float("-inf"))


# ---------------------------------------------------------------------------
# 3. Observations
# ---------------------------------------------------------------------------

def example_observation():
    """Agent out of BS range with a fairly full buffer. Rover 1 is in range and can
    reach the BS; rover 2 is in range but can't; rovers 3-6 are out of range."""
    nf = torch.zeros(N, len(FEATS))
    #           is_self lander bs_conn buffer dist  dr_bs  dr_peer
    nf[0] = torch.tensor([1, 0, 0, 0.8, 0.6, 0.0, 0.5])   # self
    nf[1] = torch.tensor([0, 0, 1, 0.2, 0.3, 0.4, 0.5])   # rover 1: reaches BS
    nf[2] = torch.tensor([0, 0, 0, 0.5, 0.7, 0.0, 0.5])   # rover 2: doesn't
    for k in range(3, 7):
        nf[k] = torch.tensor([0, 0, 0, 0.3, 0.8, 0.0, 0.0])
    nf[7] = torch.tensor([0, 1, 1, 0.0, 0.0, 0.0, 0.0])   # base station
    adj = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
    return nf.unsqueeze(0), adj.unsqueeze(0)


def random_observations(B, gen):
    """Random graphs in the same format, for the fitting demo."""
    nf = torch.zeros(B, N, len(FEATS))
    adj = torch.zeros(B, N)
    conn = (torch.rand(B, N, generator=gen) < 0.3).float()          # who reaches the BS
    nf[:, :, BS_CONN] = conn
    nf[:, :, BUF] = torch.rand(B, N, generator=gen)
    nf[:, :, DIST] = torch.rand(B, N, generator=gen) * (1 - 0.6 * conn)
    nf[:, :, DR_BS] = conn * torch.rand(B, N, generator=gen)
    nf[:, :, DR_PEER] = torch.rand(B, N, generator=gen)
    nf[:, 0, IS_SELF] = 1
    nf[:, -1] = torch.tensor([0, 1, 1, 0, 0, 0, 0.0])
    adj[:, 0] = 1
    adj[:, 1:-1] = (torch.rand(B, N - 2, generator=gen) < 0.4).float()
    adj[:, -1] = conn[:, 0]                                         # BS reachable iff self connected
    return nf, adj


def relay_connected_rule(nf, adj):
    """The scripted baseline (lozano_scripted:relay_connected): BS if reachable, else
    the first in-range rover that can reach the BS, else hold (0)."""
    target = torch.zeros(nf.shape[0], dtype=torch.long)
    for b in range(nf.shape[0]):
        if adj[b, -1]:
            target[b] = N - 1
            continue
        for k in range(1, N - 1):
            if adj[b, k] and nf[b, k, BS_CONN]:
                target[b] = k
                break
    return target


# ---------------------------------------------------------------------------
# 4. Demo
# ---------------------------------------------------------------------------

def action_name(a):
    return "hold" if a == 0 else ("BS" if a == N - 1 else f"rover {a}")


def show(net, title):
    nf, adj = example_observation()
    with torch.no_grad():
        q = net(nf, adj)[0]
    alpha = net.gat1.last_alpha[0, 0].mean(-1)   # agent's attention, averaged over heads
    print(f"\n== {title}")
    print("  agent's layer-1 attention:",
          ", ".join(f"{action_name(j) if j else 'self'}={alpha[j]:.2f}"
                    for j in range(N) if alpha[j] > 0))
    print("  Q-values:", ", ".join(f"{action_name(a)}={q[a]:.3f}" for a in range(N)
                                  if torch.isfinite(q[a])),
          "| masked:", ", ".join(action_name(a) for a in range(N) if not torch.isfinite(q[a])))
    print("  greedy action:", action_name(int(q.argmax())))


def main():
    torch.manual_seed(0)
    net = GATQNetwork()
    print("Parameters:", sum(p.numel() for p in net.parameters()))
    show(net, "Untrained network (hold starts at Q=0; send scores are random)")

    # Supervised fit to the scripted rule. This is not how DQN trains (DQN regresses
    # Q toward reward + discounted next-state Q); it only checks the rule is
    # representable by this architecture.
    gen = torch.Generator().manual_seed(1)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    test_nf, test_adj = random_observations(2000, gen)
    test_y = relay_connected_rule(test_nf, test_adj)
    for step in range(1, 1501):
        nf, adj = random_observations(256, gen)
        loss = F.cross_entropy(net(nf, adj), relay_connected_rule(nf, adj))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 300 == 0:
            with torch.no_grad():
                pred = net(test_nf, test_adj).argmax(1)
            exact = (pred == test_y).float().mean()
            # The rule breaks ties by rover index, which the network can't see (every
            # rover is scored by the same comm_score layer), so also count "picked
            # some in-range rover that reaches the BS" when the rule picked a rover.
            rows = torch.arange(len(pred))
            rule_rover = (test_y > 0) & (test_y < N - 1)
            ok_rover = rule_rover & (pred > 0) & (pred < N - 1) \
                & (test_nf[rows, pred, BS_CONN] == 1)
            same_kind = ((pred == test_y) | ok_rover).float().mean()
            print(f"  fit step {step:4d}  loss {loss.item():.3f}  held-out graphs: "
                  f"same action {exact:.1%}, same decision up to tie-break {same_kind:.1%}")
    show(net, "After fitting to relay_connected (expected: send to rover 1)")


if __name__ == "__main__":
    main()
