import copy, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

# -------------------- 1. Exact Scale-Invariant Directed Topology Features --------------------

def _gnorm(v, mask=None, clip_val=5.0):
    if mask is not None and mask.any():
        vals = v[mask]
    else:
        vals = v
    mu = vals.mean()
    sd = vals.std(unbiased=False)
    if float(sd.item()) < 1e-4:
        return torch.zeros_like(v)
    return ((v - mu) / sd).clamp(-clip_val, clip_val)

def compute_invariant_topology(src, dst, num_nodes):
    """
    Pure scale-invariant directed graph topology features (ZERO flow statistics X!).
    Mathematically invariant to arbitrary flow-statistic drift (d/dX == 0) and
    resilient to both graph scale-down (edge drop) and scale-up (flash-crowd surge).
    Returns: e_topo [E, 30], node_topo [N, 12], edge_topo_only [E, 6]
    """
    E = src.shape[0]
    device = src.device
    ones = torch.ones(E, device=device, dtype=torch.float32)

    d_out = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    d_in = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    d_out.index_add_(0, src, ones)
    d_in.index_add_(0, dst, ones)
    d_tot = d_out + d_in
    active = d_tot > 0
    n_active = float(active.sum().clamp(min=1).item())

    # Exact unique directed edge multiplicity & unique neighbor counts in O(E log E) on GPU
    N64 = int(num_nodes)
    fwd_key = src.to(torch.int64) * N64 + dst.to(torch.int64)
    uniq_keys, inv, counts = torch.unique(fwd_key, sorted=True, return_inverse=True, return_counts=True)
    m_fwd = counts[inv].to(torch.float32)

    # Reverse edge multiplicity lookup via sorted search
    rev_key = dst.to(torch.int64) * N64 + src.to(torch.int64)
    idx_rev = torch.searchsorted(uniq_keys, rev_key)
    idx_rev_clamped = idx_rev.clamp(max=max(len(uniq_keys) - 1, 0))
    has_rev = (idx_rev < len(uniq_keys)) & (uniq_keys[idx_rev_clamped] == rev_key)
    m_rev = torch.where(has_rev, counts[idx_rev_clamped].to(torch.float32), torch.zeros_like(m_fwd))

    # Unique in/out neighbor degree per node
    u_src = torch.div(uniq_keys, N64, rounding_mode="floor")
    u_dst = uniq_keys % N64
    u_ones = torch.ones(len(uniq_keys), device=device, dtype=torch.float32)
    q_out = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    q_in = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    q_out.index_add_(0, u_src, u_ones)
    q_in.index_add_(0, u_dst, u_ones)

    ld_out = torch.log1p(d_out)
    ld_in = torch.log1p(d_in)
    ld_tot = torch.log1p(d_tot)
    lq_out = torch.log1p(q_out)
    lq_in = torch.log1p(q_in)

    z_dout = _gnorm(ld_out, active)
    z_din = _gnorm(ld_in, active)
    z_dtot = _gnorm(ld_tot, active)
    z_qout = _gnorm(lq_out, active)
    z_qin = _gnorm(lq_in, active)

    asym_flow = (d_out - d_in) / (d_tot + 1.0)
    asym_peer = (q_out - q_in) / (q_out + q_in + 1.0)
    div_out = lq_out / (ld_out + 1e-4)
    div_in = lq_in / (ld_in + 1e-4)
    # Relative traffic concentration: d_tot / (2E / n_active) -> exact scale-invariant!
    rel_share = torch.log1p(d_tot * (n_active / (2.0 * max(E, 1)))).clamp(max=6.0)

    # 1-hop neighbor mean of z_dtot and asym_flow (captures host structural role in neighborhood)
    neigh_z = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    neigh_a = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    neigh_z.index_add_(0, src, z_dtot[dst])
    neigh_z.index_add_(0, dst, z_dtot[src])
    neigh_a.index_add_(0, src, asym_flow[dst])
    neigh_a.index_add_(0, dst, asym_flow[src])
    dt_safe = d_tot.clamp(min=1.0)
    neigh_z = neigh_z / dt_safe
    neigh_a = neigh_a / dt_safe

    node_topo = torch.stack([
        z_dout, z_din, z_dtot, z_qout, z_qin,
        asym_flow, asym_peer, div_out, div_in,
        rel_share, neigh_z, neigh_a
    ], dim=1)  # [N, 12]

    lm_fwd = torch.log1p(m_fwd)
    edge_topo = torch.stack([
        lm_fwd / (ld_out[src] + 1e-4),
        lm_fwd / (ld_in[dst] + 1e-4),
        m_rev / (m_fwd + m_rev + 1.0),
        has_rev.to(torch.float32),
        (z_dout[src] - z_din[dst]).clamp(-5.0, 5.0),
        (z_qout[src] - z_qin[dst]).clamp(-5.0, 5.0),
    ], dim=1)  # [E, 6]

    e_topo = torch.cat([node_topo[src], node_topo[dst], edge_topo], dim=1)  # [E, 30]
    return e_topo, node_topo, edge_topo

# -------------------- 2. Directed 1-Hop Aggregations & Within-Graph Affine Normalization --------------------

def directed_1hop_means(src, dst, F_mat, num_nodes):
    """Compute separate directed outgoing and incoming 1-hop mean flow features per node."""
    E, D = F_mat.shape
    device = F_mat.device
    ones = torch.ones(E, device=device, dtype=F_mat.dtype)
    d_out = torch.zeros(num_nodes, device=device, dtype=F_mat.dtype)
    d_in = torch.zeros(num_nodes, device=device, dtype=F_mat.dtype)
    d_out.index_add_(0, src, ones)
    d_in.index_add_(0, dst, ones)

    s_out = torch.zeros((num_nodes, D), device=device, dtype=F_mat.dtype)
    s_in = torch.zeros((num_nodes, D), device=device, dtype=F_mat.dtype)
    s_out.index_add_(0, src, F_mat)
    s_in.index_add_(0, dst, F_mat)

    h_out = s_out / d_out.clamp(min=1.0).unsqueeze(1)
    h_in = s_in / d_in.clamp(min=1.0).unsqueeze(1)
    return h_out, h_in

def within_graph_affine_norm(X, clip_val=6.0):
    """
    Exact affine-invariant within-graph feature standardization:
      For any s > 0, b in R: norm(s*X + b) == norm(X) identically!
    Handles constant columns cleanly (returns 0 without noise blowup).
    """
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, unbiased=False, keepdim=True)
    active = sd > 1e-4
    sd_safe = torch.where(active, sd, torch.ones_like(sd))
    X_hat = torch.where(active, (X - mu) / sd_safe, torch.zeros_like(X))
    return X_hat.clamp(-clip_val, clip_val)

# -------------------- 3. InvMoE Architecture --------------------

class ResMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        h = self.in_proj(x)
        h = F.gelu(h + self.block(h))
        return self.head(h)

class InvMoEModel(nn.Module):
    """
    InvMoE: Shift-Calibrated Invariant Mixture-of-Experts for Graph-Drift-Resilient
    Encrypted Malicious Traffic Detection.

    Three orthogonal invariance experts:
      0. Phys-Expert (E_phys): Global physical coordinates + directed 1-hop context + edge topo
         -> Peak accuracy when flow statistics are non-drifted (IID, Scale-Down, Scale-Up)
      1. Rel-Expert  (E_rel):  Within-graph affine-normalized flow + directed ego-residuals
         -> Double-invariant to BOTH arbitrary affine/multiplicative flow drift AND graph scale drift
      2. Topo-Expert (E_topo): Pure scale-invariant directed graph topology (ZERO X input!)
         -> 100% mathematically invariant to ANY flow drift (additive, multiplicative, nonlinear, adversarial)

    Router:
      Unsupervised Wasserstein-2 Manifold Shift Sensor + Per-Edge Mahalanobis OOD +
      Monotone Shift Penalty + Compact Calibrated Evidence Gate.
    """
    def __init__(self, feat_dim, hidden_dim=128, dropout=0.1,
                 use_phys=True, use_rel=True, use_topo=True,
                 use_shift_sensor=True, use_edge_ood=True, fuse_mode="prob"):
        super().__init__()
        self.feat_dim = feat_dim
        self.use_phys = use_phys
        self.use_rel = use_rel
        self.use_topo = use_topo
        self.use_shift_sensor = use_shift_sensor
        self.use_edge_ood = use_edge_ood
        self.fuse_mode = fuse_mode

        # Expert input dimensions
        # Phys: [X, h_out[src], h_in[dst], h_in[src], h_out[dst]] + 6 edge topo = 5*D + 6
        self.phys_dim = 5 * feat_dim + 6
        # Rel:  [X_hat, h_out_hat[src], h_in_hat[dst], X_hat - h_out_hat[src], X_hat - h_in_hat[dst]] + 6 edge topo = 5*D + 6
        self.rel_dim = 5 * feat_dim + 6
        # Topo: pure scale-invariant directed topology = 30
        self.topo_dim = 30

        self.phys_expert = ResMLP(self.phys_dim, hidden_dim, 2, dropout)
        self.rel_expert = ResMLP(self.rel_dim, hidden_dim, 2, dropout)
        self.topo_expert = ResMLP(self.topo_dim, hidden_dim, 2, dropout)

        # Per-expert calibration temperatures (positive via softplus/exp)
        self.log_temp = nn.Parameter(torch.zeros(3))

        # Unsupervised Reference Manifold Buffers (fit strictly on train graphs!)
        self.register_buffer("ref_phys_mu_mean", torch.zeros(feat_dim))
        self.register_buffer("ref_phys_mu_std", torch.ones(feat_dim))
        self.register_buffer("ref_phys_lstd_mean", torch.zeros(feat_dim))
        self.register_buffer("ref_phys_lstd_std", torch.ones(feat_dim))
        self.register_buffer("ref_phys_edge_mu", torch.zeros(feat_dim))
        self.register_buffer("ref_phys_edge_std", torch.ones(feat_dim))

        self.register_buffer("ref_topo_mu_mean", torch.zeros(self.topo_dim))
        self.register_buffer("ref_topo_mu_std", torch.ones(self.topo_dim))
        self.register_buffer("ref_topo_lstd_mean", torch.zeros(self.topo_dim))
        self.register_buffer("ref_topo_lstd_std", torch.ones(self.topo_dim))

        self.register_buffer("ref_rel_kurt_mean", torch.zeros(feat_dim))
        self.register_buffer("ref_rel_kurt_std", torch.ones(feat_dim))

        # Monotone shift-penalty parameters (guaranteed >= 0 via softplus!)
        # Initialized with clear prior: raw phys shift strongly suppresses phys_expert!
        self.raw_lambda_graph = nn.Parameter(torch.tensor([1.5, 0.3, 0.2]))
        self.tau_graph = nn.Parameter(torch.tensor([1.8, 2.0, 2.0]))
        self.raw_eta_edge = nn.Parameter(torch.tensor([0.5, 0.1, 0.1]))
        self.tau_edge = nn.Parameter(torch.tensor([2.0, 2.5, 2.5]))

        # Compact, OOD-safe Evidence Gate over 13 summary features:
        # [3 graph shifts (capped/log1p), 3 edge OODs (log1p), 3 expert confidences, 3 expert probs, 1 max disagreement]
        self.gate_bias = nn.Parameter(torch.tensor([0.4, 0.2, 0.0]))
        self.gate_net = nn.Sequential(
            nn.Linear(13, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 3),
        )

    @torch.no_grad()
    def fit_reference_stats(self, train_graphs, device):
        phys_mus, phys_lstds, all_X = [], [], []
        topo_mus, topo_lstds = [], []
        rel_kurts = []

        for g in train_graphs:
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            x = torch.as_tensor(g.X, device=device)
            phys_mus.append(x.mean(dim=0))
            phys_lstds.append(torch.log(x.std(dim=0, unbiased=False) + 0.05))
            all_X.append(x)

            e_topo, _, _ = compute_invariant_topology(s, t, g.num_nodes)
            topo_mus.append(e_topo.mean(dim=0))
            topo_lstds.append(torch.log(e_topo.std(dim=0, unbiased=False) + 0.05))

            x_hat = within_graph_affine_norm(x)
            # 4th-moment proxy (kurtosis-like tail energy) for detecting heavy-noise corruption in rel space
            rel_kurts.append((x_hat.abs() ** 3).mean(dim=0))

        pm = torch.stack(phys_mus, dim=0)
        pl = torch.stack(phys_lstds, dim=0)
        tm = torch.stack(topo_mus, dim=0)
        tl = torch.stack(topo_lstds, dim=0)
        rk = torch.stack(rel_kurts, dim=0)
        X_cat = torch.cat(all_X, dim=0)

        self.ref_phys_mu_mean.copy_(pm.mean(dim=0))
        self.ref_phys_mu_std.copy_(pm.std(dim=0, unbiased=False).clamp(min=0.15))
        self.ref_phys_lstd_mean.copy_(pl.mean(dim=0))
        self.ref_phys_lstd_std.copy_(pl.std(dim=0, unbiased=False).clamp(min=0.15))
        self.ref_phys_edge_mu.copy_(X_cat.mean(dim=0))
        self.ref_phys_edge_std.copy_(X_cat.std(dim=0, unbiased=False).clamp(min=0.25))

        self.ref_topo_mu_mean.copy_(tm.mean(dim=0))
        self.ref_topo_mu_std.copy_(tm.std(dim=0, unbiased=False).clamp(min=0.15))
        self.ref_topo_lstd_mean.copy_(tl.mean(dim=0))
        self.ref_topo_lstd_std.copy_(tl.std(dim=0, unbiased=False).clamp(min=0.15))

        self.ref_rel_kurt_mean.copy_(rk.mean(dim=0))
        self.ref_rel_kurt_std.copy_(rk.std(dim=0, unbiased=False).clamp(min=0.25))

    def build_expert_inputs(self, src, dst, X, num_nodes):
        e_topo, _, edge_topo = compute_invariant_topology(src, dst, num_nodes)

        # Physical directed 1-hop context
        h_out_p, h_in_p = directed_1hop_means(src, dst, X, num_nodes)
        e_phys = torch.cat([X, h_out_p[src], h_in_p[dst], h_in_p[src], h_out_p[dst], edge_topo], dim=1)

        # Double-invariant within-graph normalized + ego-contrastive context
        X_hat = within_graph_affine_norm(X)
        h_out_r, h_in_r = directed_1hop_means(src, dst, X_hat, num_nodes)
        e_rel = torch.cat([
            X_hat, h_out_r[src], h_in_r[dst],
            X_hat - h_out_r[src], X_hat - h_in_r[dst],
            edge_topo
        ], dim=1)
        return e_phys, e_rel, e_topo, X_hat

    def compute_shift_energies(self, X, X_hat, e_topo):
        """
        Closed-form O(|E|) Unsupervised Manifold-Shift Sensor:
          Returns:
            delta_graph: [3] (phys, rel, topo) graph-level distributional shift energies
            delta_edge:  [E, 3] per-edge OOD Mahalanobis energies
        """
        # 1. Phys graph shift (1D Wasserstein-like normalized shift in mean & log-std)
        mu_p = X.mean(dim=0)
        lstd_p = torch.log(X.std(dim=0, unbiased=False) + 0.05)
        d_phys_g = (
            ((mu_p - self.ref_phys_mu_mean).abs() / self.ref_phys_mu_std).mean() +
            ((lstd_p - self.ref_phys_lstd_mean).abs() / self.ref_phys_lstd_std).mean()
        ) * 0.5

        # 2. Rel graph shift (tail/shape distortion after affine invariance)
        rk = (X_hat.abs() ** 3).mean(dim=0)
        d_rel_g = ((rk - self.ref_rel_kurt_mean).abs() / self.ref_rel_kurt_std).mean()

        # 3. Topo graph shift (structural manifold shift)
        mu_t = e_topo.mean(dim=0)
        lstd_t = torch.log(e_topo.std(dim=0, unbiased=False) + 0.05)
        d_topo_g = (
            ((mu_t - self.ref_topo_mu_mean).abs() / self.ref_topo_mu_std).mean() +
            ((lstd_t - self.ref_topo_lstd_mean).abs() / self.ref_topo_lstd_std).mean()
        ) * 0.5

        delta_graph = torch.stack([d_phys_g, d_rel_g, d_topo_g], dim=0)  # [3]

        # Per-edge OOD Mahalanobis distance
        d_phys_e = (((X - self.ref_phys_edge_mu) / self.ref_phys_edge_std) ** 2).mean(dim=1)
        d_rel_e = (X_hat ** 2).mean(dim=1)
        d_topo_e = (((e_topo - self.ref_topo_mu_mean) / self.ref_topo_mu_std.clamp(min=0.5)) ** 2).mean(dim=1)
        delta_edge = torch.stack([d_phys_e, d_rel_e, d_topo_e], dim=1)  # [E, 3]
        return delta_graph, delta_edge

    def forward_experts(self, src, dst, X, num_nodes):
        e_phys, e_rel, e_topo, X_hat = self.build_expert_inputs(src, dst, X, num_nodes)
        l_phys = self.phys_expert(e_phys)
        l_rel = self.rel_expert(e_rel)
        l_topo = self.topo_expert(e_topo)
        delta_graph, delta_edge = self.compute_shift_energies(X, X_hat, e_topo)
        return (l_phys, l_rel, l_topo), delta_graph, delta_edge

    def route_and_fuse(self, expert_logits, delta_graph, delta_edge, return_details=False):
        E = expert_logits[0].shape[0]
        device = expert_logits[0].device
        temps = F.softplus(self.log_temp) + 0.35  # smooth positive temperature
        cal_logits = torch.stack([expert_logits[k] / temps[k] for k in range(3)], dim=1)  # [E, 3, 2]
        probs_3 = F.softmax(cal_logits, dim=-1)  # [E, 3, 2]
        p_pos = probs_3[:, :, 1]                 # [E, 3]

        # Expert predictive confidence = 1 - H(p)/log(2) in [0, 1]
        ent = -(probs_3 * torch.log(probs_3.clamp(min=1e-7))).sum(dim=-1) / math.log(2.0)
        conf = (1.0 - ent).clamp(0.0, 1.0)       # [E, 3]

        # Compact OOD-safe summary input for residual gate
        dg_feat = torch.log1p(delta_graph.clamp(min=0.0)).unsqueeze(0).expand(E, 3)
        de_feat = torch.log1p(delta_edge.clamp(min=0.0))
        disagree = (p_pos.max(dim=1, keepdim=True).values - p_pos.min(dim=1, keepdim=True).values)
        s_in = torch.cat([dg_feat.detach(), de_feat.detach(), conf.detach(), p_pos.detach(), disagree.detach()], dim=1)

        g_res = self.gate_net(s_in) + self.gate_bias.unsqueeze(0)

        # Explicit Monotone Shift Penalty (provably suppresses drifted experts even on UNSEEN drift magnitudes!)
        if self.use_shift_sensor:
            lam_g = F.softplus(self.raw_lambda_graph)
            pen_g = lam_g * F.softplus(delta_graph.detach() - self.tau_graph)  # [3]
            g_res = g_res - pen_g.unsqueeze(0)
        if self.use_edge_ood:
            eta_e = F.softplus(self.raw_eta_edge)
            pen_e = eta_e.unsqueeze(0) * F.softplus(torch.log1p(delta_edge.detach().clamp(min=0.0)) - self.tau_edge.unsqueeze(0))
            g_res = g_res - pen_e

        # Mask disabled experts (for clean single-variable ablations!)
        active_mask = torch.tensor([self.use_phys, self.use_rel, self.use_topo], device=device, dtype=torch.bool)
        g_res = g_res.masked_fill(~active_mask.unsqueeze(0), -1e9)

        weights = F.softmax(g_res, dim=-1)  # [E, 3]
        if self.fuse_mode == "logit":
            fused_logits = (weights.unsqueeze(-1) * cal_logits).sum(dim=1)
            fused_probs = F.softmax(fused_logits, dim=-1)
        else:
            fused_probs = (weights.unsqueeze(-1) * probs_3).sum(dim=1).clamp(min=1e-7, max=1.0 - 1e-7)
            fused_logits = torch.log(fused_probs)

        if return_details:
            return fused_probs, fused_logits, weights, probs_3, delta_graph, delta_edge
        return fused_probs, fused_logits, weights

    @torch.no_grad()
    def predict_probs(self, src, dst, X, num_nodes, mode="invmoe"):
        expert_logits, dg, de = self.forward_experts(src, dst, X, num_nodes)
        if mode == "phys_only":
            return F.softmax(expert_logits[0], dim=-1)[:, 1]
        if mode == "rel_only":
            return F.softmax(expert_logits[1], dim=-1)[:, 1]
        if mode == "topo_only":
            return F.softmax(expert_logits[2], dim=-1)[:, 1]
        fused_probs, _, _ = self.route_and_fuse(expert_logits, dg, de)
        return fused_probs[:, 1]

# -------------------- Training (Zero Test-Drift Leakage!) --------------------

def _class_weights(train_graphs, device):
    ys = np.concatenate([g.y for g in train_graphs])
    n0 = max(int((ys == 0).sum()), 1)
    n1 = max(int((ys == 1).sum()), 1)
    w0 = math.sqrt((n0 + n1) / (2.0 * n0))
    w1 = math.sqrt((n0 + n1) / (2.0 * n1))
    return torch.tensor([min(max(w0, 0.5), 4.0), min(max(w1, 0.5), 4.0)], device=device, dtype=torch.float32)

def _augment_generic_s1(src, dst, X, y, num_nodes):
    """Light generic regularization ONLY (same mild noise/drop budget as MalMoE S1; NEVER sees P4/P5/P6!)."""
    device = X.device
    E, D = X.shape
    # Mild Gaussian jitter for rel/phys regularization
    X_aug = X + torch.randn_like(X) * 0.15
    # Mild random edge thinning (keep 0.6..1.0)
    a = float(torch.empty(1).uniform_(0.6, 1.0).item())
    if a < 0.99:
        keep = torch.rand(E, device=device) <= a
        if int(keep.sum().item()) < 32:
            keep[:min(32, E)] = True
        return src[keep], dst[keep], X_aug[keep], y[keep], num_nodes
    return src, dst, X_aug, y, num_nodes

def _augment_gate_calibration(src, dst, X, y, num_nodes):
    """
    Stage-2 gate calibration using ONLY MalMoE's own generic augmentation family (additive bias+noise & edge drop).
    STRICTLY NEVER uses multiplicative scaling (P4) or flash-crowd scale-up (P5/P6)!
    """
    device = X.device
    E, D = X.shape
    mode = int(np.random.randint(0, 4))
    X_aug = X
    if mode in (0, 2):
        b = (torch.rand((1, D), device=device) * 2.0 - 1.0) * 1.2
        sig = torch.rand((1, D), device=device) * 1.0
        X_aug = X + b + torch.randn_like(X) * sig
    if mode in (1, 2):
        a = float(torch.empty(1).uniform_(0.2, 1.0).item())
        keep = torch.rand(E, device=device) <= a
        if int(keep.sum().item()) < 32:
            keep[:min(32, E)] = True
        return src[keep], dst[keep], X_aug[keep], y[keep], num_nodes
    return src, dst, X_aug, y, num_nodes

def train_invmoe(train_graphs, val_graphs, feat_dim, device, seed=42,
                 epochs_s1=35, epochs_s2=20, hidden_dim=128,
                 use_phys=True, use_rel=True, use_topo=True,
                 use_shift_sensor=True, use_edge_ood=True, fuse_mode="prob",
                 use_s1_aug=True):
    from baselines import _build_val_bundle, _eval_val_macro_f1
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = InvMoEModel(
        feat_dim, hidden_dim=hidden_dim, dropout=0.1,
        use_phys=use_phys, use_rel=use_rel, use_topo=use_topo,
        use_shift_sensor=use_shift_sensor, use_edge_ood=use_edge_ood,
        fuse_mode=fuse_mode,
    ).to(device)
    model.fit_reference_stats(train_graphs, device)
    cw = _class_weights(train_graphs, device)
    val_bundle = _build_val_bundle(val_graphs, seed=777)

    tr_gpu = [(torch.as_tensor(g.src, device=device),
               torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device),
               torch.as_tensor(g.y, device=device),
               g.num_nodes) for g in train_graphs]

    # Stage 1: Train all 3 experts cleanly & independently (zero gradient interference!)
    exp_params = (
        list(model.phys_expert.parameters()) +
        list(model.rel_expert.parameters()) +
        list(model.topo_expert.parameters())
    )
    opt1 = torch.optim.AdamW(exp_params, lr=2e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_s1)
    best_s1, best_s1_state = -1.0, copy.deepcopy(model.state_dict())

    for ep in range(epochs_s1):
        model.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            if use_s1_aug:
                s, t, x, y, nn_ = _augment_generic_s1(s, t, x, y, nn_)
            opt1.zero_grad()
            (lp, lr_, lt), _, _ = model.forward_experts(s, t, x, nn_)
            loss = (
                F.cross_entropy(lp, y, weight=cw) +
                F.cross_entropy(lr_, y, weight=cw) +
                F.cross_entropy(lt, y, weight=cw)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(exp_params, 2.0)
            opt1.step()
        sched1.step()

        if (ep + 1) % 3 == 0 or ep == epochs_s1 - 1:
            model.eval()
            def _pred_s1(g):
                return model.predict_probs(
                    torch.as_tensor(g.src, device=device),
                    torch.as_tensor(g.dst, device=device),
                    torch.as_tensor(g.X, device=device),
                    g.num_nodes, mode="invmoe"
                ).cpu().numpy()
            sc = _eval_val_macro_f1(_pred_s1, val_bundle)
            if sc > best_s1:
                best_s1 = sc
                best_s1_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s1_state)

    # Stage 2: Freeze experts, calibrate router temperatures + shift penalties + compact evidence gate
    for p in exp_params:
        p.requires_grad_(False)
    gate_params = [p for p in model.parameters() if p.requires_grad]
    opt2 = torch.optim.AdamW(gate_params, lr=5e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_s2)

    best_s2, best_s2_state = best_s1, copy.deepcopy(model.state_dict())
    for ep in range(epochs_s2):
        model.train()
        model.phys_expert.eval()
        model.rel_expert.eval()
        model.topo_expert.eval()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = _augment_gate_calibration(s, t, x, y, nn_)
            with torch.no_grad():
                exp_logits, dg, de = model.forward_experts(s, t, x, nn_)
            opt2.zero_grad()
            fused_p, fused_l, weights = model.route_and_fuse(
                tuple(z.detach() for z in exp_logits), dg.detach(), de.detach()
            )
            if fuse_mode == "logit":
                loss_g = F.cross_entropy(fused_l, y, weight=cw)
            else:
                loss_g = F.nll_loss(torch.log(fused_p.clamp(min=1e-7)), y, weight=cw)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gate_params, 2.0)
            opt2.step()
        sched2.step()

        if (ep + 1) % 2 == 0 or ep == epochs_s2 - 1:
            model.eval()
            def _pred_s2(g):
                return model.predict_probs(
                    torch.as_tensor(g.src, device=device),
                    torch.as_tensor(g.dst, device=device),
                    torch.as_tensor(g.X, device=device),
                    g.num_nodes, mode="invmoe"
                ).cpu().numpy()
            sc = _eval_val_macro_f1(_pred_s2, val_bundle)
            if sc > best_s2:
                best_s2 = sc
                best_s2_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s2_state)
    model.eval()
    return model
