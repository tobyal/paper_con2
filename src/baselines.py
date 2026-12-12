import copy, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# -------------------- Fast Vectorized 1-Hop Graph Primitives --------------------

def compute_1hop_avg_deg(src, dst, X, num_nodes):
    """
    Exact MalMoE Eq. (1) & Eq. (2):
      h_{u,avg} = (sum_{in} f + sum_{out} f) / (deg_in + deg_out)
      h_{u,deg} = deg_in + deg_out
    All pure vectorized PyTorch on GPU/CPU in O(|E|).
    """
    E, D = X.shape
    device = X.device
    deg = torch.zeros(num_nodes, device=device, dtype=X.dtype)
    ones = torch.ones(E, device=device, dtype=X.dtype)
    deg.index_add_(0, src, ones)
    deg.index_add_(0, dst, ones)
    deg_safe = deg.clamp(min=1.0)

    feat_sum = torch.zeros((num_nodes, D), device=device, dtype=X.dtype)
    feat_sum.index_add_(0, src, X)
    feat_sum.index_add_(0, dst, X)
    h_avg = feat_sum / deg_safe.unsqueeze(1)
    h_deg = deg.unsqueeze(1)  # [N, 1]
    return h_avg, h_deg

def augment_graph_malmoe(src, dst, X, y, num_nodes, alpha, beta, min_keep, rng_torch=None):
    """Exact MalMoE Section III-D1 augmentation: additive bias+noise + random edge dropping."""
    device = X.device
    E, D = X.shape
    if alpha > 0.0 or beta > 0.0:
        b = (torch.rand((1, D), device=device) * 2.0 - 1.0) * alpha
        sigma = torch.rand((1, D), device=device) * beta
        X_aug = X + b + torch.randn_like(X) * sigma
    else:
        X_aug = X

    if min_keep < 1.0:
        a = float(torch.empty(1).uniform_(min_keep, 1.0).item())
        keep = torch.rand(E, device=device) <= a
        if int(keep.sum().item()) < 32:
            keep[:min(32, E)] = True
        return src[keep], dst[keep], X_aug[keep], y[keep], num_nodes
    return src, dst, X_aug, y, num_nodes

def make_mlp(in_dim, hidden_dim, out_dim, dropout=0.1):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )

# -------------------- 1. MalMoE (Exact IEEE INFOCOM 2026) --------------------

class MalMoEModel(nn.Module):
    def __init__(self, feat_dim, hidden_dim=128, dropout=0.1, use_graph_input=True, hard_select=True):
        super().__init__()
        self.feat_dim = feat_dim
        self.use_graph_input = use_graph_input
        self.hard_select = hard_select
        self.avg_in_dim = 3 * feat_dim
        self.deg_in_dim = feat_dim + 2

        self.avg_expert = make_mlp(self.avg_in_dim, hidden_dim, 2, dropout)
        self.deg_expert = make_mlp(self.deg_in_dim, hidden_dim, 2, dropout)

        # Degree standardization buffers (fit on train graphs)
        self.register_buffer("deg_mean", torch.tensor(0.0))
        self.register_buffer("deg_std", torch.tensor(1.0))

        gate_in = (self.avg_in_dim + self.deg_in_dim) * (2 if use_graph_input else 1)
        self.gate = make_mlp(gate_in, hidden_dim, 2, dropout)

    def fit_deg_stats(self, train_graphs, device):
        degs = []
        for g in train_graphs:
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            d = torch.zeros(g.num_nodes, device=device, dtype=torch.float32)
            ones = torch.ones(len(g.src), device=device, dtype=torch.float32)
            d.index_add_(0, s, ones)
            d.index_add_(0, t, ones)
            degs.append(torch.log1p(d))
        all_d = torch.cat(degs)
        self.deg_mean.fill_(float(all_d.mean().item()))
        self.deg_std.fill_(max(float(all_d.std().item()), 1e-5))

    def build_embeddings(self, src, dst, X, num_nodes):
        h_avg, h_deg = compute_1hop_avg_deg(src, dst, X, num_nodes)
        h_deg_norm = (torch.log1p(h_deg) - self.deg_mean) / self.deg_std
        e_avg = torch.cat([h_avg[src], h_avg[dst], X], dim=1)
        e_deg = torch.cat([h_deg_norm[src], h_deg_norm[dst], X], dim=1)
        return e_avg, e_deg

    def forward_experts(self, src, dst, X, num_nodes):
        e_avg, e_deg = self.build_embeddings(src, dst, X, num_nodes)
        logits_avg = self.avg_expert(e_avg)
        logits_deg = self.deg_expert(e_deg)
        return logits_avg, logits_deg, e_avg, e_deg

    def forward_gate(self, e_avg, e_deg):
        if self.use_graph_input:
            g_avg = e_avg.mean(dim=0, keepdim=True).expand_as(e_avg)
            g_deg = e_deg.mean(dim=0, keepdim=True).expand_as(e_deg)
            g_in = torch.cat([e_avg, e_deg, g_avg, g_deg], dim=1)
        else:
            g_in = torch.cat([e_avg, e_deg], dim=1)
        return self.gate(g_in)

    @torch.no_grad()
    def predict_probs(self, src, dst, X, num_nodes, mode="malmoe"):
        logits_avg, logits_deg, e_avg, e_deg = self.forward_experts(src, dst, X, num_nodes)
        p_avg = F.softmax(logits_avg, dim=-1)[:, 1]
        p_deg = F.softmax(logits_deg, dim=-1)[:, 1]
        if mode == "avg_only":
            return p_avg
        if mode == "deg_only":
            return p_deg
        gate_logits = self.forward_gate(e_avg, e_deg)
        if self.hard_select:
            sel = gate_logits.argmax(dim=-1)  # 0=avg, 1=deg
            return torch.where(sel == 0, p_avg, p_deg)
        else:
            w = F.softmax(gate_logits, dim=-1)
            return w[:, 0] * p_avg + w[:, 1] * p_deg

# -------------------- 2. AVG-DEG-AUG Single Concatenated Model --------------------

class AvgDegConcatModel(nn.Module):
    def __init__(self, feat_dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.register_buffer("deg_mean", torch.tensor(0.0))
        self.register_buffer("deg_std", torch.tensor(1.0))
        self.net = make_mlp(3 * feat_dim + 2, hidden_dim, 2, dropout)

    def fit_deg_stats(self, train_graphs, device):
        degs = []
        for g in train_graphs:
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            d = torch.zeros(g.num_nodes, device=device, dtype=torch.float32)
            ones = torch.ones(len(g.src), device=device, dtype=torch.float32)
            d.index_add_(0, s, ones)
            d.index_add_(0, t, ones)
            degs.append(torch.log1p(d))
        all_d = torch.cat(degs)
        self.deg_mean.fill_(float(all_d.mean().item()))
        self.deg_std.fill_(max(float(all_d.std().item()), 1e-5))

    def forward(self, src, dst, X, num_nodes):
        h_avg, h_deg = compute_1hop_avg_deg(src, dst, X, num_nodes)
        h_deg_n = (torch.log1p(h_deg) - self.deg_mean) / self.deg_std
        e = torch.cat([h_avg[src], h_avg[dst], h_deg_n[src], h_deg_n[dst], X], dim=1)
        return self.net(e)

# -------------------- 3. E-GraphSAGE (2-Hop Inductive Edge GNN, NOMS 2022) --------------------

class EGraphSAGEModel(nn.Module):
    def __init__(self, feat_dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        # Layer 1: aggregate incident edge features into node hidden
        self.lin_edge_1 = nn.Linear(feat_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        # Layer 2: aggregate neighbor node embeddings + self
        self.lin_node_2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.edge_cls = make_mlp(2 * hidden_dim + feat_dim, hidden_dim, 2, dropout)

    def forward(self, src, dst, X, num_nodes):
        E = X.shape[0]
        device = X.device
        deg = torch.zeros(num_nodes, device=device, dtype=X.dtype)
        ones = torch.ones(E, device=device, dtype=X.dtype)
        deg.index_add_(0, src, ones)
        deg.index_add_(0, dst, ones)
        deg_safe = deg.clamp(min=1.0).unsqueeze(1)

        # Hop 1: mean of incident edge embeddings
        em = self.lin_edge_1(X)
        h1 = torch.zeros((num_nodes, em.shape[1]), device=device, dtype=X.dtype)
        h1.index_add_(0, src, em)
        h1.index_add_(0, dst, em)
        h1 = self.dropout(F.relu(self.norm1(h1 / deg_safe)))

        # Hop 2: mean of 1-hop neighbor node embeddings
        neigh = torch.zeros_like(h1)
        neigh.index_add_(0, src, h1[dst])
        neigh.index_add_(0, dst, h1[src])
        neigh = neigh / deg_safe
        h2 = self.dropout(F.relu(self.norm2(self.lin_node_2(torch.cat([h1, neigh], dim=1)))))

        e_feat = torch.cat([h2[src], h2[dst], X], dim=1)
        return self.edge_cls(e_feat)

# -------------------- 4. GraphMETRO-style SoftMoE (NeurIPS 2024 baseline) --------------------

class SoftMoEGraphModel(nn.Module):
    """End-to-end aligned Soft-MoE with K=3 homogeneous 1-hop GNN experts + graph-aware soft gate."""
    def __init__(self, feat_dim, hidden_dim=128, num_experts=3, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.register_buffer("deg_mean", torch.tensor(0.0))
        self.register_buffer("deg_std", torch.tensor(1.0))
        in_dim = 3 * feat_dim + 2
        self.experts = nn.ModuleList([make_mlp(in_dim, hidden_dim, 2, dropout) for _ in range(num_experts)])
        self.router = make_mlp(2 * in_dim, hidden_dim, num_experts, dropout)

    def fit_deg_stats(self, train_graphs, device):
        degs = []
        for g in train_graphs:
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            d = torch.zeros(g.num_nodes, device=device, dtype=torch.float32)
            ones = torch.ones(len(g.src), device=device, dtype=torch.float32)
            d.index_add_(0, s, ones)
            d.index_add_(0, t, ones)
            degs.append(torch.log1p(d))
        all_d = torch.cat(degs)
        self.deg_mean.fill_(float(all_d.mean().item()))
        self.deg_std.fill_(max(float(all_d.std().item()), 1e-5))

    def forward(self, src, dst, X, num_nodes):
        h_avg, h_deg = compute_1hop_avg_deg(src, dst, X, num_nodes)
        h_deg_n = (torch.log1p(h_deg) - self.deg_mean) / self.deg_std
        e = torch.cat([h_avg[src], h_avg[dst], h_deg_n[src], h_deg_n[dst], X], dim=1)
        g_ctx = e.mean(dim=0, keepdim=True).expand_as(e)
        weights = F.softmax(self.router(torch.cat([e, g_ctx], dim=1)), dim=-1)  # [E, K]
        expert_logits = torch.stack([exp(e) for exp in self.experts], dim=1)   # [E, K, 2]
        logits = (weights.unsqueeze(-1) * expert_logits).sum(dim=1)
        # Load balance auxiliary loss
        avg_w = weights.mean(dim=0)
        bal_loss = ((avg_w - 1.0 / self.num_experts) ** 2).sum()
        return logits, bal_loss

# -------------------- 5. NetVigil-style Unsupervised 1-Hop GNN Anomaly Detector --------------------

class NetVigilUnsupModel(nn.Module):
    """Unsupervised benign-only 1-hop graph autoencoder (trained strictly on benign flows)."""
    def __init__(self, feat_dim, hidden_dim=128):
        super().__init__()
        in_dim = 3 * feat_dim
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def recon_error(self, src, dst, X, num_nodes):
        h_avg, _ = compute_1hop_avg_deg(src, dst, X, num_nodes)
        e = torch.cat([h_avg[src], h_avg[dst], X], dim=1)
        rec = self.dec(self.enc(e))
        return ((rec - e) ** 2).mean(dim=1)

# -------------------- Training & Zero-Leakage Validation Helpers --------------------

def _class_weights(train_graphs, device):
    ys = np.concatenate([g.y for g in train_graphs])
    n0 = max(int((ys == 0).sum()), 1)
    n1 = max(int((ys == 1).sum()), 1)
    # Mild inverse sqrt / balanced weight clamped to [0.5, 5.0] to optimize Macro-F1 cleanly without destroying precision
    w0 = math.sqrt((n0 + n1) / (2.0 * n0))
    w1 = math.sqrt((n0 + n1) / (2.0 * n1))
    return torch.tensor([min(max(w0, 0.5), 4.0), min(max(w1, 0.5), 4.0)], device=device, dtype=torch.float32)

def _build_val_bundle(val_graphs, seed=777):
    """
    Zero-leakage validation bundle using ONLY val_graphs:
    V0 (clean val), V1 (generic stat noise), V2 (generic edge drop).
    NEVER touches test graphs or P4/P5/P6 unseen drift generators!
    """
    from eval_harness import apply_drift_to_graph
    rng1 = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 1)
    v0 = val_graphs
    v1 = [apply_drift_to_graph(g, "P1_StatDrift", rng1) for g in val_graphs]
    v2 = [apply_drift_to_graph(g, "P2_ScaleDown", rng2) for g in val_graphs]
    return [v0, v1, v2]

def _eval_val_macro_f1(predict_fn, val_bundle):
    scores = []
    for glist in val_bundle:
        ys, ps = [], []
        for g in glist:
            pr = predict_fn(g)
            ys.append(g.y[g.eval_mask])
            ps.append(pr[g.eval_mask])
        y_all = np.concatenate(ys)
        p_all = (np.concatenate(ps) >= 0.5).astype(np.int64)
        scores.append(float(f1_score(y_all, p_all, average="macro", zero_division=0)))
    return float(np.mean(scores))

def train_malmoe(train_graphs, val_graphs, feat_dim, device, seed=42,
                 epochs_s1=30, epochs_s2=25, use_s1_aug=True,
                 use_graph_input=True, hard_select=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MalMoEModel(feat_dim, hidden_dim=128, dropout=0.1,
                        use_graph_input=use_graph_input, hard_select=hard_select).to(device)
    model.fit_deg_stats(train_graphs, device)
    cw = _class_weights(train_graphs, device)
    val_bundle = _build_val_bundle(val_graphs, seed=777)

    # Pre-upload train graphs to GPU (fast! ~100MB total)
    tr_gpu = [(torch.as_tensor(g.src, device=device),
               torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device),
               torch.as_tensor(g.y, device=device),
               g.num_nodes) for g in train_graphs]

    # Stage 1: Train Avg-Expert and Deg-Expert
    opt1 = torch.optim.AdamW(
        list(model.avg_expert.parameters()) + list(model.deg_expert.parameters()),
        lr=2e-3, weight_decay=1e-4
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_s1)
    best_s1_score, best_s1_state = -1.0, None

    for ep in range(epochs_s1):
        model.train()
        perm = np.random.permutation(len(tr_gpu))
        for i in perm:
            s, t, x, y, nn_ = tr_gpu[i]
            if use_s1_aug:
                s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, alpha=0.2, beta=0.5, min_keep=0.5)
            opt1.zero_grad()
            la, ld, _, _ = model.forward_experts(s, t, x, nn_)
            loss = F.cross_entropy(la, y, weight=cw) + F.cross_entropy(ld, y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt1.step()
        sched1.step()

        if (ep + 1) % 3 == 0 or ep == epochs_s1 - 1:
            model.eval()
            def _pred_avg_deg_mean(g):
                with torch.no_grad():
                    s = torch.as_tensor(g.src, device=device)
                    t = torch.as_tensor(g.dst, device=device)
                    x = torch.as_tensor(g.X, device=device)
                    la, ld, _, _ = model.forward_experts(s, t, x, g.num_nodes)
                    pa = F.softmax(la, dim=-1)[:, 1]
                    pd = F.softmax(ld, dim=-1)[:, 1]
                    return (0.5 * (pa + pd)).cpu().numpy()
            sc = _eval_val_macro_f1(_pred_avg_deg_mean, val_bundle)
            if sc > best_s1_score:
                best_s1_score = sc
                best_s1_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s1_state)

    # Stage 2: Freeze experts, train Gate with stronger augmentation (alpha=1.0, beta=1.0, min_keep=0.2)
    for p in model.avg_expert.parameters(): p.requires_grad_(False)
    for p in model.deg_expert.parameters(): p.requires_grad_(False)
    opt2 = torch.optim.AdamW(model.gate.parameters(), lr=2e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_s2)

    best_s2_score, best_s2_state = -1.0, copy.deepcopy(model.state_dict())
    for ep in range(epochs_s2):
        model.train()
        model.avg_expert.eval()
        model.deg_expert.eval()
        perm = np.random.permutation(len(tr_gpu))
        for i in perm:
            s, t, x, y, nn_ = tr_gpu[i]
            # Mix clean, stat-only drift, scale-only drift, and joint drift in Stage 2 (exact MalMoE intent!)
            mode_r = np.random.randint(0, 4)
            if mode_r == 0:
                s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, alpha=1.2, beta=1.0, min_keep=1.0)
            elif mode_r == 1:
                s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, alpha=0.0, beta=0.0, min_keep=0.2)
            elif mode_r == 2:
                s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, alpha=1.0, beta=1.0, min_keep=0.2)
            # else clean
            with torch.no_grad():
                la, ld, e_avg, e_deg = model.forward_experts(s, t, x, nn_)
                loss_a = F.cross_entropy(la, y, reduction="none")
                loss_d = F.cross_entropy(ld, y, reduction="none")
                y_gate = (loss_d < loss_a).long()  # 0=avg, 1=deg
                disagree = (la.argmax(dim=-1) != ld.argmax(dim=-1))

            opt2.zero_grad()
            g_logits = model.forward_gate(e_avg.detach(), e_deg.detach())
            if hard_select:
                if int(disagree.sum().item()) > 0:
                    loss_g = F.cross_entropy(g_logits[disagree], y_gate[disagree])
                else:
                    loss_g = F.cross_entropy(g_logits, y_gate)
            else:
                # Soft selection end-to-end classification loss
                w = F.softmax(g_logits, dim=-1)
                p_mix = w[:, 0:1] * F.softmax(la.detach(), dim=-1) + w[:, 1:2] * F.softmax(ld.detach(), dim=-1)
                loss_g = F.nll_loss(torch.log(p_mix.clamp(min=1e-7)), y, weight=cw)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(model.gate.parameters(), 2.0)
            opt2.step()
        sched2.step()

        if (ep + 1) % 3 == 0 or ep == epochs_s2 - 1:
            model.eval()
            def _pred(g):
                with torch.no_grad():
                    return model.predict_probs(
                        torch.as_tensor(g.src, device=device),
                        torch.as_tensor(g.dst, device=device),
                        torch.as_tensor(g.X, device=device),
                        g.num_nodes, mode="malmoe"
                    ).cpu().numpy()
            sc = _eval_val_macro_f1(_pred, val_bundle)
            if sc > best_s2_score:
                best_s2_score = sc
                best_s2_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s2_state)
    model.eval()
    return model

def train_single_gnn_baseline(model_type, train_graphs, val_graphs, feat_dim, device, seed=42, epochs=35):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if model_type == "e_graphsage":
        model = EGraphSAGEModel(feat_dim, hidden_dim=128).to(device)
        use_aug = False
    elif model_type == "avg_deg_aug":
        model = AvgDegConcatModel(feat_dim, hidden_dim=128).to(device)
        model.fit_deg_stats(train_graphs, device)
        use_aug = True
    elif model_type == "softmoe":
        model = SoftMoEGraphModel(feat_dim, hidden_dim=128, num_experts=3).to(device)
        model.fit_deg_stats(train_graphs, device)
        use_aug = True
    else:
        raise ValueError(model_type)

    cw = _class_weights(train_graphs, device)
    val_bundle = _build_val_bundle(val_graphs, seed=777)
    tr_gpu = [(torch.as_tensor(g.src, device=device),
               torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device),
               torch.as_tensor(g.y, device=device),
               g.num_nodes) for g in train_graphs]

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_sc, best_st = -1.0, copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        model.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            if use_aug:
                s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, alpha=0.5, beta=0.6, min_keep=0.35)
            opt.zero_grad()
            if model_type == "softmoe":
                logits, bal = model(s, t, x, nn_)
                loss = F.cross_entropy(logits, y, weight=cw) + 0.1 * bal
            else:
                logits = model(s, t, x, nn_)
                loss = F.cross_entropy(logits, y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            def _pred(g):
                with torch.no_grad():
                    s = torch.as_tensor(g.src, device=device)
                    t = torch.as_tensor(g.dst, device=device)
                    x = torch.as_tensor(g.X, device=device)
                    out = model(s, t, x, g.num_nodes)
                    logits = out[0] if isinstance(out, tuple) else out
                    return F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            sc = _eval_val_macro_f1(_pred, val_bundle)
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_st)
    model.eval()
    return model

def train_netbeacon_rf(train_graphs, seed=42, max_samples=150000):
    rng = np.random.default_rng(seed)
    X_tr = np.concatenate([g.X for g in train_graphs], axis=0)
    y_tr = np.concatenate([g.y for g in train_graphs], axis=0)
    if len(y_tr) > max_samples:
        idx = rng.choice(len(y_tr), size=max_samples, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    clf = RandomForestClassifier(
        n_estimators=100, max_depth=20, min_samples_leaf=5,
        class_weight="balanced_subsample", n_jobs=16, random_state=seed
    )
    clf.fit(X_tr, y_tr)
    return clf

def train_netvigil_unsup(train_graphs, val_graphs, feat_dim, device, seed=42, epochs=20):
    """Unsupervised benign-only 1-hop GNN anomaly detector; threshold tuned strictly on clean val."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = NetVigilUnsupModel(feat_dim, hidden_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    tr_gpu = [(torch.as_tensor(g.src, device=device),
               torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device),
               torch.as_tensor(g.y, device=device),
               g.num_nodes) for g in train_graphs]
    for ep in range(epochs):
        model.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            ben = (y == 0)
            if int(ben.sum().item()) < 16:
                continue
            opt.zero_grad()
            err = model.recon_error(s, t, x, nn_)
            loss = err[ben].mean()
            loss.backward()
            opt.step()
    model.eval()
    # Calibrate threshold strictly on clean validation set (zero test leakage!)
    ys, errs = [], []
    with torch.no_grad():
        for g in val_graphs:
            er = model.recon_error(
                torch.as_tensor(g.src, device=device),
                torch.as_tensor(g.dst, device=device),
                torch.as_tensor(g.X, device=device),
                g.num_nodes
            ).cpu().numpy()
            ys.append(g.y)
            errs.append(er)
    y_val = np.concatenate(ys)
    e_val = np.concatenate(errs)
    best_th, best_f1 = float(np.median(e_val)), -1.0
    for q in np.linspace(5, 98, 40):
        th = float(np.percentile(e_val, q))
        sc = float(f1_score(y_val, (e_val >= th).astype(int), average="macro", zero_division=0))
        if sc > best_f1:
            best_f1, best_th = sc, th
    # Return wrapper producing smooth pseudo-prob centered at 0.5 for th
    scale = max(float(np.std(e_val)), 1e-4)
    def predict_fn(g):
        with torch.no_grad():
            er = model.recon_error(
                torch.as_tensor(g.src, device=device),
                torch.as_tensor(g.dst, device=device),
                torch.as_tensor(g.X, device=device),
                g.num_nodes
            ).cpu().numpy()
        z = np.clip((er - best_th) / scale, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-z))
    return model, predict_fn
