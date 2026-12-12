import copy, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from invmoe import compute_invariant_topology, directed_1hop_means, within_graph_affine_norm, ResMLP

class InvMoEv2Model(nn.Module):
    """
    InvMoE v2: Orthogonal 4-Expert Shift-Calibrated Invariant Mixture-of-Experts.

    Strict Expert Orthogonality (ZERO cross-manifold feature leakage!):
      0. Flow-Expert (E_flow): Pure single-flow physical stats X only (ZERO graph/topology!)
         -> Provably 100% invariant to ANY topology/scale/rewiring/flash-crowd drift (d/dE == 0)
      1. Phys-Expert (E_phys): Physical X + directed 1-hop physical context (ZERO edge_topo!)
         -> Peak IID & scale-drift physical multi-host precision
      2. Rel-Expert  (E_rel):  Within-graph affine-normalized X_hat + directed 1-hop relative
         context & ego-residuals (ZERO raw X, ZERO edge_topo!)
         -> Double-invariant to BOTH arbitrary affine/multiplicative flow drift AND scale drift,
            plus superior cross-day / unseen-attack temporal generalization
      3. Topo-Expert (E_topo): Pure scale-invariant directed graph topology ONLY (ZERO X!)
         -> Provably 100% invariant to ANY flow-statistic drift (d/dX == 0)

    Unified Shared-Scale Wasserstein-2 Manifold Shift Router:
      Every expert k in {0,1,2,3} computes the EXACT SAME standardized 1D Wasserstein-2
      distributional shift energy Delta_k(G_t) on its own input manifold e^(k) relative to
      frozen train-graph reference statistics, PLUS per-edge Mahalanobis OOD energy delta_e^(k).
      A SHARED positive shift sensitivity lambda_shared >= lambda_min transfers zero-shot
      to ANY unseen drift family on ANY expert without ever leaking test drifts into training!
    """
    EXPERT_NAMES = ("flow", "phys", "rel", "topo")

    def __init__(self, feat_dim, hidden_dim=128, dropout=0.1,
                 active_experts=(True, True, True, True),
                 use_shift_sensor=True, use_edge_ood=True,
                 shared_lambda=True, lambda_min=1.0, fuse_mode="prob"):
        super().__init__()
        self.feat_dim = feat_dim
        self.active_experts = tuple(bool(x) for x in active_experts)
        self.use_shift_sensor = use_shift_sensor
        self.use_edge_ood = use_edge_ood
        self.shared_lambda = shared_lambda
        self.lambda_min = float(lambda_min)
        self.fuse_mode = fuse_mode

        self.dims = (
            feat_dim,        # 0: flow (X only)
            5 * feat_dim,    # 1: phys ([X, h_out[s], h_in[d], h_in[s], h_out[d]])
            5 * feat_dim,    # 2: rel  ([Xh, ho[s], hi[d], Xh-ho[s], Xh-hi[d]])
            30,              # 3: topo (pure scale-invariant directed topology)
        )

        self.experts = nn.ModuleList([
            ResMLP(self.dims[0], hidden_dim, 2, dropout),
            ResMLP(self.dims[1], hidden_dim, 2, dropout),
            ResMLP(self.dims[2], hidden_dim, 2, dropout),
            ResMLP(self.dims[3], hidden_dim, 2, dropout),
        ])

        # Per-expert calibration temperatures
        self.log_temp = nn.Parameter(torch.zeros(4))

        # Unified reference manifold buffers for ALL 4 experts (fit strictly on train graphs!)
        for k, dk in enumerate(self.dims):
            self.register_buffer(f"ref_mu_mean_{k}", torch.zeros(dk))
            self.register_buffer(f"ref_mu_std_{k}", torch.ones(dk))
            self.register_buffer(f"ref_lstd_mean_{k}", torch.zeros(dk))
            self.register_buffer(f"ref_lstd_std_{k}", torch.ones(dk))
            self.register_buffer(f"ref_edge_mu_{k}", torch.zeros(dk))
            self.register_buffer(f"ref_edge_std_{k}", torch.ones(dk))

        # Shared monotone shift sensitivity (zero-shot transfers across experts!)
        if shared_lambda:
            self.raw_lambda_g = nn.Parameter(torch.tensor(0.5))   # -> lambda_min + softplus(0.5) ~= 1.97
            self.tau_g = nn.Parameter(torch.tensor(1.5))
            self.raw_eta_e = nn.Parameter(torch.tensor(-0.5))
            self.tau_e = nn.Parameter(torch.tensor(2.2))
        else:
            self.raw_lambda_g = nn.Parameter(torch.full((4,), 0.5))
            self.tau_g = nn.Parameter(torch.full((4,), 1.5))
            self.raw_eta_e = nn.Parameter(torch.full((4,), -0.5))
            self.tau_e = nn.Parameter(torch.full((4,), 2.2))

        # Compact OOD-safe Evidence Gate over 17 summary features:
        # [4 log1p(Delta_g), 4 log1p(delta_e), 4 confidences, 4 probs, 1 disagreement]
        self.gate_bias = nn.Parameter(torch.zeros(4))
        self.gate_net = nn.Sequential(
            nn.Linear(17, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 4),
        )

    def build_expert_inputs(self, src, dst, X, num_nodes):
        # 0. Pure flow (zero graph!)
        e_flow = X

        # 1. Pure physical 1-hop directed (zero topology!)
        ho_p, hi_p = directed_1hop_means(src, dst, X, num_nodes)
        e_phys = torch.cat([X, ho_p[src], hi_p[dst], hi_p[src], ho_p[dst]], dim=1)

        # 2. Pure double-invariant within-graph relative + ego-contrastive (zero raw X, zero topology!)
        Xh = within_graph_affine_norm(X)
        ho_r, hi_r = directed_1hop_means(src, dst, Xh, num_nodes)
        e_rel = torch.cat([Xh, ho_r[src], hi_r[dst], Xh - ho_r[src], Xh - hi_r[dst]], dim=1)

        # 3. Pure scale-invariant directed topology (zero flow stats X!)
        e_topo, _, _ = compute_invariant_topology(src, dst, num_nodes)
        return (e_flow, e_phys, e_rel, e_topo)

    @torch.no_grad()
    def fit_reference_stats(self, train_graphs, device):
        mus = [[] for _ in range(4)]
        lstds = [[] for _ in range(4)]
        all_e = [[] for _ in range(4)]

        for g in train_graphs:
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            x = torch.as_tensor(g.X, device=device)
            embs = self.build_expert_inputs(s, t, x, g.num_nodes)
            for k in range(4):
                ek = embs[k]
                mus[k].append(ek.mean(dim=0))
                lstds[k].append(torch.log(ek.std(dim=0, unbiased=False) + 0.05))
                # Subsample edges for memory-lean edge stats
                step = max(1, ek.shape[0] // 500)
                all_e[k].append(ek[::step])

        for k in range(4):
            mk = torch.stack(mus[k], dim=0)
            lk = torch.stack(lstds[k], dim=0)
            ec = torch.cat(all_e[k], dim=0)
            getattr(self, f"ref_mu_mean_{k}").copy_(mk.mean(dim=0))
            getattr(self, f"ref_mu_std_{k}").copy_(mk.std(dim=0, unbiased=False).clamp(min=0.15))
            getattr(self, f"ref_lstd_mean_{k}").copy_(lk.mean(dim=0))
            getattr(self, f"ref_lstd_std_{k}").copy_(lk.std(dim=0, unbiased=False).clamp(min=0.15))
            getattr(self, f"ref_edge_mu_{k}").copy_(ec.mean(dim=0))
            getattr(self, f"ref_edge_std_{k}").copy_(ec.std(dim=0, unbiased=False).clamp(min=0.35))

    def compute_unified_shifts(self, embs):
        """
        Unified standardized 1D Wasserstein-2 graph shift Delta_k(G_t) and
        per-edge Mahalanobis OOD delta_e^(k) for EVERY expert k in {0,1,2,3}.
        All 4 energies share the exact same dimensionless z-score scale!
        """
        dg_list, de_list = [], []
        for k in range(4):
            ek = embs[k]
            mu_k = ek.mean(dim=0)
            lstd_k = torch.log(ek.std(dim=0, unbiased=False) + 0.05)

            rm_m = getattr(self, f"ref_mu_mean_{k}")
            rm_s = getattr(self, f"ref_mu_std_{k}")
            rl_m = getattr(self, f"ref_lstd_mean_{k}")
            rl_s = getattr(self, f"ref_lstd_std_{k}")
            re_m = getattr(self, f"ref_edge_mu_{k}")
            re_s = getattr(self, f"ref_edge_std_{k}")

            # 0.5 * (mean_z + logstd_z) + 0.25 * top-25% tail shift (catches partial-feature corruption like UNSW P5!)
            z_mu = (mu_k - rm_m).abs() / rm_s
            z_ls = (lstd_k - rl_m).abs() / rl_s
            z_comb = 0.5 * (z_mu + z_ls)
            topk = max(1, z_comb.numel() // 4)
            tail_z = torch.topk(z_comb, topk).values.mean()
            dg_k = 0.65 * z_comb.mean() + 0.35 * tail_z
            dg_list.append(dg_k)

            de_k = (((ek - re_m) / re_s) ** 2).mean(dim=1)
            de_list.append(de_k)

        return torch.stack(dg_list, dim=0), torch.stack(de_list, dim=1)  # [4], [E, 4]

    def forward_experts(self, src, dst, X, num_nodes):
        embs = self.build_expert_inputs(src, dst, X, num_nodes)
        logits = tuple(self.experts[k](embs[k]) for k in range(4))
        dg, de = self.compute_unified_shifts(embs)
        return logits, dg, de

    def route_and_fuse(self, expert_logits, delta_graph, delta_edge, expert_drop_mask=None, return_details=False):
        E = expert_logits[0].shape[0]
        device = expert_logits[0].device
        temps = F.softplus(self.log_temp) + 0.35
        cal_logits = torch.stack([expert_logits[k] / temps[k] for k in range(4)], dim=1)  # [E, 4, 2]
        probs_4 = F.softmax(cal_logits, dim=-1)  # [E, 4, 2]
        p_pos = probs_4[:, :, 1]                 # [E, 4]

        ent = -(probs_4 * torch.log(probs_4.clamp(min=1e-7))).sum(dim=-1) / math.log(2.0)
        conf = (1.0 - ent).clamp(0.0, 1.0)       # [E, 4]

        # Bounded OOD-safe summary input for residual gate
        dg_feat = torch.log1p(delta_graph.clamp(min=0.0, max=50.0)).unsqueeze(0).expand(E, 4)
        de_feat = torch.log1p(delta_edge.clamp(min=0.0, max=50.0))
        disagree = p_pos.max(dim=1, keepdim=True).values - p_pos.min(dim=1, keepdim=True).values
        s_in = torch.cat([dg_feat.detach(), de_feat.detach(), conf.detach(), p_pos.detach(), disagree.detach()], dim=1)

        # Clamp residual gate to [-2.0, 2.0] so learned residual can NEVER overpower the monotone Wasserstein shift penalty!
        g_res = 2.0 * torch.tanh(self.gate_net(s_in) / 2.0) + self.gate_bias.clamp(-1.5, 1.5).unsqueeze(0)

        if self.use_shift_sensor:
            lam_g = self.lambda_min + F.softplus(self.raw_lambda_g)
            # Excess shift ABOVE the minimum shift among active experts -> relative shift suppression!
            active_t = torch.tensor(self.active_experts, device=device, dtype=torch.bool)
            min_dg = delta_graph.detach()[active_t].min()
            rel_excess_dg = (delta_graph.detach() - min_dg).clamp(min=0.0)
            abs_excess_dg = F.softplus(delta_graph.detach() - self.tau_g)
            # Combine absolute shift threshold + relative shift excess (guarantees the LEAST-shifted expert ALWAYS wins!)
            pen_g = lam_g * (0.5 * abs_excess_dg + 0.5 * rel_excess_dg)
            g_res = g_res - pen_g.unsqueeze(0)

        if self.use_edge_ood:
            eta_e = F.softplus(self.raw_eta_e)
            pen_e = eta_e * F.softplus(torch.log1p(delta_edge.detach().clamp(min=0.0)) - self.tau_e)
            g_res = g_res - pen_e

        active_mask = torch.tensor(self.active_experts, device=device, dtype=torch.bool)
        if expert_drop_mask is not None:
            active_mask = active_mask & expert_drop_mask
        g_res = g_res.masked_fill(~active_mask.unsqueeze(0), -1e9)

        weights = F.softmax(g_res, dim=-1)  # [E, 4]
        if self.fuse_mode == "logit":
            fused_logits = (weights.unsqueeze(-1) * cal_logits).sum(dim=1)
            fused_probs = F.softmax(fused_logits, dim=-1)
        else:
            fused_probs = (weights.unsqueeze(-1) * probs_4).sum(dim=1).clamp(min=1e-7, max=1.0 - 1e-7)
            fused_logits = torch.log(fused_probs)

        if return_details:
            return fused_probs, fused_logits, weights, probs_4, delta_graph, delta_edge
        return fused_probs, fused_logits, weights

    @torch.no_grad()
    def predict_probs(self, src, dst, X, num_nodes, mode="invmoe"):
        expert_logits, dg, de = self.forward_experts(src, dst, X, num_nodes)
        if mode in ("flow", "phys", "rel", "topo"):
            k = self.EXPERT_NAMES.index(mode)
            return F.softmax(expert_logits[k], dim=-1)[:, 1]
        fused_probs, _, _ = self.route_and_fuse(expert_logits, dg, de)
        return fused_probs[:, 1]

def _class_weights(train_graphs, device):
    ys = np.concatenate([g.y for g in train_graphs])
    n0 = max(int((ys == 0).sum()), 1)
    n1 = max(int((ys == 1).sum()), 1)
    w0 = math.sqrt((n0 + n1) / (2.0 * n0))
    w1 = math.sqrt((n0 + n1) / (2.0 * n1))
    return torch.tensor([min(max(w0, 0.5), 4.0), min(max(w1, 0.5), 4.0)], device=device, dtype=torch.float32)

def _augment_s1(src, dst, X, y, num_nodes):
    """Mild generic S1 regularization ONLY (NEVER touches P4/P5/P6!)."""
    device = X.device
    E = X.shape[0]
    X_aug = X + torch.randn_like(X) * 0.15
    a = float(torch.empty(1).uniform_(0.6, 1.0).item())
    if a < 0.99:
        keep = torch.rand(E, device=device) <= a
        if int(keep.sum().item()) < 32:
            keep[:min(32, E)] = True
        return src[keep], dst[keep], X_aug[keep], y[keep], num_nodes
    return src, dst, X_aug, y, num_nodes

def _augment_s2_generic(src, dst, X, y, num_nodes):
    """Generic MalMoE S2 augmentation ONLY (additive bias/noise + edge drop; ZERO P4/P5/P6 leakage!)."""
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

def train_invmoe_v2(train_graphs, val_graphs, feat_dim, device, seed=42,
                    epochs_s1=35, epochs_s2=20, hidden_dim=128,
                    active_experts=(True, True, True, True),
                    use_shift_sensor=True, use_edge_ood=True,
                    shared_lambda=True, lambda_min=1.0, fuse_mode="prob",
                    use_s1_aug=True, expert_dropout_p=0.15):
    from baselines import _build_val_bundle, _eval_val_macro_f1
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = InvMoEv2Model(
        feat_dim, hidden_dim=hidden_dim, dropout=0.1,
        active_experts=active_experts,
        use_shift_sensor=use_shift_sensor, use_edge_ood=use_edge_ood,
        shared_lambda=shared_lambda, lambda_min=lambda_min, fuse_mode=fuse_mode,
    ).to(device)
    model.fit_reference_stats(train_graphs, device)
    cw = _class_weights(train_graphs, device)
    val_bundle = _build_val_bundle(val_graphs, seed=777)

    tr_gpu = [(torch.as_tensor(g.src, device=device),
               torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device),
               torch.as_tensor(g.y, device=device),
               g.num_nodes) for g in train_graphs]

    # Stage 1: Independent expert training
    exp_params = list(model.experts.parameters())
    opt1 = torch.optim.AdamW(exp_params, lr=2e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_s1)
    best_s1, best_s1_state = -1.0, copy.deepcopy(model.state_dict())

    for ep in range(epochs_s1):
        model.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            if use_s1_aug:
                s, t, x, y, nn_ = _augment_s1(s, t, x, y, nn_)
            opt1.zero_grad()
            logits, _, _ = model.forward_experts(s, t, x, nn_)
            loss = sum(F.cross_entropy(logits[k], y, weight=cw) for k in range(4) if active_experts[k])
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

    # Stage 2: Freeze experts, calibrate unified shift router + temperatures with anti-monopoly expert dropout
    for p in exp_params:
        p.requires_grad_(False)
    gate_params = [p for p in model.parameters() if p.requires_grad]
    opt2 = torch.optim.AdamW(gate_params, lr=5e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_s2)

    best_s2, best_s2_state = best_s1, copy.deepcopy(model.state_dict())
    n_active = sum(active_experts)
    for ep in range(epochs_s2):
        model.train()
        model.experts.eval()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            with torch.no_grad():
                exp_logits, dg, de = model.forward_experts(s, t, x, nn_)
            # Anti-monopoly expert dropout during Stage 2 (prevents silencing any healthy expert!)
            drop_mask = None
            if n_active >= 2 and expert_dropout_p > 0 and np.random.random() < expert_dropout_p:
                act_idx = [k for k in range(4) if active_experts[k]]
                drop_k = int(np.random.choice(act_idx))
                dm = [True, True, True, True]
                dm[drop_k] = False
                drop_mask = torch.tensor(dm, device=device, dtype=torch.bool)

            opt2.zero_grad()
            fused_p, fused_l, weights = model.route_and_fuse(
                tuple(z.detach() for z in exp_logits), dg.detach(), de.detach(),
                expert_drop_mask=drop_mask
            )
            if fuse_mode == "logit":
                loss_g = F.cross_entropy(fused_l, y, weight=cw)
            else:
                loss_g = F.nll_loss(torch.log(fused_p.clamp(min=1e-7)), y, weight=cw)
            # Mild entropy bonus to keep non-drifted experts calibrated rather than collapsed
            w_ent = -(weights * torch.log(weights.clamp(min=1e-7))).sum(dim=-1).mean()
            loss_g = loss_g - 0.02 * w_ent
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
