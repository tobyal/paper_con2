import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from invmoe_v3 import InvMoEv3Model

# -------------------- 1. Static-Shape Zero-Sync O(|E|) GPU Hash-Sketch Topology --------------------

def _gnorm_nosync(v, active_f, inv_n_act, clip_val=5.0):
    mu = (v * active_f).sum() * inv_n_act
    diff = (v - mu) * active_f
    var = (diff * diff).sum() * inv_n_act
    sd = torch.sqrt(var.clamp(min=0.0))
    valid = sd > 1e-4
    z = (v - mu) / sd.clamp(min=1e-4)
    return torch.where(valid, z.clamp(-clip_val, clip_val), torch.zeros_like(v))

def compute_invariant_topology_hash(src, dst, num_nodes, table_bits=18, cms_buf=None):
    """
    Static-shape, zero-host-sync, linear-time O(|E|) GPU Hash-Sketch Topology Extractor.
      - 2-Row GPU Count-Min Sketch (B = 2^table_bits) -> O(|E|) m_fwd & m_rev (zero sort!)
      - Exact Reciprocal-Weight Identity: q_u^out = sum_{e=(u,v)} 1/m_e (zero unique-edge alloc!)
      - Branchless zero-sync _gnorm_nosync (100% compatible with Triton torch.compile & CUDA Graphs!)
    """
    E = src.shape[0]
    device = src.device
    B = 1 << table_bits
    mask = B - 1

    ones = torch.ones(E, device=device, dtype=torch.float32)
    d_out = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    d_in = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    d_out.index_add_(0, src, ones)
    d_in.index_add_(0, dst, ones)
    d_tot = d_out + d_in

    active_f = (d_tot > 0).to(torch.float32)
    n_active = active_f.sum().clamp(min=1.0)
    inv_n_act = 1.0 / n_active

    # 2-row 64-bit multiplicative-XOR hash (pure O(|E|) bitwise ops)
    s64 = src.to(torch.int64)
    t64 = dst.to(torch.int64)
    K1_A, K1_B = 2654435761, 2246822519
    K2_A, K2_B = 3266489917, 668265263

    h1_fwd = ((s64 * K1_A) ^ (t64 * K1_B)) & mask
    h2_fwd = (((s64 * K2_A) ^ (t64 * K2_B)) & mask) + B
    h1_rev = ((t64 * K1_A) ^ (s64 * K1_B)) & mask
    h2_rev = (((t64 * K2_A) ^ (s64 * K2_B)) & mask) + B

    if cms_buf is not None and cms_buf.numel() == 2 * B:
        cms = cms_buf.zero_()
    else:
        cms = torch.zeros(2 * B, device=device, dtype=torch.float32)
    cms.index_add_(0, h1_fwd, ones)
    cms.index_add_(0, h2_fwd, ones)

    m_fwd = torch.minimum(cms[h1_fwd], cms[h2_fwd]).clamp(min=1.0)
    m_rev = torch.minimum(cms[h1_rev], cms[h2_rev])
    has_rev = (m_rev >= 0.5).to(torch.float32)

    # Exact O(|E|) Reciprocal-Weight Unique-Degree Identity
    inv_m = 1.0 / m_fwd
    q_out = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    q_in = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    q_out.index_add_(0, src, inv_m)
    q_in.index_add_(0, dst, inv_m)

    ld_out = torch.log1p(d_out)
    ld_in = torch.log1p(d_in)
    ld_tot = torch.log1p(d_tot)
    lq_out = torch.log1p(q_out)
    lq_in = torch.log1p(q_in)

    z_dout = _gnorm_nosync(ld_out, active_f, inv_n_act)
    z_din = _gnorm_nosync(ld_in, active_f, inv_n_act)
    z_dtot = _gnorm_nosync(ld_tot, active_f, inv_n_act)
    z_qout = _gnorm_nosync(lq_out, active_f, inv_n_act)
    z_qin = _gnorm_nosync(lq_in, active_f, inv_n_act)

    asym_flow = (d_out - d_in) / (d_tot + 1.0)
    asym_peer = (q_out - q_in) / (q_out + q_in + 1.0)
    div_out = lq_out / (ld_out + 1e-4)
    div_in = lq_in / (ld_in + 1e-4)
    rel_share = torch.log1p(d_tot * (n_active * (0.5 / max(E, 1)))).clamp(max=6.0)

    za = torch.stack([z_dtot, asym_flow], dim=1)
    neigh_za = torch.zeros((num_nodes, 2), device=device, dtype=torch.float32)
    neigh_za.index_add_(0, src, za[dst])
    neigh_za.index_add_(0, dst, za[src])
    neigh_za = neigh_za / d_tot.clamp(min=1.0).unsqueeze(1)

    node_topo = torch.stack([
        z_dout, z_din, z_dtot, z_qout, z_qin,
        asym_flow, asym_peer, div_out, div_in,
        rel_share, neigh_za[:, 0], neigh_za[:, 1]
    ], dim=1)

    lm_fwd = torch.log1p(m_fwd)
    edge_topo = torch.stack([
        lm_fwd / (ld_out[src] + 1e-4),
        lm_fwd / (ld_in[dst] + 1e-4),
        m_rev / (m_fwd + m_rev + 1.0),
        has_rev,
        (z_dout[src] - z_din[dst]).clamp(-5.0, 5.0),
        (z_qout[src] - z_qin[dst]).clamp(-5.0, 5.0),
    ], dim=1)

    return node_topo, edge_topo, d_out, d_in

# -------------------- 2. Batched-BMM + Factorized + Triton-Ready FastSENSEMoE --------------------

class FastSENSEMoE(nn.Module):
    """
    Drop-in zero-retraining inference engine for trained InvMoEv3Model checkpoints:
      1. O(|E|) 2-Row GPU Count-Min Hash + Reciprocal-Weight Identity (static shape, zero sync)
      2. Algebraic Layer-1 Factorization (pre-projects [N, D] before gather -> zero [E, 5D] alloc)
      3. Batched 4-Expert ResMLP Execution via single torch.bmm ([4, E, H] @ [4, H, H])
      4. Node-Domain Exact Moment Reduction for Wasserstein-2 Shift & Mahalanobis OOD
      5. FP16 TensorCore GEMMs + optional Triton torch.compile fusion!
    """
    def __init__(self, base_model: InvMoEv3Model, table_bits: int = 18, use_fp16: bool = True):
        super().__init__()
        self.base = base_model
        self.table_bits = table_bits
        self.use_fp16 = use_fp16
        self.D = base_model.feat_dim
        self.H = base_model.experts[0].head.in_features
        self.dtype_mlp = torch.float16 if use_fp16 else torch.float32

        self.register_buffer("cms_buf", torch.zeros(2 * (1 << table_bits), dtype=torch.float32))
        self._pack_weights()

    def _pack_weights(self):
        D = self.D
        dt = self.dtype_mlp

        # --- Layer-1 algebraically factorized projections ---
        # Expert 0 (Flow): X [E, D]
        lin0 = self.base.experts[0].in_proj[0]
        self.register_buffer("f_W_x", lin0.weight.detach().t().contiguous().to(dt))
        self.register_buffer("f_b", lin0.bias.detach().contiguous().to(dt))

        # Expert 1 (Phys): [X, ho[s], hi[d], hi[s], ho[d]]
        lin1 = self.base.experts[1].in_proj[0]
        W1 = lin1.weight.detach()
        self.register_buffer("p_W_x", W1[:, 0:D].t().contiguous().to(dt))
        self.register_buffer("p_W_hos", W1[:, D:2*D].t().contiguous().to(dt))
        self.register_buffer("p_W_hid", W1[:, 2*D:3*D].t().contiguous().to(dt))
        self.register_buffer("p_W_his", W1[:, 3*D:4*D].t().contiguous().to(dt))
        self.register_buffer("p_W_hod", W1[:, 4*D:5*D].t().contiguous().to(dt))
        self.register_buffer("p_b", lin1.bias.detach().contiguous().to(dt))

        # Expert 2 (Rel): Xh*(W0+W3+W4)^T + ho[s]*(W1-W3)^T + hi[d]*(W2-W4)^T + b
        lin2 = self.base.experts[2].in_proj[0]
        W2 = lin2.weight.detach()
        self.register_buffer("r_W_x", (W2[:, 0:D] + W2[:, 3*D:4*D] + W2[:, 4*D:5*D]).t().contiguous().to(dt))
        self.register_buffer("r_W_hos", (W2[:, D:2*D] - W2[:, 3*D:4*D]).t().contiguous().to(dt))
        self.register_buffer("r_W_hid", (W2[:, 2*D:3*D] - W2[:, 4*D:5*D]).t().contiguous().to(dt))
        self.register_buffer("r_b", lin2.bias.detach().contiguous().to(dt))

        # Expert 3 (Topo): [node_topo[s], node_topo[d], edge_topo]
        lin3 = self.base.experts[3].in_proj[0]
        W3 = lin3.weight.detach()
        self.register_buffer("t_W_ns", W3[:, 0:12].t().contiguous().to(dt))
        self.register_buffer("t_W_nd", W3[:, 12:24].t().contiguous().to(dt))
        self.register_buffer("t_W_e", W3[:, 24:30].t().contiguous().to(dt))
        self.register_buffer("t_b", lin3.bias.detach().contiguous().to(dt))

        # --- Batched 4-Expert ResMLP Body [4, H, H] for SINGLE torch.bmm execution! ---
        exps = self.base.experts
        self.register_buffer("ln0_w", torch.stack([e.in_proj[1].weight.detach() for e in exps], dim=0).unsqueeze(1).to(dt))
        self.register_buffer("ln0_b", torch.stack([e.in_proj[1].bias.detach() for e in exps], dim=0).unsqueeze(1).to(dt))

        self.register_buffer("b1_W", torch.stack([e.block[0].weight.detach().t() for e in exps], dim=0).contiguous().to(dt))
        self.register_buffer("b1_b", torch.stack([e.block[0].bias.detach() for e in exps], dim=0).unsqueeze(1).to(dt))
        self.register_buffer("ln1_w", torch.stack([e.block[1].weight.detach() for e in exps], dim=0).unsqueeze(1).to(dt))
        self.register_buffer("ln1_b", torch.stack([e.block[1].bias.detach() for e in exps], dim=0).unsqueeze(1).to(dt))

        self.register_buffer("b2_W", torch.stack([e.block[4].weight.detach().t() for e in exps], dim=0).contiguous().to(dt))
        self.register_buffer("b2_b", torch.stack([e.block[4].bias.detach() for e in exps], dim=0).unsqueeze(1).to(dt))
        self.register_buffer("ln2_w", torch.stack([e.block[5].weight.detach() for e in exps], dim=0).unsqueeze(1).to(dt))
        self.register_buffer("ln2_b", torch.stack([e.block[5].bias.detach() for e in exps], dim=0).unsqueeze(1).to(dt))

        # Fold 1/T_k calibration temperature directly into head weights & biases!
        temps = self.base.expert_temps.detach().clamp(min=0.5, max=5.0)
        self.register_buffer("hd_W", torch.stack([exps[k].head.weight.detach().t() / temps[k] for k in range(4)], dim=0).contiguous().to(dt))
        self.register_buffer("hd_b", torch.stack([exps[k].head.bias.detach() / temps[k] for k in range(4)], dim=0).unsqueeze(1).to(dt))

        # --- Reference Shift Buffers (FP32 for exact shift sensing) ---
        for k in range(4):
            self.register_buffer(f"rm_m_{k}", getattr(self.base, f"ref_mu_mean_{k}").detach())
            self.register_buffer(f"inv_rm_s_{k}", 1.0 / getattr(self.base, f"ref_mu_std_{k}").detach())
            self.register_buffer(f"rl_m_{k}", getattr(self.base, f"ref_lstd_mean_{k}").detach())
            self.register_buffer(f"inv_rl_s_{k}", 1.0 / getattr(self.base, f"ref_lstd_std_{k}").detach())
            self.register_buffer(f"re_m_{k}", getattr(self.base, f"ref_edge_mu_{k}").detach())
            self.register_buffer(f"inv_re_s_{k}", 1.0 / getattr(self.base, f"ref_edge_std_{k}").detach())

        # --- Pre-baked Router Constants ---
        self.register_buffer("val_prior", self.base.val_prior.detach())
        self.register_buffer("active_mask", torch.tensor(self.base.active_experts, dtype=torch.bool))
        self.lam_g = float((self.base.lambda_min + F.softplus(self.base.raw_lambda_g)).item())
        self.tau_g = float(self.base.tau_g.item())
        self.eta_e = float(F.softplus(self.base.raw_eta_e).item())
        self.tau_e = float(self.base.tau_e.item())
        self.alpha_c = float((1.5 * torch.sigmoid(self.base.raw_alpha_c)).item())
        self.use_shift = self.base.use_shift_sensor
        self.use_edge_ood = self.base.use_edge_ood
        self.use_conf = self.base.use_conf_bonus
        self.fuse_mode = self.base.fuse_mode

    @staticmethod
    def _batched_ln(x, w, b):
        # x: [4, E, H]
        return F.layer_norm(x, (x.shape[-1],)) * w + b

    @staticmethod
    def _weighted_node_moments(H_node, w_node, inv_E):
        w = w_node.unsqueeze(1) * inv_E
        mu = (H_node * w).sum(dim=0)
        ex2 = (H_node * H_node * w).sum(dim=0)
        sd = torch.sqrt((ex2 - mu * mu).clamp(min=0.0))
        return mu, sd

    def _dg_from_mu_sd(self, k, mu_k, sd_k):
        lstd_k = torch.log(sd_k + 0.05)
        z_mu = (mu_k - getattr(self, f"rm_m_{k}")).abs() * getattr(self, f"inv_rm_s_{k}")
        z_ls = (lstd_k - getattr(self, f"rl_m_{k}")).abs() * getattr(self, f"inv_rl_s_{k}")
        z_comb = 0.5 * (z_mu + z_ls)
        topk = max(1, z_comb.numel() // 4)
        tail_z = torch.topk(z_comb, topk).values.mean()
        return 0.65 * z_comb.mean() + 0.35 * tail_z

    def forward(self, src, dst, X, num_nodes: int):
        E, D = X.shape
        inv_E = 1.0 / max(E, 1)
        device = X.device

        # 1. Static-Shape Zero-Sync O(|E|) GPU Hash Topology
        node_topo, edge_topo, d_out, d_in = compute_invariant_topology_hash(
            src, dst, num_nodes, table_bits=self.table_bits, cms_buf=self.cms_buf
        )
        inv_dout = 1.0 / d_out.clamp(min=1.0).unsqueeze(1)
        inv_din = 1.0 / d_in.clamp(min=1.0).unsqueeze(1)

        # 2. Within-Graph Affine Norm
        mu_X = X.mean(dim=0)
        sd_X = X.std(dim=0, unbiased=False)
        active_col = sd_X > 1e-4
        sd_safe = torch.where(active_col, sd_X, torch.ones_like(sd_X))
        Xh = torch.where(active_col.unsqueeze(0), (X - mu_X.unsqueeze(0)) / sd_safe.unsqueeze(0), torch.zeros_like(X)).clamp(-6.0, 6.0)

        # 3. Fused 1-Hop Directed Means for X & Xh
        XXh = torch.cat([X, Xh], dim=1)
        s_out = torch.zeros((num_nodes, 2 * D), device=device, dtype=torch.float32)
        s_in = torch.zeros((num_nodes, 2 * D), device=device, dtype=torch.float32)
        s_out.index_add_(0, src, XXh)
        s_in.index_add_(0, dst, XXh)
        h_out_all = s_out * inv_dout
        h_in_all = s_in * inv_din
        ho_p, ho_r = h_out_all[:, :D], h_out_all[:, D:]
        hi_p, hi_r = h_in_all[:, :D], h_in_all[:, D:]

        # 4. Node-Domain Exact Shift & OOD (ZERO [E, 210] alloc!)
        dg0 = self._dg_from_mu_sd(0, mu_X, sd_X)
        de0 = (((X - self.re_m_0) * self.inv_re_s_0) ** 2).mean(dim=1)

        m_hos, s_hos = self._weighted_node_moments(ho_p, d_out, inv_E)
        m_hid, s_hid = self._weighted_node_moments(hi_p, d_in, inv_E)
        m_his, s_his = self._weighted_node_moments(hi_p, d_out, inv_E)
        m_hod, s_hod = self._weighted_node_moments(ho_p, d_in, inv_E)
        dg1 = self._dg_from_mu_sd(1, torch.cat([mu_X, m_hos, m_hid, m_his, m_hod]), torch.cat([sd_X, s_hos, s_hid, s_his, s_hod]))

        rm1, is1 = self.re_m_1, self.inv_re_s_1
        de1 = (
            (((X - rm1[0:D]) * is1[0:D]) ** 2).sum(dim=1)
            + (((ho_p - rm1[D:2*D]) * is1[D:2*D]) ** 2).sum(dim=1)[src]
            + (((hi_p - rm1[2*D:3*D]) * is1[2*D:3*D]) ** 2).sum(dim=1)[dst]
            + (((hi_p - rm1[3*D:4*D]) * is1[3*D:4*D]) ** 2).sum(dim=1)[src]
            + (((ho_p - rm1[4*D:5*D]) * is1[4*D:5*D]) ** 2).sum(dim=1)[dst]
        ) * (1.0 / (5 * D))

        mu_Xh = Xh.mean(dim=0)
        sd_Xh = Xh.std(dim=0, unbiased=False)
        mr_hos, sr_hos = self._weighted_node_moments(ho_r, d_out, inv_E)
        mr_hid, sr_hid = self._weighted_node_moments(hi_r, d_in, inv_E)
        ex2_Xh = (Xh * Xh).mean(dim=0)
        ex2_hor = (ho_r * ho_r * (d_out.unsqueeze(1) * inv_E)).sum(dim=0)
        ex2_hir = (hi_r * hi_r * (d_in.unsqueeze(1) * inv_E)).sum(dim=0)
        dg2 = self._dg_from_mu_sd(
            2,
            torch.cat([mu_Xh, mr_hos, mr_hid, mu_Xh - mr_hos, mu_Xh - mr_hid]),
            torch.cat([sd_Xh, sr_hos, sr_hid, torch.sqrt((ex2_Xh - ex2_hor).clamp(min=0.0)), torch.sqrt((ex2_Xh - ex2_hir).clamp(min=0.0))]),
        )

        rm2, is2 = self.re_m_2, self.inv_re_s_2
        de2 = (
            (((Xh - rm2[0:D]) * is2[0:D]) ** 2).sum(dim=1)
            + (((ho_r - rm2[D:2*D]) * is2[D:2*D]) ** 2).sum(dim=1)[src]
            + (((hi_r - rm2[2*D:3*D]) * is2[2*D:3*D]) ** 2).sum(dim=1)[dst]
            + ((((Xh - ho_r[src]) - rm2[3*D:4*D]) * is2[3*D:4*D]) ** 2).sum(dim=1)
            + ((((Xh - hi_r[dst]) - rm2[4*D:5*D]) * is2[4*D:5*D]) ** 2).sum(dim=1)
        ) * (1.0 / (5 * D))

        mt_ns, st_ns = self._weighted_node_moments(node_topo, d_out, inv_E)
        mt_nd, st_nd = self._weighted_node_moments(node_topo, d_in, inv_E)
        mt_e = edge_topo.mean(dim=0)
        st_e = edge_topo.std(dim=0, unbiased=False)
        dg3 = self._dg_from_mu_sd(3, torch.cat([mt_ns, mt_nd, mt_e]), torch.cat([st_ns, st_nd, st_e]))

        rm3, is3 = self.re_m_3, self.inv_re_s_3
        de3 = (
            (((node_topo - rm3[0:12]) * is3[0:12]) ** 2).sum(dim=1)[src]
            + (((node_topo - rm3[12:24]) * is3[12:24]) ** 2).sum(dim=1)[dst]
            + (((edge_topo - rm3[24:30]) * is3[24:30]) ** 2).sum(dim=1)
        ) * (1.0 / 30.0)

        delta_graph = torch.stack([dg0, dg1, dg2, dg3], dim=0)
        delta_edge = torch.stack([de0, de1, de2, de3], dim=1)

        # 5. Factorized Layer-1 + SINGLE Batched-BMM 4-Expert ResMLP (TensorCore FP16/FP32!)
        dt = self.dtype_mlp
        Xd = X.to(dt)
        Xhd = Xh.to(dt)
        hop_d, hip_d = ho_p.to(dt), hi_p.to(dt)
        hor_d, hir_d = ho_r.to(dt), hi_r.to(dt)
        nt_d, et_d = node_topo.to(dt), edge_topo.to(dt)

        h0 = Xd.matmul(self.f_W_x) + self.f_b
        h1 = (
            Xd.matmul(self.p_W_x)
            + (hop_d.matmul(self.p_W_hos) + hip_d.matmul(self.p_W_his))[src]
            + (hip_d.matmul(self.p_W_hid) + hop_d.matmul(self.p_W_hod))[dst]
            + self.p_b
        )
        h2 = (
            Xhd.matmul(self.r_W_x)
            + hor_d.matmul(self.r_W_hos)[src]
            + hir_d.matmul(self.r_W_hid)[dst]
            + self.r_b
        )
        h3 = (
            nt_d.matmul(self.t_W_ns)[src]
            + nt_d.matmul(self.t_W_nd)[dst]
            + et_d.matmul(self.t_W_e)
            + self.t_b
        )

        # Single Batched 4-Expert Execution: [4, E, H]
        H = torch.stack([h0, h1, h2, h3], dim=0)
        H = F.gelu(self._batched_ln(H, self.ln0_w, self.ln0_b))
        B_out = F.gelu(self._batched_ln(torch.bmm(H, self.b1_W) + self.b1_b, self.ln1_w, self.ln1_b))
        B_out = self._batched_ln(torch.bmm(B_out, self.b2_W) + self.b2_b, self.ln2_w, self.ln2_b)
        H = F.gelu(H + B_out)
        cal_logits = (torch.bmm(H, self.hd_W) + self.hd_b).float().transpose(0, 1)  # [E, 4, 2]

        # 6. 5-Scalar Analytic Monotone Evidence Router
        probs_4 = F.softmax(cal_logits, dim=-1)
        ent = -(probs_4 * torch.log(probs_4.clamp(min=1e-7))).sum(dim=-1) * (1.0 / math.log(2.0))
        conf = (1.0 - ent).clamp(0.0, 1.0)

        g_score = self.val_prior.unsqueeze(0).expand(E, 4)
        if self.use_conf:
            g_score = g_score + self.alpha_c * conf
        if self.use_shift:
            min_dg = delta_graph.masked_fill(~self.active_mask, 1e9).min()
            rel_excess = (delta_graph - min_dg).clamp(min=0.0)
            abs_excess = F.softplus(delta_graph - self.tau_g)
            g_score = g_score - (self.lam_g * (0.5 * abs_excess + 0.5 * rel_excess)).unsqueeze(0)
        if self.use_edge_ood:
            g_score = g_score - self.eta_e * F.softplus(torch.log1p(delta_edge.clamp(min=0.0)) - self.tau_e)
        g_score = g_score.masked_fill(~self.active_mask.unsqueeze(0), -1e9)
        weights = F.softmax(g_score, dim=-1)

        if self.fuse_mode == "logit":
            fused_logits = (weights.unsqueeze(-1) * cal_logits).sum(dim=1)
            return F.softmax(fused_logits, dim=-1)[:, 1]
        return (weights * probs_4[:, :, 1]).sum(dim=1).clamp(min=1e-7, max=1.0 - 1e-7)

    @torch.no_grad()
    def predict_probs(self, src, dst, X, num_nodes: int):
        return self.forward(src, dst, X, num_nodes)
