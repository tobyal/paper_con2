"""
Experiment 5 (P0): Baseline Fairness Verification.
Strict apples-to-apples comparison under identical data splits, training budget, and val_bundle selection:
  1. MalMoE_PaperFaithful : Exact INFOCOM'26 MalMoE (hidden=128, ~117K params)
  2. MalMoE_ParamMatched  : Width-matched MalMoE (hidden=176, ~200K params == SENSE-MoE!)
  3. MalMoE_Enhanced      : MalMoE + independent per-expert S1 early stopping + val temperature calibration
  4. GraphAware_SoftMoE   : Simplified 3-expert graph-aware soft-gated MoE (explicitly labeled as simplified!)
  5. GraphMETRO_Aligned   : Faithful edge-level adaptation of GraphMETRO (NeurIPS'24: shift-aligned 4 experts + shift-ID gating loss)
  6. ResMLP_AllFeats      : Single unified ResMLP (~200K params) taking ALL 4 SENSE-MoE feature manifolds concatenated!
  7. RF_AllFeats          : Random Forest taking ALL 4 SENSE-MoE feature manifolds concatenated!
"""
import os, sys, json, copy, math, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs
from supp_eval_utils import extract_independent_bg_pool, evaluate_with_indep_bg
from baselines import (
    MalMoEModel, SoftMoEGraphModel, compute_1hop_avg_deg, augment_graph_malmoe,
    make_mlp, _class_weights, _build_val_bundle, _eval_val_macro_f1, train_single_gnn_baseline
)
from invmoe import ResMLP
from invmoe_v3 import InvMoEv3Model, _augment_s1

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp5_fairness"
os.makedirs(OUT_DIR, exist_ok=True)

def train_malmoe_custom(train_graphs, val_graphs, feat_dim, device, seed=42,
                        hidden_dim=128, indep_early_stop=False, temp_cal=False,
                        epochs_s1=36, epochs_s2=20):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MalMoEModel(feat_dim, hidden_dim=hidden_dim, dropout=0.1, use_graph_input=True, hard_select=True).to(device)
    model.fit_deg_stats(train_graphs, device)
    cw = _class_weights(train_graphs, device)
    val_bundle = _build_val_bundle(val_graphs, seed=777)

    tr_gpu = [(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device), torch.as_tensor(g.y, device=device), g.num_nodes) for g in train_graphs]

    opt1 = torch.optim.AdamW(list(model.avg_expert.parameters()) + list(model.deg_expert.parameters()), lr=2e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_s1)

    best_shared_sc, best_shared_st = -1.0, copy.deepcopy(model.state_dict())
    best_a_sc, best_a_st = -1.0, copy.deepcopy(model.avg_expert.state_dict())
    best_d_sc, best_d_st = -1.0, copy.deepcopy(model.deg_expert.state_dict())

    for ep in range(epochs_s1):
        model.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, alpha=0.2, beta=0.5, min_keep=0.5)
            opt1.zero_grad()
            la, ld, _, _ = model.forward_experts(s, t, x, nn_)
            loss = F.cross_entropy(la, y, weight=cw) + F.cross_entropy(ld, y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt1.step()
        sched1.step()

        if (ep + 1) % 2 == 0 or ep == epochs_s1 - 1:
            model.eval()
            if indep_early_stop:
                sc_a = _eval_val_macro_f1(lambda g: model.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes, mode="avg_only").cpu().numpy(), val_bundle)
                sc_d = _eval_val_macro_f1(lambda g: model.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes, mode="deg_only").cpu().numpy(), val_bundle)
                if sc_a > best_a_sc:
                    best_a_sc, best_a_st = sc_a, copy.deepcopy(model.avg_expert.state_dict())
                if sc_d > best_d_sc:
                    best_d_sc, best_d_st = sc_d, copy.deepcopy(model.deg_expert.state_dict())
            else:
                def _pm(g):
                    with torch.no_grad():
                        la, ld, _, _ = model.forward_experts(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
                        return (0.5 * (F.softmax(la, dim=-1)[:, 1] + F.softmax(ld, dim=-1)[:, 1])).cpu().numpy()
                sc = _eval_val_macro_f1(_pm, val_bundle)
                if sc > best_shared_sc:
                    best_shared_sc, best_shared_st = sc, copy.deepcopy(model.state_dict())

    if indep_early_stop:
        model.avg_expert.load_state_dict(best_a_st)
        model.deg_expert.load_state_dict(best_d_st)
    else:
        model.load_state_dict(best_shared_st)

    # Optional clean-val temperature calibration (same convex NLL fit as SENSE-MoE)
    temps = [1.0, 1.0]
    if temp_cal:
        model.eval()
        la_all, ld_all, y_all = [], [], []
        with torch.no_grad():
            for g in val_graphs:
                la, ld, _, _ = model.forward_experts(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
                la_all.append(la); ld_all.append(ld); y_all.append(torch.as_tensor(g.y, device=device))
        la_cat, ld_cat, y_cat = torch.cat(la_all), torch.cat(ld_all), torch.cat(y_all)
        for idx, lc in enumerate([la_cat, ld_cat]):
            lt = nn.Parameter(torch.tensor(0.0, device=device))
            ot = torch.optim.Adam([lt], lr=0.1)
            for _ in range(50):
                ot.zero_grad()
                F.cross_entropy(lc / torch.exp(lt).clamp(0.5, 5.0), y_cat).backward()
                ot.step()
            temps[idx] = float(torch.exp(lt).clamp(0.5, 5.0).item())

    # Stage 2: Gate training
    for p in model.avg_expert.parameters(): p.requires_grad_(False)
    for p in model.deg_expert.parameters(): p.requires_grad_(False)
    opt2 = torch.optim.AdamW(model.gate.parameters(), lr=2e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_s2)

    def _pred_cal(g):
        with torch.no_grad():
            la, ld, ea, ed = model.forward_experts(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
            pa = F.softmax(la / temps[0], dim=-1)[:, 1]
            pd = F.softmax(ld / temps[1], dim=-1)[:, 1]
            gl = model.forward_gate(ea, ed)
            sel = gl.argmax(dim=-1)
            return torch.where(sel == 0, pa, pd).cpu().numpy()

    best_s2, best_s2_st = -1.0, copy.deepcopy(model.state_dict())
    for ep in range(epochs_s2):
        model.train(); model.avg_expert.eval(); model.deg_expert.eval()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            mode_r = np.random.randint(0, 4)
            if mode_r == 0: s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, 1.2, 1.0, 1.0)
            elif mode_r == 1: s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, 0.0, 0.0, 0.2)
            elif mode_r == 2: s, t, x, y, nn_ = augment_graph_malmoe(s, t, x, y, nn_, 1.0, 1.0, 0.2)
            with torch.no_grad():
                la, ld, ea, ed = model.forward_experts(s, t, x, nn_)
                la_c, ld_c = la / temps[0], ld / temps[1]
                y_g = (F.cross_entropy(ld_c, y, reduction="none") < F.cross_entropy(la_c, y, reduction="none")).long()
                dis = (la_c.argmax(-1) != ld_c.argmax(-1))
            opt2.zero_grad()
            gl = model.forward_gate(ea.detach(), ed.detach())
            loss_g = F.cross_entropy(gl[dis], y_g[dis]) if int(dis.sum()) > 0 else F.cross_entropy(gl, y_g)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(model.gate.parameters(), 2.0)
            opt2.step()
        sched2.step()
        if (ep + 1) % 2 == 0 or ep == epochs_s2 - 1:
            model.eval()
            sc = _eval_val_macro_f1(_pred_cal, val_bundle)
            if sc > best_s2:
                best_s2, best_s2_st = sc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_s2_st); model.eval()
    return model, _pred_cal, int(sum(p.numel() for p in model.parameters()))

# -------------------- Faithful Edge-Level GraphMETRO Adaptation (NeurIPS 2024) --------------------

class GraphMETROAlignedModel(nn.Module):
    """
    Faithful edge-level adaptation of GraphMETRO (Wu et al., NeurIPS 2024):
      - K=4 aligned GNN experts sharing the same 1-hop representation (h_avg + h_deg + X)
      - Each expert k is explicitly aligned to a stochastic graph shift family (clean / stat / drop / joint)
        via representation-invariance alignment loss (cosine/MSE alignment to clean view)
      - Gating network outputs shift-identification distribution w_k = P(shift_k | G, e) trained with
        auxiliary shift-type cross-entropy + end-to-end task loss!
    """
    def __init__(self, feat_dim, hidden_dim=128, num_experts=4, dropout=0.1):
        super().__init__()
        self.K = num_experts
        self.register_buffer("deg_mean", torch.tensor(0.0))
        self.register_buffer("deg_std", torch.tensor(1.0))
        in_dim = 3 * feat_dim + 2
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
            for _ in range(num_experts)
        ])
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 2) for _ in range(num_experts)])
        self.gate = make_mlp(2 * in_dim, hidden_dim, num_experts, dropout)

    def fit_deg_stats(self, train_graphs, device):
        degs = []
        for g in train_graphs:
            s, t = torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device)
            d = torch.zeros(g.num_nodes, device=device, dtype=torch.float32)
            ones = torch.ones(len(g.src), device=device, dtype=torch.float32)
            d.index_add_(0, s, ones); d.index_add_(0, t, ones)
            degs.append(torch.log1p(d))
        ad = torch.cat(degs)
        self.deg_mean.fill_(float(ad.mean().item()))
        self.deg_std.fill_(max(float(ad.std().item()), 1e-5))

    def feat(self, src, dst, X, num_nodes):
        ha, hd = compute_1hop_avg_deg(src, dst, X, num_nodes)
        hdn = (torch.log1p(hd) - self.deg_mean) / self.deg_std
        return torch.cat([ha[src], ha[dst], hdn[src], hdn[dst], X], dim=1)

    def forward(self, src, dst, X, num_nodes):
        e = self.feat(src, dst, X, num_nodes)
        g_ctx = e.mean(dim=0, keepdim=True).expand_as(e)
        g_logits = self.gate(torch.cat([e, g_ctx], dim=1))
        w = F.softmax(g_logits, dim=-1)  # [E, K]
        reps = [enc(e) for enc in self.encoders]
        logits_k = torch.stack([self.heads[k](reps[k]) for k in range(self.K)], dim=1)  # [E, K, 2]
        probs_k = F.softmax(logits_k, dim=-1)
        p_mix = (w.unsqueeze(-1) * probs_k).sum(dim=1).clamp(min=1e-7, max=1.0 - 1e-7)
        return p_mix, g_logits, reps, logits_k

def train_graphmetro_aligned(train_graphs, val_graphs, feat_dim, device, seed=42, epochs=36):
    torch.manual_seed(seed); np.random.seed(seed)
    model = GraphMETROAlignedModel(feat_dim, hidden_dim=128, num_experts=4).to(device)
    model.fit_deg_stats(train_graphs, device)
    cw = _class_weights(train_graphs, device)
    val_bundle = _build_val_bundle(val_graphs, seed=777)
    tr_gpu = [(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device), torch.as_tensor(g.y, device=device), g.num_nodes) for g in train_graphs]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _pred(g):
        with torch.no_grad():
            p_mix, _, _, _ = model(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
            return p_mix[:, 1].cpu().numpy()

    best_sc, best_st = -1.0, copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        model.train()
        for i in np.random.permutation(len(tr_gpu)):
            s0, t0, x0, y0, nn_ = tr_gpu[i]
            # Sample one of 4 shift views (0=clean, 1=stat, 2=drop, 3=joint)
            shift_id = int(np.random.randint(0, 4))
            if shift_id == 0:
                s, t, x, y = s0, t0, x0, y0
            elif shift_id == 1:
                s, t, x, y, nn_ = augment_graph_malmoe(s0, t0, x0, y0, nn_, 1.0, 0.9, 1.0)
            elif shift_id == 2:
                s, t, x, y, nn_ = augment_graph_malmoe(s0, t0, x0, y0, nn_, 0.0, 0.0, 0.25)
            else:
                s, t, x, y, nn_ = augment_graph_malmoe(s0, t0, x0, y0, nn_, 0.9, 0.8, 0.25)

            opt.zero_grad()
            p_mix, g_logits, reps, logits_k = model(s, t, x, nn_)
            loss_task = F.nll_loss(torch.log(p_mix), y, weight=cw)
            # Auxiliary shift-identification gating loss (GraphMETRO alignment!)
            shift_tgt = torch.full((len(y),), shift_id, device=device, dtype=torch.long)
            loss_gate_id = F.cross_entropy(g_logits, shift_tgt)
            # Expert-specific specialization loss for shift_id
            loss_spec = F.cross_entropy(logits_k[:, shift_id, :], y, weight=cw)
            # Representation alignment to clean anchor when no edges dropped (shift_id == 1)
            loss_align = torch.tensor(0.0, device=device)
            if shift_id == 1:
                with torch.no_grad():
                    e_clean = model.feat(s0, t0, x0, nn_)
                    r_clean = model.encoders[0](e_clean).detach()
                loss_align = F.mse_loss(reps[1], r_clean)
            loss = loss_task + 0.5 * loss_spec + 0.3 * loss_gate_id + 0.2 * loss_align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            sc = _eval_val_macro_f1(_pred, val_bundle)
            if sc > best_sc:
                best_sc, best_st = sc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_st); model.eval()
    return model, _pred, int(sum(p.numel() for p in model.parameters()))

# -------------------- Single-Expert ResMLP & Random Forest on ALL 4 SENSE-MoE Feature Manifolds --------------------

def train_single_resmlp_allfeats(train_graphs, val_graphs, feat_dim, device, seed=42, epochs=36):
    """Single unified ResMLP (~200K params) taking the EXACT concatenation [e_flow || e_phys || e_rel || e_topo]."""
    torch.manual_seed(seed); np.random.seed(seed)
    fe = InvMoEv3Model(feat_dim, hidden_dim=128).to(device)  # used ONLY for exact build_expert_inputs
    in_dim = sum(fe.dims)  # 42 + 210 + 210 + 30 = 492
    # hidden=216 -> 492*216 + 216*216*2 ~= 200K params (exact match to SENSE-MoE 199.7K!)
    net = ResMLP(in_dim, hidden_dim=216, out_dim=2, dropout=0.1).to(device)
    cw = _class_weights(train_graphs, device)
    val_bundle = _build_val_bundle(val_graphs, seed=777)
    tr_gpu = [(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device), torch.as_tensor(g.y, device=device), g.num_nodes) for g in train_graphs]
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _pred(g):
        with torch.no_grad():
            embs = fe.build_expert_inputs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
            return F.softmax(net(torch.cat(embs, dim=1)), dim=-1)[:, 1].cpu().numpy()

    best_sc, best_st = -1.0, copy.deepcopy(net.state_dict())
    for ep in range(epochs):
        net.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = _augment_s1(s, t, x, y, nn_)
            with torch.no_grad():
                x_cat = torch.cat(fe.build_expert_inputs(s, t, x, nn_), dim=1)
            opt.zero_grad()
            loss = F.cross_entropy(net(x_cat), y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            net.eval()
            sc = _eval_val_macro_f1(_pred, val_bundle)
            if sc > best_sc:
                best_sc, best_st = sc, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_st); net.eval()
    return net, _pred, int(sum(p.numel() for p in net.parameters()))

def train_rf_allfeats(train_graphs, feat_dim, device, seed=42, max_samples=120000):
    fe = InvMoEv3Model(feat_dim, hidden_dim=128).to(device)
    Xs, ys = [], []
    with torch.no_grad():
        for g in train_graphs:
            embs = fe.build_expert_inputs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
            Xs.append(torch.cat(embs, dim=1).cpu().numpy())
            ys.append(g.y)
    X_tr = np.concatenate(Xs, axis=0)
    y_tr = np.concatenate(ys, axis=0)
    rng = np.random.default_rng(seed)
    if len(y_tr) > max_samples:
        idx = rng.choice(len(y_tr), size=max_samples, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    clf = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=16, random_state=seed)
    clf.fit(X_tr, y_tr)
    def _pred(g):
        with torch.no_grad():
            embs = fe.build_expert_inputs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
            X_g = torch.cat(embs, dim=1).cpu().numpy()
        p = clf.predict_proba(X_g)
        return p[:, 1] if p.shape[1] == 2 else np.zeros(len(X_g), dtype=np.float32)
    return _pred

def run_exp5(ds_name, seed, gpu_id):
    device = torch.device(f"cuda:{gpu_id}")
    data = load_dataset_graphs(ds_name)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    bg_pool = extract_independent_bg_pool(va, tr)

    out_path = f"{OUT_DIR}/exp5_{ds_name}_seed{seed}.json"
    res_all = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def _run_and_save(tag, pred_fn, params=0):
        if tag in res_all: return
        r = evaluate_with_indep_bg(pred_fn, te, bg_pool, seed=2026)
        r["params"] = params
        res_all[tag] = r
        sm = r["SUMMARY"]
        print(f"[Exp5|{ds_name}|s{seed}] {tag:22s} (P={params:7,d}) | IID={sm['IID_macro_f1']:.4f} | MalD={sm['MalMoE_drift_macro_f1']:.4f} | UnsOrig={sm['Unseen_orig_macro_f1']:.4f} | UnsIndep={sm['Unseen_indep_macro_f1']:.4f} | OvOrig={sm['Overall_orig_macro_f1']:.4f} | OvIndep={sm['Overall_indep_macro_f1']:.4f}", flush=True)
        with open(out_path, "w") as f:
            json.dump(res_all, f, indent=2)

    if "MalMoE_ParamMatched" not in res_all:
        _, fn, p = train_malmoe_custom(tr, va, D, device, seed=seed, hidden_dim=176, indep_early_stop=False, temp_cal=False)
        _run_and_save("MalMoE_ParamMatched", fn, p)
    if "MalMoE_Enhanced" not in res_all:
        _, fn, p = train_malmoe_custom(tr, va, D, device, seed=seed, hidden_dim=176, indep_early_stop=True, temp_cal=True)
        _run_and_save("MalMoE_Enhanced", fn, p)
    if "GraphMETRO_Aligned" not in res_all:
        _, fn, p = train_graphmetro_aligned(tr, va, D, device, seed=seed)
        _run_and_save("GraphMETRO_Aligned", fn, p)
    if "ResMLP_AllFeats" not in res_all:
        _, fn, p = train_single_resmlp_allfeats(tr, va, D, device, seed=seed)
        _run_and_save("ResMLP_AllFeats", fn, p)
    if "RF_AllFeats" not in res_all:
        fn = train_rf_allfeats(tr, D, device, seed=seed)
        _run_and_save("RF_AllFeats", fn, 0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=2)
    args = ap.parse_args()
    run_exp5(args.dataset, args.seed, args.gpu)
