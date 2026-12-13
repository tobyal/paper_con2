"""
Decisive Experiment (Exp 7): Can Robust Experts Be Reliably Routed under Unseen Graph Drifts?

Core Scientific Question:
  "Expert Robustness Does Not Guarantee Routing Robustness."
  Freezes the EXACT 4 trained experts, input manifolds, and clean-validation temperature
  calibration parameters of the locked SENSE-MoE model, and compares 8 routing mechanisms
  strictly on IDENTICAL temperature-calibrated expert probabilities probs_4:
    1. Calibrated_Uniform_Fusion  : equal 0.25 probability fusion
    2. Calibrated_Best_Val_Expert : fixed single best expert selected on val_bundle
    3. Calibrated_MLP_Hard_Gate   : MalMoE-style learned hard gate (feature+graph readout -> argmax)
    4. Calibrated_MLP_Soft_Gate   : learned soft gate (feature+graph readout -> softmax)
    5. Evidence_MLP_Router        : unconstrained MLP taking IDENTICAL 16D SENSE evidence
                                    [delta_graph (4), log1p(delta_edge) (4), conf (4), val_prior (4)]
    6. Calibrated_Shift_Only      : 2-scalar monotone shift-only router (raw_lambda_g, tau_g)
                                    fitted on train + selected on val_bundle
    7. SENSE_Router               : locked 5-scalar monotone evidence router
    8. Oracle_Router              : per-edge ground-truth upper bound (for analysis only)

All learnable routers use IDENTICAL training augmentation (_augment_s2_generic), class weights,
validation bundle (_build_val_bundle), and strictly val-only checkpoint selection.
Evaluates P0..P6 + P5_IndepBG + P6_IndepBG across all 6 benchmarks x 3 seeds (42, 100, 202),
recording Macro-F1, Worst-Drift Macro-F1, and RQ3 expert-disagreement accuracy & correct-expert weight.
"""
import os, sys, copy, json, math, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, PROTOCOLS, apply_drift_to_graph, compute_metrics
from supp_eval_utils import extract_independent_bg_pool, apply_indep_bg_drift
from invmoe_v3 import InvMoEv3Model, _augment_s2_generic, _class_weights
from baselines import _build_val_bundle

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp7_decisive_routing"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_PROTO_NAMES = list(PROTOCOLS) + ["P5_IndepBG", "P6_IndepBG"]


def get_calibrated_bundle(base: InvMoEv3Model, s, t, x, nn_: int):
    """Single canonical forward pass producing identical calibrated probs & evidence for all 8 routers."""
    with torch.no_grad():
        embs = base.build_expert_inputs(s, t, x, nn_)
        exp_logits = tuple(base.experts[k](embs[k]) for k in range(4))
        dg, de = base.compute_unified_shifts(embs)
        temps = base.expert_temps.clamp(min=0.5, max=5.0)
        cal_logits = torch.stack([exp_logits[k] / temps[k] for k in range(4)], dim=1)  # [E, 4, 2]
        probs_4 = F.softmax(cal_logits, dim=-1)  # [E, 4, 2]
        ent = -(probs_4 * torch.log(probs_4.clamp(min=1e-7))).sum(dim=-1) / math.log(2.0)
        conf = (1.0 - ent).clamp(0.0, 1.0)  # [E, 4]
        E = probs_4.shape[0]
        ev16 = torch.cat([
            dg.unsqueeze(0).expand(E, 4),
            torch.log1p(de.clamp(min=0.0)),
            conf,
            base.val_prior.unsqueeze(0).expand(E, 4),
        ], dim=1)  # [E, 16]
    return embs, exp_logits, cal_logits, probs_4, dg, de, conf, ev16


def eval_router_on_val_bundle(router_weight_fn, base, val_bundle_cache):
    """Evaluate macro-F1 across val_bundle [V0, V1, V2] strictly using cached calibrated probs_4."""
    scores = []
    for glist in val_bundle_cache:
        ys, ps = [], []
        with torch.no_grad():
            for item in glist:
                w = router_weight_fn(item)  # [E, 4]
                p_fused = (w * item["probs_4"][:, :, 1]).sum(dim=1).clamp(1e-7, 1.0 - 1e-7)
                ys.append(item["y_eval"])
                ps.append(p_fused[item["em"]].cpu().numpy())
        y_all = np.concatenate(ys)
        p_all = (np.concatenate(ps) >= 0.5).astype(np.int64)
        scores.append(float(f1_score(y_all, p_all, average="macro", zero_division=0)))
    return float(np.mean(scores))


class FeatureMLPGate(nn.Module):
    """Standard high-dimensional feature+graph-readout MLP gate (MalMoE-style)."""
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, 4),
        )

    def forward(self, embs):
        e_cat = torch.cat(embs, dim=1)
        g_cat = e_cat.mean(dim=0, keepdim=True).expand_as(e_cat)
        return self.net(torch.cat([e_cat, g_cat], dim=1))


class EvidenceMLPGate(nn.Module):
    """Unconstrained small MLP taking IDENTICAL 16D SENSE evidence [dg, log1p(de), conf, val_prior]."""
    def __init__(self, in_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, 4),
        )

    def forward(self, ev16):
        return self.net(ev16)


class ShiftOnlyRouter(nn.Module):
    """2-scalar monotone shift-only router: g_k = -lambda_g * (0.5*softplus(dg - tau_g) + 0.5*(dg - min_dg))."""
    def __init__(self, lambda_min: float = 1.0):
        super().__init__()
        self.lambda_min = lambda_min
        self.raw_lambda_g = nn.Parameter(torch.tensor(0.5))
        self.tau_g = nn.Parameter(torch.tensor(0.8))

    def weights(self, dg, E: int):
        lam_g = self.lambda_min + F.softplus(self.raw_lambda_g)
        rel_ex = (dg - dg.min()).clamp(min=0.0)
        abs_ex = F.softplus(dg - self.tau_g)
        g = -(lam_g * (0.5 * abs_ex + 0.5 * rel_ex))
        w = F.softmax(g, dim=-1).unsqueeze(0).expand(E, 4)
        return w


def train_feature_mlp_gate(base, tr_gpu, val_bundle_cache, cw, device, seed, hard=True, epochs=20):
    torch.manual_seed(seed)
    np.random.seed(seed)
    total_dim = sum(base.dims) * 2
    gate = FeatureMLPGate(total_dim, hidden=128).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _w_fn(item):
        gate.eval()
        gl = gate(item["embs"])
        if hard:
            sel = gl.argmax(dim=-1)
            return F.one_hot(sel, num_classes=4).to(torch.float32)
        return F.softmax(gl, dim=-1)

    best_sc = eval_router_on_val_bundle(_w_fn, base, val_bundle_cache)
    best_st = copy.deepcopy(gate.state_dict())

    for ep in range(epochs):
        gate.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            embs, _, cal_logits, probs_4, _, _, _, _ = get_calibrated_bundle(base, s, t, x, nn_)
            opt.zero_grad()
            gl = gate(tuple(e.detach() for e in embs))
            if hard:
                # Target: best calibrated expert per edge on disagreement edges
                ce4 = torch.stack([F.cross_entropy(cal_logits[:, k, :], y, reduction="none") for k in range(4)], dim=1)
                y_gate = ce4.argmin(dim=1)
                preds4 = cal_logits.argmax(dim=-1)
                disagree = (preds4.max(dim=1).values != preds4.min(dim=1).values)
                if int(disagree.sum().item()) > 0:
                    loss = F.cross_entropy(gl[disagree], y_gate[disagree])
                else:
                    loss = F.cross_entropy(gl, y_gate)
            else:
                w = F.softmax(gl, dim=-1).unsqueeze(-1)
                p_mix = (w * probs_4.detach()).sum(dim=1).clamp(min=1e-7)
                loss = F.nll_loss(torch.log(p_mix), y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            sc = eval_router_on_val_bundle(_w_fn, base, val_bundle_cache)
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(gate.state_dict())

    gate.load_state_dict(best_st)
    gate.eval()
    return _w_fn, best_sc


def train_evidence_mlp_gate(base, tr_gpu, val_bundle_cache, cw, device, seed, epochs=20):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gate = EvidenceMLPGate(in_dim=16, hidden=64).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _w_fn(item):
        gate.eval()
        return F.softmax(gate(item["ev16"]), dim=-1)

    best_sc = eval_router_on_val_bundle(_w_fn, base, val_bundle_cache)
    best_st = copy.deepcopy(gate.state_dict())

    for ep in range(epochs):
        gate.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            _, _, _, probs_4, _, _, _, ev16 = get_calibrated_bundle(base, s, t, x, nn_)
            opt.zero_grad()
            w = F.softmax(gate(ev16.detach()), dim=-1).unsqueeze(-1)
            p_mix = (w * probs_4.detach()).sum(dim=1).clamp(min=1e-7)
            loss = F.nll_loss(torch.log(p_mix), y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            sc = eval_router_on_val_bundle(_w_fn, base, val_bundle_cache)
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(gate.state_dict())

    gate.load_state_dict(best_st)
    gate.eval()
    return _w_fn, best_sc


def train_shift_only_router(base, tr_gpu, val_bundle_cache, cw, device, seed, epochs=12):
    """Exact same Stage-2 training setup as SENSE-MoE (epochs=12, AdamW lr=2e-2, _augment_s2_generic, val_bundle early stop)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    router = ShiftOnlyRouter(lambda_min=base.lambda_min).to(device)
    opt = torch.optim.AdamW(router.parameters(), lr=2e-2, weight_decay=0.0)

    def _w_fn(item):
        router.eval()
        return router.weights(item["dg"], item["probs_4"].shape[0])

    best_sc = eval_router_on_val_bundle(_w_fn, base, val_bundle_cache)
    best_st = copy.deepcopy(router.state_dict())

    for ep in range(epochs):
        router.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            _, _, _, probs_4, dg, _, _, _ = get_calibrated_bundle(base, s, t, x, nn_)
            opt.zero_grad()
            w = router.weights(dg.detach(), probs_4.shape[0]).unsqueeze(-1)
            p_mix = (w * probs_4.detach()).sum(dim=1).clamp(min=1e-7)
            loss = F.nll_loss(torch.log(p_mix), y, weight=cw)
            loss.backward()
            opt.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            sc = eval_router_on_val_bundle(_w_fn, base, val_bundle_cache)
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(router.state_dict())

    router.load_state_dict(best_st)
    router.eval()
    fitted = {
        "lambda_g": round(float((router.lambda_min + F.softplus(router.raw_lambda_g)).item()), 4),
        "tau_g": round(float(router.tau_g.item()), 4),
    }
    return _w_fn, best_sc, fitted


def evaluate_all_routers_cached(routers_dict, base, test_graphs, bg_pool, device, eval_seed=2026):
    """
    Runs frozen experts ONCE per test protocol graph, then evaluates ALL 8 routers
    simultaneously on the EXACT same calibrated probabilities & evidence tensors.
    Computes both standard metrics and RQ3 expert-disagreement routing metrics.
    """
    results = {rname: {} for rname in routers_dict}

    for pi, pname in enumerate(ALL_PROTO_NAMES):
        if pname == "P5_IndepBG":
            rng = np.random.default_rng(eval_seed + 500)
            gs = [apply_indep_bg_drift(g, pname, bg_pool, rng) for g in test_graphs]
        elif pname == "P6_IndepBG":
            rng = np.random.default_rng(eval_seed + 600)
            gs = [apply_indep_bg_drift(g, pname, bg_pool, rng) for g in test_graphs]
        else:
            rng = np.random.default_rng(eval_seed + 100 * pi)
            gs = [apply_drift_to_graph(g, pname, rng) for g in test_graphs]

        # Per-router accumulators across all test graphs in this protocol
        acc = {
            rname: {"y": [], "p": [], "w": [], "preds4": []}
            for rname in routers_dict
        }

        with torch.no_grad():
            for g in gs:
                s = torch.as_tensor(g.src, device=device)
                t = torch.as_tensor(g.dst, device=device)
                x = torch.as_tensor(g.X, device=device)
                y_t = torch.as_tensor(g.y, device=device)
                embs, exp_logits, cal_logits, probs_4, dg, de, conf, ev16 = get_calibrated_bundle(
                    base, s, t, x, g.num_nodes
                )
                item = {
                    "embs": embs,
                    "exp_logits": exp_logits,
                    "cal_logits": cal_logits,
                    "probs_4": probs_4,
                    "dg": dg,
                    "de": de,
                    "conf": conf,
                    "ev16": ev16,
                    "y": y_t,
                }
                em = g.eval_mask
                y_ev = g.y[em]
                preds4_ev = (probs_4[:, :, 1] >= 0.5).to(torch.int64)[em].cpu().numpy()  # [E_ev, 4]
                p1_4 = probs_4[:, :, 1]  # [E, 4]

                for rname, w_fn in routers_dict.items():
                    w = w_fn(item)  # [E, 4]
                    p_fused = (w * p1_4).sum(dim=1).clamp(1e-7, 1.0 - 1e-7)
                    acc[rname]["y"].append(y_ev)
                    acc[rname]["p"].append(p_fused[em].cpu().numpy())
                    acc[rname]["w"].append(w[em].cpu().numpy())
                    acc[rname]["preds4"].append(preds4_ev)

        for rname in routers_dict:
            y_all = np.concatenate(acc[rname]["y"])
            p_all = np.concatenate(acc[rname]["p"])
            w_all = np.concatenate(acc[rname]["w"], axis=0)  # [N, 4]
            preds4_all = np.concatenate(acc[rname]["preds4"], axis=0)  # [N, 4]

            m = compute_metrics(y_all, p_all)
            # RQ3: Expert-disagreement subset
            disagree = (preds4_all.max(axis=1) != preds4_all.min(axis=1))
            n_dis = int(disagree.sum())
            dis_frac = float(n_dis / max(len(y_all), 1))
            if n_dis > 0:
                y_d = y_all[disagree]
                p_d = p_all[disagree]
                w_d = w_all[disagree]
                pr4_d = preds4_all[disagree]
                yhat_d = (p_d >= 0.5).astype(np.int64)
                dis_acc = float((yhat_d == y_d).mean())
                dis_f1 = float(f1_score(y_d, yhat_d, average="macro", zero_division=0))
                correct_mask = (pr4_d == y_d[:, None]).astype(np.float32)  # [N_d, 4]
                w_on_correct = float((w_d * correct_mask).sum(axis=1).mean())
                top1_exp = w_d.argmax(axis=1)
                top1_hit = float(correct_mask[np.arange(n_dis), top1_exp].mean())
            else:
                dis_acc = 1.0
                dis_f1 = 1.0
                w_on_correct = 1.0
                top1_hit = 1.0

            m["disagree_count"] = n_dis
            m["disagree_frac"] = round(dis_frac, 5)
            m["disagree_acc"] = round(dis_acc, 5)
            m["disagree_macro_f1"] = round(dis_f1, 5)
            m["disagree_w_correct"] = round(w_on_correct, 5)
            m["disagree_top1_hit"] = round(top1_hit, 5)
            m["mean_weights"] = [round(float(v), 4) for v in w_all.mean(axis=0)]
            results[rname][pname] = m

    # Summaries
    for rname, r in results.items():
        orig_drift = [r[p]["macro_f1"] for p in PROTOCOLS[1:]]
        indep_drift = [r[p]["macro_f1"] for p in ["P1_StatDrift", "P2_ScaleDown", "P3_JointDrift", "P4_Unseen_MultScale", "P5_IndepBG", "P6_IndepBG"]]
        seen_p = ["P1_StatDrift", "P2_ScaleDown", "P3_JointDrift"]
        uns_orig_p = ["P4_Unseen_MultScale", "P5_Unseen_ScaleUp", "P6_Unseen_Compound"]
        uns_ind_p = ["P4_Unseen_MultScale", "P5_IndepBG", "P6_IndepBG"]
        all_orig_p = list(PROTOCOLS)
        all_ind_p = ["P0_IID", "P1_StatDrift", "P2_ScaleDown", "P3_JointDrift", "P4_Unseen_MultScale", "P5_IndepBG", "P6_IndepBG"]

        r["SUMMARY"] = {
            "IID_macro_f1": round(r["P0_IID"]["macro_f1"], 5),
            "Seen_drift_macro_f1": round(float(np.mean([r[p]["macro_f1"] for p in seen_p])), 5),
            "Unseen_orig_macro_f1": round(float(np.mean([r[p]["macro_f1"] for p in uns_orig_p])), 5),
            "Unseen_indep_macro_f1": round(float(np.mean([r[p]["macro_f1"] for p in uns_ind_p])), 5),
            "Overall_orig_macro_f1": round(float(np.mean([r[p]["macro_f1"] for p in all_orig_p])), 5),
            "Overall_indep_macro_f1": round(float(np.mean([r[p]["macro_f1"] for p in all_ind_p])), 5),
            "Worst_drift_orig_macro_f1": round(float(np.min(orig_drift)), 5),
            "Worst_drift_indep_macro_f1": round(float(np.min(indep_drift)), 5),
            "Disagree_acc_seen": round(float(np.mean([r[p]["disagree_acc"] for p in seen_p])), 5),
            "Disagree_acc_unseen_orig": round(float(np.mean([r[p]["disagree_acc"] for p in uns_orig_p])), 5),
            "Disagree_acc_unseen_indep": round(float(np.mean([r[p]["disagree_acc"] for p in uns_ind_p])), 5),
            "Disagree_acc_overall_orig": round(float(np.mean([r[p]["disagree_acc"] for p in all_orig_p])), 5),
            "Disagree_w_correct_seen": round(float(np.mean([r[p]["disagree_w_correct"] for p in seen_p])), 5),
            "Disagree_w_correct_unseen_orig": round(float(np.mean([r[p]["disagree_w_correct"] for p in uns_orig_p])), 5),
            "Disagree_w_correct_unseen_indep": round(float(np.mean([r[p]["disagree_w_correct"] for p in uns_ind_p])), 5),
            "Disagree_w_correct_overall_orig": round(float(np.mean([r[p]["disagree_w_correct"] for p in all_orig_p])), 5),
        }
    return results


def run_dataset_seed(ds_name: str, seed: int, gpu_id: int):
    t0 = time.time()
    device = torch.device(f"cuda:{gpu_id}")
    data = load_dataset_graphs(ds_name)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    bg_pool = extract_independent_bg_pool(va, tr)
    val_bundle = _build_val_bundle(va, seed=777)

    if ds_name == "bot_iot_strict":
        ckpt_path = f"{ROOT}/results/supplementary/exp1_audit/ckpts/SENSE_MoE_bot_iot_strict_seed{seed}.pt"
    else:
        ckpt_path = f"{ROOT}/results/final_main/ckpts/SENSE_MoE_{ds_name}_seed{seed}.pt"

    base = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device)
    base.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    # Pre-cache train tensors & val_bundle calibrated bundles ONCE for fast, zero-confounder router training!
    tr_gpu = [(
        torch.as_tensor(g.src, device=device),
        torch.as_tensor(g.dst, device=device),
        torch.as_tensor(g.X, device=device),
        torch.as_tensor(g.y, device=device),
        g.num_nodes,
    ) for g in tr]
    cw = _class_weights(tr, device)

    val_bundle_cache = []
    for glist in val_bundle:
        cached_list = []
        for g in glist:
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            x = torch.as_tensor(g.X, device=device)
            embs, exp_logits, cal_logits, probs_4, dg, de, conf, ev16 = get_calibrated_bundle(
                base, s, t, x, g.num_nodes
            )
            cached_list.append({
                "embs": embs, "cal_logits": cal_logits, "probs_4": probs_4,
                "dg": dg, "de": de, "conf": conf, "ev16": ev16,
                "em": g.eval_mask, "y_eval": g.y[g.eval_mask],
            })
        val_bundle_cache.append(cached_list)

    # 1. Calibrated Uniform Fusion
    def w_uniform(item):
        E = item["probs_4"].shape[0]
        return torch.full((E, 4), 0.25, device=device, dtype=torch.float32)

    # 2. Calibrated Best-Val Expert (selected strictly on val_bundle using calibrated probs_4)
    exp_val_f1 = []
    for k in range(4):
        def _wk(item, _k=k):
            E = item["probs_4"].shape[0]
            w = torch.zeros((E, 4), device=device, dtype=torch.float32)
            w[:, _k] = 1.0
            return w
        exp_val_f1.append(eval_router_on_val_bundle(_wk, base, val_bundle_cache))
    best_val_k = int(np.argmax(exp_val_f1))

    def w_best_val(item):
        E = item["probs_4"].shape[0]
        w = torch.zeros((E, 4), device=device, dtype=torch.float32)
        w[:, best_val_k] = 1.0
        return w

    # 3. Calibrated MLP Hard Gate
    w_mlp_hard, val_hard = train_feature_mlp_gate(base, tr_gpu, val_bundle_cache, cw, device, seed=seed, hard=True, epochs=20)

    # 4. Calibrated MLP Soft Gate
    w_mlp_soft, val_soft = train_feature_mlp_gate(base, tr_gpu, val_bundle_cache, cw, device, seed=seed, hard=False, epochs=20)

    # 5. Evidence MLP Router (unconstrained MLP on exact same 16D SENSE evidence!)
    w_ev_mlp, val_ev = train_evidence_mlp_gate(base, tr_gpu, val_bundle_cache, cw, device, seed=seed, epochs=20)

    # 6. Calibrated Shift-Only Router (2 scalars fitted strictly on train + val_bundle!)
    w_shift_only, val_shift, shift_params = train_shift_only_router(base, tr_gpu, val_bundle_cache, cw, device, seed=seed, epochs=12)

    # 7. Locked SENSE Router
    def w_sense(item):
        _, _, w = base.route_and_fuse(item["exp_logits"], item["dg"], item["de"])
        return w

    # 8. Oracle Router (upper bound using calibrated logits & ground-truth y)
    def w_oracle(item):
        ce4 = torch.stack([F.cross_entropy(item["cal_logits"][:, k, :], item["y"], reduction="none") for k in range(4)], dim=1)
        best_e = ce4.argmin(dim=1)
        return F.one_hot(best_e, num_classes=4).to(torch.float32)

    routers_dict = {
        "Calibrated_Uniform_Fusion": w_uniform,
        "Calibrated_Best_Val_Expert": w_best_val,
        "Calibrated_MLP_Hard_Gate": w_mlp_hard,
        "Calibrated_MLP_Soft_Gate": w_mlp_soft,
        "Evidence_MLP_Router": w_ev_mlp,
        "Calibrated_Shift_Only": w_shift_only,
        "SENSE_Router": w_sense,
        "Oracle_Router": w_oracle,
    }

    res = evaluate_all_routers_cached(routers_dict, base, te, bg_pool, device, eval_seed=2026)
    elapsed = round(time.time() - t0, 1)

    for rname in routers_dict:
        sm = res[rname]["SUMMARY"]
        print(
            f"[Exp7|{ds_name:16s}|s{seed:3d}] {rname:26s} | IID={sm['IID_macro_f1']:.4f} | Seen={sm['Seen_drift_macro_f1']:.4f} | "
            f"UnsO={sm['Unseen_orig_macro_f1']:.4f} | UnsI={sm['Unseen_indep_macro_f1']:.4f} | "
            f"OvO={sm['Overall_orig_macro_f1']:.4f} | OvI={sm['Overall_indep_macro_f1']:.4f} | "
            f"WstO={sm['Worst_drift_orig_macro_f1']:.4f} | DisAccO={sm['Disagree_acc_unseen_orig']:.4f} | WCorrO={sm['Disagree_w_correct_unseen_orig']:.4f}",
            flush=True,
        )

    out = {
        "dataset": ds_name,
        "seed": seed,
        "ckpt_path": ckpt_path,
        "elapsed_s": elapsed,
        "expert_temps": [round(float(v), 4) for v in base.expert_temps.cpu().tolist()],
        "best_val_expert": best_val_k,
        "exp_val_f1": [round(float(v), 4) for v in exp_val_f1],
        "val_bundle_scores": {
            "Calibrated_MLP_Hard_Gate": round(val_hard, 4),
            "Calibrated_MLP_Soft_Gate": round(val_soft, 4),
            "Evidence_MLP_Router": round(val_ev, 4),
            "Calibrated_Shift_Only": round(val_shift, 4),
        },
        "fitted_shift_only_params": shift_params,
        "routers": res,
    }
    out_path = f"{OUT_DIR}/exp7_{ds_name}_seed{seed}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=3)
    args = ap.parse_args()
    run_dataset_seed(args.dataset, args.seed, args.gpu)
