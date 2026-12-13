"""
Experiment 8: Real-World Natural Graph Drift Evaluation (UGR'16 & LITNET-2020).

Evaluates the core hypothesis:
  "Expert Robustness Does Not Guarantee Routing Robustness."
under strictly chronological, real-timestamp, natural operational-network graph drift
(ZERO synthetic test perturbation, ZERO online retraining, ZERO test-time tuning).

Compares EXACTLY the 6 required methods (+ Oracle for analysis):
  1. MalMoE                     (seed method)
  2. ResMLP_AllFeats            (strong non-MoE baseline using all 4 SENSE-MoE manifolds)
  3. Calibrated_Uniform_Fusion  (shared frozen experts + shared calibrated probs_4)
  4. Evidence_MLP_Router        (shared frozen experts + shared calibrated probs_4 + same 16D evidence)
  5. Calibrated_Shift_Only      (shared frozen experts + shared calibrated probs_4 + 2-scalar monotone)
  6. SENSE_MoE                  (locked 5-scalar monotone router on shared experts & calibrated probs_4)
  +  Oracle_Router              (upper bound on shared calibrated probs_4, analysis only)
"""
import os, sys, gc, copy, json, math, time, argparse
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score, confusion_matrix

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import FlowGraph
from invmoe_v3 import InvMoEv3Model, _augment_s1, _augment_s2_generic, _class_weights
from baselines import MalMoEModel, _build_val_bundle, _eval_val_macro_f1

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp8_realworld_temporal"
os.makedirs(OUT_DIR, exist_ok=True)


def load_realworld_dataset(ds_name: str):
    npz_path = f"{ROOT}/data/processed/{ds_name}.npz"
    meta_path = f"{OUT_DIR}/{ds_name.replace('_realworld', '')}_windows_meta.json"
    z = np.load(npz_path, allow_pickle=True)
    src = z["src"]
    dst = z["dst"]
    X = z["X"]
    y = z["y"]
    offsets = z["graph_offsets"]
    num_nodes = z["graph_num_nodes"]
    splits = z["graph_splits"]
    meta_hdr = json.loads(str(z["meta_json"]))
    with open(meta_path) as f:
        full_meta = json.load(f)
    win_meta = full_meta["windows"]

    tr, va, te = [], [], []
    tr_m, va_m, te_m = [], [], []
    for gi in range(len(num_nodes)):
        st, en = int(offsets[gi]), int(offsets[gi + 1])
        g = FlowGraph(
            src=src[st:en].astype(np.int64),
            dst=dst[st:en].astype(np.int64),
            X=X[st:en].astype(np.float32),
            y=y[st:en].astype(np.int64),
            num_nodes=int(num_nodes[gi]),
            eval_mask=np.ones(en - st, dtype=bool),
            graph_id=gi,
        )
        sp = int(splits[gi])
        if sp == 0:
            tr.append(g); tr_m.append(win_meta[gi])
        elif sp == 1:
            va.append(g); va_m.append(win_meta[gi])
        else:
            te.append(g); te_m.append(win_meta[gi])

    return {
        "train": tr, "val": va, "test": te,
        "train_meta": tr_m, "val_meta": va_m, "test_meta": te_m,
        "meta": meta_hdr,
    }


def compute_rw_metrics(y_true, probs, threshold=0.5):
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = (probs >= threshold).astype(np.int64)
    n = len(y_true)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    mal_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    acc = float((y_pred == y_true).mean()) if n > 0 else 0.0
    if n_pos > 0 and n_neg > 0:
        pr_auc = float(average_precision_score(y_true, probs))
        roc_auc = float(roc_auc_score(y_true, probs))
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr = float(fp / max(fp + tn, 1))
        tpr = float(tp / max(tp + fn, 1))
    else:
        pr_auc = float("nan")
        roc_auc = float("nan")
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fpr = float(fp / max(n_neg, 1)) if n_neg > 0 else float("nan")
        tpr = float("nan")
    return {
        "n_flows": n, "n_mal": n_pos, "n_ben": n_neg,
        "macro_f1": round(macro_f1, 5),
        "mal_f1": round(mal_f1, 5),
        "pr_auc": None if np.isnan(pr_auc) else round(pr_auc, 5),
        "roc_auc": None if np.isnan(roc_auc) else round(roc_auc, 5),
        "fpr": None if np.isnan(fpr) else round(fpr, 5),
        "tpr": None if np.isnan(tpr) else round(tpr, 5),
        "acc": round(acc, 5),
    }


def _to_gpu(g: FlowGraph, device):
    return (
        torch.as_tensor(g.src, device=device, dtype=torch.long),
        torch.as_tensor(g.dst, device=device, dtype=torch.long),
        torch.as_tensor(g.X, device=device, dtype=torch.float32),
        torch.as_tensor(g.y, device=device, dtype=torch.long),
        g.num_nodes,
    )


def get_cal_bundle(base: InvMoEv3Model, s, t, x, nn_: int):
    with torch.no_grad():
        embs = base.build_expert_inputs(s, t, x, nn_)
        exp_logits = tuple(base.experts[k](embs[k]) for k in range(4))
        dg, de = base.compute_unified_shifts(embs)
        temps = base.expert_temps.clamp(min=0.5, max=5.0)
        cal_logits = torch.stack([exp_logits[k] / temps[k] for k in range(4)], dim=1)
        probs_4 = F.softmax(cal_logits, dim=-1)
        ent = -(probs_4 * torch.log(probs_4.clamp(min=1e-7))).sum(dim=-1) / math.log(2.0)
        conf = (1.0 - ent).clamp(0.0, 1.0)
        E = probs_4.shape[0]
        ev16 = torch.cat([
            dg.unsqueeze(0).expand(E, 4),
            torch.log1p(de.clamp(min=0.0)),
            conf,
            base.val_prior.unsqueeze(0).expand(E, 4),
        ], dim=1)
    return embs, exp_logits, cal_logits, probs_4, dg, de, conf, ev16


@torch.no_grad()
def fit_reference_stats_mem_safe(model: InvMoEv3Model, train_graphs, device):
    """Exact bit-for-bit identical math to InvMoEv3Model.fit_reference_stats,
    cloning the subsampled edge slice ek[::step] so full graph tensors are freed immediately."""
    mus = [[] for _ in range(4)]
    lstds = [[] for _ in range(4)]
    all_e = [[] for _ in range(4)]
    for g in train_graphs:
        s, t, x, _, nn_ = _to_gpu(g, device)
        embs = model.build_expert_inputs(s, t, x, nn_)
        for k in range(4):
            ek = embs[k]
            mus[k].append(ek.mean(dim=0).clone())
            lstds[k].append(torch.log(ek.std(dim=0, unbiased=False) + 0.05).clone())
            step = max(1, ek.shape[0] // 500)
            all_e[k].append(ek[::step].clone())
        del s, t, x, embs
    for k in range(4):
        mk = torch.stack(mus[k], dim=0)
        lk = torch.stack(lstds[k], dim=0)
        ec = torch.cat(all_e[k], dim=0)
        getattr(model, f"ref_mu_mean_{k}").copy_(mk.mean(dim=0))
        getattr(model, f"ref_mu_std_{k}").copy_(mk.std(dim=0, unbiased=False).clamp(min=0.15))
        getattr(model, f"ref_lstd_mean_{k}").copy_(lk.mean(dim=0))
        getattr(model, f"ref_lstd_std_{k}").copy_(lk.std(dim=0, unbiased=False).clamp(min=0.15))
        getattr(model, f"ref_edge_mu_{k}").copy_(ec.mean(dim=0))
        getattr(model, f"ref_edge_std_{k}").copy_(ec.std(dim=0, unbiased=False).clamp(min=0.35))
    tr_dgs = []
    for g in train_graphs:
        s, t, x, _, nn_ = _to_gpu(g, device)
        embs = model.build_expert_inputs(s, t, x, nn_)
        raw_dg, _ = model._compute_raw_shifts(embs)
        tr_dgs.append(raw_dg.clone())
        del s, t, x, embs, raw_dg
    dg_mat = torch.stack(tr_dgs, dim=0)
    model.ref_dg_mean.copy_(dg_mat.mean(dim=0))
    model.ref_dg_std.copy_(dg_mat.std(dim=0, unbiased=False).clamp(min=0.20))
    torch.cuda.empty_cache()


def train_sense_streaming(tr, va, val_bundle, D, device, seed, epochs_s1=36, epochs_s2=12):
    """Exact locked InvMoEv3Model & training recipe, streaming one graph at a time to GPU for OOM safety."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = InvMoEv3Model(D, hidden_dim=128, dropout=0.1, fuse_mode="prob").to(device)
    fit_reference_stats_mem_safe(model, tr, device)
    cw = _class_weights(tr, device)

    exp_params = list(model.experts.parameters())
    opt1 = torch.optim.AdamW(exp_params, lr=2e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_s1)

    best_exp_sc = [-1.0] * 4
    best_exp_st = [copy.deepcopy(model.experts[k].state_dict()) for k in range(4)]

    for ep in range(epochs_s1):
        model.train()
        for i in np.random.permutation(len(tr)):
            s, t, x, y, nn_ = _to_gpu(tr[i], device)
            s, t, x, y, nn_ = _augment_s1(s, t, x, y, nn_)
            with torch.no_grad():
                embs = model.build_expert_inputs(s, t, x, nn_)
            opt1.zero_grad()
            # Sequential per-expert backward: mathematically identical gradient, 4x lower peak VRAM!
            for k in range(4):
                lk = model.experts[k](embs[k])
                loss_k = F.cross_entropy(lk, y, weight=cw)
                loss_k.backward()
                del lk, loss_k
            torch.nn.utils.clip_grad_norm_(exp_params, 2.0)
            opt1.step()
            del s, t, x, y, embs
        sched1.step()

        if (ep + 1) % 3 == 0 or ep == epochs_s1 - 1:
            model.eval()
            with torch.no_grad():
                per_exp_scores = [[] for _ in range(4)]
                for glist in val_bundle:
                    ys_list = []
                    ps_lists = [[] for _ in range(4)]
                    for g in glist:
                        s, t, x, _, nn_ = _to_gpu(g, device)
                        el, _, _ = model.forward_experts(s, t, x, nn_)
                        ys_list.append(g.y[g.eval_mask])
                        for k in range(4):
                            ps_lists[k].append((el[k][:, 1] > el[k][:, 0]).cpu().numpy()[g.eval_mask])
                        del s, t, x, el
                    y_all = np.concatenate(ys_list)
                    for k in range(4):
                        p_all = np.concatenate(ps_lists[k]).astype(np.int64)
                        per_exp_scores[k].append(float(f1_score(y_all, p_all, average="macro", zero_division=0)))
                for k in range(4):
                    sc_k = float(np.mean(per_exp_scores[k]))
                    if sc_k > best_exp_sc[k]:
                        best_exp_sc[k] = sc_k
                        best_exp_st[k] = copy.deepcopy(model.experts[k].state_dict())

    for k in range(4):
        model.experts[k].load_state_dict(best_exp_st[k])

    # Clean-val temperature calibration + val_prior (exact locked logic!)
    model.calibrate_on_val(va, device)
    clean_f1 = model.val_f1s.cpu().numpy().astype(np.float64)
    bundle_f1 = np.array([max(0.0, s) for s in best_exp_sc], dtype=np.float64)
    comb_q = np.clip(0.5 * clean_f1 + 0.5 * bundle_f1, 0.30, 0.992)
    logit_q = np.log(comb_q / (1.0 - comb_q))
    logit_q = logit_q - logit_q.mean()
    prior = np.clip(model.prior_scale * logit_q, -2.0, 2.0)
    model.val_prior.copy_(torch.tensor(prior, device=device, dtype=torch.float32))

    # Stage 2: Freeze experts, tune ONLY the 5 global scalars
    for p in model.experts.parameters():
        p.requires_grad_(False)
    router_params = [model.raw_lambda_g, model.tau_g, model.raw_eta_e, model.tau_e, model.raw_alpha_c]
    opt2 = torch.optim.AdamW(router_params, lr=2e-2, weight_decay=0.0)

    def _eval_r():
        model.eval()
        def _p(g):
            s, t, x, _, nn_ = _to_gpu(g, device)
            out = model.predict_probs(s, t, x, nn_, mode="invmoe").cpu().numpy()
            del s, t, x
            return out
        return _eval_val_macro_f1(_p, val_bundle)

    best_s2 = _eval_r()
    best_s2_st = copy.deepcopy(model.state_dict())
    for ep in range(epochs_s2):
        model.train(); model.experts.eval()
        for i in np.random.permutation(len(tr)):
            s, t, x, y, nn_ = _to_gpu(tr[i], device)
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            with torch.no_grad():
                el, dg, de = model.forward_experts(s, t, x, nn_)
            opt2.zero_grad()
            fp, _, _ = model.route_and_fuse(tuple(z.detach() for z in el), dg.detach(), de.detach())
            loss = F.nll_loss(torch.log(fp.clamp(min=1e-7)), y, weight=cw)
            loss.backward()
            opt2.step()
            del s, t, x, y, el, dg, de, fp, loss
        if (ep + 1) % 2 == 0 or ep == epochs_s2 - 1:
            sc = _eval_r()
            if sc > best_s2:
                best_s2 = sc
                best_s2_st = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s2_st)
    model.eval()
    return model


class EvidenceMLPGate(nn.Module):
    def __init__(self, in_dim=16, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hidden, 4),
        )
    def forward(self, ev16):
        return self.net(ev16)


class ShiftOnlyRouter(nn.Module):
    def __init__(self, lambda_min=1.0):
        super().__init__()
        self.lambda_min = lambda_min
        self.raw_lambda_g = nn.Parameter(torch.tensor(0.5))
        self.tau_g = nn.Parameter(torch.tensor(0.8))
    def weights(self, dg, E: int):
        lam_g = self.lambda_min + F.softplus(self.raw_lambda_g)
        rel_ex = (dg - dg.min()).clamp(min=0.0)
        abs_ex = F.softplus(dg - self.tau_g)
        g = -(lam_g * (0.5 * abs_ex + 0.5 * rel_ex))
        return F.softmax(g, dim=-1).unsqueeze(0).expand(E, 4)


def train_evidence_mlp_streaming(base, tr, val_bundle, cw, device, seed, epochs=20):
    torch.manual_seed(seed); np.random.seed(seed)
    gate = EvidenceMLPGate(16, 64).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _eval_g():
        gate.eval()
        def _p(g):
            with torch.no_grad():
                s, t, x, _, nn_ = _to_gpu(g, device)
                _, _, _, probs_4, _, _, _, ev16 = get_cal_bundle(base, s, t, x, nn_)
                w = F.softmax(gate(ev16), dim=-1)
                out = (w * probs_4[:, :, 1]).sum(dim=1).cpu().numpy()
                del s, t, x, probs_4, ev16, w
                return out
        return _eval_val_macro_f1(_p, val_bundle)

    best_sc = _eval_g()
    best_st = copy.deepcopy(gate.state_dict())
    for ep in range(epochs):
        gate.train()
        for i in np.random.permutation(len(tr)):
            s, t, x, y, nn_ = _to_gpu(tr[i], device)
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            _, _, _, probs_4, _, _, _, ev16 = get_cal_bundle(base, s, t, x, nn_)
            opt.zero_grad()
            w = F.softmax(gate(ev16.detach()), dim=-1).unsqueeze(-1)
            p_mix = (w * probs_4.detach()).sum(dim=1).clamp(min=1e-7)
            loss = F.nll_loss(torch.log(p_mix), y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 2.0)
            opt.step()
            del s, t, x, y, probs_4, ev16, w, p_mix, loss
        sched.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            sc = _eval_g()
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(gate.state_dict())
    gate.load_state_dict(best_st); gate.eval()
    return gate


def train_shift_only_streaming(base, tr, val_bundle, cw, device, seed, epochs=12):
    torch.manual_seed(seed); np.random.seed(seed)
    router = ShiftOnlyRouter(lambda_min=base.lambda_min).to(device)
    opt = torch.optim.AdamW(router.parameters(), lr=2e-2, weight_decay=0.0)

    def _eval_s():
        router.eval()
        def _p(g):
            with torch.no_grad():
                s, t, x, _, nn_ = _to_gpu(g, device)
                _, _, _, probs_4, dg, _, _, _ = get_cal_bundle(base, s, t, x, nn_)
                w = router.weights(dg, probs_4.shape[0])
                out = (w * probs_4[:, :, 1]).sum(dim=1).cpu().numpy()
                del s, t, x, probs_4, dg, w
                return out
        return _eval_val_macro_f1(_p, val_bundle)

    best_sc = _eval_s()
    best_st = copy.deepcopy(router.state_dict())
    for ep in range(epochs):
        router.train()
        for i in np.random.permutation(len(tr)):
            s, t, x, y, nn_ = _to_gpu(tr[i], device)
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            _, _, _, probs_4, dg, _, _, _ = get_cal_bundle(base, s, t, x, nn_)
            opt.zero_grad()
            w = router.weights(dg.detach(), probs_4.shape[0]).unsqueeze(-1)
            p_mix = (w * probs_4.detach()).sum(dim=1).clamp(min=1e-7)
            loss = F.nll_loss(torch.log(p_mix), y, weight=cw)
            loss.backward()
            opt.step()
            del s, t, x, y, probs_4, dg, w, p_mix, loss
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            sc = _eval_s()
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(router.state_dict())
    router.load_state_dict(best_st); router.eval()
    return router


def train_malmoe_streaming(tr, val_bundle, D, device, seed, epochs_s1=36, epochs_s2=12):
    """Exact MalMoEModel (AVG + DEG experts + graph-aware hard gate) streaming graphs to GPU for OOM safety."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = MalMoEModel(D, hidden_dim=128, use_graph_input=True, hard_select=True).to(device)
    model.fit_deg_stats(tr, device)
    cw = _class_weights(tr, device)

    exp_params = list(model.avg_expert.parameters()) + list(model.deg_expert.parameters())
    opt1 = torch.optim.AdamW(exp_params, lr=2e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_s1)
    best_s1, best_s1_st = -1.0, copy.deepcopy(model.state_dict())

    for ep in range(epochs_s1):
        model.train()
        for i in np.random.permutation(len(tr)):
            s, t, x, y, nn_ = _to_gpu(tr[i], device)
            s, t, x, y, nn_ = _augment_s1(s, t, x, y, nn_)
            with torch.no_grad():
                e_avg, e_deg = model.build_embeddings(s, t, x, nn_)
            opt1.zero_grad()
            la = model.avg_expert(e_avg)
            loss_a = F.cross_entropy(la, y, weight=cw)
            loss_a.backward()
            del la, loss_a
            ld = model.deg_expert(e_deg)
            loss_d = F.cross_entropy(ld, y, weight=cw)
            loss_d.backward()
            del ld, loss_d
            torch.nn.utils.clip_grad_norm_(exp_params, 2.0)
            opt1.step()
            del s, t, x, y, e_avg, e_deg
        sched1.step()
        if (ep + 1) % 3 == 0 or ep == epochs_s1 - 1:
            model.eval()
            def _p_avg(g):
                with torch.no_grad():
                    s, t, x, _, nn_ = _to_gpu(g, device)
                    la, ld, _, _ = model.forward_experts(s, t, x, nn_)
                    p = 0.5 * (F.softmax(la, -1)[:, 1] + F.softmax(ld, -1)[:, 1])
                    out = p.cpu().numpy()
                    del s, t, x, la, ld, p
                    return out
            sc = _eval_val_macro_f1(_p_avg, val_bundle)
            if sc > best_s1:
                best_s1 = sc
                best_s1_st = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s1_st)
    for p in exp_params:
        p.requires_grad_(False)
    opt2 = torch.optim.AdamW(model.gate.parameters(), lr=2e-3, weight_decay=1e-4)

    def _eval_m():
        model.eval()
        def _p(g):
            with torch.no_grad():
                s, t, x, _, nn_ = _to_gpu(g, device)
                out = model.predict_probs(s, t, x, nn_).cpu().numpy()
                del s, t, x
                return out
        return _eval_val_macro_f1(_p, val_bundle)

    best_s2 = _eval_m()
    best_s2_st = copy.deepcopy(model.state_dict())
    for ep in range(epochs_s2):
        model.train()
        for i in np.random.permutation(len(tr)):
            s, t, x, y, nn_ = _to_gpu(tr[i], device)
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            with torch.no_grad():
                la, ld, e_avg, e_deg = model.forward_experts(s, t, x, nn_)
                ce_a = F.cross_entropy(la, y, reduction="none")
                ce_d = F.cross_entropy(ld, y, reduction="none")
                y_g = (ce_d < ce_a).long()
                dis = (la.argmax(dim=-1) != ld.argmax(dim=-1))
            opt2.zero_grad()
            gl = model.forward_gate(e_avg.detach(), e_deg.detach())
            loss = F.cross_entropy(gl[dis], y_g[dis]) if int(dis.sum().item()) > 0 else F.cross_entropy(gl, y_g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.gate.parameters(), 2.0)
            opt2.step()
            del s, t, x, y, la, ld, e_avg, e_deg, ce_a, ce_d, gl, loss
        if (ep + 1) % 2 == 0 or ep == epochs_s2 - 1:
            sc = _eval_m()
            if sc > best_s2:
                best_s2 = sc
                best_s2_st = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_s2_st); model.eval()
    return model


class SingleResMLPAllFeats(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 192, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.head = nn.Linear(hidden, 2)
    def forward(self, x):
        h = self.in_proj(x)
        h = F.gelu(h + self.b1(h))
        h = F.gelu(h + self.b2(h))
        return self.head(h)


def train_resmlp_allfeats_streaming(base_feat_extractor, tr, val_bundle, device, seed, epochs=36):
    torch.manual_seed(seed); np.random.seed(seed)
    in_dim = sum(base_feat_extractor.dims)
    model = SingleResMLPAllFeats(in_dim, hidden=192, dropout=0.1).to(device)
    cw = _class_weights(tr, device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _eval_r():
        model.eval()
        def _p(g):
            with torch.no_grad():
                s, t, x, _, nn_ = _to_gpu(g, device)
                embs = base_feat_extractor.build_expert_inputs(s, t, x, nn_)
                out = F.softmax(model(torch.cat(embs, dim=1)), dim=-1)[:, 1].cpu().numpy()
                del s, t, x, embs
                return out
        return _eval_val_macro_f1(_p, val_bundle)

    best_sc, best_st = -1.0, copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        model.train()
        for i in np.random.permutation(len(tr)):
            s, t, x, y, nn_ = _to_gpu(tr[i], device)
            s, t, x, y, nn_ = _augment_s1(s, t, x, y, nn_)
            with torch.no_grad():
                embs = base_feat_extractor.build_expert_inputs(s, t, x, nn_)
                xc = torch.cat(embs, dim=1).detach()
            opt.zero_grad()
            loss = F.cross_entropy(model(xc), y, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            del s, t, x, y, embs, xc, loss
        sched.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            sc = _eval_r()
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_st); model.eval()
    return model


def assign_time_block(ds_name: str, wmeta: dict, idx_in_test: int, n_test: int):
    """Pre-defined calendar/chronological aggregation rule (ZERO model-based filtering!)."""
    if "litnet" in ds_name:
        ts = wmeta["ts_start"]
        if ts < int(np.datetime64("2020-01-30T16:00:00", "s").astype(np.int64)):
            return "Ep1_2020-01-30_12h_LAND"
        elif ts < int(np.datetime64("2020-01-31T00:00:00", "s").astype(np.int64)):
            return "Ep2_2020-01-30_20h_RedWorm"
        else:
            return "Ep3_2020-01-31_15h_ICMP_Smurf"
    else:
        utc = wmeta["start_utc"]
        date_part = utc[:10]
        hr = int(utc[11:13])
        half = "H00-11" if hr < 12 else "H12-23"
        return f"{date_part}_{half}"


def run_exp8(ds_name: str, seed: int, gpu_id: int):
    t0 = time.time()
    device = torch.device(f"cuda:{gpu_id}")
    data = load_realworld_dataset(ds_name)
    tr, va, te = data["train"], data["val"], data["test"]
    tr_m, va_m, te_m = data["train_meta"], data["val_meta"], data["test_meta"]
    D = data["meta"]["feat_dim"]
    val_bundle = _build_val_bundle(va, seed=777)
    cw = _class_weights(tr, device)

    print(f"\n[Exp8|{ds_name}|s{seed}] Loaded tr={len(tr)}, va={len(va)}, te={len(te)}, D={D}", flush=True)

    ckpt_dir = f"{OUT_DIR}/ckpts"
    os.makedirs(ckpt_dir, exist_ok=True)
    p_sense = f"{ckpt_dir}/{ds_name}_s{seed}_sense.pt"
    p_ev    = f"{ckpt_dir}/{ds_name}_s{seed}_evmlp.pt"
    p_sh    = f"{ckpt_dir}/{ds_name}_s{seed}_shonly.pt"
    p_mal   = f"{ckpt_dir}/{ds_name}_s{seed}_malmoe.pt"
    p_res   = f"{ckpt_dir}/{ds_name}_s{seed}_resmlp.pt"

    t1 = time.time()
    if os.path.exists(p_sense):
        sense = InvMoEv3Model(D, hidden_dim=128, dropout=0.1, fuse_mode="prob").to(device)
        sense.load_state_dict(torch.load(p_sense, map_location=device), strict=False)
        sense.eval()
        print(f"  Loaded cached SENSE-MoE ({p_sense})", flush=True)
    else:
        sense = train_sense_streaming(tr, va, val_bundle, D, device, seed=seed)
        torch.save(sense.state_dict(), p_sense)
        print(f"  Trained SENSE-MoE in {time.time()-t1:.1f}s | temps={[round(x,3) for x in sense.expert_temps.cpu().tolist()]}", flush=True)
    for p in sense.parameters():
        p.requires_grad_(False)

    t1 = time.time()
    if os.path.exists(p_ev) and os.path.exists(p_sh):
        ev_mlp = EvidenceMLPGate(16, 64).to(device)
        ev_mlp.load_state_dict(torch.load(p_ev, map_location=device))
        ev_mlp.eval()
        sh_only = ShiftOnlyRouter(lambda_min=sense.lambda_min).to(device)
        sh_only.load_state_dict(torch.load(p_sh, map_location=device))
        sh_only.eval()
        print(f"  Loaded cached Evidence_MLP & Shift_Only", flush=True)
    else:
        ev_mlp = train_evidence_mlp_streaming(sense, tr, val_bundle, cw, device, seed=seed)
        torch.save(ev_mlp.state_dict(), p_ev)
        sh_only = train_shift_only_streaming(sense, tr, val_bundle, cw, device, seed=seed)
        torch.save(sh_only.state_dict(), p_sh)
        print(f"  Trained Evidence_MLP & Shift_Only in {time.time()-t1:.1f}s", flush=True)

    t1 = time.time()
    if os.path.exists(p_mal):
        malmoe = MalMoEModel(D, hidden_dim=128, use_graph_input=True, hard_select=True).to(device)
        malmoe.load_state_dict(torch.load(p_mal, map_location=device))
        malmoe.eval()
        print(f"  Loaded cached MalMoE", flush=True)
    else:
        malmoe = train_malmoe_streaming(tr, val_bundle, D, device, seed=seed)
        torch.save(malmoe.state_dict(), p_mal)
        print(f"  Trained MalMoE in {time.time()-t1:.1f}s", flush=True)

    t1 = time.time()
    if os.path.exists(p_res):
        resmlp = SingleResMLPAllFeats(sum(sense.dims), hidden=192, dropout=0.1).to(device)
        resmlp.load_state_dict(torch.load(p_res, map_location=device))
        resmlp.eval()
        print(f"  Loaded cached ResMLP_AllFeats", flush=True)
    else:
        resmlp = train_resmlp_allfeats_streaming(sense, tr, val_bundle, device, seed=seed)
        torch.save(resmlp.state_dict(), p_res)
        print(f"  Trained ResMLP_AllFeats in {time.time()-t1:.1f}s", flush=True)

    # PART A: Natural Graph Drift Observation + strict Train+Val / ValBundle thresholds
    drift_series = []
    tv_max_dg = []
    vb_max_dg = []

    with torch.no_grad():
        for sp_name, glist, mlist in [("train", tr, tr_m), ("val", va, va_m), ("test", te, te_m)]:
            for g, wm in zip(glist, mlist):
                s, t, x, _, nn_ = _to_gpu(g, device)
                embs = sense.build_expert_inputs(s, t, x, nn_)
                dg, _ = sense.compute_unified_shifts(embs)
                dg_np = dg.cpu().numpy()
                del s, t, x, embs, dg
                d_max = float(dg_np.max())
                d_mean = float(dg_np.mean())
                if sp_name in ("train", "val"):
                    tv_max_dg.append(d_max)
                drift_series.append({
                    "graph_id": wm["graph_id"],
                    "start_utc": wm["start_utc"],
                    "split": sp_name,
                    "n_flows": wm["n_flows"],
                    "n_nodes": wm["n_nodes"],
                    "n_mal": wm["n_mal"],
                    "mal_rate": wm["mal_rate"],
                    "mean_bytes_per_pkt": wm["mean_bytes_per_pkt"],
                    "delta_graph": [round(float(v), 4) for v in dg_np],
                    "delta_max": round(d_max, 4),
                    "delta_mean": round(d_mean, 4),
                })

        for glist in val_bundle:
            for g in glist:
                s, t, x, _, nn_ = _to_gpu(g, device)
                embs = sense.build_expert_inputs(s, t, x, nn_)
                dg, _ = sense.compute_unified_shifts(embs)
                vb_max_dg.append(float(dg.max().item()))
                del s, t, x, embs, dg

    th_tv = (float(np.percentile(tv_max_dg, 50)), float(np.percentile(tv_max_dg, 85)))
    th_vb = (float(np.percentile(vb_max_dg, 33.3)), float(np.percentile(vb_max_dg, 66.7)))

    METHODS = [
        "MalMoE", "ResMLP_AllFeats",
        "Calibrated_Uniform_Fusion", "Evidence_MLP_Router",
        "Calibrated_Shift_Only", "SENSE_MoE", "Oracle_Router",
    ]
    SENSE_ROUTERS = ["Calibrated_Uniform_Fusion", "Evidence_MLP_Router", "Calibrated_Shift_Only", "SENSE_MoE", "Oracle_Router"]

    overall_y = []
    overall_p = {m: [] for m in METHODS}
    overall_dis = {r: {"y": [], "p": [], "w": [], "pr4": []} for r in SENSE_ROUTERS}
    overall_exp_p = [[] for _ in range(4)]

    by_block = defaultdict(lambda: {"y": [], "p": {m: [] for m in METHODS}, "n_wins": 0})
    by_bucket_vb = defaultdict(lambda: {
        "y": [], "p": {m: [] for m in METHODS}, "n_wins": 0,
        "dis": {r: {"y": [], "p": [], "w": [], "pr4": []} for r in SENSE_ROUTERS},
        "w_all": {r: [] for r in SENSE_ROUTERS},
    })
    by_bucket_tv = defaultdict(lambda: {
        "y": [], "p": {m: [] for m in METHODS}, "n_wins": 0,
        "dis": {r: {"y": [], "p": [], "w": [], "pr4": []} for r in SENSE_ROUTERS},
        "w_all": {r: [] for r in SENSE_ROUTERS},
    })

    test_drift_entries = [e for e in drift_series if e["split"] == "test"]
    with torch.no_grad():
        for ti, (g, wm, de_row) in enumerate(zip(te, te_m, test_drift_entries)):
            s, t, x, y_t, nn_ = _to_gpu(g, device)
            y_np = g.y
            E = len(y_np)

            embs, exp_logits, cal_logits, probs_4, dg, de, conf, ev16 = get_cal_bundle(sense, s, t, x, nn_)
            p1_4 = probs_4[:, :, 1]
            preds4_np = (p1_4 >= 0.5).to(torch.int64).cpu().numpy()

            for k in range(4):
                overall_exp_p[k].append(p1_4[:, k].cpu().numpy())

            w_unif = torch.full((E, 4), 0.25, device=device, dtype=torch.float32)
            w_ev = F.softmax(ev_mlp(ev16), dim=-1)
            w_sh = sh_only.weights(dg, E)
            _, _, w_se = sense.route_and_fuse(exp_logits, dg, de)
            ce4 = torch.stack([F.cross_entropy(cal_logits[:, k, :], y_t, reduction="none") for k in range(4)], dim=1)
            w_or = F.one_hot(ce4.argmin(dim=1), num_classes=4).to(torch.float32)

            w_map = {
                "Calibrated_Uniform_Fusion": w_unif,
                "Evidence_MLP_Router": w_ev,
                "Calibrated_Shift_Only": w_sh,
                "SENSE_MoE": w_se,
                "Oracle_Router": w_or,
            }
            p_map = {r: (w_map[r] * p1_4).sum(dim=1).clamp(1e-7, 1.0 - 1e-7).cpu().numpy() for r in SENSE_ROUTERS}
            p_map["MalMoE"] = malmoe.predict_probs(s, t, x, nn_).cpu().numpy()
            p_map["ResMLP_AllFeats"] = F.softmax(resmlp(torch.cat(embs, dim=1)), dim=-1)[:, 1].cpu().numpy()

            dis_mask = (preds4_np.max(axis=1) != preds4_np.min(axis=1))
            w_np_map = {r: w_map[r].cpu().numpy() for r in SENSE_ROUTERS}

            overall_y.append(y_np)
            for m in METHODS:
                overall_p[m].append(p_map[m])
            if dis_mask.any():
                for r in SENSE_ROUTERS:
                    overall_dis[r]["y"].append(y_np[dis_mask])
                    overall_dis[r]["p"].append(p_map[r][dis_mask])
                    overall_dis[r]["w"].append(w_np_map[r][dis_mask])
                    overall_dis[r]["pr4"].append(preds4_np[dis_mask])

            blk = assign_time_block(ds_name, wm, ti, len(te))
            by_block[blk]["y"].append(y_np)
            by_block[blk]["n_wins"] += 1
            for m in METHODS:
                by_block[blk]["p"][m].append(p_map[m])

            d_val = de_row["delta_max"]
            for th, bdict in [(th_vb, by_bucket_vb), (th_tv, by_bucket_tv)]:
                bname = "Low" if d_val < th[0] else ("Med" if d_val < th[1] else "High")
                bdict[bname]["y"].append(y_np)
                bdict[bname]["n_wins"] += 1
                for m in METHODS:
                    bdict[bname]["p"][m].append(p_map[m])
                for r in SENSE_ROUTERS:
                    bdict[bname]["w_all"][r].append(w_np_map[r].mean(axis=0))
                    if dis_mask.any():
                        bdict[bname]["dis"][r]["y"].append(y_np[dis_mask])
                        bdict[bname]["dis"][r]["p"].append(p_map[r][dis_mask])
                        bdict[bname]["dis"][r]["w"].append(w_np_map[r][dis_mask])
                        bdict[bname]["dis"][r]["pr4"].append(preds4_np[dis_mask])

            del s, t, x, y_t, embs, exp_logits, cal_logits, probs_4, dg, de, conf, ev16, w_map

    def _agg_dis(d_acc, total_n):
        if not d_acc["y"]:
            return {"disagree_frac": 0.0, "disagree_acc": None, "disagree_w_correct": None}
        yd = np.concatenate(d_acc["y"])
        pd_ = np.concatenate(d_acc["p"])
        wd = np.concatenate(d_acc["w"], axis=0)
        pr4 = np.concatenate(d_acc["pr4"], axis=0)
        acc = float(((pd_ >= 0.5).astype(np.int64) == yd).mean())
        cm = (pr4 == yd[:, None]).astype(np.float32)
        wcorr = float((wd * cm).sum(axis=1).mean())
        return {
            "disagree_count": int(len(yd)),
            "disagree_frac": round(len(yd) / max(total_n, 1), 5),
            "disagree_acc": round(acc, 5),
            "disagree_w_correct": round(wcorr, 5),
        }

    y_all = np.concatenate(overall_y)
    overall_res = {}
    for m in METHODS:
        overall_res[m] = compute_rw_metrics(y_all, np.concatenate(overall_p[m]))
        if m in SENSE_ROUTERS:
            overall_res[m].update(_agg_dis(overall_dis[m], len(y_all)))
    expert_overall = {
        kname: compute_rw_metrics(y_all, np.concatenate(overall_exp_p[k]))
        for k, kname in enumerate(["Flow", "Phys", "Rel", "Topo"])
    }

    blocks_res = {}
    for blk in sorted(by_block.keys()):
        yb = np.concatenate(by_block[blk]["y"])
        n_pos = int((yb == 1).sum()); n_neg = int((yb == 0).sum())
        blocks_res[blk] = {
            "n_wins": by_block[blk]["n_wins"],
            "n_flows": int(len(yb)),
            "n_mal": n_pos, "n_ben": n_neg,
            "sufficient_support": bool(n_pos >= 100 and n_neg >= 100),
            "methods": {m: compute_rw_metrics(yb, np.concatenate(by_block[blk]["p"][m])) for m in METHODS},
        }

    def _finalize_buckets(bdict, th):
        out_b = {"thresholds_low_high": [round(th[0], 4), round(th[1], 4)], "buckets": {}}
        for bname in ["Low", "Med", "High"]:
            if bname not in bdict or not bdict[bname]["y"]:
                out_b["buckets"][bname] = {"n_wins": 0, "n_flows": 0}
                continue
            yb = np.concatenate(bdict[bname]["y"])
            mres = {}
            for m in METHODS:
                mres[m] = compute_rw_metrics(yb, np.concatenate(bdict[bname]["p"][m]))
                if m in SENSE_ROUTERS:
                    mres[m].update(_agg_dis(bdict[bname]["dis"][m], len(yb)))
                    mres[m]["mean_weights"] = [round(float(v), 4) for v in np.mean(bdict[bname]["w_all"][m], axis=0)]
            orac_f1 = mres["Oracle_Router"]["macro_f1"]
            for m in METHODS:
                mres[m]["oracle_gap_f1"] = round(mres[m]["macro_f1"] - orac_f1, 5)
            out_b["buckets"][bname] = {
                "n_wins": bdict[bname]["n_wins"],
                "n_flows": int(len(yb)),
                "n_mal": int((yb == 1).sum()),
                "methods": mres,
            }
        return out_b

    buckets_vb = _finalize_buckets(by_bucket_vb, th_vb)
    buckets_tv = _finalize_buckets(by_bucket_tv, th_tv)

    print(f"\n[Exp8|{ds_name}|s{seed}] OVERALL NATURAL TEST PERFORMANCE ({len(te)} wins, {len(y_all):,} flows, {int((y_all==1).sum()):,} mal):", flush=True)
    for m in METHODS:
        r = overall_res[m]
        dstr = f" | DisAcc={r.get('disagree_acc')} WCorr={r.get('disagree_w_correct')}" if m in SENSE_ROUTERS else ""
        print(f"  {m:26s} | MacroF1={r['macro_f1']:.4f} | MalF1={r['mal_f1']:.4f} | PRAUC={r['pr_auc']} | FPR={r['fpr']}{dstr}", flush=True)
    print("  Individual Experts:", {k: v["macro_f1"] for k, v in expert_overall.items()}, flush=True)

    out_obj = {
        "dataset": ds_name,
        "seed": seed,
        "elapsed_s": round(time.time() - t0, 1),
        "meta": data["meta"],
        "part_a_drift_series": drift_series if seed == 42 else None,
        "part_b_overall": overall_res,
        "part_b_individual_experts": expert_overall,
        "part_b_time_blocks": blocks_res,
        "part_c_drift_buckets_valbundle": buckets_vb,
        "part_c_drift_buckets_trainval": buckets_tv,
    }
    out_path = f"{OUT_DIR}/exp8_{ds_name}_seed{seed}.json"
    with open(out_path, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"Saved {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()
    run_exp8(args.dataset, args.seed, args.gpu)

