"""
Experiment 2 (P0): Fixed-Expert Routing Mechanism Comparison.
Freezes the EXACT 4 trained experts from locked SENSE-MoE checkpoints and swaps ONLY the router:
  1. Uniform Fusion      (1/4 equal probability average)
  2. Best-Val Expert     (single best expert selected strictly on val_bundle)
  3. MLP Hard Gate       (MalMoE-style MLP gate trained with masked hard argmin-CE loss on S2 aug)
  4. MLP Soft Gate       (MLP soft router trained end-to-end with soft probability NLL on S2 aug)
  5. Shift-Only Router   (pure unsupervised graph Wasserstein-2 shift penalty, zero val_prior/TempCal/EdgeOOD/Conf)
  6. SENSE Router        (locked full 5-scalar analytic shift-calibrated evidence router)
  7. Oracle Router       (analytical upper bound ONLY: per-edge min true CE expert)
"""
import os, sys, json, copy, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, compute_metrics, PROTOCOLS
from supp_eval_utils import extract_independent_bg_pool, evaluate_with_indep_bg
from baselines import _build_val_bundle, _eval_val_macro_f1
from invmoe_v3 import InvMoEv3Model, _augment_s2_generic, _class_weights

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp2_routing"
os.makedirs(OUT_DIR, exist_ok=True)

class MLPGate(nn.Module):
    """MalMoE-style MLP gate taking concatenated edge+graph representations across all 4 experts."""
    def __init__(self, in_dim, hidden=128):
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
        # embs: tuple of 4 tensors [E, D_k]; concat edge features + graph-level mean readout
        e_cat = torch.cat(embs, dim=1)
        g_cat = e_cat.mean(dim=0, keepdim=True).expand_as(e_cat)
        return self.net(torch.cat([e_cat, g_cat], dim=1))

def train_mlp_gate(base_model, train_graphs, val_bundle, device, seed, hard=True, epochs=20):
    torch.manual_seed(seed)
    np.random.seed(seed)
    total_dim = sum(base_model.dims) * 2
    gate = MLPGate(total_dim, hidden=128).to(device)
    cw = _class_weights(train_graphs, device)
    opt = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_gpu = [(torch.as_tensor(g.src, device=device),
               torch.as_tensor(g.dst, device=device),
               torch.as_tensor(g.X, device=device),
               torch.as_tensor(g.y, device=device),
               g.num_nodes) for g in train_graphs]

    def _pred_gate(g):
        gate.eval()
        with torch.no_grad():
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            x = torch.as_tensor(g.X, device=device)
            embs = base_model.build_expert_inputs(s, t, x, g.num_nodes)
            logits_4 = torch.stack([base_model.experts[k](embs[k]) for k in range(4)], dim=1)
            probs_4 = F.softmax(logits_4, dim=-1)[:, :, 1]  # [E, 4]
            gl = gate(embs)
            if hard:
                sel = gl.argmax(dim=-1)
                return probs_4[torch.arange(len(sel), device=device), sel].cpu().numpy()
            else:
                w = F.softmax(gl, dim=-1)
                return (w * probs_4).sum(dim=1).cpu().numpy()

    best_sc, best_st = -1.0, copy.deepcopy(gate.state_dict())
    for ep in range(epochs):
        gate.train()
        for i in np.random.permutation(len(tr_gpu)):
            s, t, x, y, nn_ = tr_gpu[i]
            s, t, x, y, nn_ = _augment_s2_generic(s, t, x, y, nn_)
            with torch.no_grad():
                embs = base_model.build_expert_inputs(s, t, x, nn_)
                logits_4 = torch.stack([base_model.experts[k](embs[k]) for k in range(4)], dim=1)  # [E, 4, 2]
                probs_4 = F.softmax(logits_4, dim=-1)  # [E, 4, 2]
            opt.zero_grad()
            gl = gate(tuple(e.detach() for e in embs))
            if hard:
                # Per-edge Cross-Entropy for each of 4 experts -> argmin target, masked to disagreement edges
                ce4 = torch.stack([F.cross_entropy(logits_4[:, k, :], y, reduction="none") for k in range(4)], dim=1)
                y_gate = ce4.argmin(dim=1)
                preds4 = logits_4.argmax(dim=-1)  # [E, 4]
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
            sc = _eval_val_macro_f1(_pred_gate, val_bundle)
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy(gate.state_dict())

    gate.load_state_dict(best_st)
    gate.eval()
    return _pred_gate

def run_dataset_seed(ds_name, seed, gpu_id, ckpt_path=None):
    device = torch.device(f"cuda:{gpu_id}")
    data = load_dataset_graphs(ds_name)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    bg_pool = extract_independent_bg_pool(va, tr)
    val_bundle = _build_val_bundle(va, seed=777)

    if ckpt_path is None:
        ckpt_path = f"{ROOT}/results/final_main/ckpts/SENSE_MoE_{ds_name}_seed{seed}.pt"
    base = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device)
    base.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    # Identify Best-Val single expert strictly on val_bundle
    exp_val_f1 = []
    for k, ename in enumerate(base.EXPERT_NAMES):
        def _pk(g, _en=ename):
            return base.predict_probs(
                torch.as_tensor(g.src, device=device),
                torch.as_tensor(g.dst, device=device),
                torch.as_tensor(g.X, device=device),
                g.num_nodes, mode=_en
            ).cpu().numpy()
        exp_val_f1.append(_eval_val_macro_f1(_pk, val_bundle))
    best_k = int(np.argmax(exp_val_f1))
    best_ename = base.EXPERT_NAMES[best_k]

    # Build all 7 router predictors using the EXACT SAME frozen experts!
    def pred_uniform(g):
        with torch.no_grad():
            el, _, _ = base.forward_experts(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
            p4 = torch.stack([F.softmax(el[k], dim=-1)[:, 1] for k in range(4)], dim=1)
            return p4.mean(dim=1).cpu().numpy()

    def pred_best_val(g):
        return base.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes, mode=best_ename).cpu().numpy()

    def pred_shift_only(g):
        # Pure unsupervised graph Wasserstein-2 shift penalty ONLY (zero val_prior, zero TempCal, zero EdgeOOD, zero Conf, zero S2 learning!)
        with torch.no_grad():
            el, dg, _ = base.forward_experts(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
            p4 = torch.stack([F.softmax(el[k], dim=-1)[:, 1] for k in range(4)], dim=1)
            min_dg = dg.min()
            pen = 2.0 * (0.5 * F.softplus(dg - 1.3) + 0.5 * (dg - min_dg).clamp(min=0.0))
            w = F.softmax(-pen, dim=0)  # [4]
            return (p4 * w.unsqueeze(0)).sum(dim=1).cpu().numpy()

    def pred_sense(g):
        return base.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes, mode="invmoe").cpu().numpy()

    def pred_oracle(g):
        # Analytical upper bound ONLY: per-edge expert with minimum true CE loss
        with torch.no_grad():
            s = torch.as_tensor(g.src, device=device)
            t = torch.as_tensor(g.dst, device=device)
            x = torch.as_tensor(g.X, device=device)
            y = torch.as_tensor(g.y, device=device)
            el, _, _ = base.forward_experts(s, t, x, g.num_nodes)
            ce4 = torch.stack([F.cross_entropy(el[k], y, reduction="none") for k in range(4)], dim=1)
            p4 = torch.stack([F.softmax(el[k], dim=-1)[:, 1] for k in range(4)], dim=1)
            best_e = ce4.argmin(dim=1)
            return p4[torch.arange(len(best_e), device=device), best_e].cpu().numpy()

    pred_mlp_hard = train_mlp_gate(base, tr, val_bundle, device, seed=seed, hard=True, epochs=20)
    pred_mlp_soft = train_mlp_gate(base, tr, val_bundle, device, seed=seed, hard=False, epochs=20)

    routers = [
        ("Uniform_Fusion", pred_uniform),
        ("Best_Val_Expert", pred_best_val),
        ("MLP_Hard_Gate", pred_mlp_hard),
        ("MLP_Soft_Gate", pred_mlp_soft),
        ("Shift_Only_Router", pred_shift_only),
        ("SENSE_Router", pred_sense),
        ("Oracle_UpperBound", pred_oracle),
    ]

    out = {"dataset": ds_name, "seed": seed, "best_val_expert": best_ename, "exp_val_f1": [round(v, 4) for v in exp_val_f1], "routers": {}}
    for rname, rfn in routers:
        res = evaluate_with_indep_bg(rfn, te, bg_pool, seed=2026)
        out["routers"][rname] = res
        sm = res["SUMMARY"]
        print(f"[Exp2|{ds_name}|s{seed}] {rname:18s} | IID={sm['IID_macro_f1']:.4f} | MalD={sm['MalMoE_drift_macro_f1']:.4f} | UnsOrig={sm['Unseen_orig_macro_f1']:.4f} | UnsIndep={sm['Unseen_indep_macro_f1']:.4f} | OvOrig={sm['Overall_orig_macro_f1']:.4f} | OvIndep={sm['Overall_indep_macro_f1']:.4f}", flush=True)

    out_path = f"{OUT_DIR}/exp2_{ds_name}_seed{seed}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    run_dataset_seed(args.dataset, args.seed, args.gpu, args.ckpt)
