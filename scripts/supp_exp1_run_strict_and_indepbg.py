import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, PROTOCOLS
from supp_eval_utils import extract_independent_bg_pool, evaluate_with_indep_bg
from invmoe_v3 import InvMoEv3Model, train_invmoe_v3
from baselines import train_malmoe, train_single_gnn_baseline, train_netbeacon_rf, train_netvigil_unsup

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT = f"{ROOT}/results/supplementary/exp1_audit"
os.makedirs(f"{OUT}/ckpts", exist_ok=True)

def run_bot_strict_seed(seed, gpu_id):
    device = torch.device(f"cuda:{gpu_id}")
    data = load_dataset_graphs("bot_iot_strict")
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    bg_pool = extract_independent_bg_pool(va, tr)

    out = {}
    # 1. SENSE-MoE (locked architecture!)
    m_s = train_invmoe_v3(tr, va, D, device, seed=seed, fuse_mode="prob")
    torch.save(m_s.state_dict(), f"{OUT}/ckpts/SENSE_MoE_bot_iot_strict_seed{seed}.pt")
    out["SENSE_MoE"] = evaluate_with_indep_bg(
        lambda g: m_s.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes).cpu().numpy(),
        te, bg_pool, seed=2026
    )

    # 2. MalMoE
    m_m = train_malmoe(tr, va, D, device, seed=seed, use_s1_aug=True, use_graph_input=True, hard_select=True)
    out["MalMoE"] = evaluate_with_indep_bg(
        lambda g: m_m.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes).cpu().numpy(),
        te, bg_pool, seed=2026
    )

    # 3. SoftMoE, AVG_DEG_AUG, E_GraphSAGE
    for tag, mtype in [("SoftMoE_GraphMETRO", "softmoe"), ("AVG_DEG_AUG", "avg_deg_aug"), ("E_GraphSAGE", "e_graphsage")]:
        m_g = train_single_gnn_baseline(mtype, tr, va, D, device, seed=seed)
        def _pg(g, _m=m_g):
            with torch.no_grad():
                o = _m(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes)
                logits = o[0] if isinstance(o, tuple) else o
                return F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        out[tag] = evaluate_with_indep_bg(_pg, te, bg_pool, seed=2026)

    # 4. NetBeacon RF & NetVigil Unsup
    rf = train_netbeacon_rf(tr, seed=seed)
    out["NetBeacon_RF"] = evaluate_with_indep_bg(
        lambda g: (rf.predict_proba(g.X)[:, 1] if rf.predict_proba(g.X).shape[1] == 2 else np.zeros(len(g.X))),
        te, bg_pool, seed=2026
    )
    _, pred_nv = train_netvigil_unsup(tr, va, D, device, seed=seed)
    out["NetVigil_Unsup"] = evaluate_with_indep_bg(pred_nv, te, bg_pool, seed=2026)

    for k, v in out.items():
        sm = v["SUMMARY"]
        print(f"[bot_iot_strict|s{seed}] {k:20s} | IID={sm['IID_macro_f1']:.4f} | MalD={sm['MalMoE_drift_macro_f1']:.4f} | UnsOrig={sm['Unseen_orig_macro_f1']:.4f} | UnsIndep={sm['Unseen_indep_macro_f1']:.4f} | OvOrig={sm['Overall_orig_macro_f1']:.4f} | OvIndep={sm['Overall_indep_macro_f1']:.4f}", flush=True)

    with open(f"{OUT}/bot_iot_strict_seed{seed}.json", "w") as f:
        json.dump(out, f, indent=2)

def run_indepbg_other_datasets(gpu_id):
    """Evaluate locked SENSE-MoE & re-trained MalMoE/SoftMoE on P5_IndepBG & P6_IndepBG across the other 5 datasets (seeds 42, 100, 202)."""
    device = torch.device(f"cuda:{gpu_id}")
    other_ds = ["unsw_nb15", "ton_iot", "cic_ids2018", "cic_infiltration", "ton_iot_crossday"]
    res_all = {}
    for ds in other_ds:
        data = load_dataset_graphs(ds)
        tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
        D = meta["feat_dim"]
        bg_pool = extract_independent_bg_pool(va, tr)
        res_all[ds] = {}
        for sd in [42, 100, 202]:
            # Load locked SENSE-MoE checkpoint directly (zero retraining!)
            m_s = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device)
            m_s.load_state_dict(torch.load(f"{ROOT}/results/final_main/ckpts/SENSE_MoE_{ds}_seed{sd}.pt", map_location=device), strict=False)
            m_s.eval()
            r_s = evaluate_with_indep_bg(
                lambda g: m_s.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes).cpu().numpy(),
                te, bg_pool, seed=2026
            )
            # Train MalMoE & SoftMoE on same seed to compare P5_orig vs P5_IndepBG & P6_orig vs P6_IndepBG directly!
            m_m = train_malmoe(tr, va, D, device, seed=sd, use_s1_aug=True, use_graph_input=True, hard_select=True)
            r_m = evaluate_with_indep_bg(
                lambda g: m_m.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes).cpu().numpy(),
                te, bg_pool, seed=2026
            )
            res_all[ds][f"seed{sd}"] = {"SENSE_MoE": r_s, "MalMoE": r_m}
            print(f"[IndepBG|{ds}|s{sd}] SENSE P5(orig/indep)={r_s['P5_Unseen_ScaleUp']['macro_f1']:.4f}/{r_s['P5_IndepBG']['macro_f1']:.4f}, P6={r_s['P6_Unseen_Compound']['macro_f1']:.4f}/{r_s['P6_IndepBG']['macro_f1']:.4f} | MalMoE P5={r_m['P5_Unseen_ScaleUp']['macro_f1']:.4f}/{r_m['P5_IndepBG']['macro_f1']:.4f}, P6={r_m['P6_Unseen_Compound']['macro_f1']:.4f}/{r_m['P6_IndepBG']['macro_f1']:.4f}", flush=True)
    with open(f"{OUT}/indepbg_5ds_3seed.json", "w") as f:
        json.dump(res_all, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bot_strict", "indepbg_5ds"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=2)
    args = ap.parse_args()
    if args.mode == "bot_strict":
        run_bot_strict_seed(args.seed, args.gpu)
    else:
        run_indepbg_other_datasets(args.gpu)
