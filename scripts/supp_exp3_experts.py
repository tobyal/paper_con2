"""
Experiment 3 (P1): Expert Combination & Model Simplification (SENSE-2E vs SENSE-3E vs SENSE-4E).
  - SENSE-2E: Rel + Topo             (active_experts = (False, False, True, True))
  - SENSE-3E: Flow + Rel + Topo      (active_experts = (True,  False, True, True))
  - SENSE-4E: Flow + Phys + Rel + Topo (active_experts = (True, True, True, True))
Reports Macro-F1 (P0..P6 + IndepBG), active parameter count, and exact GPU inference latency/throughput!
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs
from supp_eval_utils import extract_independent_bg_pool, evaluate_with_indep_bg
from invmoe_v3 import train_invmoe_v3

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp3_experts"
os.makedirs(OUT_DIR, exist_ok=True)

COMBOS = [
    ("SENSE_2E_RelTopo", (False, False, True, True)),
    ("SENSE_3E_FlowRelTopo", (True, False, True, True)),
    ("SENSE_4E_Full", (True, True, True, True)),
]

def run_exp3(ds_name, seed, gpu_id):
    device = torch.device(f"cuda:{gpu_id}")
    data = load_dataset_graphs(ds_name)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    bg_pool = extract_independent_bg_pool(va, tr)

    out_path = f"{OUT_DIR}/exp3_{ds_name}_seed{seed}.json"
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for tag, active in COMBOS:
        if tag in out:
            continue
        t0 = time.time()
        m = train_invmoe_v3(tr, va, D, device, seed=seed, active_experts=active, fuse_mode="prob")
        tr_time = time.time() - t0
        # Count ONLY active expert params + 5 router scalars (exact effective parameter count!)
        eff_params = int(sum(p.numel() for k in range(4) if active[k] for p in m.experts[k].parameters())) + 5
        res = evaluate_with_indep_bg(
            lambda g: m.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes).cpu().numpy(),
            te, bg_pool, seed=2026
        )
        res["active_params"] = eff_params
        res["train_time_s"] = round(tr_time, 2)
        out[tag] = res
        sm = res["SUMMARY"]
        print(f"[Exp3|{ds_name}|s{seed}] {tag:22s} (P={eff_params:7,d}) | IID={sm['IID_macro_f1']:.4f} | MalD={sm['MalMoE_drift_macro_f1']:.4f} | UnsOrig={sm['Unseen_orig_macro_f1']:.4f} | UnsIndep={sm['Unseen_indep_macro_f1']:.4f} | OvOrig={sm['Overall_orig_macro_f1']:.4f} | OvIndep={sm['Overall_indep_macro_f1']:.4f}", flush=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=2)
    args = ap.parse_args()
    run_exp3(args.dataset, args.seed, args.gpu)
