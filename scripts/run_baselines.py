import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, evaluate_predictor_on_suite, ALL_DATASETS, PROTOCOLS
from baselines import (
    train_malmoe, train_single_gnn_baseline, train_netbeacon_rf, train_netvigil_unsup
)

def run_one_dataset(ds_name, seed, gpu_id, out_dir, methods):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    data = load_dataset_graphs(ds_name)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"baselines_{ds_name}_seed{seed}.json")

    results = {}
    if os.path.exists(out_file):
        with open(out_file) as f:
            results = json.load(f)

    def _save():
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    # 1. MalMoE (full + internal AVG/DEG experts)
    if "malmoe" in methods and "MalMoE" not in results:
        t0 = time.time()
        m = train_malmoe(tr, va, D, device, seed=seed, use_s1_aug=True, use_graph_input=True, hard_select=True)
        tr_time = time.time() - t0
        for tag, mode in [("MalMoE", "malmoe"), ("MalMoE_AVG_AUG", "avg_only"), ("MalMoE_DEG_AUG", "deg_only")]:
            def _pred(g, _mode=mode):
                return m.predict_probs(
                    torch.as_tensor(g.src, device=device),
                    torch.as_tensor(g.dst, device=device),
                    torch.as_tensor(g.X, device=device),
                    g.num_nodes, mode=_mode
                ).cpu().numpy()
            res = evaluate_predictor_on_suite(_pred, te, seed=2026)
            res["train_time_s"] = round(tr_time, 2)
            res["params"] = int(sum(p.numel() for p in m.parameters()))
            results[tag] = res
            print(f"[{ds_name}|s{seed}] {tag:18s} | IID={res['SUMMARY']['IID_macro_f1']:.4f} | MalDrift={res['SUMMARY']['MalMoE_drift_macro_f1']:.4f} | Unseen={res['SUMMARY']['Unseen_drift_macro_f1']:.4f} | AllDrift={res['SUMMARY']['All_drift_macro_f1']:.4f} | Overall={res['SUMMARY']['Overall_macro_f1']:.4f} ({tr_time:.1f}s)", flush=True)
        _save()

    # 2. MalMoE (w/o S1 AUG) + pure AVG / DEG without AUG (diagnoses MalMoE's real vs aug-leaked invariance!)
    if "malmoe_noaug" in methods and "MalMoE_woAUG" not in results:
        t0 = time.time()
        m = train_malmoe(tr, va, D, device, seed=seed, use_s1_aug=False, use_graph_input=True, hard_select=True)
        tr_time = time.time() - t0
        for tag, mode in [("MalMoE_woAUG", "malmoe"), ("AVG_woAUG", "avg_only"), ("DEG_woAUG", "deg_only")]:
            def _pred(g, _mode=mode):
                return m.predict_probs(
                    torch.as_tensor(g.src, device=device),
                    torch.as_tensor(g.dst, device=device),
                    torch.as_tensor(g.X, device=device),
                    g.num_nodes, mode=_mode
                ).cpu().numpy()
            res = evaluate_predictor_on_suite(_pred, te, seed=2026)
            res["train_time_s"] = round(tr_time, 2)
            results[tag] = res
            print(f"[{ds_name}|s{seed}] {tag:18s} | IID={res['SUMMARY']['IID_macro_f1']:.4f} | MalDrift={res['SUMMARY']['MalMoE_drift_macro_f1']:.4f} | Unseen={res['SUMMARY']['Unseen_drift_macro_f1']:.4f} | AllDrift={res['SUMMARY']['All_drift_macro_f1']:.4f} | Overall={res['SUMMARY']['Overall_macro_f1']:.4f}", flush=True)
        _save()

    # 3. Single GNN baselines: E-GraphSAGE, AVG-DEG-AUG, SoftMoE (GraphMETRO-style)
    for tag, mtype in [("E_GraphSAGE", "e_graphsage"), ("AVG_DEG_AUG", "avg_deg_aug"), ("SoftMoE_GraphMETRO", "softmoe")]:
        if mtype in methods and tag not in results:
            t0 = time.time()
            m = train_single_gnn_baseline(mtype, tr, va, D, device, seed=seed)
            tr_time = time.time() - t0
            def _pred(g, _m=m):
                with torch.no_grad():
                    out = _m(
                        torch.as_tensor(g.src, device=device),
                        torch.as_tensor(g.dst, device=device),
                        torch.as_tensor(g.X, device=device),
                        g.num_nodes
                    )
                    logits = out[0] if isinstance(out, tuple) else out
                    return F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            res = evaluate_predictor_on_suite(_pred, te, seed=2026)
            res["train_time_s"] = round(tr_time, 2)
            res["params"] = int(sum(p.numel() for p in m.parameters()))
            results[tag] = res
            print(f"[{ds_name}|s{seed}] {tag:18s} | IID={res['SUMMARY']['IID_macro_f1']:.4f} | MalDrift={res['SUMMARY']['MalMoE_drift_macro_f1']:.4f} | Unseen={res['SUMMARY']['Unseen_drift_macro_f1']:.4f} | AllDrift={res['SUMMARY']['All_drift_macro_f1']:.4f} | Overall={res['SUMMARY']['Overall_macro_f1']:.4f} ({tr_time:.1f}s)", flush=True)
            _save()

    # 4. NetBeacon (RF)
    if "netbeacon" in methods and "NetBeacon_RF" not in results:
        t0 = time.time()
        clf = train_netbeacon_rf(tr, seed=seed)
        tr_time = time.time() - t0
        def _pred_rf(g):
            p = clf.predict_proba(g.X)
            return p[:, 1] if p.shape[1] == 2 else np.zeros(len(g.X), dtype=np.float32)
        res = evaluate_predictor_on_suite(_pred_rf, te, seed=2026)
        res["train_time_s"] = round(tr_time, 2)
        results["NetBeacon_RF"] = res
        print(f"[{ds_name}|s{seed}] {'NetBeacon_RF':18s} | IID={res['SUMMARY']['IID_macro_f1']:.4f} | MalDrift={res['SUMMARY']['MalMoE_drift_macro_f1']:.4f} | Unseen={res['SUMMARY']['Unseen_drift_macro_f1']:.4f} | AllDrift={res['SUMMARY']['All_drift_macro_f1']:.4f} | Overall={res['SUMMARY']['Overall_macro_f1']:.4f} ({tr_time:.1f}s)", flush=True)
        _save()

    # 5. NetVigil (Unsupervised 1-hop GNN)
    if "netvigil" in methods and "NetVigil_Unsup" not in results:
        t0 = time.time()
        _, pred_nv = train_netvigil_unsup(tr, va, D, device, seed=seed)
        tr_time = time.time() - t0
        res = evaluate_predictor_on_suite(pred_nv, te, seed=2026)
        res["train_time_s"] = round(tr_time, 2)
        results["NetVigil_Unsup"] = res
        print(f"[{ds_name}|s{seed}] {'NetVigil_Unsup':18s} | IID={res['SUMMARY']['IID_macro_f1']:.4f} | MalDrift={res['SUMMARY']['MalMoE_drift_macro_f1']:.4f} | Unseen={res['SUMMARY']['Unseen_drift_macro_f1']:.4f} | AllDrift={res['SUMMARY']['All_drift_macro_f1']:.4f} | Overall={res['SUMMARY']['Overall_macro_f1']:.4f} ({tr_time:.1f}s)", flush=True)
        _save()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--out_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_con2/results/baselines")
    ap.add_argument("--methods", default="malmoe,malmoe_noaug,e_graphsage,avg_deg_aug,softmoe,netbeacon,netvigil")
    args = ap.parse_args()
    run_one_dataset(args.dataset, args.seed, args.gpu, args.out_dir, args.methods.split(","))
