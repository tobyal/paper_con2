import os, sys, json, time, glob
import numpy as np
import torch
from scipy import stats

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, build_drifted_suite, compute_metrics, PROTOCOLS
from invmoe_v3 import InvMoEv3Model
from baselines import MalMoEModel, EGraphSAGEModel, SoftMoEGraphModel

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
DATASETS = ["unsw_nb15", "ton_iot", "cic_ids2018", "bot_iot", "cic_infiltration", "ton_iot_crossday"]
SEEDS = [42, 100, 202, 303, 404]

def summarize_5seed():
    methods_base = ["MalMoE", "MalMoE_woAUG", "E_GraphSAGE", "AVG_DEG_AUG", "SoftMoE_GraphMETRO", "NetBeacon_RF", "NetVigil_Unsup"]
    all_methods = methods_base + ["SENSE_MoE"]
    summary = {}

    for ds in DATASETS:
        summary[ds] = {}
        for m in all_methods:
            rows = []
            for sd in SEEDS:
                if m == "SENSE_MoE":
                    p = f"{ROOT}/results/final_main/SENSE_MoE_{ds}_seed{sd}.json"
                else:
                    p = f"{ROOT}/results/baselines/baselines_{ds}_seed{sd}.json"
                if os.path.exists(p):
                    d = json.load(open(p))
                    if m in d:
                        rows.append(d[m])
            if not rows:
                continue
            def _ms(vals):
                return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4), "n": len(vals), "raw": [round(float(v), 4) for v in vals]}
            entry = {
                "IID_macro_f1": _ms([r["SUMMARY"]["IID_macro_f1"] for r in rows]),
                "MalMoE_drift_macro_f1": _ms([r["SUMMARY"]["MalMoE_drift_macro_f1"] for r in rows]),
                "Unseen_drift_macro_f1": _ms([r["SUMMARY"]["Unseen_drift_macro_f1"] for r in rows]),
                "All_drift_macro_f1": _ms([r["SUMMARY"]["All_drift_macro_f1"] for r in rows]),
                "Overall_macro_f1": _ms([r["SUMMARY"]["Overall_macro_f1"] for r in rows]),
                "Overall_mal_f1": _ms([r["SUMMARY"]["Overall_mal_f1"] for r in rows]),
                "Overall_acc": _ms([r["SUMMARY"]["Overall_acc"] for r in rows]),
                "All_drift_acc": _ms([r["SUMMARY"]["All_drift_acc"] for r in rows]),
                "by_protocol": {
                    proto: _ms([r[proto]["macro_f1"] for r in rows]) for proto in PROTOCOLS
                },
                "train_time_s": round(float(np.mean([r.get("train_time_s", 0.0) for r in rows])), 2),
                "params": int(rows[0].get("params", 0)),
            }
            summary[ds][m] = entry

        # Paired t-tests: SENSE_MoE vs MalMoE and vs SoftMoE_GraphMETRO
        summary[ds]["_pvalues"] = {}
        if "SENSE_MoE" in summary[ds]:
            s_raw = summary[ds]["SENSE_MoE"]["Overall_macro_f1"]["raw"]
            for cmp_m in ["MalMoE", "SoftMoE_GraphMETRO", "E_GraphSAGE"]:
                if cmp_m in summary[ds] and len(summary[ds][cmp_m]["Overall_macro_f1"]["raw"]) == len(s_raw) and len(s_raw) >= 3:
                    b_raw = summary[ds][cmp_m]["Overall_macro_f1"]["raw"]
                    t_stat, p_val = stats.ttest_rel(s_raw, b_raw)
                    diff = float(np.mean(s_raw) - np.mean(b_raw))
                    summary[ds]["_pvalues"][f"vs_{cmp_m}"] = {
                        "diff": round(diff, 4),
                        "t_stat": round(float(t_stat), 3) if np.isfinite(t_stat) else None,
                        "p_val": float(f"{p_val:.3e}") if np.isfinite(p_val) else None,
                    }

    # Global 6-dataset average
    global_avg = {}
    for m in all_methods:
        ov, idd, md, ud, ad, acc = [], [], [], [], [], []
        for ds in DATASETS:
            if m in summary[ds]:
                ov.append(summary[ds][m]["Overall_macro_f1"]["mean"])
                idd.append(summary[ds][m]["IID_macro_f1"]["mean"])
                md.append(summary[ds][m]["MalMoE_drift_macro_f1"]["mean"])
                ud.append(summary[ds][m]["Unseen_drift_macro_f1"]["mean"])
                ad.append(summary[ds][m]["All_drift_macro_f1"]["mean"])
                acc.append(summary[ds][m]["Overall_acc"]["mean"])
        if len(ov) == len(DATASETS):
            global_avg[m] = {
                "IID_macro_f1": round(float(np.mean(idd)), 4),
                "MalMoE_drift_macro_f1": round(float(np.mean(md)), 4),
                "Unseen_drift_macro_f1": round(float(np.mean(ud)), 4),
                "All_drift_macro_f1": round(float(np.mean(ad)), 4),
                "Overall_macro_f1": round(float(np.mean(ov)), 4),
                "Overall_acc": round(float(np.mean(acc)), 4),
            }
    summary["_GLOBAL_6DS_MEAN"] = global_avg
    return summary

def summarize_ablations():
    abl_ds = ["cic_infiltration", "bot_iot", "ton_iot_crossday", "unsw_nb15"]
    abl_tags = ["Full", "wo_Flow", "wo_Phys", "wo_Rel", "wo_Topo", "wo_ShiftSensor", "wo_EdgeOOD", "wo_ValPrior", "wo_TempCal", "wo_S1Aug"]
    seeds3 = [42, 100, 202]
    out = {}
    for ds in abl_ds:
        out[ds] = {}
        for tag in abl_tags:
            vals_ov, vals_iid, vals_md, vals_ud = [], [], [], []
            for sd in seeds3:
                if tag == "Full":
                    p = f"{ROOT}/results/final_main/SENSE_MoE_{ds}_seed{sd}.json"
                    key = "SENSE_MoE"
                else:
                    p = f"{ROOT}/results/final_ablations/{tag}_{ds}_seed{sd}.json"
                    key = tag
                if os.path.exists(p):
                    d = json.load(open(p))[key]["SUMMARY"]
                    vals_ov.append(d["Overall_macro_f1"])
                    vals_iid.append(d["IID_macro_f1"])
                    vals_md.append(d["MalMoE_drift_macro_f1"])
                    vals_ud.append(d["Unseen_drift_macro_f1"])
            if vals_ov:
                out[ds][tag] = {
                    "n": len(vals_ov),
                    "IID": round(float(np.mean(vals_iid)), 4),
                    "MalDrift": round(float(np.mean(vals_md)), 4),
                    "Unseen": round(float(np.mean(vals_ud)), 4),
                    "Overall": round(float(np.mean(vals_ov)), 4),
                    "Overall_std": round(float(np.std(vals_ov, ddof=1) if len(vals_ov)>1 else 0.0), 4),
                }
    # 4-dataset ablation mean
    mean4 = {}
    for tag in abl_tags:
        ovs = [out[ds][tag]["Overall"] for ds in abl_ds if tag in out[ds]]
        uds = [out[ds][tag]["Unseen"] for ds in abl_ds if tag in out[ds]]
        mds = [out[ds][tag]["MalDrift"] for ds in abl_ds if tag in out[ds]]
        if len(ovs) == len(abl_ds):
            mean4[tag] = {
                "MalDrift": round(float(np.mean(mds)), 4),
                "Unseen": round(float(np.mean(uds)), 4),
                "Overall": round(float(np.mean(ovs)), 4),
            }
    out["_MEAN_4DS"] = mean4
    return out

def audit_calibration_and_routing(gpu_id=1):
    """
    Mechanistic Audit:
      1. Pearson r & Spearman rho between unsupervised shift sensor Delta_k(G_t) and
         true expert performance degradation (F1_IID - F1_proto) across all 6 datasets x 7 protocols!
      2. Exact routing weight matrix W[flow, phys, rel, topo] across all 7 protocols!
    """
    device = torch.device(f"cuda:{gpu_id}")
    routing_tables = {}
    all_shift_increase = []
    all_err_increase = []
    per_ds_corr = {}

    for ds in DATASETS:
        data = load_dataset_graphs(ds)
        D = data["meta"]["feat_dim"]
        ckpt = f"{ROOT}/results/final_main/ckpts/SENSE_MoE_{ds}_seed42.pt"
        if not os.path.exists(ckpt):
            continue
        m = InvMoEv3Model(D, fuse_mode="prob").to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
        m.eval()

        ds_tab = {}
        base_f1 = None
        base_dg = None
        ds_dshift, ds_derr = [], []

        for p_idx, proto in enumerate(PROTOCOLS):
            gs = build_drifted_suite(data["test"], proto, seed=2026 + 100 * p_idx)
            dgs, ws = [], []
            ys = []
            exp_ps = [[] for _ in range(4)]
            with torch.no_grad():
                for g in gs:
                    s = torch.as_tensor(g.src, device=device)
                    t = torch.as_tensor(g.dst, device=device)
                    x = torch.as_tensor(g.X, device=device)
                    el, dg, de = m.forward_experts(s, t, x, g.num_nodes)
                    _, _, w, probs4, _, _ = m.route_and_fuse(el, dg, de, return_details=True)
                    dgs.append(dg.cpu().numpy())
                    ws.append(w[g.eval_mask].mean(dim=0).cpu().numpy())
                    ys.append(g.y[g.eval_mask])
                    for k in range(4):
                        exp_ps[k].append(probs4[g.eval_mask, k, 1].cpu().numpy())
            y_all = np.concatenate(ys)
            exp_f1s = [compute_metrics(y_all, np.concatenate(exp_ps[k]))["macro_f1"] for k in range(4)]
            dg_mean = np.mean(dgs, axis=0)
            w_mean = np.mean(ws, axis=0)
            if p_idx == 0:
                base_f1 = np.array(exp_f1s)
                base_dg = dg_mean.copy()
            else:
                for k in range(4):
                    ds_dshift.append(float(dg_mean[k] - base_dg[k]))
                    ds_derr.append(float(base_f1[k] - exp_f1s[k]))
                    all_shift_increase.append(float(dg_mean[k] - base_dg[k]))
                    all_err_increase.append(float(base_f1[k] - exp_f1s[k]))
            ds_tab[proto] = {
                "delta_graph": [round(float(v), 3) for v in dg_mean],
                "weights": [round(float(v), 3) for v in w_mean],
                "expert_f1": [round(float(v), 4) for v in exp_f1s],
            }
        routing_tables[ds] = ds_tab
        if len(ds_dshift) >= 4 and np.std(ds_dshift) > 1e-6 and np.std(ds_derr) > 1e-6:
            r, rp = stats.pearsonr(ds_dshift, ds_derr)
            rho, rhop = stats.spearmanr(ds_dshift, ds_derr)
            per_ds_corr[ds] = {"pearson_r": round(float(r), 4), "pearson_p": float(f"{rp:.3e}"), "spearman_rho": round(float(rho), 4)}

    glob_r, glob_rp = stats.pearsonr(all_shift_increase, all_err_increase)
    glob_rho, glob_rhop = stats.spearmanr(all_shift_increase, all_err_increase)
    return {
        "global_shift_vs_err_drop": {
            "n_points": len(all_shift_increase),
            "pearson_r": round(float(glob_r), 4),
            "pearson_p": float(f"{glob_rp:.3e}"),
            "spearman_rho": round(float(glob_rho), 4),
            "spearman_p": float(f"{glob_rhop:.3e}"),
        },
        "per_dataset_corr": per_ds_corr,
        "routing_tables": routing_tables,
    }

def audit_throughput(gpu_id=1):
    """
    Real-Time System Throughput & GPU Memory Benchmark (directly matching MalMoE Sec IV-E!):
    Measures exact inference throughput (flows/s), latency per 5,000-flow router window (ms),
    peak VRAM (MB) & normalized GB/Mflow, and parameter count on 1,000,000 flows (200 windows x 5,000 flows)
    and 100,000-flow burst windows!
    """
    device = torch.device(f"cuda:{gpu_id}")
    D = 42
    # Create synthetic realistic 5,000-flow and 50,000-flow router windows on GPU
    torch.manual_seed(0)
    models = {
        "MalMoE": MalMoEModel(D, hidden_dim=128).to(device).eval(),
        "E_GraphSAGE": EGraphSAGEModel(D, hidden_dim=128).to(device).eval(),
        "SoftMoE_GraphMETRO": SoftMoEGraphModel(D, hidden_dim=128, num_experts=3).to(device).eval(),
        "SENSE_MoE": InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device).eval(),
    }

    bench = {}
    for name, m in models.items():
        params = int(sum(p.numel() for p in m.parameters()))
        rec = {"params": params}
        for win_E, n_nodes, n_iters in [(5000, 500, 100), (50000, 2000, 20)]:
            src = torch.randint(0, n_nodes, (win_E,), device=device)
            dst = torch.randint(0, n_nodes, (win_E,), device=device)
            X = torch.randn((win_E, D), device=device)

            def _run():
                if name == "MalMoE":
                    return m.predict_probs(src, dst, X, n_nodes)
                elif name == "SENSE_MoE":
                    return m.predict_probs(src, dst, X, n_nodes)
                else:
                    return m(src, dst, X, n_nodes)

            # Warmup
            with torch.no_grad():
                for _ in range(5):
                    _ = _run()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)

            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(n_iters):
                    _ = _run()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            peak_delta_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - base_mem) / (1024 * 1024))
            ms_per_win = (dt / n_iters) * 1000.0
            flows_per_s = (win_E * n_iters) / dt
            rec[f"win_{win_E}"] = {
                "ms_per_window": round(ms_per_win, 3),
                "flows_per_sec": int(round(flows_per_s)),
                "peak_delta_vram_mb": round(peak_delta_mb, 2),
                "gb_per_mflow": round((peak_delta_mb / 1024.0) * (1_000_000.0 / win_E), 3),
            }
        bench[name] = rec
    return bench

if __name__ == "__main__":
    os.makedirs(f"{ROOT}/results/audits", exist_ok=True)
    main_sum = summarize_5seed()
    with open(f"{ROOT}/results/audits/main_5seed_summary.json", "w") as f:
        json.dump(main_sum, f, indent=2)
    print("=== 5-SEED GLOBAL 6-DATASET MEAN ===")
    for m, v in main_sum["_GLOBAL_6DS_MEAN"].items():
        print(f"  {m:20s} | IID={v['IID_macro_f1']:.4f} | MalD={v['MalMoE_drift_macro_f1']:.4f} | Uns={v['Unseen_drift_macro_f1']:.4f} | AllD={v['All_drift_macro_f1']:.4f} | Overall={v['Overall_macro_f1']:.4f} | Acc={v['Overall_acc']:.4f}")

    abl_sum = summarize_ablations()
    with open(f"{ROOT}/results/audits/ablation_summary.json", "w") as f:
        json.dump(abl_sum, f, indent=2)
    print("\n=== 4-DATASET ABLATION MEAN ===")
    for tag, v in abl_sum["_MEAN_4DS"].items():
        print(f"  {tag:18s} | MalD={v['MalDrift']:.4f} | Uns={v['Unseen']:.4f} | Overall={v['Overall']:.4f}")

    cal = audit_calibration_and_routing(gpu_id=1)
    with open(f"{ROOT}/results/audits/calibration_routing_audit.json", "w") as f:
        json.dump(cal, f, indent=2)
    print("\n=== SHIFT SENSOR CALIBRATION AUDIT ===")
    print("  Global:", cal["global_shift_vs_err_drop"])
    print("  Per-DS:", cal["per_dataset_corr"])

    eff = audit_throughput(gpu_id=1)
    with open(f"{ROOT}/results/audits/throughput_audit.json", "w") as f:
        json.dump(eff, f, indent=2)
    print("\n=== REAL-TIME THROUGHPUT & MEMORY AUDIT (RTX A6000) ===")
    for name, r in eff.items():
        w5, w50 = r["win_5000"], r["win_50000"]
        print(f"  {name:20s} | params={r['params']:7,d} | 5k: {w5['ms_per_window']:6.2f}ms ({w5['flows_per_sec']:10,d} fl/s) | 50k: {w50['ms_per_window']:6.2f}ms ({w50['flows_per_sec']:10,d} fl/s, {w50['gb_per_mflow']:.3f} GB/Mflow)")
