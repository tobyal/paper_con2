"""
Master 3-seed Aggregation & Analysis Script for Experiment 8:
Real-World Natural Graph Drift Evaluation (UGR'16 & LITNET-2020).
"""
import os, json, math
from collections import defaultdict
import numpy as np

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp8_realworld_temporal"
SEEDS = [42, 100, 202]
METHODS = [
    "MalMoE", "ResMLP_AllFeats",
    "Calibrated_Uniform_Fusion", "Evidence_MLP_Router",
    "Calibrated_Shift_Only", "SENSE_MoE", "Oracle_Router",
]
SENSE_ROUTERS = [
    "Calibrated_Uniform_Fusion", "Evidence_MLP_Router",
    "Calibrated_Shift_Only", "SENSE_MoE", "Oracle_Router",
]
EXPERTS = ["Flow", "Phys", "Rel", "Topo"]


def ms(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals, ddof=0))


def fmt(mean, std, digits=4):
    if mean is None:
        return "N/A"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def summarize_part_a(ds_name, series):
    by_split = defaultdict(list)
    by_group = defaultdict(list)
    for row in series:
        by_split[row["split"]].append(row)
        if "ugr16" in ds_name:
            # Group by calendar day + split
            grp = f"{row['split']}:{row['start_utc'][:10]}"
        else:
            # Group by chronological operational date + split
            grp = f"{row['split']}:{row['start_utc'][:13]}h"
        by_group[grp].append(row)

    def _agg_rows(rows):
        dgs = np.array([r["delta_graph"] for r in rows], dtype=np.float64)
        return {
            "n_wins": len(rows),
            "start_utc": rows[0]["start_utc"],
            "end_utc": rows[-1]["start_utc"],
            "total_flows": int(sum(r["n_flows"] for r in rows)),
            "total_mal": int(sum(r["n_mal"] for r in rows)),
            "mean_flows": round(float(np.mean([r["n_flows"] for r in rows])), 1),
            "std_flows": round(float(np.std([r["n_flows"] for r in rows])), 1),
            "mean_nodes": round(float(np.mean([r["n_nodes"] for r in rows])), 1),
            "mean_bpp": round(float(np.mean([r["mean_bytes_per_pkt"] for r in rows])), 1),
            "mean_mal_rate": round(float(np.mean([r["mal_rate"] for r in rows])), 5),
            "mean_dg": [round(float(x), 4) for x in dgs.mean(axis=0)],
            "mean_dmax": round(float(np.mean([r["delta_max"] for r in rows])), 4),
            "p90_dmax": round(float(np.percentile([r["delta_max"] for r in rows], 90)), 4),
            "max_dmax": round(float(np.max([r["delta_max"] for r in rows])), 4),
        }

    return {
        "by_split": {sp: _agg_rows(by_split[sp]) for sp in ["train", "val", "test"] if sp in by_split},
        "by_period": {g: _agg_rows(by_group[g]) for g in sorted(by_group.keys())},
    }


def analyze_dataset(ds_name):
    runs = {}
    for s in SEEDS:
        p = f"{OUT_DIR}/exp8_{ds_name}_seed{s}.json"
        if os.path.exists(p):
            with open(p) as f:
                runs[s] = json.load(f)
    if not runs:
        print(f"[{ds_name}] No seed JSONs found yet.")
        return None

    avail_seeds = sorted(runs.keys())
    print("=" * 95)
    print(f"DATASET: {ds_name} | Seeds available: {avail_seeds}")
    print("=" * 95)

    # Part A
    part_a = None
    if 42 in runs and runs[42].get("part_a_drift_series"):
        part_a = summarize_part_a(ds_name, runs[42]["part_a_drift_series"])
        print("\n--- PART A: Natural Graph Drift Observation ---")
        print(f"{'Split':8s} | {'Wins':>4s} | {'Flows/30s':>11s} | {'Nodes/30s':>9s} | {'BPP':>7s} | {'Mal%':>7s} | {'Mean dG [F,P,R,T]':>29s} | {'dMax(mean/p90/max)':>20s}")
        for sp, r in part_a["by_split"].items():
            dg_s = "[" + ",".join(f"{x:.2f}" for x in r["mean_dg"]) + "]"
            print(f"{sp:8s} | {r['n_wins']:4d} | {r['mean_flows']:11.1f} | {r['mean_nodes']:9.1f} | {r['mean_bpp']:7.1f} | {100*r['mean_mal_rate']:6.2f}% | {dg_s:>29s} | {r['mean_dmax']:.2f}/{r['p90_dmax']:.2f}/{r['max_dmax']:.2f}")
        print("\n  Chronological Period Breakdown:")
        for grp, r in part_a["by_period"].items():
            dg_s = "[" + ",".join(f"{x:.2f}" for x in r["mean_dg"]) + "]"
            print(f"  {grp:24s} | w={r['n_wins']:3d} | flows={r['mean_flows']:8.0f} | nodes={r['mean_nodes']:7.0f} | BPP={r['mean_bpp']:6.1f} | mal={100*r['mean_mal_rate']:5.2f}% | dG={dg_s} | dMax={r['mean_dmax']:.2f}")

    # Part B Overall
    print("\n--- PART B: Overall Natural Test Performance (3-seed mean ± std) ---")
    overall_agg = {}
    print(f"{'Method':26s} | {'Macro-F1':>16s} | {'Mal-F1':>16s} | {'PR-AUC':>16s} | {'FPR':>16s} | {'DisAcc':>15s} | {'WCorr':>15s}")
    for m in METHODS:
        d = {}
        for k in ["macro_f1", "mal_f1", "pr_auc", "roc_auc", "fpr", "tpr", "acc", "disagree_frac", "disagree_acc", "disagree_w_correct"]:
            vals = [runs[s]["part_b_overall"][m].get(k) for s in avail_seeds]
            mu, sd = ms(vals)
            d[k] = {"mean": mu, "std": sd, "seeds": vals}
        overall_agg[m] = d
        print(
            f"{m:26s} | {fmt(d['macro_f1']['mean'], d['macro_f1']['std']):>16s} | "
            f"{fmt(d['mal_f1']['mean'], d['mal_f1']['std']):>16s} | "
            f"{fmt(d['pr_auc']['mean'], d['pr_auc']['std']):>16s} | "
            f"{fmt(d['fpr']['mean'], d['fpr']['std']):>16s} | "
            f"{fmt(d['disagree_acc']['mean'], d['disagree_acc']['std']):>15s} | "
            f"{fmt(d['disagree_w_correct']['mean'], d['disagree_w_correct']['std']):>15s}"
        )

    # Individual Experts
    exp_agg = {}
    print("\n  Individual Calibrated Experts (Overall Test):")
    for ek in EXPERTS:
        d = {}
        for k in ["macro_f1", "mal_f1", "pr_auc", "fpr"]:
            vals = [runs[s]["part_b_individual_experts"][ek].get(k) for s in avail_seeds]
            mu, sd = ms(vals)
            d[k] = {"mean": mu, "std": sd}
        exp_agg[ek] = d
        print(f"    {ek:6s} | MacroF1={fmt(d['macro_f1']['mean'], d['macro_f1']['std'])} | MalF1={fmt(d['mal_f1']['mean'], d['mal_f1']['std'])} | PRAUC={fmt(d['pr_auc']['mean'], d['pr_auc']['std'])} | FPR={fmt(d['fpr']['mean'], d['fpr']['std'])}")

    # Paired differences on Overall Macro-F1
    pairs = [
        ("SENSE_MoE", "MalMoE"),
        ("SENSE_MoE", "ResMLP_AllFeats"),
        ("SENSE_MoE", "Calibrated_Uniform_Fusion"),
        ("SENSE_MoE", "Evidence_MLP_Router"),
        ("SENSE_MoE", "Calibrated_Shift_Only"),
        ("Calibrated_Shift_Only", "Calibrated_Uniform_Fusion"),
        ("Calibrated_Shift_Only", "Evidence_MLP_Router"),
        ("Evidence_MLP_Router", "Calibrated_Uniform_Fusion"),
    ]
    paired_overall = {}
    print("\n  Paired Differences on Overall Macro-F1 (A - B, in F1 points):")
    for a, b in pairs:
        diffs = [100.0 * (runs[s]["part_b_overall"][a]["macro_f1"] - runs[s]["part_b_overall"][b]["macro_f1"]) for s in avail_seeds]
        mu, sd = ms(diffs)
        wins = sum(1 for x in diffs if x > 1e-6)
        losses = sum(1 for x in diffs if x < -1e-6)
        paired_overall[f"{a}_vs_{b}"] = {"mean_pts": round(mu, 3), "std_pts": round(sd, 3), "seeds_pts": [round(x, 3) for x in diffs], "W_L": [wins, losses]}
        print(f"    {a:25s} - {b:25s}: {mu:+7.3f} ± {sd:.3f} pts | W/L={wins}/{losses} | per-seed={[round(x,2) for x in diffs]}")

    # Part B Time Blocks
    print("\n--- PART B: Pre-Defined Chronological Time Blocks (Macro-F1, 3-seed mean ± std) ---")
    blocks = sorted(runs[avail_seeds[0]]["part_b_time_blocks"].keys())
    blocks_agg = {}
    for blk in blocks:
        b0 = runs[avail_seeds[0]]["part_b_time_blocks"][blk]
        sup = b0["sufficient_support"]
        b_dict = {
            "n_wins": b0["n_wins"], "n_flows": b0["n_flows"],
            "n_mal": b0["n_mal"], "n_ben": b0["n_ben"], "sufficient_support": sup,
            "methods": {},
        }
        for m in METHODS:
            md = {}
            for k in ["macro_f1", "mal_f1", "pr_auc", "fpr"]:
                vals = [runs[s]["part_b_time_blocks"][blk]["methods"][m].get(k) for s in avail_seeds]
                mu, sd = ms(vals)
                md[k] = {"mean": mu, "std": sd}
            b_dict["methods"][m] = md
        blocks_agg[blk] = b_dict
        tag = "OK" if sup else "LOW-SUP"
        row_s = " | ".join(f"{m[:7]}={b_dict['methods'][m]['macro_f1']['mean']:.4f}" for m in METHODS)
        print(f"  {blk:28s} [{tag:7s}] w={b0['n_wins']:2d} mal={b0['n_mal']:7d} | {row_s}")

    # Part C Drift Buckets (both valbundle and trainval)
    buckets_agg = {}
    for bkey in ["part_c_drift_buckets_valbundle", "part_c_drift_buckets_trainval"]:
        print(f"\n--- PART C: Routing Robustness by Natural Drift Bucket ({bkey}) ---")
        th = runs[avail_seeds[0]][bkey]["thresholds_low_high"]
        print(f"  Thresholds (strictly Train/Val, no Test leakage): Low < {th[0]:.4f} <= Med < {th[1]:.4f} <= High")
        b_out = {"thresholds_low_high": th, "buckets": {}}
        for bname in ["Low", "Med", "High"]:
            b0 = runs[avail_seeds[0]][bkey]["buckets"][bname]
            if b0.get("n_wins", 0) == 0:
                print(f"  [{bname:4s}] 0 windows")
                b_out["buckets"][bname] = {"n_wins": 0, "n_flows": 0}
                continue
            print(f"  [{bname:4s}] wins={b0['n_wins']:3d}, flows={b0['n_flows']:10,d}, mal={b0['n_mal']:8,d} ({100*b0['n_mal']/max(b0['n_flows'],1):.2f}%)")
            md_all = {}
            for m in METHODS:
                md = {}
                for k in ["macro_f1", "mal_f1", "pr_auc", "fpr", "oracle_gap_f1", "disagree_frac", "disagree_acc", "disagree_w_correct"]:
                    vals = [runs[s][bkey]["buckets"][bname]["methods"][m].get(k) for s in avail_seeds]
                    mu, sd = ms(vals)
                    md[k] = {"mean": mu, "std": sd}
                if m in SENSE_ROUTERS:
                    ws = np.array([runs[s][bkey]["buckets"][bname]["methods"][m]["mean_weights"] for s in avail_seeds])
                    md["mean_weights"] = [round(float(x), 4) for x in ws.mean(axis=0)]
                md_all[m] = md
                w_str = f" W={md['mean_weights']}" if m in SENSE_ROUTERS else ""
                print(
                    f"    {m:26s} | F1={fmt(md['macro_f1']['mean'], md['macro_f1']['std'])} | "
                    f"OracGap={fmt(md['oracle_gap_f1']['mean'], md['oracle_gap_f1']['std'])} | "
                    f"DisAcc={fmt(md['disagree_acc']['mean'], md['disagree_acc']['std'])} | "
                    f"WCorr={fmt(md['disagree_w_correct']['mean'], md['disagree_w_correct']['std'])}{w_str}"
                )
            b_out["buckets"][bname] = {
                "n_wins": b0["n_wins"], "n_flows": b0["n_flows"], "n_mal": b0["n_mal"],
                "methods": md_all,
            }
        buckets_agg[bkey] = b_out

    return {
        "dataset": ds_name,
        "seeds": avail_seeds,
        "part_a": part_a,
        "part_b_overall": overall_agg,
        "part_b_individual_experts": exp_agg,
        "paired_overall_f1_pts": paired_overall,
        "part_b_time_blocks": blocks_agg,
        "part_c_buckets": buckets_agg,
    }


def main():
    summary = {}
    for ds in ["ugr16_realworld", "litnet2020_realworld"]:
        res = analyze_dataset(ds)
        if res is not None:
            summary[ds] = res
    out_p = f"{OUT_DIR}/exp8_summary_3seed.json"
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved 3-seed master summary to {out_p}")


if __name__ == "__main__":
    main()

