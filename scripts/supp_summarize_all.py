"""
Master aggregation script for Supplementary Experiments 1-6.
Computes exact mean +/- std, paired t-tests, before/after comparisons,
per-protocol P0-P6 + IndepBG breakdowns, and saves a consolidated JSON summary.
"""
import os, sys, json, glob
import numpy as np
from scipy import stats

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
SUPP = f"{ROOT}/results/supplementary"
ALL_DS = ["unsw_nb15", "ton_iot", "cic_ids2018", "bot_iot_strict", "cic_infiltration", "ton_iot_crossday"]
KEY3 = ["bot_iot_strict", "cic_infiltration", "ton_iot_crossday"]
SEEDS3 = [42, 100, 202]
SEEDS5 = [42, 100, 202, 303, 404]

def fmt(vals):
    if not vals:
        return "N/A"
    a = np.array(vals, dtype=np.float64)
    if len(a) == 1:
        return f"{a[0]:.4f}"
    return f"{a.mean():.4f} +/- {a.std(ddof=1):.4f}"

def paired_p(a, b):
    if len(a) < 2 or len(a) != len(b):
        return None
    diff = np.array(a) - np.array(b)
    if np.allclose(diff, 0.0):
        return 1.0
    _, p = stats.ttest_rel(a, b)
    return float(p)

def summarize_exp1():
    print("\n" + "="*80)
    print("EXPERIMENT 1: DATA LEAKAGE AUDIT, BOT-IOT-STRICT & INDEPENDENT-BG P5/P6")
    print("="*80)
    with open(f"{SUPP}/exp1_audit/data_leakage_audit_original.json") as f:
        orig_audit = json.load(f)
    with open(f"{SUPP}/exp1_audit/bot_iot_strict_audit.json") as f:
        strict_audit = json.load(f)

    print("\n--- 1A. Dataset Leakage & Timestamp Audit ---")
    print(f"{'Dataset':18s} | {'GlobalChrono':12s} | {'ExactDup(TeInTr)':16s} | {'FeatDup(TeBenInTr)':18s} | {'FeatDup(TeMalInTr)':18s} | {'Train/Val/Test Flows'}")
    for ds in ["unsw_nb15", "ton_iot", "cic_ids2018", "bot_iot", "cic_infiltration", "ton_iot_crossday"]:
        a = orig_audit[ds]
        ex = a["exact_row_dup_with_ts"]["test_in_train_pct"]
        fb = a["feature_row_dup_no_ts"]["test_benign_in_train_pct"]
        fm = a["feature_row_dup_no_ts"]["test_mal_in_train_pct"]
        sp = a["splits"]
        print(f"{ds:18s} | {str(a['global_strict_chrono']):12s} | {ex:15.3f}% | {fb:17.3f}% | {fm:17.3f}% | {sp['train']['n_flows']}/{sp['val']['n_flows']}/{sp['test']['n_flows']}")
    sa = strict_audit["audit"]
    sp = sa["splits"]
    print(f"{'bot_iot_strict':18s} | {str(sa['global_strict_chrono']):12s} | {sa['exact_row_dup_with_ts']['test_in_train_pct']:15.3f}% | {sa['feature_row_dup_no_ts']['test_benign_in_train_pct']:17.3f}% | {sa['feature_row_dup_no_ts']['test_mal_in_train_pct']:17.3f}% | {sp['train']['n_flows']}/{sp['val']['n_flows']}/{sp['test']['n_flows']}")

    print("\n--- 1B. ToN-IoT-CrossDay Exact UTC Boundaries & Attack Isolation ---")
    tc = orig_audit["ton_iot_crossday"]["splits"]
    for spn in ["train", "val", "test"]:
        s = tc[spn]
        print(f"  {spn:5s}: {s['min_utc']} .. {s['max_utc']} | n={s['n_flows']} | attacks={s['attacks']}")

    print("\n--- 1C. BoT-IoT-Strict (5 seeds: 42,100,202,303,404) vs Original BoT-IoT ---")
    models = ["SENSE_MoE", "MalMoE", "SoftMoE_GraphMETRO", "AVG_DEG_AUG", "E_GraphSAGE", "NetBeacon_RF", "NetVigil_Unsup"]
    runs = []
    for sd in SEEDS5:
        p = f"{SUPP}/exp1_audit/bot_iot_strict_seed{sd}.json"
        if os.path.exists(p):
            with open(p) as f:
                runs.append(json.load(f))
    print(f"Loaded {len(runs)}/5 bot_iot_strict seeds.")
    print(f"{'Model':20s} | {'IID':17s} | {'MalMoE-Drift':17s} | {'Unseen-Orig':17s} | {'Unseen-IndepBG':17s} | {'Overall-Orig':17s} | {'Overall-IndepBG':17s}")
    sense_ov_orig = [r["SENSE_MoE"]["SUMMARY"]["Overall_orig_macro_f1"] for r in runs]
    sense_ov_ind = [r["SENSE_MoE"]["SUMMARY"]["Overall_indep_macro_f1"] for r in runs]
    for m in models:
        iid = [r[m]["SUMMARY"]["IID_macro_f1"] for r in runs]
        mal = [r[m]["SUMMARY"]["MalMoE_drift_macro_f1"] for r in runs]
        uo = [r[m]["SUMMARY"]["Unseen_orig_macro_f1"] for r in runs]
        ui = [r[m]["SUMMARY"]["Unseen_indep_macro_f1"] for r in runs]
        oo = [r[m]["SUMMARY"]["Overall_orig_macro_f1"] for r in runs]
        oi = [r[m]["SUMMARY"]["Overall_indep_macro_f1"] for r in runs]
        p_o = paired_p(sense_ov_orig, oo)
        p_i = paired_p(sense_ov_ind, oi)
        pstr = "" if m == "SENSE_MoE" else f" (p_orig={p_o:.2e}, p_ind={p_i:.2e})"
        print(f"{m:20s} | {fmt(iid):17s} | {fmt(mal):17s} | {fmt(uo):17s} | {fmt(ui):17s} | {fmt(oo):17s} | {fmt(oi):17s}{pstr}")

    print("\n--- 1D. Independent-BG (P5_IndepBG / P6_IndepBG) vs Original (P5 / P6) Across All 6 Datasets (3 seeds) ---")
    with open(f"{SUPP}/exp1_audit/indepbg_5ds_3seed.json") as f:
        ind5 = json.load(f)
    print(f"{'Dataset':18s} | {'SENSE P5(O/I)':17s} | {'MalMoE P5(O/I)':17s} | {'SENSE P6(O/I)':17s} | {'MalMoE P6(O/I)':17s} | {'SENSE OvInd':11s} | {'MalMoE OvInd':12s}")
    for ds in ALL_DS:
        if ds == "bot_iot_strict":
            s_p5o = [runs[i]["SENSE_MoE"]["P5_Unseen_ScaleUp"]["macro_f1"] for i in range(3)]
            s_p5i = [runs[i]["SENSE_MoE"]["P5_IndepBG"]["macro_f1"] for i in range(3)]
            s_p6o = [runs[i]["SENSE_MoE"]["P6_Unseen_Compound"]["macro_f1"] for i in range(3)]
            s_p6i = [runs[i]["SENSE_MoE"]["P6_IndepBG"]["macro_f1"] for i in range(3)]
            s_oi  = [runs[i]["SENSE_MoE"]["SUMMARY"]["Overall_indep_macro_f1"] for i in range(3)]
            m_p5o = [runs[i]["MalMoE"]["P5_Unseen_ScaleUp"]["macro_f1"] for i in range(3)]
            m_p5i = [runs[i]["MalMoE"]["P5_IndepBG"]["macro_f1"] for i in range(3)]
            m_p6o = [runs[i]["MalMoE"]["P6_Unseen_Compound"]["macro_f1"] for i in range(3)]
            m_p6i = [runs[i]["MalMoE"]["P6_IndepBG"]["macro_f1"] for i in range(3)]
            m_oi  = [runs[i]["MalMoE"]["SUMMARY"]["Overall_indep_macro_f1"] for i in range(3)]
        else:
            s_p5o = [ind5[ds][f"seed{sd}"]["SENSE_MoE"]["P5_Unseen_ScaleUp"]["macro_f1"] for sd in SEEDS3]
            s_p5i = [ind5[ds][f"seed{sd}"]["SENSE_MoE"]["P5_IndepBG"]["macro_f1"] for sd in SEEDS3]
            s_p6o = [ind5[ds][f"seed{sd}"]["SENSE_MoE"]["P6_Unseen_Compound"]["macro_f1"] for sd in SEEDS3]
            s_p6i = [ind5[ds][f"seed{sd}"]["SENSE_MoE"]["P6_IndepBG"]["macro_f1"] for sd in SEEDS3]
            s_oi  = [ind5[ds][f"seed{sd}"]["SENSE_MoE"]["SUMMARY"]["Overall_indep_macro_f1"] for sd in SEEDS3]
            m_p5o = [ind5[ds][f"seed{sd}"]["MalMoE"]["P5_Unseen_ScaleUp"]["macro_f1"] for sd in SEEDS3]
            m_p5i = [ind5[ds][f"seed{sd}"]["MalMoE"]["P5_IndepBG"]["macro_f1"] for sd in SEEDS3]
            m_p6o = [ind5[ds][f"seed{sd}"]["MalMoE"]["P6_Unseen_Compound"]["macro_f1"] for sd in SEEDS3]
            m_p6i = [ind5[ds][f"seed{sd}"]["MalMoE"]["P6_IndepBG"]["macro_f1"] for sd in SEEDS3]
            m_oi  = [ind5[ds][f"seed{sd}"]["MalMoE"]["SUMMARY"]["Overall_indep_macro_f1"] for sd in SEEDS3]
        print(f"{ds:18s} | {np.mean(s_p5o):.4f} / {np.mean(s_p5i):.4f}  | {np.mean(m_p5o):.4f} / {np.mean(m_p5i):.4f}  | {np.mean(s_p6o):.4f} / {np.mean(s_p6i):.4f}  | {np.mean(m_p6o):.4f} / {np.mean(m_p6i):.4f}  | {np.mean(s_oi):11.4f} | {np.mean(m_oi):12.4f}")

def summarize_exp2():
    print("\n" + "="*80)
    print("EXPERIMENT 2: FIXED-EXPERT 7-WAY ROUTING COMPARISON (6 DATASETS x 3 SEEDS)")
    print("="*80)
    routers = ["Uniform_Fusion", "Best_Val_Expert", "MLP_Hard_Gate", "MLP_Soft_Gate", "Shift_Only_Router", "SENSE_Router", "Oracle_UpperBound"]
    for metric_name, mkey in [("Overall-Orig (P0-P6)", "Overall_orig_macro_f1"), ("Unseen-Orig (P4-P6)", "Unseen_orig_macro_f1"), ("Overall-IndepBG", "Overall_indep_macro_f1"), ("Unseen-IndepBG", "Unseen_indep_macro_f1")]:
        print(f"\n--- 2. {metric_name} ---")
        hdr = f"{'Router':18s} | " + " | ".join(f"{ds[:10]:10s}" for ds in ALL_DS) + " |  6-DS Mean"
        print(hdr)
        for rt in routers:
            ds_means = []
            cells = []
            for ds in ALL_DS:
                vals = []
                for sd in SEEDS3:
                    p = f"{SUPP}/exp2_routing/exp2_{ds}_seed{sd}.json"
                    if os.path.exists(p):
                        with open(p) as f:
                            vals.append(json.load(f)["routers"][rt]["SUMMARY"][mkey])
                m = float(np.mean(vals)) if vals else float("nan")
                ds_means.append(m)
                cells.append(f"{m:10.4f}")
            print(f"{rt:18s} | " + " | ".join(cells) + f" | {np.nanmean(ds_means):10.4f}")

def summarize_exp3():
    print("\n" + "="*80)
    print("EXPERIMENT 3: EXPERT COMBINATION & MODEL SIMPLIFICATION (2E vs 3E vs 4E)")
    print("="*80)
    tags = ["SENSE_2E_RelTopo", "SENSE_3E_FlowRelTopo", "SENSE_4E_Full"]
    for metric_name, mkey in [("Overall-Orig", "Overall_orig_macro_f1"), ("Overall-IndepBG", "Overall_indep_macro_f1")]:
        print(f"\n--- 3. {metric_name} ---")
        hdr = f"{'Model':22s} | {'Params':8s} | " + " | ".join(f"{ds[:10]:10s}" for ds in ALL_DS) + " | Mean(avail)"
        print(hdr)
        for tg in tags:
            ds_means, cells, params = [], [], []
            for ds in ALL_DS:
                vals = []
                for sd in SEEDS3:
                    p = f"{SUPP}/exp3_experts/exp3_{ds}_seed{sd}.json"
                    if os.path.exists(p):
                        with open(p) as f:
                            d = json.load(f)
                        if tg in d:
                            vals.append(d[tg]["SUMMARY"][mkey])
                            params.append(d[tg]["active_params"])
                if vals:
                    ds_means.append(float(np.mean(vals)))
                    cells.append(f"{np.mean(vals):10.4f}")
                else:
                    cells.append(f"{'---':>10s}")
            pstr = f"{int(np.mean(params)):8,d}" if params else "     ---"
            mstr = f"{np.mean(ds_means):10.4f}" if ds_means else "       ---"
            print(f"{tg:22s} | {pstr} | " + " | ".join(cells) + f" | {mstr}")

def summarize_exp4():
    print("\n" + "="*80)
    print("EXPERIMENT 4: DRIFT SENSOR COMPARISON & SEVERITY SWEEP CORRELATIONS (6 DS x 3 SEEDS)")
    print("="*80)
    sensors = ["No_Sensor", "Mean_Distance", "Gaussian_W2", "Standardized_Moment", "Calibrated_Moment"]
    for metric_name, mkey in [("Overall-Orig (P0-P6)", "Overall_orig_macro_f1"), ("Unseen-Orig (P4-P6)", "Unseen_orig_macro_f1"), ("Overall-IndepBG", "Overall_indep_macro_f1")]:
        print(f"\n--- 4A. {metric_name} ---")
        hdr = f"{'Sensor':20s} | " + " | ".join(f"{ds[:10]:10s}" for ds in ALL_DS) + " |  6-DS Mean"
        print(hdr)
        for sn in sensors:
            ds_means, cells = [], []
            for ds in ALL_DS:
                vals = []
                for sd in SEEDS3:
                    p = f"{SUPP}/exp4_sensor/exp4_{ds}_seed{sd}.json"
                    if os.path.exists(p):
                        with open(p) as f:
                            vals.append(json.load(f)["sensor_comparison"][sn]["SUMMARY"][mkey])
                m = float(np.mean(vals)) if vals else float("nan")
                ds_means.append(m)
                cells.append(f"{m:10.4f}")
            print(f"{sn:20s} | " + " | ".join(cells) + f" | {np.nanmean(ds_means):10.4f}")

    print("\n--- 4B. Absolute (Delta vs 1-F1) vs Incremental (Delta-Delta0 vs F1_0-F1) Correlations (3-seed mean) ---")
    print(f"{'Sensor':20s} | {'Abs Pearson r':14s} | {'Abs Spearman':14s} | {'Inc Pearson r':14s} | {'Inc Spearman':14s} | {'Key3 Inc r':11s}")
    for sn in sensors[1:]:
        ar, arho, ir, irho, k3_ir = [], [], [], [], []
        for ds in ALL_DS:
            for sd in SEEDS3:
                p = f"{SUPP}/exp4_sensor/exp4_{ds}_seed{sd}.json"
                if os.path.exists(p):
                    with open(p) as f:
                        c = json.load(f)["correlations"][sn]
                    if not np.isnan(c["abs_pearson_r"]): ar.append(c["abs_pearson_r"])
                    if not np.isnan(c["abs_spearman_rho"]): arho.append(c["abs_spearman_rho"])
                    if not np.isnan(c["inc_pearson_r"]):
                        ir.append(c["inc_pearson_r"])
                        if ds in KEY3: k3_ir.append(c["inc_pearson_r"])
                    if not np.isnan(c["inc_spearman_rho"]): irho.append(c["inc_spearman_rho"])
        print(f"{sn:20s} | {np.mean(ar):14.4f} | {np.mean(arho):14.4f} | {np.mean(ir):14.4f} | {np.mean(irho):14.4f} | {np.mean(k3_ir):11.4f}")

    print("\n--- 4C. Per-Dataset Incremental Pearson r (Delta-Delta0 vs F1_drop) ---")
    for ds in ALL_DS:
        parts = []
        for sn in sensors[1:]:
            vals = []
            for sd in SEEDS3:
                p = f"{SUPP}/exp4_sensor/exp4_{ds}_seed{sd}.json"
                if os.path.exists(p):
                    with open(p) as f:
                        v = json.load(f)["correlations"][sn]["inc_pearson_r"]
                    if not np.isnan(v): vals.append(v)
            parts.append(f"{sn[:8]}={np.mean(vals):+.3f}")
        print(f"  {ds:18s}: " + " | ".join(parts))

def summarize_exp5():
    print("\n" + "="*80)
    print("EXPERIMENT 5: BASELINE FAIRNESS VERIFICATION")
    print("="*80)
    models = ["MalMoE_ParamMatched", "MalMoE_Enhanced", "GraphMETRO_Aligned", "ResMLP_AllFeats", "RF_AllFeats"]
    # Also pull SENSE-MoE from Exp 2 (SENSE_Router == exact locked SENSE-MoE!) for direct apples-to-apples 3-seed comparison
    for metric_name, mkey in [("Overall-Orig (P0-P6)", "Overall_orig_macro_f1"), ("Unseen-Orig (P4-P6)", "Unseen_orig_macro_f1"), ("Overall-IndepBG", "Overall_indep_macro_f1"), ("Unseen-IndepBG", "Unseen_indep_macro_f1")]:
        print(f"\n--- 5. {metric_name} ---")
        hdr = f"{'Model':22s} | " + " | ".join(f"{ds[:10]:10s}" for ds in ALL_DS) + " | Key3 Mean  | Avail Mean"
        print(hdr)
        for m in models + ["SENSE_MoE_Locked"]:
            ds_means, k3_means, cells = [], [], []
            for ds in ALL_DS:
                vals = []
                for sd in SEEDS3:
                    if m == "SENSE_MoE_Locked":
                        p = f"{SUPP}/exp2_routing/exp2_{ds}_seed{sd}.json"
                        if os.path.exists(p):
                            with open(p) as f:
                                vals.append(json.load(f)["routers"]["SENSE_Router"]["SUMMARY"][mkey])
                    else:
                        p = f"{SUPP}/exp5_fairness/exp5_{ds}_seed{sd}.json"
                        if os.path.exists(p):
                            with open(p) as f:
                                d = json.load(f)
                            if m in d:
                                vals.append(d[m]["SUMMARY"][mkey])
                if vals:
                    mv = float(np.mean(vals))
                    ds_means.append(mv)
                    if ds in KEY3: k3_means.append(mv)
                    cells.append(f"{mv:10.4f}")
                else:
                    cells.append(f"{'---':>10s}")
            print(f"{m:22s} | " + " | ".join(cells) + f" | {np.mean(k3_means):10.4f} | {np.mean(ds_means):10.4f}")

    # Per-protocol P0..P6 comparison of ResMLP_AllFeats vs SENSE_MoE_Locked on Key 3 datasets!
    print("\n--- 5B. Per-Protocol Deep Dive: SENSE-MoE vs ResMLP_AllFeats vs MalMoE_ParamMatched (Key 3, 3-seed mean) ---")
    protos = ["P0_IID", "P1_StatDrift", "P2_ScaleDown", "P3_JointDrift", "P4_Unseen_MultScale", "P5_Unseen_ScaleUp", "P6_Unseen_Compound", "P5_IndepBG", "P6_IndepBG"]
    for ds in KEY3:
        print(f"\n  Dataset: {ds}")
        print(f"  {'Model':22s} | " + " | ".join(f"{pr[:6]:6s}" for pr in protos))
        for m in ["MalMoE_ParamMatched", "GraphMETRO_Aligned", "ResMLP_AllFeats", "SENSE_MoE_Locked"]:
            cells = []
            for pr in protos:
                vals = []
                for sd in SEEDS3:
                    if m == "SENSE_MoE_Locked":
                        with open(f"{SUPP}/exp2_routing/exp2_{ds}_seed{sd}.json") as f:
                            vals.append(json.load(f)["routers"]["SENSE_Router"][pr]["macro_f1"])
                    else:
                        with open(f"{SUPP}/exp5_fairness/exp5_{ds}_seed{sd}.json") as f:
                            vals.append(json.load(f)[m][pr]["macro_f1"])
                cells.append(f"{np.mean(vals):6.4f}")
            print(f"  {m:22s} | " + " | ".join(cells))

if __name__ == "__main__":
    summarize_exp1()
    summarize_exp2()
    summarize_exp3()
    summarize_exp4()
    summarize_exp5()
