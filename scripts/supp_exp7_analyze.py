"""
Comprehensive statistical aggregation for Exp 7 (Decisive Routing Experiment):
RQ1, RQ2 (with paired differences, 95% CIs, t-test & Wilcoxon p-values, ResMLP_AllFeats comparison),
and RQ3 (disagreement-sample accuracy & weight allocated to correct experts).
"""
import os, json
import numpy as np
from scipy import stats

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
EXP7 = f"{ROOT}/results/supplementary/exp7_decisive_routing"
EXP5 = f"{ROOT}/results/supplementary/exp5_fairness"

ALL_DS = ["unsw_nb15", "ton_iot", "cic_ids2018", "bot_iot_strict", "cic_infiltration", "ton_iot_crossday"]
FOCUS3 = ["cic_infiltration", "ton_iot", "ton_iot_crossday"]
KEY3 = ["bot_iot_strict", "cic_infiltration", "ton_iot_crossday"]
SEEDS = [42, 100, 202]
ROUTERS = [
    "Calibrated_Best_Val_Expert",
    "Calibrated_MLP_Hard_Gate",
    "Calibrated_MLP_Soft_Gate",
    "Evidence_MLP_Router",
    "Calibrated_Uniform_Fusion",
    "Calibrated_Shift_Only",
    "SENSE_Router",
    "Oracle_Router",
]

# Load all 18 Exp 7 JSONs + 18 ResMLP_AllFeats JSONs from Exp 5
data7 = {(ds, sd): json.load(open(f"{EXP7}/exp7_{ds}_seed{sd}.json")) for ds in ALL_DS for sd in SEEDS}
data5 = {(ds, sd): json.load(open(f"{EXP5}/exp5_{ds}_seed{sd}.json"))["ResMLP_AllFeats"] for ds in ALL_DS for sd in SEEDS}

def get_resmlp_metric(ds, sd, mkey):
    r = data5[(ds, sd)]
    if mkey == "IID_macro_f1": return r["P0_IID"]["macro_f1"]
    if mkey == "Seen_drift_macro_f1": return r["SUMMARY"]["MalMoE_drift_macro_f1"]
    if mkey == "Unseen_orig_macro_f1": return r["SUMMARY"]["Unseen_orig_macro_f1"]
    if mkey == "Unseen_indep_macro_f1": return r["SUMMARY"]["Unseen_indep_macro_f1"]
    if mkey == "Overall_orig_macro_f1": return r["SUMMARY"]["Overall_orig_macro_f1"]
    if mkey == "Overall_indep_macro_f1": return r["SUMMARY"]["Overall_indep_macro_f1"]
    if mkey == "Worst_drift_orig_macro_f1":
        return min(r[p]["macro_f1"] for p in ["P1_StatDrift", "P2_ScaleDown", "P3_JointDrift", "P4_Unseen_MultScale", "P5_Unseen_ScaleUp", "P6_Unseen_Compound"])
    if mkey == "Worst_drift_indep_macro_f1":
        return min(r[p]["macro_f1"] for p in ["P1_StatDrift", "P2_ScaleDown", "P3_JointDrift", "P4_Unseen_MultScale", "P5_IndepBG", "P6_IndepBG"])
    raise ValueError(mkey)

def paired_stats(a, b, n_boot=10000):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    mean_d = float(d.mean())
    std_d = float(d.std(ddof=1))
    se = std_d / np.sqrt(len(d))
    t_crit = stats.t.ppf(0.975, df=len(d) - 1)
    ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
    # Bootstrap 95% CI
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bmeans = d[idx].mean(axis=1)
    b_lo, b_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    t_stat, p_t = stats.ttest_rel(a, b) if not np.allclose(d, 0) else (0.0, 1.0)
    try:
        _, p_w = stats.wilcoxon(d)
    except Exception:
        p_w = 1.0
    wins = int((d > 1e-5).sum())
    ties = int((np.abs(d) <= 1e-5).sum())
    losses = int((d < -1e-5).sum())
    return {
        "diff": mean_d, "ci_t": (ci_lo, ci_hi), "ci_boot": (b_lo, b_hi),
        "p_t": float(p_t), "p_w": float(p_w), "wtl": f"{wins}/{ties}/{losses}"
    }

print("="*95)
print("RQ1: DOES EXPERT ROBUSTNESS GUARANTEE ROUTING ROBUSTNESS? (6-DS MEAN & FOCUS-3 MEAN)")
print("="*95)
print(f"{'Router':26s} | {'P0(IID)':8s} | {'Seen(P1-3)':10s} | {'UnsO(P4-6)':10s} | {'Drop(S->U)':10s} | {'Gap2Orac(U)':11s} | {'Focus3 UnsO':11s}")
orac_u = np.mean([data7[(ds, sd)]["routers"]["Oracle_Router"]["SUMMARY"]["Unseen_orig_macro_f1"] for ds in ALL_DS for sd in SEEDS])
for rt in ROUTERS:
    p0 = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["IID_macro_f1"] for ds in ALL_DS for sd in SEEDS])
    sn = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["Seen_drift_macro_f1"] for ds in ALL_DS for sd in SEEDS])
    uo = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["Unseen_orig_macro_f1"] for ds in ALL_DS for sd in SEEDS])
    f3 = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["Unseen_orig_macro_f1"] for ds in FOCUS3 for sd in SEEDS])
    print(f"{rt:26s} | {p0:8.4f} | {sn:10.4f} | {uo:10.4f} | {uo-sn:+10.4f} | {uo-orac_u:+11.4f} | {f3:11.4f}")

print("\n" + "="*95)
print("RQ2A: FULL 6-DATASET SUMMARY (ALL 8 ROUTERS + ResMLP_AllFeats)")
print("="*95)
print(f"{'Method':26s} | {'Ov-Orig':8s} | {'Uns-Orig':8s} | {'Ov-Indep':8s} | {'Uns-Indep':9s} | {'Worst-O':8s} | {'Worst-I':8s} | {'F3 Ov-O':8s} | {'F3 Uns-I':8s}")
for rt in ROUTERS + ["ResMLP_AllFeats"]:
    def _arr(mk, dset=ALL_DS):
        if rt == "ResMLP_AllFeats":
            return [get_resmlp_metric(ds, sd, mk) for ds in dset for sd in SEEDS]
        return [data7[(ds, sd)]["routers"][rt]["SUMMARY"][mk] for ds in dset for sd in SEEDS]
    print(
        f"{rt:26s} | {np.mean(_arr('Overall_orig_macro_f1')):8.4f} | {np.mean(_arr('Unseen_orig_macro_f1')):8.4f} | "
        f"{np.mean(_arr('Overall_indep_macro_f1')):8.4f} | {np.mean(_arr('Unseen_indep_macro_f1')):9.4f} | "
        f"{np.mean(_arr('Worst_drift_orig_macro_f1')):8.4f} | {np.mean(_arr('Worst_drift_indep_macro_f1')):8.4f} | "
        f"{np.mean(_arr('Overall_orig_macro_f1', FOCUS3)):8.4f} | {np.mean(_arr('Unseen_indep_macro_f1', FOCUS3)):8.4f}"
    )

print("\n" + "="*95)
print("RQ2B: PER-DATASET BREAKDOWN (Unseen-Orig / Unseen-IndepBG / Overall-Orig / Worst-Drift-Orig)")
print("="*95)
for mk, label in [
    ("Overall_orig_macro_f1", "Overall-Orig (P0-P6)"),
    ("Unseen_orig_macro_f1", "Unseen-Orig (P4-P6)"),
    ("Overall_indep_macro_f1", "Overall-IndepBG"),
    ("Unseen_indep_macro_f1", "Unseen-IndepBG"),
    ("Worst_drift_orig_macro_f1", "Worst-Drift-Orig"),
    ("Worst_drift_indep_macro_f1", "Worst-Drift-IndepBG"),
]:
    print(f"\n--- {label} ---")
    print(f"{'Method':26s} | " + " | ".join(f"{ds[:10]:10s}" for ds in ALL_DS) + " | 6-DS Mean")
    for rt in ROUTERS + ["ResMLP_AllFeats"]:
        cells, vals = [], []
        for ds in ALL_DS:
            if rt == "ResMLP_AllFeats":
                v = np.mean([get_resmlp_metric(ds, sd, mk) for sd in SEEDS])
            else:
                v = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"][mk] for sd in SEEDS])
            vals.append(v)
            cells.append(f"{v:10.4f}")
        print(f"{rt:26s} | " + " | ".join(cells) + f" | {np.mean(vals):9.4f}")

print("\n" + "="*95)
print("RQ2C: PAIRED DIFFERENCES & 95% CIs (n=18 DATASET x SEED PAIRS)")
print("="*95)
for anchor in ["SENSE_Router", "Calibrated_Shift_Only"]:
    print(f"\n>>> Anchor: {anchor}")
    for mk, mlabel in [
        ("Overall_orig_macro_f1", "Ov-Orig"),
        ("Unseen_orig_macro_f1", "Uns-Orig"),
        ("Overall_indep_macro_f1", "Ov-Indep"),
        ("Unseen_indep_macro_f1", "Uns-Indep"),
        ("Worst_drift_orig_macro_f1", "Worst-O"),
        ("Worst_drift_indep_macro_f1", "Worst-I"),
    ]:
        a = [data7[(ds, sd)]["routers"][anchor]["SUMMARY"][mk] for ds in ALL_DS for sd in SEEDS]
        print(f"  [{mlabel}]")
        comps = [r for r in ["Calibrated_MLP_Hard_Gate", "Calibrated_MLP_Soft_Gate", "Evidence_MLP_Router", "Calibrated_Uniform_Fusion", "Calibrated_Shift_Only", "SENSE_Router", "ResMLP_AllFeats"] if r != anchor]
        for cmp_m in comps:
            b = [get_resmlp_metric(ds, sd, mk) for ds in ALL_DS for sd in SEEDS] if cmp_m == "ResMLP_AllFeats" else [data7[(ds, sd)]["routers"][cmp_m]["SUMMARY"][mk] for ds in ALL_DS for sd in SEEDS]
            st = paired_stats(a, b)
            print(f"    vs {cmp_m:26s}: diff={st['diff']:+.4f} | 95%CI_boot=[{st['ci_boot'][0]:+.4f}, {st['ci_boot'][1]:+.4f}] | p_t={st['p_t']:.3e} | p_wilc={st['p_w']:.3e} | W/T/L={st['wtl']}")

print("\n" + "="*95)
print("RQ3: DISAGREEMENT-SAMPLE ACCURACY & WEIGHT ON CORRECT EXPERTS")
print("="*95)
# Disagreement fraction per dataset
print("\n--- Disagreement Fraction (% of test flows where 4 calibrated experts disagree) ---")
for ds in ALL_DS:
    f_p0 = np.mean([data7[(ds, sd)]["routers"]["SENSE_Router"]["P0_IID"]["disagree_frac"] for sd in SEEDS])
    f_sn = np.mean([data7[(ds, sd)]["routers"]["SENSE_Router"][p]["disagree_frac"] for sd in SEEDS for p in ["P1_StatDrift", "P2_ScaleDown", "P3_JointDrift"]])
    f_uo = np.mean([data7[(ds, sd)]["routers"]["SENSE_Router"][p]["disagree_frac"] for sd in SEEDS for p in ["P4_Unseen_MultScale", "P5_Unseen_ScaleUp", "P6_Unseen_Compound"]])
    f_ui = np.mean([data7[(ds, sd)]["routers"]["SENSE_Router"][p]["disagree_frac"] for sd in SEEDS for p in ["P4_Unseen_MultScale", "P5_IndepBG", "P6_IndepBG"]])
    print(f"  {ds:18s}: P0={100*f_p0:5.2f}% | Seen={100*f_sn:5.2f}% | Unseen-Orig={100*f_uo:5.2f}% | Unseen-Indep={100*f_ui:5.2f}%")

print("\n--- RQ3 Table: 6-DS Mean & Focus-3 Mean on Disagreement Samples ---")
print(f"{'Router':26s} | {'DisAcc(Seen)':12s} | {'DisAcc(UnsO)':12s} | {'DisAcc(UnsI)':12s} | {'WCorr(Seen)':11s} | {'WCorr(UnsO)':11s} | {'WCorr(UnsI)':11s} | {'F3 DisAcc(UO)':13s} | {'F3 WCorr(UO)':12s}")
for rt in ROUTERS:
    def _m(mk, dset=ALL_DS):
        return float(np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"][mk] for ds in dset for sd in SEEDS]))
    print(
        f"{rt:26s} | {_m('Disagree_acc_seen'):12.4f} | {_m('Disagree_acc_unseen_orig'):12.4f} | {_m('Disagree_acc_unseen_indep'):12.4f} | "
        f"{_m('Disagree_w_correct_seen'):11.4f} | {_m('Disagree_w_correct_unseen_orig'):11.4f} | {_m('Disagree_w_correct_unseen_indep'):11.4f} | "
        f"{_m('Disagree_acc_unseen_orig', FOCUS3):13.4f} | {_m('Disagree_w_correct_unseen_orig', FOCUS3):12.4f}"
    )

print("\n--- RQ3 Per-Dataset Disagreement Accuracy (Unseen-Orig / Unseen-IndepBG) & WCorr (Unseen-Orig / Unseen-IndepBG) ---")
for ds in ["cic_infiltration", "ton_iot", "ton_iot_crossday", "bot_iot_strict"]:
    print(f"\n  [{ds}]")
    for rt in ROUTERS:
        ao = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["Disagree_acc_unseen_orig"] for sd in SEEDS])
        ai = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["Disagree_acc_unseen_indep"] for sd in SEEDS])
        wo = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["Disagree_w_correct_unseen_orig"] for sd in SEEDS])
        wi = np.mean([data7[(ds, sd)]["routers"][rt]["SUMMARY"]["Disagree_w_correct_unseen_indep"] for sd in SEEDS])
        print(f"    {rt:26s} | DisAcc(UO/UI)={ao:.4f} / {ai:.4f} | WCorr(UO/UI)={wo:.4f} / {wi:.4f}")

print("\n--- Fitted Calibrated_Shift_Only Params Across Datasets ---")
for ds in ALL_DS:
    lams = [data7[(ds, sd)]["fitted_shift_only_params"]["lambda_g"] for sd in SEEDS]
    taus = [data7[(ds, sd)]["fitted_shift_only_params"]["tau_g"] for sd in SEEDS]
    print(f"  {ds:18s}: lambda_g={lams}, tau_g={taus}")
