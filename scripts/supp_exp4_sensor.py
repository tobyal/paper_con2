"""
Experiment 4 (P0): Drift Sensor Effectiveness & Multi-Severity Sweep.
Freezes the EXACT 4 trained experts AND the exact SENSE router framework, replacing ONLY the graph-level drift metric:
  1. No_Sensor           : Delta_k == 0
  2. Mean_Distance       : (1/D_k) sum_j |mu_G,j - ref_mu_j|
  3. Gaussian_W2         : exact 1D Gaussian Wasserstein-2 = (1/D_k) sum_j sqrt((mu_G - ref_mu)^2 + (sd_G - ref_sd)^2)
  4. Standardized_Moment : current SENSE-MoE sensor (normalized mean + log-std with Top-25% tail focus)
  5. Calibrated_Moment   : per-expert train-distribution standardized excess z-score (Delta_k - mu_D) / sd_D

Also runs a controlled 5-level severity sweep across:
  - Flow Statistic Drift (additive + multiplicative severity s in [0, 0.5, 1.0, 1.5, 2.5])
  - Graph Scale-Down Drift (keep_prob in [1.0, 0.50, 0.30, 0.15, 0.05])
  - Graph Scale-Up Drift (independent-BG surge multiplier in [1, 2, 3, 5, 8])
Reporting BOTH:
  - Absolute shift Delta_k vs expert error (1 - F1_k)
  - Incremental shift (Delta_k - Delta_k^P0) vs F1 drop (F1_k^P0 - F1_k)
"""
import os, sys, json, math, argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, FlowGraph, _reindex_graph, compute_metrics, PROTOCOLS
from supp_eval_utils import extract_independent_bg_pool, evaluate_with_indep_bg
from invmoe_v3 import InvMoEv3Model

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp4_sensor"
os.makedirs(OUT_DIR, exist_ok=True)

SENSORS = ["No_Sensor", "Mean_Distance", "Gaussian_W2", "Standardized_Moment", "Calibrated_Moment"]

class SensorRefCache:
    """Computes exact raw-mean, raw-std, and per-expert train-baseline stats strictly on train_graphs."""
    def __init__(self, base: InvMoEv3Model, train_graphs, device):
        self.base = base
        self.ref_mu = []
        self.ref_sd = []
        mus = [[] for _ in range(4)]
        sds = [[] for _ in range(4)]
        raw_std_dgs = []
        with torch.no_grad():
            for g in train_graphs:
                s = torch.as_tensor(g.src, device=device)
                t = torch.as_tensor(g.dst, device=device)
                x = torch.as_tensor(g.X, device=device)
                embs = base.build_expert_inputs(s, t, x, g.num_nodes)
                for k in range(4):
                    mus[k].append(embs[k].mean(dim=0))
                    sds[k].append(embs[k].std(dim=0, unbiased=False))
                dg_std, _ = base.compute_unified_shifts(embs)
                raw_std_dgs.append(dg_std)
        for k in range(4):
            self.ref_mu.append(torch.stack(mus[k], 0).mean(dim=0))
            self.ref_sd.append(torch.stack(sds[k], 0).mean(dim=0))
        dmat = torch.stack(raw_std_dgs, dim=0)
        self.dg_mean = dmat.mean(dim=0)
        self.dg_std = dmat.std(dim=0, unbiased=False).clamp(min=0.20)

    def compute_dg(self, embs, sensor_name):
        if sensor_name == "No_Sensor":
            return torch.zeros(4, device=embs[0].device)
        elif sensor_name == "Mean_Distance":
            return torch.stack([(embs[k].mean(dim=0) - self.ref_mu[k]).abs().mean() for k in range(4)])
        elif sensor_name == "Gaussian_W2":
            vals = []
            for k in range(4):
                dm = embs[k].mean(dim=0) - self.ref_mu[k]
                ds = embs[k].std(dim=0, unbiased=False) - self.ref_sd[k]
                vals.append(torch.sqrt((dm * dm + ds * ds).clamp(min=1e-12)).mean())
            return torch.stack(vals)
        elif sensor_name == "Standardized_Moment":
            dg, _ = self.base.compute_unified_shifts(embs)
            return dg
        elif sensor_name == "Calibrated_Moment":
            dg, _ = self.base.compute_unified_shifts(embs)
            return ((dg - self.dg_mean) / self.dg_std).clamp(min=0.0)
        else:
            raise ValueError(sensor_name)

def apply_severity_graph(g: FlowGraph, family: str, level_val: float, bg_pool: np.ndarray, rng: np.random.Generator):
    src, dst, X, y = g.src.copy(), g.dst.copy(), g.X.copy(), g.y.copy()
    E, D = X.shape
    if family == "stat_mult":
        if level_val <= 1e-6:
            return FlowGraph(src, dst, X, y, g.num_nodes, np.ones(E, dtype=bool), g.graph_id)
        sc = np.exp(rng.uniform(-0.45 * level_val, 0.45 * level_val, size=(1, D))).astype(np.float32)
        b = rng.uniform(-0.6 * level_val, 0.6 * level_val, size=(1, D)).astype(np.float32)
        X = X * sc + b + rng.normal(0.0, 0.4 * level_val, size=(E, D)).astype(np.float32)
        return FlowGraph(src, dst, X, y, g.num_nodes, np.ones(E, dtype=bool), g.graph_id)
    elif family == "scale_down":
        if level_val >= 0.999:
            return FlowGraph(src, dst, X, y, g.num_nodes, np.ones(E, dtype=bool), g.graph_id)
        keep = rng.random(E) <= level_val
        if keep.sum() < 40:
            keep[:min(40, E)] = True
        s, t, nn = _reindex_graph(src[keep], dst[keep])
        return FlowGraph(s, t, X[keep], y[keep], nn, np.ones(keep.sum(), dtype=bool), g.graph_id)
    elif family == "scale_up":
        mult = int(round(level_val))
        if mult <= 1:
            return FlowGraph(src, dst, X, y, g.num_nodes, np.ones(E, dtype=bool), g.graph_id)
        n_extra = (mult - 1) * E
        bg_pick = rng.integers(0, len(bg_pool), size=n_extra)
        extra_X = bg_pool[bg_pick] + rng.normal(0.0, 0.10, size=(n_extra, D)).astype(np.float32)
        e_pick = rng.integers(0, E, size=n_extra)
        extra_src = src[e_pick].copy()
        extra_dst = dst[e_pick].copy()
        rewire = rng.random(n_extra) < 0.20
        if rewire.any():
            extra_dst[rewire] = rng.integers(0, g.num_nodes, size=int(rewire.sum()))
        em = np.zeros(E + n_extra, dtype=bool)
        em[:E] = True
        return FlowGraph(
            np.concatenate([src, extra_src]),
            np.concatenate([dst, extra_dst]),
            np.concatenate([X, extra_X], axis=0),
            np.concatenate([y, np.zeros(n_extra, dtype=np.int64)]),
            g.num_nodes, em, g.graph_id
        )
    raise ValueError(family)

def run_exp4(ds_name, seed, gpu_id, ckpt_path=None):
    device = torch.device(f"cuda:{gpu_id}")
    data = load_dataset_graphs(ds_name)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    bg_pool = extract_independent_bg_pool(va, tr)

    if ckpt_path is None:
        ckpt_path = f"{ROOT}/results/final_main/ckpts/SENSE_MoE_{ds_name}_seed{seed}.pt"
    base = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device)
    base.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
    base.eval()
    cache = SensorRefCache(base, tr, device)

    # Part A: Compare all 5 sensors across P0..P6 + P5_IndepBG/P6_IndepBG with EXACT same experts & router!
    sensor_results = {}
    for sname in SENSORS:
        def _pred(g, _sn=sname):
            with torch.no_grad():
                s = torch.as_tensor(g.src, device=device)
                t = torch.as_tensor(g.dst, device=device)
                x = torch.as_tensor(g.X, device=device)
                embs = base.build_expert_inputs(s, t, x, g.num_nodes)
                el = tuple(base.experts[k](embs[k]) for k in range(4))
                _, de = base.compute_unified_shifts(embs)
                dg = cache.compute_dg(embs, _sn)
                old_flag = base.use_shift_sensor
                base.use_shift_sensor = (_sn != "No_Sensor")
                fp, _, _ = base.route_and_fuse(el, dg, de)
                base.use_shift_sensor = old_flag
                return fp[:, 1].cpu().numpy()
        res = evaluate_with_indep_bg(_pred, te, bg_pool, seed=2026)
        sensor_results[sname] = res
        sm = res["SUMMARY"]
        print(f"[Exp4|{ds_name}|s{seed}] {sname:20s} | IID={sm['IID_macro_f1']:.4f} | MalD={sm['MalMoE_drift_macro_f1']:.4f} | UnsOrig={sm['Unseen_orig_macro_f1']:.4f} | UnsIndep={sm['Unseen_indep_macro_f1']:.4f} | OvOrig={sm['Overall_orig_macro_f1']:.4f} | OvIndep={sm['Overall_indep_macro_f1']:.4f}", flush=True)

    # Part B: Controlled 5-level severity sweep (only on seed 42 to keep compact, or all seeds)
    sweep = {}
    sweep_cfg = [
        ("stat_mult", [0.0, 0.5, 1.0, 1.5, 2.5]),
        ("scale_down", [1.0, 0.50, 0.30, 0.15, 0.05]),
        ("scale_up", [1.0, 2.0, 3.0, 5.0, 8.0]),
    ]
    abs_d, abs_e, inc_d, inc_e = {sn: [] for sn in SENSORS[1:]}, {sn: [] for sn in SENSORS[1:]}, {sn: [] for sn in SENSORS[1:]}, {sn: [] for sn in SENSORS[1:]}

    for fam, levels in sweep_cfg:
        sweep[fam] = []
        base_f1_0 = None
        base_dg_0 = {sn: None for sn in SENSORS[1:]}
        for li, lv in enumerate(levels):
            rng = np.random.default_rng(5000 + 100 * li)
            gs = [apply_severity_graph(g, fam, lv, bg_pool, rng) for g in te]
            ys, fused_ps = [], []
            exp_ps = [[] for _ in range(4)]
            ws = []
            dgs_by_sn = {sn: [] for sn in SENSORS[1:]}
            with torch.no_grad():
                for g in gs:
                    s = torch.as_tensor(g.src, device=device)
                    t = torch.as_tensor(g.dst, device=device)
                    x = torch.as_tensor(g.X, device=device)
                    embs = base.build_expert_inputs(s, t, x, g.num_nodes)
                    el = tuple(base.experts[k](embs[k]) for k in range(4))
                    dg_std, de = base.compute_unified_shifts(embs)
                    fp, _, w, probs4, _, _ = base.route_and_fuse(el, dg_std, de, return_details=True)
                    ys.append(g.y[g.eval_mask])
                    fused_ps.append(fp[g.eval_mask, 1].cpu().numpy())
                    ws.append(w[g.eval_mask].mean(dim=0).cpu().numpy())
                    for k in range(4):
                        exp_ps[k].append(probs4[g.eval_mask, k, 1].cpu().numpy())
                    for sn in SENSORS[1:]:
                        dgs_by_sn[sn].append(cache.compute_dg(embs, sn).cpu().numpy())
            y_all = np.concatenate(ys)
            fused_f1 = compute_metrics(y_all, np.concatenate(fused_ps))["macro_f1"]
            exp_f1s = [compute_metrics(y_all, np.concatenate(exp_ps[k]))["macro_f1"] for k in range(4)]
            dg_means = {sn: np.mean(dgs_by_sn[sn], axis=0) for sn in SENSORS[1:]}
            w_mean = np.mean(ws, axis=0)

            if li == 0:
                base_f1_0 = np.array(exp_f1s)
                for sn in SENSORS[1:]:
                    base_dg_0[sn] = dg_means[sn].copy()
            for sn in SENSORS[1:]:
                for k in range(4):
                    abs_d[sn].append(float(dg_means[sn][k]))
                    abs_e[sn].append(float(1.0 - exp_f1s[k]))
                    if li > 0:
                        inc_d[sn].append(float(dg_means[sn][k] - base_dg_0[sn][k]))
                        inc_e[sn].append(float(base_f1_0[k] - exp_f1s[k]))
            sweep[fam].append({
                "level": lv,
                "fused_f1": fused_f1,
                "expert_f1": [round(float(v), 4) for v in exp_f1s],
                "weights_sense": [round(float(v), 3) for v in w_mean],
                "delta_std": [round(float(v), 3) for v in dg_means["Standardized_Moment"]],
                "delta_w2": [round(float(v), 3) for v in dg_means["Gaussian_W2"]],
                "delta_cal": [round(float(v), 3) for v in dg_means["Calibrated_Moment"]],
            })

    corrs = {}
    for sn in SENSORS[1:]:
        ar, ap = stats.pearsonr(abs_d[sn], abs_e[sn])
        arho, arhop = stats.spearmanr(abs_d[sn], abs_e[sn])
        ir, ip = stats.pearsonr(inc_d[sn], inc_e[sn])
        irho, irhop = stats.spearmanr(inc_d[sn], inc_e[sn])
        corrs[sn] = {
            "abs_pearson_r": round(float(ar), 4), "abs_pearson_p": float(f"{ap:.2e}"),
            "abs_spearman_rho": round(float(arho), 4), "abs_spearman_p": float(f"{arhop:.2e}"),
            "inc_pearson_r": round(float(ir), 4), "inc_pearson_p": float(f"{ip:.2e}"),
            "inc_spearman_rho": round(float(irho), 4), "inc_spearman_p": float(f"{irhop:.2e}"),
        }

    out = {"dataset": ds_name, "seed": seed, "sensor_comparison": sensor_results, "severity_sweep": sweep, "correlations": corrs}
    with open(f"{OUT_DIR}/exp4_{ds_name}_seed{seed}.json", "w") as f:
        json.dump(out, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    run_exp4(args.dataset, args.seed, args.gpu, args.ckpt)
