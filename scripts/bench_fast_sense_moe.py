import os, sys, json, time
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, evaluate_predictor_on_suite, PROTOCOLS
from invmoe import compute_invariant_topology
from invmoe_v3 import InvMoEv3Model
from baselines import MalMoEModel, EGraphSAGEModel, SoftMoEGraphModel
from fast_sense_moe import compute_invariant_topology_hash, FastSENSEMoE

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
DATASETS = ["unsw_nb15", "ton_iot", "cic_ids2018", "bot_iot", "cic_infiltration", "ton_iot_crossday"]

def pick_lightest_gpu():
    # Pick GPU with most free memory
    best_i, best_free = 1, -1
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free, best_i = free, i
    return best_i

def run_all():
    gpu_id = pick_lightest_gpu()
    device = torch.device(f"cuda:{gpu_id}")
    print(f"Using GPU {gpu_id} ({torch.cuda.get_device_name(gpu_id)})", flush=True)

    # 1. Exact vs O(|E|) Hash Topology Fidelity & End-to-End 6-Dataset x 7-Protocol Accuracy Verification
    print("\n=== 1. TOPOLOGY FIDELITY & END-TO-END 6-DATASET ACCURACY VERIFICATION (SEED 42) ===", flush=True)
    fidelity = {}
    for ds in DATASETS:
        data = load_dataset_graphs(ds)
        D = data["meta"]["feat_dim"]
        ckpt = f"{ROOT}/results/final_main/ckpts/SENSE_MoE_{ds}_seed42.pt"
        base = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device)
        base.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
        base.eval()

        fast32 = FastSENSEMoE(base, table_bits=18, use_fp16=False).to(device).eval()
        fast16 = FastSENSEMoE(base, table_bits=18, use_fp16=True).to(device).eval()

        # Feature fidelity across all test graphs
        topo_maes, topo_maxs, prob_maes_32, prob_maes_16 = [], [], [], []
        with torch.no_grad():
            for g in data["test"]:
                s = torch.as_tensor(g.src, device=device)
                t = torch.as_tensor(g.dst, device=device)
                x = torch.as_tensor(g.X, device=device)
                et_ex, nt_ex, edge_ex = compute_invariant_topology(s, t, g.num_nodes)
                nt_h, edge_h, _, _ = compute_invariant_topology_hash(s, t, g.num_nodes, table_bits=18)
                et_h = torch.cat([nt_h[s], nt_h[t], edge_h], dim=1)
                diff_t = (et_ex - et_h).abs()
                topo_maes.append(float(diff_t.mean().item()))
                topo_maxs.append(float(diff_t.max().item()))

                p_ex = base.predict_probs(s, t, x, g.num_nodes)
                p_f32 = fast32.predict_probs(s, t, x, g.num_nodes)
                p_f16 = fast16.predict_probs(s, t, x, g.num_nodes)
                prob_maes_32.append(float((p_ex - p_f32).abs().mean().item()))
                prob_maes_16.append(float((p_ex - p_f16).abs().mean().item()))

        # Full 7-protocol Macro-F1 comparison
        def _mk(mod):
            return lambda g: mod.predict_probs(
                torch.as_tensor(g.src, device=device),
                torch.as_tensor(g.dst, device=device),
                torch.as_tensor(g.X, device=device),
                g.num_nodes
            ).cpu().numpy()

        r_ex = evaluate_predictor_on_suite(_mk(base), data["test"], seed=2026)["SUMMARY"]
        r_32 = evaluate_predictor_on_suite(_mk(fast32), data["test"], seed=2026)["SUMMARY"]
        r_16 = evaluate_predictor_on_suite(_mk(fast16), data["test"], seed=2026)["SUMMARY"]

        fidelity[ds] = {
            "topo_mae": float(f"{np.mean(topo_maes):.2e}"),
            "topo_max": float(f"{np.max(topo_maxs):.2e}"),
            "prob_mae_fp32": float(f"{np.mean(prob_maes_32):.2e}"),
            "prob_mae_fp16": float(f"{np.mean(prob_maes_16):.2e}"),
            "exact_overall_f1": r_ex["Overall_macro_f1"],
            "fast_fp32_overall_f1": r_32["Overall_macro_f1"],
            "fast_fp16_overall_f1": r_16["Overall_macro_f1"],
            "delta_fp32": round(r_32["Overall_macro_f1"] - r_ex["Overall_macro_f1"], 4),
            "delta_fp16": round(r_16["Overall_macro_f1"] - r_ex["Overall_macro_f1"], 4),
        }
        print(f"  {ds:18s} | topo_MAE={np.mean(topo_maes):.2e} | prob_MAE(32/16)={np.mean(prob_maes_32):.2e}/{np.mean(prob_maes_16):.2e} | F1 Exact={r_ex['Overall_macro_f1']:.4f} | Hash32={r_32['Overall_macro_f1']:.4f} ({r_32['Overall_macro_f1']-r_ex['Overall_macro_f1']:+.4f}) | Hash16={r_16['Overall_macro_f1']:.4f} ({r_16['Overall_macro_f1']-r_ex['Overall_macro_f1']:+.4f})", flush=True)

    mean_ex = np.mean([v["exact_overall_f1"] for v in fidelity.values()])
    mean_32 = np.mean([v["fast_fp32_overall_f1"] for v in fidelity.values()])
    mean_16 = np.mean([v["fast_fp16_overall_f1"] for v in fidelity.values()])
    fidelity["_MEAN_6DS"] = {
        "exact_overall_f1": round(float(mean_ex), 4),
        "fast_fp32_overall_f1": round(float(mean_32), 4),
        "fast_fp16_overall_f1": round(float(mean_16), 4),
        "delta_fp32": round(float(mean_32 - mean_ex), 4),
        "delta_fp16": round(float(mean_16 - mean_ex), 4),
    }
    print(f"  {'6-DS MEAN':18s} | Exact={mean_ex:.4f} | Hash32={mean_32:.4f} ({mean_32-mean_ex:+.4f}) | Hash16={mean_16:.4f} ({mean_16-mean_ex:+.4f})", flush=True)

    # 2. Throughput, Latency & Peak VRAM Benchmark across 5k, 50k, 200k windows!
    print("\n=== 2. REAL-TIME THROUGHPUT, LATENCY & MEMORY BENCHMARK (RTX A6000) ===", flush=True)
    D = 42
    base_s = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device).eval()
    models = {
        "MalMoE (FP32)": ("malmoe", MalMoEModel(D, hidden_dim=128).to(device).eval()),
        "E-GraphSAGE (FP32)": ("raw", EGraphSAGEModel(D, hidden_dim=128).to(device).eval()),
        "SoftMoE (FP32)": ("raw", SoftMoEGraphModel(D, hidden_dim=128, num_experts=3).to(device).eval()),
        "SENSE-MoE (Exact Sort FP32)": ("sense", base_s),
        "SENSE-MoE (O(|E|) Hash+Fact FP32)": ("sense", FastSENSEMoE(base_s, table_bits=18, use_fp16=False).to(device).eval()),
        "SENSE-MoE (O(|E|) Hash+Fact FP16)": ("sense", FastSENSEMoE(base_s, table_bits=18, use_fp16=True).to(device).eval()),
    }

    # Also measure standalone topology speedup (Exact Sort vs O(|E|) Hash)
    topo_bench = {}
    for win_E, n_nodes, n_it in [(5000, 500, 100), (50000, 2000, 50), (200000, 5000, 20)]:
        torch.manual_seed(0)
        s = torch.randint(0, n_nodes, (win_E,), device=device)
        t = torch.randint(0, n_nodes, (win_E,), device=device)
        with torch.no_grad():
            for _ in range(10): compute_invariant_topology(s, t, n_nodes)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(n_it): compute_invariant_topology(s, t, n_nodes)
            torch.cuda.synchronize(device)
            ms_ex = (time.perf_counter() - t0) / n_it * 1000.0

            for _ in range(10): compute_invariant_topology_hash(s, t, n_nodes, table_bits=18)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(n_it): compute_invariant_topology_hash(s, t, n_nodes, table_bits=18)
            torch.cuda.synchronize(device)
            ms_h = (time.perf_counter() - t0) / n_it * 1000.0
        topo_bench[f"win_{win_E}"] = {
            "exact_sort_ms": round(ms_ex, 3),
            "hash_o_e_ms": round(ms_h, 3),
            "speedup_x": round(ms_ex / max(ms_h, 1e-6), 2),
        }
        print(f"  [Topo Kernel] E={win_E:7,d}: Exact Sort={ms_ex:6.2f}ms vs O(|E|) Hash={ms_h:5.2f}ms -> {ms_ex/ms_h:.2f}x speedup!", flush=True)

    e2e_bench = {}
    for name, (kind, mod) in models.items():
        rec = {}
        for win_E, n_nodes, n_it in [(5000, 500, 100), (50000, 2000, 50), (200000, 5000, 20)]:
            torch.manual_seed(0)
            s = torch.randint(0, n_nodes, (win_E,), device=device)
            t = torch.randint(0, n_nodes, (win_E,), device=device)
            x = torch.randn((win_E, D), device=device)
            def _call():
                if kind in ("malmoe", "sense"):
                    return mod.predict_probs(s, t, x, n_nodes)
                return mod(s, t, x, n_nodes)
            with torch.no_grad():
                for _ in range(10): _call()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(n_it): _call()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            ms = (dt / n_it) * 1000.0
            fps = (win_E * n_it) / dt
            peak_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - base_mem) / (1024 * 1024))
            gb_m = (peak_mb / 1024.0) * (1_000_000.0 / win_E)
            rec[f"win_{win_E}"] = {
                "ms": round(ms, 3),
                "flows_per_sec": int(round(fps)),
                "peak_vram_mb": round(peak_mb, 2),
                "gb_per_mflow": round(gb_m, 3),
            }
        e2e_bench[name] = rec
        w5, w50, w200 = rec["win_5000"], rec["win_50000"], rec["win_200000"]
        print(f"  {name:35s} | 5k: {w5['ms']:5.2f}ms ({w5['flows_per_sec']:10,d} fl/s) | 50k: {w50['ms']:5.2f}ms ({w50['flows_per_sec']:10,d} fl/s, {w50['gb_per_mflow']:.2f} GB/Mf) | 200k: {w200['ms']:6.2f}ms ({w200['flows_per_sec']:10,d} fl/s)", flush=True)

    out = {"gpu": torch.cuda.get_device_name(gpu_id), "fidelity": fidelity, "topo_kernel": topo_bench, "e2e_benchmark": e2e_bench}
    os.makedirs(f"{ROOT}/results/audits", exist_ok=True)
    with open(f"{ROOT}/results/audits/fast_hash_accel_audit.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/audits/fast_hash_accel_audit.json cleanly!", flush=True)

if __name__ == "__main__":
    run_all()
