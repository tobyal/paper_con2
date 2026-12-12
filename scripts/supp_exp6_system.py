"""
Experiment 6 (P1): Strict Apples-to-Apples System Performance, Hash Approximation Error,
and End-to-End Flow Processing Pipeline Breakdown.

Part A: Same GPU, SAME precision (FP32 / FP16), SAME compile mode (Eager / torch.compile)
        comparing MalMoE, SENSE-MoE (Exact Sort), and FastSENSEMoE (table_bits=18)
        at E in {5k, 50k, 200k} flows: Mean, P50, P95, P99 latency (ms), throughput (M flows/s),
        and true peak VRAM (MB & GB/Mflow).
Part B: Hash table size (table_bits in 14..20) x unique-edge density (2k, 10k, 50k, 150k)
        collision rate & 30D topology MAE/MaxAE, PLUS real-dataset Macro-F1 loss sweep
        on cic_infiltration, ton_iot, and bot_iot_strict across P0..P6.
Part C: End-to-End Pipeline Breakdown (CPU IP factorize/index + log1p/StandardScaler + H2D
        + GPU model inference) at 5k, 50k, 200k flows, clearly separating GPU-only throughput
        from full flow-processing throughput.
"""
import os, sys, gc, json, time, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, evaluate_predictor_on_suite
from invmoe_v3 import InvMoEv3Model, compute_invariant_topology
from fast_sense_moe import FastSENSEMoE, compute_invariant_topology_hash
from baselines import MalMoEModel

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
OUT_DIR = f"{ROOT}/results/supplementary/exp6_system"
os.makedirs(OUT_DIR, exist_ok=True)


def make_synthetic_graph(E: int, target_unique_edges: int, D: int, seed: int = 123, device="cuda"):
    rng = np.random.default_rng(seed)
    N = max(512, int(np.sqrt(target_unique_edges * 4)))
    N = min(N, max(2048, E // 2))
    # Generate exactly ~target_unique_edges distinct (u, v) pairs, then sample E flows from them
    u_pool = rng.integers(0, N, size=int(target_unique_edges * 1.25), dtype=np.int64)
    v_pool = rng.integers(0, N, size=int(target_unique_edges * 1.25), dtype=np.int64)
    keys = u_pool * np.int64(N) + v_pool
    uniq_keys = np.unique(keys)
    if len(uniq_keys) > target_unique_edges:
        uniq_keys = uniq_keys[:target_unique_edges]
    actual_U = len(uniq_keys)
    u_uniq = uniq_keys // np.int64(N)
    v_uniq = uniq_keys % np.int64(N)
    if E >= actual_U:
        # Include every unique edge at least once, then sample remaining with mild skew
        rem = E - actual_U
        pick = rng.integers(0, actual_U, size=rem)
        src_np = np.concatenate([u_uniq, u_uniq[pick]])
        dst_np = np.concatenate([v_uniq, v_uniq[pick]])
    else:
        pick = rng.integers(0, actual_U, size=E)
        src_np = u_uniq[pick]
        dst_np = v_uniq[pick]
    perm = rng.permutation(len(src_np))
    src_np, dst_np = src_np[perm], dst_np[perm]
    X_np = rng.standard_normal((len(src_np), D)).astype(np.float32)
    return (
        torch.as_tensor(src_np, device=device, dtype=torch.long),
        torch.as_tensor(dst_np, device=device, dtype=torch.long),
        torch.as_tensor(X_np, device=device, dtype=torch.float32),
        int(N),
        int(actual_U),
    )


def bench_fn(fn, E: int, device, n_warmup=20, n_iters=100):
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = fn()
        torch.cuda.synchronize(device)

        times_ms = []
        for _ in range(n_iters):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            _ = fn()
            e_ev.record()
            torch.cuda.synchronize(device)
            times_ms.append(s_ev.elapsed_time(e_ev))

    peak_mem_abs = torch.cuda.max_memory_allocated(device)
    peak_delta_mb = max(0.0, (peak_mem_abs - base_mem) / (1024.0 ** 2))
    peak_abs_mb = peak_mem_abs / (1024.0 ** 2)
    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    p99_ms = float(np.percentile(arr, 99))
    tps_m = float((E / (mean_ms / 1000.0)) / 1e6)
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "throughput_Mflows_s": round(tps_m, 4),
        "peak_vram_delta_MB": round(peak_delta_mb, 2),
        "peak_vram_abs_MB": round(peak_abs_mb, 2),
        "vram_GB_per_Mflow": round((peak_delta_mb / 1024.0) / (E / 1e6), 4),
    }


def part_a_strict_gpu_benchmark(device, D=42):
    print("\n=== PART A: STRICT APPLES-TO-APPLES GPU BENCHMARK ===", flush=True)
    results = {}
    windows = [5000, 50000, 200000]

    # Instantiate fresh base models
    base_sense = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device).eval()
    base_sense.load_state_dict(torch.load(f"{ROOT}/results/final_main/ckpts/SENSE_MoE_cic_infiltration_seed42.pt", map_location=device), strict=False)
    base_malmoe = MalMoEModel(D, hidden_dim=128, use_graph_input=True, hard_select=True).to(device).eval()

    ckpt_ref = f"{ROOT}/results/final_main/ckpts/SENSE_MoE_cic_infiltration_seed42.pt"
    base_sense.load_state_dict(torch.load(ckpt_ref, map_location=device), strict=False)

    fast_fp32 = FastSENSEMoE(base_sense, table_bits=18, use_fp16=False).to(device).eval()
    fast_fp16 = FastSENSEMoE(base_sense, table_bits=18, use_fp16=True).to(device).eval()

    # Also test torch.compile(mode="reduce-overhead") on ALL models that support it
    compiled_fast_fp32 = torch.compile(fast_fp32, mode="reduce-overhead")
    compiled_fast_fp16 = torch.compile(fast_fp16, mode="reduce-overhead")

    # Wrap MalMoE predict_probs in a clean nn.Module for torch.compile fairness
    class MalMoEInfer(nn.Module):
        def __init__(self, m, use_fp16=False):
            super().__init__()
            self.m = m
            self.use_fp16 = use_fp16
        def forward(self, src, dst, X, num_nodes: int):
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return self.m.predict_probs(src, dst, X, num_nodes)
            return self.m.predict_probs(src, dst, X, num_nodes)

    class SenseExactInfer(nn.Module):
        def __init__(self, m, use_fp16=False):
            super().__init__()
            self.m = m
            self.use_fp16 = use_fp16
        def forward(self, src, dst, X, num_nodes: int):
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return self.m.predict_probs(src, dst, X, num_nodes)
            return self.m.predict_probs(src, dst, X, num_nodes)

    mal_fp32 = MalMoEInfer(base_malmoe, use_fp16=False).eval()
    mal_fp16 = MalMoEInfer(base_malmoe, use_fp16=True).eval()
    sense_fp32 = SenseExactInfer(base_sense, use_fp16=False).eval()
    sense_fp16 = SenseExactInfer(base_sense, use_fp16=True).eval()

    # Try compiling MalMoE (static graph ops) and Exact SENSE (dynamic torch.unique may graph-break)
    compiled_mal_fp32 = torch.compile(mal_fp32, mode="reduce-overhead")
    compiled_mal_fp16 = torch.compile(mal_fp16, mode="reduce-overhead")
    compiled_sense_fp32 = torch.compile(sense_fp32)
    compiled_sense_fp16 = torch.compile(sense_fp16)

    for E in windows:
        U_target = min(E // 2, 40000)
        src, dst, X, N, actual_U = make_synthetic_graph(E, U_target, D, seed=42 + E, device=device)
        results[str(E)] = {"E": E, "N": N, "U": actual_U, "configs": {}}

        configs = [
            ("MalMoE_FP32_Eager", lambda: mal_fp32(src, dst, X, N)),
            ("MalMoE_FP16_Eager", lambda: mal_fp16(src, dst, X, N)),
            ("MalMoE_FP32_Compiled", lambda: compiled_mal_fp32(src, dst, X, N)),
            ("MalMoE_FP16_Compiled", lambda: compiled_mal_fp16(src, dst, X, N)),
            ("SENSE_Exact_FP32_Eager", lambda: sense_fp32(src, dst, X, N)),
            ("SENSE_Exact_FP16_Eager", lambda: sense_fp16(src, dst, X, N)),
            ("SENSE_Exact_FP32_Compiled", lambda: compiled_sense_fp32(src, dst, X, N)),
            ("SENSE_Exact_FP16_Compiled", lambda: compiled_sense_fp16(src, dst, X, N)),
            ("FastSENSE_FP32_Eager", lambda: fast_fp32(src, dst, X, N)),
            ("FastSENSE_FP16_Eager", lambda: fast_fp16(src, dst, X, N)),
            ("FastSENSE_FP32_Compiled", lambda: compiled_fast_fp32(src, dst, X, N)),
            ("FastSENSE_FP16_Compiled", lambda: compiled_fast_fp16(src, dst, X, N)),
        ]
        for cname, fn in configs:
            try:
                stats = bench_fn(fn, E, device, n_warmup=20, n_iters=100)
                results[str(E)]["configs"][cname] = stats
                print(
                    f"  [E={E:6d}] {cname:26s} | mean={stats['mean_ms']:7.3f}ms P95={stats['p95_ms']:7.3f}ms P99={stats['p99_ms']:7.3f}ms | {stats['throughput_Mflows_s']:6.3f} M/s | peak_d={stats['peak_vram_delta_MB']:6.1f}MB",
                    flush=True,
                )
            except Exception as ex:
                results[str(E)]["configs"][cname] = {"error": str(ex)[:200]}
                print(f"  [E={E:6d}] {cname:26s} | ERROR: {str(ex)[:120]}", flush=True)

    return results


def exact_m_fwd(src, dst, num_nodes):
    edge_key = src.to(torch.int64) * num_nodes + dst.to(torch.int64)
    uniq, inv, cnts = torch.unique(edge_key, return_inverse=True, return_counts=True)
    return cnts[inv].to(torch.float32), int(uniq.numel())


def hash_m_fwd(src, dst, table_bits):
    B = 1 << table_bits
    mask = B - 1
    s64, t64 = src.to(torch.int64), dst.to(torch.int64)
    h1 = ((s64 * 2654435761) ^ (t64 * 2246822519)) & mask
    h2 = (((s64 * 3266489917) ^ (t64 * 668265263)) & mask) + B
    cms = torch.zeros(2 * B, device=src.device, dtype=torch.float32)
    ones = torch.ones(src.shape[0], device=src.device, dtype=torch.float32)
    cms.index_add_(0, h1, ones)
    cms.index_add_(0, h2, ones)
    return torch.minimum(cms[h1], cms[h2]).clamp(min=1.0)


def part_b_hash_sweep(device):
    print("\n=== PART B: HASH TABLE SIZE & UNIQUE-EDGE DENSITY SWEEP ===", flush=True)
    bits_list = [14, 15, 16, 17, 18, 19, 20]
    synth_cases = [
        ("E50k_U2k", 50000, 2000),
        ("E50k_U10k", 50000, 10000),
        ("E50k_U50k", 50000, 50000),
        ("E200k_U150k", 200000, 150000),
    ]
    synth_res = {}
    for label, E, U_target in synth_cases:
        src, dst, _, N, actual_U = make_synthetic_graph(E, U_target, 42, seed=777 + U_target, device=device)
        m_ex, _ = exact_m_fwd(src, dst, N)
        topo_ex, _, _ = compute_invariant_topology(src, dst, N)
        synth_res[label] = {"E": E, "N": N, "actual_U": actual_U, "by_bits": {}}
        for b in bits_list:
            m_ha = hash_m_fwd(src, dst, b)
            coll_edge_rate = float((m_ha > m_ex + 0.5).float().mean().item())
            rel_m_err = float(((m_ha - m_ex).abs() / m_ex.clamp(min=1.0)).mean().item())
            nt_ha, et_ha, _, _ = compute_invariant_topology_hash(src, dst, N, table_bits=b)
            topo_ha = torch.cat([nt_ha[src], nt_ha[dst], et_ha], dim=1)
            diff = (topo_ha - topo_ex).abs()
            mae = float(diff.mean().item())
            maxae = float(diff.max().item())
            cms_mb = float((2 * (1 << b) * 4) / (1024.0 ** 2))
            synth_res[label]["by_bits"][str(b)] = {
                "B": 1 << b,
                "cms_MB": round(cms_mb, 3),
                "load_factor_U_over_B": round(actual_U / (1 << b), 4),
                "edge_collision_rate_pct": round(100.0 * coll_edge_rate, 4),
                "mean_rel_mult_err": round(rel_m_err, 5),
                "topo_30d_MAE": round(mae, 6),
                "topo_30d_MaxAE": round(maxae, 5),
            }
            print(
                f"  [Synth {label:11s} U={actual_U:6d}] bits={b} (B={1<<b:7d}, LF={actual_U/(1<<b):.3f}) | coll={100*coll_edge_rate:6.2f}% | topo_MAE={mae:.6f} | MaxAE={maxae:.4f}",
                flush=True,
            )

    # Real datasets: exact Macro-F1 loss across table_bits in 14..20 on cic_infiltration, ton_iot, bot_iot_strict
    real_res = {}
    real_ds = [
        ("cic_infiltration", f"{ROOT}/results/final_main/ckpts/SENSE_MoE_cic_infiltration_seed42.pt"),
        ("ton_iot", f"{ROOT}/results/final_main/ckpts/SENSE_MoE_ton_iot_seed42.pt"),
        ("bot_iot_strict", f"{ROOT}/results/supplementary/exp1_audit/ckpts/SENSE_MoE_bot_iot_strict_seed42.pt"),
    ]
    for ds, ckpt in real_ds:
        if not os.path.exists(ckpt):
            print(f"  [Real {ds}] ckpt missing ({ckpt}), skipping", flush=True)
            continue
        data = load_dataset_graphs(ds)
        te, D = data["test"], data["meta"]["feat_dim"]
        base = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device)
        base.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
        base.eval()

        exact_eval = evaluate_predictor_on_suite(
            lambda g: base.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes).cpu().numpy(),
            te, seed=2026
        )
        ex_ov = exact_eval["SUMMARY"]["Overall_macro_f1"]
        ex_p5 = exact_eval["P5_Unseen_ScaleUp"]["macro_f1"]

        # Measure unique edges on P0 test graphs
        u_counts = []
        for g in te:
            _, u = exact_m_fwd(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), g.num_nodes)
            u_counts.append(u)

        real_res[ds] = {
            "mean_unique_edges_P0": round(float(np.mean(u_counts)), 1),
            "max_unique_edges_P0": int(np.max(u_counts)),
            "exact_Overall_f1": round(ex_ov, 5),
            "exact_P5_f1": round(ex_p5, 5),
            "by_bits": {},
        }
        for b in bits_list:
            fast_b = FastSENSEMoE(base, table_bits=b, use_fp16=True).to(device).eval()
            ev = evaluate_predictor_on_suite(
                lambda g, _m=fast_b: _m.predict_probs(torch.as_tensor(g.src, device=device), torch.as_tensor(g.dst, device=device), torch.as_tensor(g.X, device=device), g.num_nodes).cpu().numpy(),
                te, seed=2026
            )
            # Compute average collision rate & topo MAE across test graphs
            colls, maes = [], []
            with torch.no_grad():
                for g in te:
                    s = torch.as_tensor(g.src, device=device)
                    t = torch.as_tensor(g.dst, device=device)
                    me, _ = exact_m_fwd(s, t, g.num_nodes)
                    mh = hash_m_fwd(s, t, b)
                    colls.append(float((mh > me + 0.5).float().mean().item()))
                    topo_e, _, _ = compute_invariant_topology(s, t, g.num_nodes)
                    nth, eth, _, _ = compute_invariant_topology_hash(s, t, g.num_nodes, table_bits=b)
                    maes.append(float((torch.cat([nth[s], nth[t], eth], 1) - topo_e).abs().mean().item()))
            ov = ev["SUMMARY"]["Overall_macro_f1"]
            p5 = ev["P5_Unseen_ScaleUp"]["macro_f1"]
            real_res[ds]["by_bits"][str(b)] = {
                "edge_collision_rate_pct": round(100.0 * float(np.mean(colls)), 4),
                "topo_30d_MAE": round(float(np.mean(maes)), 6),
                "Overall_f1": round(ov, 5),
                "Overall_f1_loss": round(ex_ov - ov, 5),
                "P5_f1": round(p5, 5),
                "P5_f1_loss": round(ex_p5 - p5, 5),
            }
            print(
                f"  [Real {ds:16s}] bits={b} | coll={100*np.mean(colls):6.3f}% | MAE={np.mean(maes):.6f} | OvF1={ov:.5f} (loss={ex_ov-ov:+.5f}) | P5_loss={ex_p5-p5:+.5f}",
                flush=True,
            )

    return {"synthetic_density_sweep": synth_res, "real_dataset_f1_sweep": real_res}


def part_c_e2e_pipeline(device, D=42):
    print("\n=== PART C: END-TO-END FLOW PROCESSING PIPELINE BREAKDOWN ===", flush=True)
    rng = np.random.default_rng(999)
    base_sense = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device).eval()
    base_malmoe = MalMoEModel(D, hidden_dim=128, use_graph_input=True, hard_select=True).to(device).eval()
    fast_fp16 = FastSENSEMoE(base_sense, table_bits=18, use_fp16=True).to(device).eval()
    compiled_fast_fp16 = torch.compile(fast_fp16, mode="reduce-overhead")

    mean_vec = rng.normal(0, 1, size=(1, D)).astype(np.float32)
    inv_std_vec = np.ones((1, D), dtype=np.float32)

    out = {}
    for E in [5000, 50000, 200000]:
        N_hosts = max(512, E // 10)
        # Generate realistic IPv4 string columns + raw float32 features
        ip_pool = np.array([f"192.168.{(i >> 8) & 255}.{i & 255}" for i in range(N_hosts)], dtype=object)
        src_ips = ip_pool[rng.integers(0, N_hosts, size=E)]
        dst_ips = ip_pool[rng.integers(0, N_hosts, size=E)]
        # Integer IPv4 representation (what DPDK / NetFlow v9 / eBPF exports directly!)
        src_u32 = rng.integers(0, N_hosts, size=E, dtype=np.int64)
        dst_u32 = rng.integers(0, N_hosts, size=E, dtype=np.int64)
        raw_X = np.abs(rng.standard_normal((E, D)).astype(np.float32)) * 100.0

        # Stage A1: CPU string IP factorize (CSV/PCAP text path)
        t_str_list = []
        for _ in range(15):
            t0 = time.perf_counter()
            both = np.concatenate([src_ips, dst_ips])
            codes, uniq = pd.factorize(both, sort=False)
            src_idx = codes[:E].astype(np.int64)
            dst_idx = codes[E:].astype(np.int64)
            n_nodes = len(uniq)
            t_str_list.append((time.perf_counter() - t0) * 1000.0)
        t_ip_str_ms = float(np.median(t_str_list))

        # Stage A2: CPU int32/int64 IPv4 hash/reindex (NetFlow/eBPF binary path)
        t_int_list = []
        for _ in range(25):
            t0 = time.perf_counter()
            both_u = np.concatenate([src_u32, dst_u32])
            codes, uniq = pd.factorize(both_u, sort=False)
            src_idx_u = codes[:E]
            dst_idx_u = codes[E:]
            n_nodes_u = len(uniq)
            t_int_list.append((time.perf_counter() - t0) * 1000.0)
        t_ip_int_ms = float(np.median(t_int_list))

        # Stage B: CPU signed_log1p + StandardScaler
        t_prep_list = []
        for _ in range(25):
            t0 = time.perf_counter()
            X_log = np.sign(raw_X) * np.log1p(np.abs(raw_X))
            X_sc = (X_log - mean_vec) * inv_std_vec
            t_prep_list.append((time.perf_counter() - t0) * 1000.0)
        t_prep_ms = float(np.median(t_prep_list))

        # Stage C1: Pageable H2D transfer
        src_cpu = torch.from_numpy(src_idx_u)
        dst_cpu = torch.from_numpy(dst_idx_u)
        X_cpu = torch.from_numpy(X_sc)
        t_h2d_page = []
        for _ in range(30):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            s_g = src_cpu.to(device)
            d_g = dst_cpu.to(device)
            x_g = X_cpu.to(device)
            torch.cuda.synchronize(device)
            t_h2d_page.append((time.perf_counter() - t0) * 1000.0)
        t_h2d_page_ms = float(np.median(t_h2d_page))

        # Stage C2: Pinned-memory H2D transfer
        src_pin = src_cpu.pin_memory()
        dst_pin = dst_cpu.pin_memory()
        X_pin = X_cpu.pin_memory()
        t_h2d_pin = []
        for _ in range(30):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            s_g = src_pin.to(device, non_blocking=True)
            d_g = dst_pin.to(device, non_blocking=True)
            x_g = X_pin.to(device, non_blocking=True)
            torch.cuda.synchronize(device)
            t_h2d_pin.append((time.perf_counter() - t0) * 1000.0)
        t_h2d_pin_ms = float(np.median(t_h2d_pin))

        # Stage D: GPU inference
        gpu_fast = bench_fn(lambda: compiled_fast_fp16(s_g, d_g, x_g, int(n_nodes_u)), E, device, n_warmup=20, n_iters=100)["mean_ms"]
        gpu_exact = bench_fn(lambda: base_sense.predict_probs(s_g, d_g, x_g, int(n_nodes_u)), E, device, n_warmup=20, n_iters=100)["mean_ms"]
        gpu_mal = bench_fn(lambda: base_malmoe.predict_probs(s_g, d_g, x_g, int(n_nodes_u)), E, device, n_warmup=20, n_iters=100)["mean_ms"]

        e2e_csv_fast = t_ip_str_ms + t_prep_ms + t_h2d_page_ms + gpu_fast
        e2e_bin_fast = t_ip_int_ms + t_prep_ms + t_h2d_pin_ms + gpu_fast
        e2e_bin_exact = t_ip_int_ms + t_prep_ms + t_h2d_pin_ms + gpu_exact
        e2e_bin_mal = t_ip_int_ms + t_prep_ms + t_h2d_pin_ms + gpu_mal

        # Also: GPU-on-device preprocessing (when raw features + int32 IPs are streamed directly via pinned memory to GPU!)
        raw_X_pin = torch.from_numpy(raw_X).pin_memory()
        mean_g = torch.from_numpy(mean_vec).to(device)
        inv_std_g = torch.from_numpy(inv_std_vec).to(device)
        t_gpu_prep = []
        for _ in range(50):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            x_raw_g = raw_X_pin.to(device, non_blocking=True)
            x_norm_g = (torch.sign(x_raw_g) * torch.log1p(torch.abs(x_raw_g)) - mean_g) * inv_std_g
            torch.cuda.synchronize(device)
            t_gpu_prep.append((time.perf_counter() - t0) * 1000.0)
        t_h2d_plus_gpu_prep_ms = float(np.median(t_gpu_prep))
        e2e_gpuprep_fast = t_ip_int_ms + t_h2d_plus_gpu_prep_ms + gpu_fast

        out[str(E)] = {
            "stage_ms": {
                "cpu_ip_str_factorize": round(t_ip_str_ms, 3),
                "cpu_ip_int_factorize": round(t_ip_int_ms, 3),
                "cpu_log1p_scaler": round(t_prep_ms, 3),
                "h2d_pageable": round(t_h2d_page_ms, 3),
                "h2d_pinned": round(t_h2d_pin_ms, 3),
                "h2d_pinned_plus_gpu_log1p_scaler": round(t_h2d_plus_gpu_prep_ms, 3),
                "gpu_FastSENSE_FP16_Compiled": round(gpu_fast, 3),
                "gpu_SENSE_Exact_FP32_Eager": round(gpu_exact, 3),
                "gpu_MalMoE_FP32_Eager": round(gpu_mal, 3),
            },
            "throughput_Mflows_s": {
                "GPU_only_FastSENSE_FP16_Compiled": round((E / (gpu_fast / 1000.0)) / 1e6, 3),
                "GPU_only_SENSE_Exact_FP32_Eager": round((E / (gpu_exact / 1000.0)) / 1e6, 3),
                "GPU_only_MalMoE_FP32_Eager": round((E / (gpu_mal / 1000.0)) / 1e6, 3),
                "E2E_CSV_StringIP_FastSENSE": round((E / (e2e_csv_fast / 1000.0)) / 1e6, 3),
                "E2E_BinaryIP_CPUprep_FastSENSE": round((E / (e2e_bin_fast / 1000.0)) / 1e6, 3),
                "E2E_BinaryIP_CPUprep_SENSE_Exact": round((E / (e2e_bin_exact / 1000.0)) / 1e6, 3),
                "E2E_BinaryIP_CPUprep_MalMoE": round((E / (e2e_bin_mal / 1000.0)) / 1e6, 3),
                "E2E_BinaryIP_GPUprep_FastSENSE": round((E / (e2e_gpuprep_fast / 1000.0)) / 1e6, 3),
            },
        }
        print(
            f"  [E2E E={E:6d}] GPU_Fast={gpu_fast:.2f}ms ({out[str(E)]['throughput_Mflows_s']['GPU_only_FastSENSE_FP16_Compiled']:.2f}M/s) | "
            f"CPU_ip_str={t_ip_str_ms:.2f}ms, CPU_ip_int={t_ip_int_ms:.2f}ms, CPU_prep={t_prep_ms:.2f}ms, H2D_pin={t_h2d_pin_ms:.2f}ms | "
            f"E2E_CSV={out[str(E)]['throughput_Mflows_s']['E2E_CSV_StringIP_FastSENSE']:.2f}M/s, "
            f"E2E_BinCPU={out[str(E)]['throughput_Mflows_s']['E2E_BinaryIP_CPUprep_FastSENSE']:.2f}M/s, "
            f"E2E_BinGPUprep={out[str(E)]['throughput_Mflows_s']['E2E_BinaryIP_GPUprep_FastSENSE']:.2f}M/s",
            flush=True,
        )
    return out



def part_d_exp3_expert_timing(device, D=42):
    """Exact GPU inference latency & throughput for SENSE-2E (Rel+Topo), SENSE-3E (Flow+Rel+Topo), SENSE-4E (Full)
    computing ONLY the active expert inputs and active experts (no wasted masked compute!)."""
    print("\n=== PART D: EXP 3 EXPERT-COUNT LATENCY & THROUGHPUT (2E vs 3E vs 4E) ===", flush=True)
    base = InvMoEv3Model(D, hidden_dim=128, fuse_mode="prob").to(device).eval()
    base.load_state_dict(torch.load(f"{ROOT}/results/final_main/ckpts/SENSE_MoE_cic_infiltration_seed42.pt", map_location=device), strict=False)
    def _scatter_mean(x, idx, num_nodes):
        out = torch.zeros((num_nodes, x.shape[1]), device=x.device, dtype=x.dtype)
        cnt = torch.zeros((num_nodes, 1), device=x.device, dtype=x.dtype)
        out.index_add_(0, idx, x)
        cnt.index_add_(0, idx, torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype))
        return out / cnt.clamp(min=1.0)
    def _graph_znorm(x):
        mu = x.mean(dim=0, keepdim=True)
        sd = x.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
        return ((x - mu) / sd).clamp(-5.0, 5.0)

    alpha_c = F.softplus(base.raw_alpha_c)
    lam_g = F.softplus(base.raw_lambda_g)
    eta_e = F.softplus(base.raw_eta_e)

    def run_subset(src, dst, X, N, active_idx):
        embs_dict = {}
        if 0 in active_idx:
            embs_dict[0] = X
        if 1 in active_idx:
            ho_p = _scatter_mean(X, src, N)
            hi_p = _scatter_mean(X, dst, N)
            embs_dict[1] = torch.cat([X, ho_p[src], hi_p[dst], hi_p[src], ho_p[dst]], dim=1)
        if 2 in active_idx:
            Xh = _graph_znorm(X)
            ho_r = _scatter_mean(Xh, src, N)
            hi_r = _scatter_mean(Xh, dst, N)
            embs_dict[2] = torch.cat([Xh, ho_r[src], hi_r[dst], Xh - ho_r[src], Xh - hi_r[dst]], dim=1)
        if 3 in active_idx:
            topo30, _, _ = compute_invariant_topology(src, dst, N)
            embs_dict[3] = topo30
        logits = [base.experts[k](embs_dict[k]) for k in active_idx]
        probs = torch.stack([F.softmax(lg / base.expert_temps[k].clamp(0.5, 5.0), dim=-1) for lg, k in zip(logits, active_idx)], dim=1)
        dgs, des = [], []
        for k in active_idx:
            em = embs_dict[k]
            mu = em.mean(0); sd = em.std(0, unbiased=False)
            zm = (mu - getattr(base, f"ref_mu_mean_{k}")).abs() / getattr(base, f"ref_mu_std_{k}")
            zs = (torch.log(sd.clamp(min=1e-4)) - getattr(base, f"ref_lstd_mean_{k}")).abs() / getattr(base, f"ref_lstd_std_{k}")
            d = 0.5 * (zm + zs)
            topk = max(1, d.numel() // 4)
            dgs.append(0.5 * d.mean() + 0.5 * torch.topk(d, topk).values.mean())
            ze = (em - getattr(base, f"ref_edge_mu_{k}")) / getattr(base, f"ref_edge_std_{k}")
            des.append((ze * ze).mean(dim=1))
        dg = torch.stack(dgs)
        de = torch.stack(des, dim=1)
        ent = -(probs * torch.log(probs.clamp(min=1e-7))).sum(dim=-1) / np.log(2.0)
        conf = (1.0 - ent).clamp(0.0, 1.0)
        vp = base.val_prior[list(active_idx)].unsqueeze(0)
        g = vp + alpha_c * conf - lam_g * (0.5 * F.softplus(dg - base.tau_g) + 0.5 * (dg - dg.min()).clamp(min=0.0)).unsqueeze(0) - eta_e * F.softplus(torch.log1p(de.clamp(min=0.0)) - base.tau_e)
        w = F.softmax(g, dim=-1)
        return (w * probs[:, :, 1]).sum(dim=1)

    subsets = [
        ("SENSE_2E_RelTopo", [2, 3]),
        ("SENSE_3E_FlowRelTopo", [0, 2, 3]),
        ("SENSE_4E_Full", [0, 1, 2, 3]),
    ]
    out = {}
    for E in [5000, 50000, 200000]:
        src, dst, X, N, _ = make_synthetic_graph(E, min(E // 2, 40000), D, seed=101 + E, device=device)
        out[str(E)] = {}
        for name, idx in subsets:
            eff_p = int(sum(p.numel() for k in idx for p in base.experts[k].parameters())) + 5
            st = bench_fn(lambda _idx=idx: run_subset(src, dst, X, N, _idx), E, device, n_warmup=15, n_iters=60)
            st["active_params"] = eff_p
            out[str(E)][name] = st
            print(f"  [Exp3-Time E={E:6d}] {name:22s} (P={eff_p:7,d}) | mean={st['mean_ms']:7.3f}ms P95={st['p95_ms']:7.3f}ms | {st['throughput_Mflows_s']:6.3f} M/s", flush=True)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=2)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Running Exp 6 on GPU {args.gpu}: {gpu_name}, PyTorch {torch.__version__}", flush=True)

    out_path = f"{OUT_DIR}/exp6_system_audit.json"
    res = {"gpu": gpu_name, "pytorch_version": torch.__version__}
    for key, fn in [
        ("part_a_strict_gpu", lambda: part_a_strict_gpu_benchmark(device, D=42)),
        ("part_b_hash_sweep", lambda: part_b_hash_sweep(device)),
        ("part_c_e2e_pipeline", lambda: part_c_e2e_pipeline(device, D=42)),
        ("part_d_exp3_timing", lambda: part_d_exp3_expert_timing(device, D=42)),
    ]:
        res[key] = fn()
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
    print(f"\nSaved Exp 6 results to {out_path}", flush=True)
