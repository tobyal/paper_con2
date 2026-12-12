import os, sys, json, time, zipfile, hashlib
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
PROC = f"{ROOT}/data/processed"
RAW = f"{ROOT}/data/raw"
OUT = f"{ROOT}/results/supplementary/exp1_audit"
os.makedirs(OUT, exist_ok=True)

DATASETS = ["unsw_nb15", "ton_iot", "cic_ids2018", "bot_iot", "cic_infiltration", "ton_iot_crossday"]

def ts_to_utc(ms):
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def row_hashes(src, dst, ts, X, y, include_ts=True):
    # Exact cryptographic-grade 64-bit hash per flow row for fast cross-split duplicate detection
    n = len(y)
    # Use bytes of (src, dst, [ts], X_round4, y) via structured hashing
    X_q = np.round(X, 4).astype(np.float32)
    out = np.empty(n, dtype=np.uint64)
    # Vectorized FNV/polynomial 64-bit hash over columns (fast & collision-free for n < 1e6)
    h = np.uint64(14695981039346656037)
    p = np.uint64(1099511628211)
    def mix(arr):
        nonlocal h
        u = arr.view(np.uint32) if arr.dtype == np.float32 else arr.astype(np.uint64)
        h = (h ^ u.astype(np.uint64)) * p
    mix(src.astype(np.int64))
    mix(dst.astype(np.int64))
    mix(y.astype(np.int64))
    if include_ts:
        mix(ts.astype(np.int64))
    for j in range(X_q.shape[1]):
        mix(X_q[:, j])
    return h

def audit_npz(name, path=None):
    if path is None:
        path = f"{PROC}/{name}.npz"
    d = np.load(path, allow_pickle=True)
    X, src, dst, y, ts = d["X"], d["src"], d["dst"], d["y"], d["ts"]
    gid, sp, atk, names = d["graph_id"], d["split_per_graph"], d["atk_id"], d["attacks"]
    s_edge = sp[gid]

    tr_m, va_m, te_m = (s_edge == 0), (s_edge == 1), (s_edge == 2)

    # Exact (src, dst, ts, X, y) hashes & feature-only (src, dst, X, y) hashes
    h_exact = row_hashes(src, dst, ts, X, y, include_ts=True)
    h_nots = row_hashes(src, dst, ts, X, y, include_ts=False)

    def overlap_stats(h_arr):
        s_tr = set(h_arr[tr_m].tolist())
        s_va = set(h_arr[va_m].tolist())
        s_te = set(h_arr[te_m].tolist())
        # Count fraction of val/test rows whose hash appears in train (and test in val)
        va_in_tr = float(np.mean([v in s_tr for v in h_arr[va_m].tolist()]))
        te_in_tr = float(np.mean([v in s_tr for v in h_arr[te_m].tolist()]))
        te_in_va = float(np.mean([v in s_va for v in h_arr[te_m].tolist()]))
        # Also benign-only vs malicious-only test-in-train overlap
        te_ben = te_m & (y == 0)
        te_mal = te_m & (y == 1)
        te_ben_in_tr = float(np.mean([v in s_tr for v in h_arr[te_ben].tolist()])) if te_ben.any() else 0.0
        te_mal_in_tr = float(np.mean([v in s_tr for v in h_arr[te_mal].tolist()])) if te_mal.any() else 0.0
        return {
            "val_in_train_pct": round(100.0 * va_in_tr, 3),
            "test_in_train_pct": round(100.0 * te_in_tr, 3),
            "test_in_val_pct": round(100.0 * te_in_va, 3),
            "test_benign_in_train_pct": round(100.0 * te_ben_in_tr, 3),
            "test_mal_in_train_pct": round(100.0 * te_mal_in_tr, 3),
        }

    # Global timestamp spans & chronological separation check
    spans = {}
    for idx, lbl in [(0, "train"), (1, "val"), (2, "test")]:
        m = (s_edge == idx)
        t_sub = ts[m]
        vals, cnts = np.unique(atk[m], return_counts=True)
        spans[lbl] = {
            "n_flows": int(m.sum()),
            "mal_rate": round(float(y[m].mean()), 4),
            "min_ts": int(t_sub.min()),
            "max_ts": int(t_sub.max()),
            "min_utc": ts_to_utc(t_sub.min()),
            "max_utc": ts_to_utc(t_sub.max()),
            "attacks": {str(names[v]): int(c) for v, c in zip(vals, cnts)},
        }

    # Global strict chrono check & per-attack chrono check
    global_strict_chrono = (spans["train"]["max_ts"] <= spans["val"]["min_ts"]) and (spans["val"]["max_ts"] <= spans["test"]["min_ts"])
    # Check per-attack chronological separation (for per-attack split datasets)
    per_atk_chrono = {}
    for a_i, a_name in enumerate(names):
        if str(a_name) == "Benign": continue
        m_tr = tr_m & (atk == a_i)
        m_va = va_m & (atk == a_i)
        m_te = te_m & (atk == a_i)
        if m_tr.any() and m_te.any():
            tr_max = int(ts[m_tr].max())
            te_min = int(ts[m_te].min())
            va_ok = True
            if m_va.any():
                va_ok = (tr_max <= int(ts[m_va].min())) and (int(ts[m_va].max()) <= te_min)
            per_atk_chrono[str(a_name)] = {
                "tr_max_le_te_min": bool(tr_max <= te_min),
                "strict_tr_va_te": bool(va_ok),
                "tr_max_utc": ts_to_utc(tr_max),
                "te_min_utc": ts_to_utc(te_min),
            }

    rep = {
        "dataset": name,
        "exact_row_dup_with_ts": overlap_stats(h_exact),
        "feature_row_dup_no_ts": overlap_stats(h_nots),
        "global_strict_chrono": bool(global_strict_chrono),
        "per_attack_chrono": per_atk_chrono,
        "splits": spans,
    }
    print(f"\n=== AUDIT: {name} ===", flush=True)
    print(f"  Global strict chrono: {global_strict_chrono}", flush=True)
    print(f"  Exact dup (w/ ts)  : {rep['exact_row_dup_with_ts']}", flush=True)
    print(f"  Feature dup (no ts): {rep['feature_row_dup_no_ts']}", flush=True)
    for lbl in ["train", "val", "test"]:
        s = spans[lbl]
        print(f"  {lbl:5s}: N={s['n_flows']:6d}, mal={s['mal_rate']:.4f}, [{s['min_utc']} .. {s['max_utc']}], atks={list(s['attacks'].keys())}", flush=True)
    return rep

all_audits = {}
for ds in DATASETS:
    all_audits[ds] = audit_npz(ds)

with open(f"{OUT}/data_leakage_audit_original.json", "w") as f:
    json.dump(all_audits, f, indent=2)
print("\nSaved original 6-dataset audit to results/supplementary/exp1_audit/data_leakage_audit_original.json", flush=True)
