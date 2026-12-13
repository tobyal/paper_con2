"""
Build strictly chronological, deduplicated 30-second-window directed flow graphs
from LITNET-2020 ALLinONE.zip (allFlows.csv) with ZERO label-generation leakage features.

Episodic nature is explicitly preserved and documented (no artificial timestamp remapping).
"""
import os, json, time, zipfile
from collections import defaultdict, Counter
import numpy as np
import pandas as pd

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
ZPATH = f"{ROOT}/data/raw/realworld/litnet2020/ALLinONE.zip"
OUT_NPZ = f"{ROOT}/data/processed/litnet2020_realworld.npz"
OUT_META = f"{ROOT}/results/supplementary/exp8_realworld_temporal/litnet2020_windows_meta.json"
os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
os.makedirs(os.path.dirname(OUT_META), exist_ok=True)

WIN_SEC = 30
MIN_FLOWS_PER_WIN = 1000  # Pre-defined density threshold excluding tiny stray 11-flow inter-month pings
FEAT_NAMES = [
    "td", "sp", "dp", "sp_wk", "dp_wk",
    "pr_tcp", "pr_udp", "pr_icmp", "pr_other",
    "flag_u", "flag_a", "flag_p", "flag_r", "flag_s", "flag_f",
    "stos", "ipkt", "ibyt", "bytes_per_pkt", "pkts_per_sec", "bytes_per_sec",
]
USECOLS = [
    "ts_year", "ts_month", "ts_day", "ts_hour", "ts_min", "ts_second",
    "td", "sa", "da", "sp", "dp", "pr",
    "_flag1", "_flag2", "_flag3", "_flag4", "_flag5", "_flag6",
    "stos", "ipkt", "ibyt", "attack_t", "attack_a",
]

# Strict chronological episode boundaries (calendar dates, zero overlap)
TRAIN_END_TS = int(pd.Timestamp("2020-01-20 00:00:00").timestamp())
VAL_END_TS   = int(pd.Timestamp("2020-01-28 00:00:00").timestamp())


def extract_features_np(df: pd.DataFrame) -> np.ndarray:
    td = pd.to_numeric(df["td"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32)
    sp = pd.to_numeric(df["sp"], errors="coerce").fillna(0.0).clip(0.0, 65535.0).to_numpy(dtype=np.float32)
    dp = pd.to_numeric(df["dp"], errors="coerce").fillna(0.0).clip(0.0, 65535.0).to_numpy(dtype=np.float32)
    sp_wk = (sp < 1024.0).astype(np.float32)
    dp_wk = (dp < 1024.0).astype(np.float32)

    pr_s = df["pr"].astype(str).str.strip().str.upper()
    pr_tcp = (pr_s == "TCP").astype(np.float32).to_numpy()
    pr_udp = (pr_s == "UDP").astype(np.float32).to_numpy()
    pr_icmp = pr_s.isin(["ICMP", "ICMP6"]).astype(np.float32).to_numpy()
    pr_other = ((pr_tcp + pr_udp + pr_icmp) < 0.5).astype(np.float32)

    # TCP flags U, A, P, R, S, F from _flag1.._flag6
    f_u = (df["_flag1"].astype(str).str.strip() == "U").astype(np.float32).to_numpy()
    f_a = (df["_flag2"].astype(str).str.strip() == "A").astype(np.float32).to_numpy()
    f_p = (df["_flag3"].astype(str).str.strip() == "P").astype(np.float32).to_numpy()
    f_r = (df["_flag4"].astype(str).str.strip() == "R").astype(np.float32).to_numpy()
    f_s = (df["_flag5"].astype(str).str.strip() == "S").astype(np.float32).to_numpy()
    f_f = (df["_flag6"].astype(str).str.strip() == "F").astype(np.float32).to_numpy()

    stos = pd.to_numeric(df["stos"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    ipkt = pd.to_numeric(df["ipkt"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32)
    ibyt = pd.to_numeric(df["ibyt"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32)

    bpp = ibyt / np.maximum(ipkt, 1.0)
    pps = ipkt / (td + 1e-3)
    bps = ibyt / (td + 1e-3)

    X = np.stack([
        td, sp, dp, sp_wk, dp_wk,
        pr_tcp, pr_udp, pr_icmp, pr_other,
        f_u, f_a, f_p, f_r, f_s, f_f,
        stos, ipkt, ibyt, bpp, pps, bps,
    ], axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def main():
    t0 = time.time()
    print("Pass 1: Streaming LITNET-2020 ALLinONE.zip, deduplicating & bucketing by 30s window...", flush=True)

    # Accumulate per-30s-window chunks in memory (only ~35M deduplicated flows -> ~3.5 GB in 503 GB RAM!)
    win_data = defaultdict(lambda: {"sa": [], "da": [], "X": [], "y": [], "at": Counter(), "seen_h": set()})
    total_raw = 0
    total_kept_dedup = 0

    with zipfile.ZipFile(ZPATH, "r") as zf:
        with zf.open("allFlows.csv") as f:
            for ci, chunk in enumerate(pd.read_csv(f, usecols=USECOLS, chunksize=1_000_000, low_memory=False)):
                total_raw += len(chunk)
                y_col = pd.to_numeric(chunk["ts_year"], errors="coerce").fillna(0).astype(np.int64)
                mo = pd.to_numeric(chunk["ts_month"], errors="coerce").fillna(1).astype(np.int64)
                da = pd.to_numeric(chunk["ts_day"], errors="coerce").fillna(1).astype(np.int64)
                hr = pd.to_numeric(chunk["ts_hour"], errors="coerce").fillna(0).astype(np.int64)
                mi = pd.to_numeric(chunk["ts_min"], errors="coerce").fillna(0).astype(np.int64)
                se = pd.to_numeric(chunk["ts_second"], errors="coerce").fillna(0).astype(np.int64)
                dt = pd.to_datetime(
                    {"year": y_col, "month": mo, "day": da, "hour": hr, "minute": mi, "second": se},
                    errors="coerce"
                )
                valid = dt.notna().to_numpy()
                if not valid.all():
                    chunk = chunk.loc[valid].reset_index(drop=True)
                    dt = dt.loc[valid].reset_index(drop=True)
                epoch_s = (dt.astype("int64") // 10**9).to_numpy(dtype=np.int64)
                win_ids = epoch_s // WIN_SEC

                # Exact tuple hash within window (exact match across files sharing same second!)
                sa_s = chunk["sa"].astype(str)
                da_s = chunk["da"].astype(str)
                h_df = pd.DataFrame({
                    "ts": epoch_s, "sa": sa_s, "da": da_s,
                    "sp": chunk["sp"].astype(str), "dp": chunk["dp"].astype(str),
                    "pr": chunk["pr"].astype(str), "ipkt": chunk["ipkt"].astype(str),
                    "ibyt": chunk["ibyt"].astype(str),
                })
                hv = pd.util.hash_pandas_object(h_df, index=False).to_numpy(dtype=np.uint64)
                X_all = extract_features_np(chunk)
                y_all = (pd.to_numeric(chunk["attack_a"], errors="coerce").fillna(0).to_numpy() > 0).astype(np.int8)
                at_all = chunk["attack_t"].astype(str).to_numpy()

                # Group by win_id cleanly using argsort
                order = np.argsort(win_ids, kind="mergesort")
                w_sorted = win_ids[order]
                splits = np.flatnonzero(np.diff(w_sorted)) + 1
                starts = np.concatenate([[0], splits])
                ends = np.concatenate([splits, [len(w_sorted)]])

                for st, en in zip(starts, ends):
                    wid = int(w_sorted[st])
                    idx = order[st:en]
                    # Deduplicate against seen hashes in this exact 30s window
                    seen = win_data[wid]["seen_h"]
                    h_sub = hv[idx]
                    # Vectorized fast path when window hasn't been seen yet
                    if len(seen) == 0:
                        u_h, first_pos = np.unique(h_sub, return_index=True)
                        first_pos.sort()
                        keep_idx = idx[first_pos]
                        seen.update(u_h.tolist())
                    else:
                        keep_mask = np.fromiter((int(h) not in seen for h in h_sub), dtype=bool, count=len(h_sub))
                        if not keep_mask.any():
                            continue
                        sub_idx = idx[keep_mask]
                        u_h, first_pos = np.unique(hv[sub_idx], return_index=True)
                        first_pos.sort()
                        keep_idx = sub_idx[first_pos]
                        seen.update(u_h.tolist())

                    total_kept_dedup += len(keep_idx)
                    wd = win_data[wid]
                    wd["sa"].append(sa_s.iloc[keep_idx].to_numpy(dtype=object))
                    wd["da"].append(da_s.iloc[keep_idx].to_numpy(dtype=object))
                    wd["X"].append(X_all[keep_idx])
                    wd["y"].append(y_all[keep_idx])
                    for k, v in Counter(at_all[keep_idx]).items():
                        wd["at"][k] += v

                if (ci + 1) % 5 == 0:
                    print(f"  chunk {ci+1}: raw={total_raw:,}, dedup_kept={total_kept_dedup:,}, wins={len(win_data)} ({time.time()-t0:.1f}s)", flush=True)

    print(f"Finished Pass 1: raw={total_raw:,}, dedup_kept={total_kept_dedup:,}, total_30s_wins={len(win_data)} ({time.time()-t0:.1f}s)", flush=True)

    # Filter strictly by pre-defined MIN_FLOWS_PER_WIN and sort chronologically
    kept_wids = []
    dropped_wins = 0
    dropped_flows = 0
    for wid in sorted(win_data.keys()):
        n_f = sum(len(a) for a in win_data[wid]["y"])
        if n_f >= MIN_FLOWS_PER_WIN:
            kept_wids.append(wid)
        else:
            dropped_wins += 1
            dropped_flows += n_f
            del win_data[wid]

    print(f"Kept {len(kept_wids)} 30s windows (>= {MIN_FLOWS_PER_WIN} flows); dropped {dropped_wins} sparse windows ({dropped_flows:,} flows).", flush=True)

    # First pass over kept Train windows to compute signed_log1p + StandardScaler stats strictly on Train!
    train_sum = np.zeros(len(FEAT_NAMES), dtype=np.float64)
    train_sq = np.zeros(len(FEAT_NAMES), dtype=np.float64)
    train_n = 0

    for wid in kept_wids:
        ts_start = wid * WIN_SEC
        if ts_start < TRAIN_END_TS:
            for Xc in win_data[wid]["X"]:
                Xl = np.sign(Xc) * np.log1p(np.abs(Xc)).astype(np.float64)
                train_sum += Xl.sum(axis=0)
                train_sq += (Xl * Xl).sum(axis=0)
                train_n += len(Xl)

    mu = (train_sum / max(train_n, 1)).astype(np.float32)
    var = np.maximum(train_sq / max(train_n, 1) - mu.astype(np.float64) ** 2, 1e-8)
    sd = np.sqrt(var).astype(np.float32)
    sd = np.where(sd < 1e-4, 1.0, sd).astype(np.float32)

    # Assemble flat arrays with per-graph local node reindexing (0..N_g-1)
    all_src, all_dst, all_X, all_y = [], [], [], []
    graph_offsets = [0]
    graph_num_nodes = []
    graph_splits = []  # 0=train, 1=val, 2=test
    win_meta = []

    for gi, wid in enumerate(kept_wids):
        wd = win_data.pop(wid)
        ts_start = wid * WIN_SEC
        if ts_start < TRAIN_END_TS:
            sp_id, sp_name = 0, "train"
        elif ts_start < VAL_END_TS:
            sp_id, sp_name = 1, "val"
        else:
            sp_id, sp_name = 2, "test"

        sa_arr = np.concatenate(wd["sa"])
        da_arr = np.concatenate(wd["da"])
        X_raw = np.concatenate(wd["X"], axis=0)
        y_arr = np.concatenate(wd["y"]).astype(np.int8)

        # Raw natural stats BEFORE normalization (for Part A Natural Graph Drift Observation!)
        mean_bpp = float(X_raw[:, FEAT_NAMES.index("bytes_per_pkt")].mean())
        med_bpp = float(np.median(X_raw[:, FEAT_NAMES.index("bytes_per_pkt")]))
        mean_td = float(X_raw[:, FEAT_NAMES.index("td")].mean())

        # Reindex IPs locally within this 30s graph (IPs used strictly for graph topology!)
        both = np.concatenate([sa_arr, da_arr])
        codes, uniq_ips = pd.factorize(both, sort=False)
        E = len(sa_arr)
        s_idx = codes[:E].astype(np.int32)
        d_idx = codes[E:].astype(np.int32)
        n_nodes = int(len(uniq_ips))

        # Apply Train-fitted signed_log1p + StandardScaler
        X_log = np.sign(X_raw) * np.log1p(np.abs(X_raw))
        X_norm = np.clip((X_log - mu[None, :]) / sd[None, :], -10.0, 10.0).astype(np.float32)

        all_src.append(s_idx)
        all_dst.append(d_idx)
        all_X.append(X_norm)
        all_y.append(y_arr)
        graph_offsets.append(graph_offsets[-1] + E)
        graph_num_nodes.append(n_nodes)
        graph_splits.append(sp_id)

        attacks_only = {k: int(v) for k, v in wd["at"].items() if k != "none"}
        n_mal = int((y_arr > 0).sum())
        win_meta.append({
            "graph_id": gi,
            "win_id": wid,
            "start_utc": str(pd.to_datetime(ts_start, unit="s")),
            "ts_start": ts_start,
            "split": sp_name,
            "n_flows": E,
            "n_nodes": n_nodes,
            "n_mal": n_mal,
            "mal_rate": round(n_mal / max(E, 1), 6),
            "mean_bytes_per_pkt": round(mean_bpp, 3),
            "median_bytes_per_pkt": round(med_bpp, 3),
            "mean_duration_s": round(mean_td, 4),
            "attacks": attacks_only,
        })

    src_cat = np.concatenate(all_src)
    dst_cat = np.concatenate(all_dst)
    X_cat = np.concatenate(all_X, axis=0)
    y_cat = np.concatenate(all_y)

    split_counts = Counter(graph_splits)
    split_flows = {s: sum(w["n_flows"] for w in win_meta if w["split"] == s) for s in ["train", "val", "test"]}
    split_mal = {s: sum(w["n_mal"] for w in win_meta if w["split"] == s) for s in ["train", "val", "test"]}
    meta_summary = {
        "name": "litnet2020_realworld",
        "source": "LITNET-2020 ALLinONE.zip (allFlows.csv)",
        "sha256": "443ddfa4e1ce15eeb636ca6847430fd5a6a6d643118d38bfc64eefb56fc9e56b",
        "window_sec": WIN_SEC,
        "min_flows_per_win": MIN_FLOWS_PER_WIN,
        "feat_dim": len(FEAT_NAMES),
        "feat_names": FEAT_NAMES,
        "total_raw_rows": total_raw,
        "total_dedup_rows": total_kept_dedup,
        "dropped_sparse_windows": dropped_wins,
        "dropped_sparse_flows": dropped_flows,
        "n_graphs": len(kept_wids),
        "split_graphs": {"train": split_counts[0], "val": split_counts[1], "test": split_counts[2]},
        "split_flows": split_flows,
        "split_mal": split_mal,
        "windows": win_meta,
    }

    np.savez(
        OUT_NPZ,
        src=src_cat,
        dst=dst_cat,
        X=X_cat,
        y=y_cat,
        graph_offsets=np.array(graph_offsets, dtype=np.int64),
        graph_num_nodes=np.array(graph_num_nodes, dtype=np.int32),
        graph_splits=np.array(graph_splits, dtype=np.int8),
        scaler_mean=mu,
        scaler_std=sd,
        meta_json=json.dumps({k: v for k, v in meta_summary.items() if k != "windows"}),
    )
    with open(OUT_META, "w") as f:
        json.dump(meta_summary, f, indent=2)

    print(f"\nSaved {OUT_NPZ} ({os.path.getsize(OUT_NPZ)/1e9:.2f} GB) in {time.time()-t0:.1f}s!", flush=True)
    print(f"Graphs: {meta_summary['split_graphs']} | Flows: {split_flows} | Mal: {split_mal}", flush=True)
    for sp in ["train", "val", "test"]:
        ws = [w for w in win_meta if w["split"] == sp]
        if ws:
            fs = [w["n_flows"] for w in ws]
            print(f"  {sp:5s}: {len(ws):3d} wins | {ws[0]['start_utc']} .. {ws[-1]['start_utc']} | flows/win min={min(fs):,} med={int(np.median(fs)):,} max={max(fs):,}", flush=True)

if __name__ == "__main__":
    main()
