"""
Build strictly chronological, deduplicated 30-second-window directed flow graphs
from UGR'16 official test archives (july_week5_csv.tar.gz + august_week1_csv.tar.gz).

Pre-defined unbiased temporal design:
  - Unbroken 5.5-day real ISP operational span: 2016-07-28 00:00:00 .. 2016-08-02 12:00:00
    * Train: 2016-07-28 00:00 .. 2016-07-30 00:00 (48h Thu-Fri weekday traffic)
    * Val  : 2016-07-30 00:00 .. 2016-07-31 00:00 (24h Saturday transition)
    * Test : 2016-07-31 00:00 .. 2016-08-02 12:00 (60h Sunday trough -> Monday/Tuesday weekday surge)
  - Exact fixed 30-second wall-clock windows sampled at deterministic 15-minute stride
    (MM in {00, 15, 30, 45}, SS in 00..29), retaining 100% of ALL real flows inside every
    selected 30s window (zero within-window subsampling, zero timestamp remapping).
  - Clean label separation:
    * y = 1: Controlled attacks ONLY {'dos', 'scan11', 'scan44', 'nerisbotnet'}
    * y = 0: Weakly-labeled ISP background {'background'} (documented as weak background)
    * Excluded from binary supervision (logged transparently): uncertain/heuristic labels
      {'blacklist', 'anomaly-spam', 'anomaly-sshscan', 'anomaly-udpscan', ...}
"""
import os, json, time, subprocess
from collections import defaultdict, Counter
import numpy as np
import pandas as pd

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_con2"
J5_TAR = f"{ROOT}/data/raw/realworld/ugr16/july_week5_csv.tar.gz"
A1_TAR = f"{ROOT}/data/raw/realworld/ugr16/august_week1_csv.tar.gz"
TMP_CSV = f"{ROOT}/data/raw/realworld/ugr16/_ugr16_5d_15m_30s.csv"
OUT_NPZ = f"{ROOT}/data/processed/ugr16_realworld.npz"
OUT_META = f"{ROOT}/results/supplementary/exp8_realworld_temporal/ugr16_windows_meta.json"
OUT_AUDIT = f"{ROOT}/results/supplementary/exp8_realworld_temporal/ugr16_audit.json"

WIN_SEC = 30
CONTROLLED_ATTACKS = {"dos", "scan11", "scan44", "nerisbotnet"}
FEAT_NAMES = [
    "td", "sp", "dp", "sp_wk", "dp_wk",
    "pr_tcp", "pr_udp", "pr_icmp", "pr_other",
    "flag_u", "flag_a", "flag_p", "flag_r", "flag_s", "flag_f",
    "fwd", "stos", "ipkt", "ibyt", "bytes_per_pkt", "pkts_per_sec", "bytes_per_sec",
]
COLS = ["ts", "td", "sa", "da", "sp", "dp", "pr", "flags", "fwd", "stos", "ipkt", "ibyt", "label"]

TRAIN_END_TS = int(pd.Timestamp("2016-07-30 00:00:00").timestamp())
VAL_END_TS   = int(pd.Timestamp("2016-07-31 00:00:00").timestamp())


def extract_30s_windows_via_awk():
    t0 = time.time()
    print("Stage 1: Streaming UGR'16 july_week5 + august_week1 via tar+awk (deterministic 15m stride, exact 30s windows)...", flush=True)
    awk_j5 = (
        r'NF>=13 { ts=$1; if (ts >= "2016-07-28 00:00:00" && ts < "2016-08-01 00:00:00") { '
        r'mm=substr(ts,15,2)+0; ss=substr(ts,18,2)+0; if ((mm%15)==0 && ss<30) print $0; } }'
    )
    awk_a1 = (
        r'NF>=13 { ts=$1; if (ts >= "2016-08-02 12:00:00") exit; '
        r'if (ts >= "2016-08-01 00:00:00") { '
        r'mm=substr(ts,15,2)+0; ss=substr(ts,18,2)+0; if ((mm%15)==0 && ss<30) print $0; } }'
    )
    cmd = f"""
    rm -f {TMP_CSV}
    tar -xOzf {J5_TAR} | awk -F',' '{awk_j5}' > {TMP_CSV}
    tar -xOzf {A1_TAR} | awk -F',' '{awk_a1}' >> {TMP_CSV}
    wc -l {TMP_CSV}
    """
    res = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
    print(f"Stage 1 done in {time.time()-t0:.1f}s: {res.stdout.strip()}", flush=True)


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

    fl = df["flags"].astype(str)
    f_u = fl.str.contains("U", regex=False).astype(np.float32).to_numpy()
    f_a = fl.str.contains("A", regex=False).astype(np.float32).to_numpy()
    f_p = fl.str.contains("P", regex=False).astype(np.float32).to_numpy()
    f_r = fl.str.contains("R", regex=False).astype(np.float32).to_numpy()
    f_s = fl.str.contains("S", regex=False).astype(np.float32).to_numpy()
    f_f = fl.str.contains("F", regex=False).astype(np.float32).to_numpy()

    fwd = pd.to_numeric(df["fwd"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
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
        fwd, stos, ipkt, ibyt, bpp, pps, bps,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    t0 = time.time()
    extract_30s_windows_via_awk()

    print("Stage 2: Auditing labels, duplicates, IP anonymization consistency & building 30s graphs...", flush=True)
    raw_label_cnt = Counter()
    excluded_uncertain_rows = 0
    total_raw_selected = 0
    total_dup_removed = 0

    win_data = defaultdict(lambda: {"sa": [], "da": [], "X": [], "y": [], "lbl": Counter(), "seen_h": set()})
    ips_by_day = defaultdict(set)
    ips_j5_last_win = set()
    ips_a1_first_win = set()

    for ci, chunk in enumerate(pd.read_csv(TMP_CSV, names=COLS, header=None, chunksize=1_000_000, low_memory=False)):
        total_raw_selected += len(chunk)
        lbl_s = chunk["label"].astype(str).str.strip().str.lower()
        raw_label_cnt.update(lbl_s.value_counts().to_dict())

        # Exclude uncertain/heuristic labels cleanly (blacklist, anomaly-*)
        keep_lbl = (lbl_s == "background") | lbl_s.isin(CONTROLLED_ATTACKS)
        excluded_uncertain_rows += int((~keep_lbl).sum())
        chunk = chunk.loc[keep_lbl].reset_index(drop=True)
        lbl_s = lbl_s.loc[keep_lbl].reset_index(drop=True)
        if len(chunk) == 0:
            continue

        dt = pd.to_datetime(chunk["ts"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        valid = dt.notna().to_numpy()
        if not valid.all():
            chunk = chunk.loc[valid].reset_index(drop=True)
            lbl_s = lbl_s.loc[valid].reset_index(drop=True)
            dt = dt.loc[valid].reset_index(drop=True)

        epoch_s = (dt.astype("int64") // 10**9).to_numpy(dtype=np.int64)
        win_ids = epoch_s // WIN_SEC

        # Track cross-day & cross-week IP anonymization consistency
        sa_s = chunk["sa"].astype(str)
        da_s = chunk["da"].astype(str)
        day_s = chunk["ts"].astype(str).str.slice(0, 10)
        for dv, grp in chunk.assign(_d=day_s).groupby("_d"):
            if len(ips_by_day[dv]) < 100000:
                ips_by_day[dv].update(grp["sa"].astype(str).head(5000).tolist())

        # Seam windows around 2016-07-31 23:45 vs 2016-08-01 00:00
        m_j5 = chunk["ts"].astype(str).str.startswith("2016-07-31 23:45")
        if m_j5.any():
            ips_j5_last_win.update(sa_s.loc[m_j5].tolist())
        m_a1 = chunk["ts"].astype(str).str.startswith("2016-08-01 00:00")
        if m_a1.any():
            ips_a1_first_win.update(sa_s.loc[m_a1].tolist())

        # Exact tuple deduplication within 30s window
        h_df = pd.DataFrame({
            "ts": epoch_s, "sa": sa_s, "da": da_s,
            "sp": chunk["sp"].astype(str), "dp": chunk["dp"].astype(str),
            "pr": chunk["pr"].astype(str), "ipkt": chunk["ipkt"].astype(str),
            "ibyt": chunk["ibyt"].astype(str),
        })
        hv = pd.util.hash_pandas_object(h_df, index=False).to_numpy(dtype=np.uint64)
        X_all = extract_features_np(chunk)
        y_all = lbl_s.isin(CONTROLLED_ATTACKS).to_numpy(dtype=np.int8)
        lbl_arr = lbl_s.to_numpy()

        order = np.argsort(win_ids, kind="mergesort")
        w_sorted = win_ids[order]
        splits = np.flatnonzero(np.diff(w_sorted)) + 1
        starts = np.concatenate([[0], splits])
        ends = np.concatenate([splits, [len(w_sorted)]])

        for st, en in zip(starts, ends):
            wid = int(w_sorted[st])
            idx = order[st:en]
            seen = win_data[wid]["seen_h"]
            h_sub = hv[idx]
            if len(seen) == 0:
                u_h, first_pos = np.unique(h_sub, return_index=True)
                first_pos.sort()
                keep_idx = idx[first_pos]
                seen.update(u_h.tolist())
            else:
                keep_mask = np.fromiter((int(h) not in seen for h in h_sub), dtype=bool, count=len(h_sub))
                if not keep_mask.any():
                    total_dup_removed += len(idx)
                    continue
                sub_idx = idx[keep_mask]
                u_h, first_pos = np.unique(hv[sub_idx], return_index=True)
                first_pos.sort()
                keep_idx = sub_idx[first_pos]
                seen.update(u_h.tolist())
            total_dup_removed += (len(idx) - len(keep_idx))
            wd = win_data[wid]
            wd["sa"].append(sa_s.iloc[keep_idx].to_numpy(dtype=object))
            wd["da"].append(da_s.iloc[keep_idx].to_numpy(dtype=object))
            wd["X"].append(X_all[keep_idx])
            wd["y"].append(y_all[keep_idx])
            for k, v in Counter(lbl_arr[keep_idx]).items():
                wd["lbl"][k] += v

        if (ci + 1) % 5 == 0:
            print(f"  parsed {total_raw_selected:,} selected rows, wins={len(win_data)} ({time.time()-t0:.1f}s)", flush=True)

    # Remove temporary CSV immediately for disk hygiene
    if os.path.exists(TMP_CSV):
        os.remove(TMP_CSV)

    kept_wids = sorted(win_data.keys())
    print(f"Total 30s windows: {len(kept_wids)} | raw_selected={total_raw_selected:,} | excluded_uncertain={excluded_uncertain_rows:,} | dup_removed={total_dup_removed:,}", flush=True)

    # Fit signed_log1p + StandardScaler strictly on Train windows
    train_sum = np.zeros(len(FEAT_NAMES), dtype=np.float64)
    train_sq = np.zeros(len(FEAT_NAMES), dtype=np.float64)
    train_n = 0
    for wid in kept_wids:
        if wid * WIN_SEC < TRAIN_END_TS:
            for Xc in win_data[wid]["X"]:
                Xl = np.sign(Xc) * np.log1p(np.abs(Xc)).astype(np.float64)
                train_sum += Xl.sum(axis=0)
                train_sq += (Xl * Xl).sum(axis=0)
                train_n += len(Xl)
    mu = (train_sum / max(train_n, 1)).astype(np.float32)
    var = np.maximum(train_sq / max(train_n, 1) - mu.astype(np.float64) ** 2, 1e-8)
    sd = np.sqrt(var).astype(np.float32)
    sd = np.where(sd < 1e-4, 1.0, sd).astype(np.float32)

    all_src, all_dst, all_X, all_y = [], [], [], []
    graph_offsets = [0]
    graph_num_nodes = []
    graph_splits = []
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

        mean_bpp = float(X_raw[:, FEAT_NAMES.index("bytes_per_pkt")].mean())
        med_bpp = float(np.median(X_raw[:, FEAT_NAMES.index("bytes_per_pkt")]))
        mean_td = float(X_raw[:, FEAT_NAMES.index("td")].mean())

        both = np.concatenate([sa_arr, da_arr])
        codes, uniq_ips = pd.factorize(both, sort=False)
        E = len(sa_arr)
        s_idx = codes[:E].astype(np.int32)
        d_idx = codes[E:].astype(np.int32)
        n_nodes = int(len(uniq_ips))

        X_log = np.sign(X_raw) * np.log1p(np.abs(X_raw))
        X_norm = np.clip((X_log - mu[None, :]) / sd[None, :], -10.0, 10.0).astype(np.float32)

        all_src.append(s_idx); all_dst.append(d_idx); all_X.append(X_norm); all_y.append(y_arr)
        graph_offsets.append(graph_offsets[-1] + E)
        graph_num_nodes.append(n_nodes)
        graph_splits.append(sp_id)

        n_mal = int((y_arr > 0).sum())
        attacks_only = {k: int(v) for k, v in wd["lbl"].items() if k in CONTROLLED_ATTACKS}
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

    # IP anonymization consistency across days & across july_week5 -> august_week1 seam!
    days = sorted(ips_by_day.keys())
    day_ip_overlap = {}
    for i in range(len(days) - 1):
        d1, d2 = days[i], days[i + 1]
        s1, s2 = ips_by_day[d1], ips_by_day[d2]
        day_ip_overlap[f"{d1}->{d2}"] = round(len(s1 & s2) / max(min(len(s1), len(s2)), 1), 4)
    seam_overlap = round(len(ips_j5_last_win & ips_a1_first_win) / max(min(len(ips_j5_last_win), len(ips_a1_first_win)), 1), 4)

    split_counts = Counter(graph_splits)
    split_flows = {s: sum(w["n_flows"] for w in win_meta if w["split"] == s) for s in ["train", "val", "test"]}
    split_mal = {s: sum(w["n_mal"] for w in win_meta if w["split"] == s) for s in ["train", "val", "test"]}

    meta_summary = {
        "name": "ugr16_realworld",
        "sources": [
            {"file": "july_week5_csv.tar.gz", "sha256": "69ad4f8d56d6602cf5f7daef77fbc4d851021f96a9097865d34affa2abcc23db"},
            {"file": "august_week1_csv.tar.gz", "sha256": "1650d31d6ee5d07df6ca64467092f6929134681e420ab174f3dad84b91ee5b5e"},
        ],
        "span_utc": "2016-07-28 00:00:00 .. 2016-08-02 12:00:00 (132 continuous hours)",
        "sampling_rule": "Deterministic 15-minute stride, exact full 30-second wall-clock windows (MM in {00,15,30,45}, SS in 00..29); 100% of real flows kept inside every 30s window",
        "window_sec": WIN_SEC,
        "feat_dim": len(FEAT_NAMES),
        "feat_names": FEAT_NAMES,
        "controlled_attack_labels": sorted(CONTROLLED_ATTACKS),
        "weak_background_label": "background",
        "excluded_uncertain_rows": excluded_uncertain_rows,
        "exact_dup_rows_removed": total_dup_removed,
        "raw_label_counts_in_selected_windows": {k: int(v) for k, v in raw_label_cnt.items()},
        "day_src_ip_overlap": day_ip_overlap,
        "cross_week_seam_ip_overlap_jul31_2345_vs_aug01_0000": seam_overlap,
        "n_graphs": len(kept_wids),
        "split_graphs": {"train": split_counts[0], "val": split_counts[1], "test": split_counts[2]},
        "split_flows": split_flows,
        "split_mal": split_mal,
        "windows": win_meta,
    }

    np.savez(
        OUT_NPZ,
        src=np.concatenate(all_src),
        dst=np.concatenate(all_dst),
        X=np.concatenate(all_X, axis=0),
        y=np.concatenate(all_y),
        graph_offsets=np.array(graph_offsets, dtype=np.int64),
        graph_num_nodes=np.array(graph_num_nodes, dtype=np.int32),
        graph_splits=np.array(graph_splits, dtype=np.int8),
        scaler_mean=mu,
        scaler_std=sd,
        meta_json=json.dumps({k: v for k, v in meta_summary.items() if k != "windows"}),
    )
    with open(OUT_META, "w") as f:
        json.dump(meta_summary, f, indent=2)
    with open(OUT_AUDIT, "w") as f:
        json.dump({k: v for k, v in meta_summary.items() if k != "windows"}, f, indent=2)

    print(f"\nSaved {OUT_NPZ} ({os.path.getsize(OUT_NPZ)/1e9:.2f} GB) in {time.time()-t0:.1f}s!", flush=True)
    print(f"Graphs: {meta_summary['split_graphs']} | Flows: {split_flows} | Mal: {split_mal}", flush=True)
    print(f"Day IP overlap: {day_ip_overlap} | Cross-week seam overlap: {seam_overlap}", flush=True)
    for sp in ["train", "val", "test"]:
        ws = [w for w in win_meta if w["split"] == sp]
        fs = [w["n_flows"] for w in ws]
        n_pos_wins = sum(1 for w in ws if w["n_mal"] > 0)
        print(f"  {sp:5s}: {len(ws):3d} wins ({n_pos_wins} with attacks) | {ws[0]['start_utc']} .. {ws[-1]['start_utc']} | flows/win min={min(fs):,} med={int(np.median(fs)):,} max={max(fs):,}", flush=True)

if __name__ == "__main__":
    main()

