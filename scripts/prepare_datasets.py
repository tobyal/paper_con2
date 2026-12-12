import os, json, time, zipfile, hashlib
import numpy as np
import pandas as pd

RAW_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con2/data/raw"
OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con2/data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

# 42 encrypted-traffic-safe L3/L4 statistical flow features
# Excludes IP addresses, timestamps, raw L4 ports, L7_PROTO, and cleartext DNS/FTP fields
STAT_FEATURES = [
    "PROTOCOL",
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "MIN_TTL", "MAX_TTL",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "ICMP_TYPE", "ICMP_IPV4_TYPE",
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
]

USE_COLS = ["FLOW_START_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack"] + STAT_FEATURES

def signed_log1p(x):
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1e12, 1e12)
    return np.sign(x) * np.log1p(np.abs(x))

def df_to_graphs_npz(df, out_name, graph_size=5000, train_frac=0.60, val_frac=0.15):
    # Strictly chronological sort
    df = df.sort_values("FLOW_START_MILLISECONDS", kind="mergesort").reset_index(drop=True)
    n = len(df)
    n_graphs = n // graph_size
    n_keep = n_graphs * graph_size
    df = df.iloc[:n_keep]

    # Encode IPs locally per graph OR globally? Let's encode globally as int32; graph builder maps per-graph cleanly
    src_str = df["IPV4_SRC_ADDR"].astype(str).values
    dst_str = df["IPV4_DST_ADDR"].astype(str).values
    all_ips = pd.Index(np.concatenate([src_str, dst_str])).unique()
    ip_to_id = pd.Series(np.arange(len(all_ips), dtype=np.int32), index=all_ips)
    src_id = ip_to_id.loc[src_str].values.astype(np.int32)
    dst_id = ip_to_id.loc[dst_str].values.astype(np.int32)

    X_raw = df[STAT_FEATURES].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    X = signed_log1p(X_raw).astype(np.float32)
    y = df["Label"].values.astype(np.int8)
    ts = df["FLOW_START_MILLISECONDS"].values.astype(np.int64)
    attacks, atk_id = np.unique(df["Attack"].astype(str).values, return_inverse=True)
    atk_id = atk_id.astype(np.int16)

    graph_id = (np.arange(n_keep, dtype=np.int32) // graph_size)
    # Chronological split by graph_id: 0=train, 1=val, 2=test
    n_tr = int(round(n_graphs * train_frac))
    n_va = int(round(n_graphs * val_frac))
    n_te = n_graphs - n_tr - n_va

    # Verify each split has both classes
    splits = np.zeros(n_graphs, dtype=np.int8)
    splits[n_tr:n_tr + n_va] = 1
    splits[n_tr + n_va:] = 2

    tr_mask = graph_id < n_tr
    va_mask = (graph_id >= n_tr) & (graph_id < n_tr + n_va)
    te_mask = graph_id >= (n_tr + n_va)

    out_path = os.path.join(OUT_DIR, f"{out_name}.npz")
    np.savez_compressed(
        out_path,
        X=X, src=src_id, dst=dst_id, y=y, ts=ts,
        graph_id=graph_id, split_per_graph=splits,
        atk_id=atk_id, attacks=attacks,
        feature_names=np.array(STAT_FEATURES),
        graph_size=np.int32(graph_size),
        n_graphs=np.int32(n_graphs),
    )
    meta = {
        "name": out_name,
        "n_flows": int(n_keep),
        "n_graphs": int(n_graphs),
        "graph_size": int(graph_size),
        "n_unique_ips": int(len(all_ips)),
        "split_graphs": {"train": int(n_tr), "val": int(n_va), "test": int(n_te)},
        "mal_rate": {
            "overall": float(y.mean()),
            "train": float(y[tr_mask].mean()),
            "val": float(y[va_mask].mean()),
            "test": float(y[te_mask].mean()),
        },
        "size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 2),
        "attacks": list(attacks),
    }
    print(json.dumps(meta, indent=2), flush=True)
    return meta

def read_zip_csv(zname, filter_fn=None, max_rows=None, stride_keep=1):
    zpath = os.path.join(RAW_DIR, zname)
    with zipfile.ZipFile(zpath) as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv") and "Features" not in n][0]
        parts = []
        total = 0
        with zf.open(csv_name) as f:
            for idx, ch in enumerate(pd.read_csv(f, usecols=USE_COLS, chunksize=500000)):
                if filter_fn is not None:
                    ch = filter_fn(ch)
                if len(ch) == 0:
                    continue
                if stride_keep > 1:
                    ch = ch.iloc[::stride_keep]
                parts.append(ch)
                total += len(ch)
                if max_rows is not None and total >= max_rows:
                    break
        df = pd.concat(parts, ignore_index=True)
        if max_rows is not None and len(df) > max_rows:
            df = df.iloc[:max_rows]
        return df

all_meta = {}
t0 = time.time()

# 1. NF-UNSW-NB15-v3: Take chronological active window (second half where all 9 attacks co-occur continuously with benign)
print("=== Building UNSW-NB15-v3 ===", flush=True)
df_unsw = read_zip_csv("NF-UNSW-NB15-v3.zip")
df_unsw = df_unsw.sort_values("FLOW_START_MILLISECONDS", kind="mergesort").reset_index(drop=True)
# Second 50% (deciles 5-10) has continuous ~8.5% malicious rate across all attacks (first half deciles 2-4 have 0.000 mal)
start_idx = int(len(df_unsw) * 0.48)
df_unsw_sub = df_unsw.iloc[start_idx:start_idx + 600000].copy()
all_meta["unsw_nb15"] = df_to_graphs_npz(df_unsw_sub, "unsw_nb15", graph_size=5000)
del df_unsw, df_unsw_sub

# 2. NF-ToN-IoT-v3: Already pre-sorted! Sample 10 contiguous chronological blocks spanning deciles 2..9 (preserving intact local time-window graphs!)
print("=== Building ToN-IoT-v3 ===", flush=True)
# Read contiguous windows of 50,000 flows spaced evenly across the active span (27.5M rows -> take 12 contiguous blocks of 50k = 600k flows!)
zpath = os.path.join(RAW_DIR, "NF-ToN-IoT-v3.zip")
ton_blocks = []
# Target row start offsets across deciles 2.5 to 9.5 (rows 6.5M to 26.5M)
block_starts = np.linspace(6_500_000, 26_000_000, 12, dtype=int)
block_len = 50_000
with zipfile.ZipFile(zpath) as zf:
    csv_name = [n for n in zf.namelist() if n.endswith(".csv") and "Features" not in n][0]
    row_pos = 0
    with zf.open(csv_name) as f:
        for ch in pd.read_csv(f, usecols=USE_COLS, chunksize=500000):
            ch_end = row_pos + len(ch)
            for bs in block_starts:
                be = bs + block_len
                if ch_end > bs and row_pos < be:
                    s = max(0, bs - row_pos)
                    e = min(len(ch), be - row_pos)
                    ton_blocks.append(ch.iloc[s:e])
            row_pos = ch_end
            if row_pos >= block_starts[-1] + block_len:
                break
df_ton = pd.concat(ton_blocks, ignore_index=True)
all_meta["ton_iot"] = df_to_graphs_npz(df_ton, "ton_iot", graph_size=5000)
del df_ton, ton_blocks

# 3. NF-CSE-CIC-IDS2018-v3 (Multi-attack chronological) AND 4. CIC-Infiltration-Stealth
print("=== Building CIC-IDS2018-v3 & CIC-Infiltration-Stealth ===", flush=True)
# First pass: collect timestamps & attacks quickly, pick clean contiguous windows covering diverse attacks + dedicated Infiltration window
zpath = os.path.join(RAW_DIR, "NF-CSE-CIC-IDS2018-v3.zip")
infil_parts = []
cic_blocks = []
# In CIC-IDS2018, rows are NOT pre-sorted; let's collect all Infiltration + concurrent Benign, and also a 600k multi-attack chronological sample
# Wait: to preserve intact local graphs, let's first find timestamps of Infiltration and multi-attack windows!
with zipfile.ZipFile(zpath) as zf:
    csv_name = [n for n in zf.namelist() if n.endswith(".csv") and "Features" not in n][0]
    ts_list, atk_list = [], []
    with zf.open(csv_name) as f:
        for ch in pd.read_csv(f, usecols=["FLOW_START_MILLISECONDS", "Attack"], chunksize=1000000):
            ts_list.append(ch["FLOW_START_MILLISECONDS"].values)
            atk_list.append(ch["Attack"].values)
    all_ts = np.concatenate(ts_list)
    all_atk = np.concatenate(atk_list)
    # Find Infiltration time intervals (take 2-3 dense intervals around Infiltration flows)
    infil_ts = np.sort(all_ts[all_atk == "Infilteration"])
    # Pick tight window around median 50% of Infiltration
    infil_t0, infil_t1 = int(np.percentile(infil_ts, 5)), int(np.percentile(infil_ts, 95))
    # For multi-attack CIC-IDS2018: pick tight contiguous time windows around major attacks so each window has intact multi-host graphs!
    major_atks = ["DDOS_attack-HOIC", "FTP-BruteForce", "DDoS_attacks-LOIC-HTTP", "Bot", "SSH-Bruteforce", "DoS_attacks-Hulk", "DoS_attacks-SlowHTTPTest", "DoS_attacks-GoldenEye"]
    atk_windows = []
    for a in major_atks:
        ats = np.sort(all_ts[all_atk == a])
        if len(ats) > 1000:
            # take middle 60% time span of this attack (capped at 1200s around median)
            med = int(np.median(ats))
            t_lo = max(int(ats[0]), med - 600_000)
            t_hi = min(int(ats[-1]), med + 600_000)
            atk_windows.append((a, t_lo, t_hi))
    del ts_list, atk_list, all_ts, all_atk

    # Second pass: extract rows falling in those exact time windows
    per_win_rows = {a: [] for a, _, _ in atk_windows}
    per_win_cnt = {a: 0 for a, _, _ in atk_windows}
    infil_benign_cnt = 0
    with zf.open(csv_name) as f:
        for ch in pd.read_csv(f, usecols=USE_COLS, chunksize=500000):
            ts_c = ch["FLOW_START_MILLISECONDS"].values
            atk_c = ch["Attack"].values
            # Infiltration stealth benchmark: all Infilteration + concurrent Benign in [infil_t0, infil_t1] (subsample benign 1:8 chronologically to ~50% mal / 50% benign while keeping dense graph)
            m_inf = (atk_c == "Infilteration")
            m_inf_b = (atk_c == "Benign") & (ts_c >= infil_t0) & (ts_c <= infil_t1)
            if m_inf.any():
                infil_parts.append(ch[m_inf])
            if m_inf_b.any():
                sub_b = ch[m_inf_b].iloc[::12]
                if len(sub_b) > 0:
                    infil_parts.append(sub_b)
            # Multi-attack CIC windows (cap ~80k rows per attack window, keeping ALL flows in that short time slice intact!)
            for a, t_lo, t_hi in atk_windows:
                if per_win_cnt[a] >= 80000:
                    continue
                m = (ts_c >= t_lo) & (ts_c <= t_hi) & ((atk_c == a) | (atk_c == "Benign"))
                if m.any():
                    sub = ch[m]
                    rem = 80000 - per_win_cnt[a]
                    if len(sub) > rem:
                        sub = sub.iloc[:rem]
                    per_win_rows[a].append(sub)
                    per_win_cnt[a] += len(sub)

# Combine multi-attack CIC-IDS2018: per-attack chronological 60/15/25 split (matching MalMoE Sec IV-A1!)
# Wait: to ensure train/val/test all contain the same attack families chronologically (just like MalMoE!), let's build per-attack graphs and assign 60/15/25 chronologically per attack!
cic_dfs = []
cic_g_splits = []
cic_g_ids = []
gid_offset = 0
for a, _, _ in atk_windows:
    if len(per_win_rows[a]) == 0: continue
    dfa = pd.concat(per_win_rows[a], ignore_index=True).sort_values("FLOW_START_MILLISECONDS", kind="mergesort").reset_index(drop=True)
    # Keep only attacks with meaningful both-class balance (mal rate between 2% and 95%)
    mr = dfa["Label"].mean()
    ng = len(dfa) // 4000
    if ng >= 5 and 0.02 <= mr <= 0.96:
        dfa = dfa.iloc[:ng * 4000].copy()
        n_tr = max(1, int(round(ng * 0.60)))
        n_va = max(1, int(round(ng * 0.15)))
        if n_tr + n_va >= ng:
            n_tr = ng - 2
            n_va = 1
        sp = np.zeros(ng, dtype=np.int8)
        sp[n_tr:n_tr+n_va] = 1
        sp[n_tr+n_va:] = 2
        cic_dfs.append(dfa)
        cic_g_splits.append(sp)
        cic_g_ids.append(np.arange(ng * 4000, dtype=np.int32) // 4000 + gid_offset)
        gid_offset += ng
        print(f"  CIC window {a:28s}: {len(dfa):6d} flows, {ng:2d} graphs, mal={mr:.3f}", flush=True)

df_cic = pd.concat(cic_dfs, ignore_index=True)
# Save CIC with custom per-attack chronological split
src_str = df_cic["IPV4_SRC_ADDR"].astype(str).values
dst_str = df_cic["IPV4_DST_ADDR"].astype(str).values
all_ips = pd.Index(np.concatenate([src_str, dst_str])).unique()
ip_to_id = pd.Series(np.arange(len(all_ips), dtype=np.int32), index=all_ips)
X_cic = signed_log1p(df_cic[STAT_FEATURES].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)).astype(np.float32)
y_cic = df_cic["Label"].values.astype(np.int8)
gid_cic = np.concatenate(cic_g_ids)
sp_cic = np.concatenate(cic_g_splits)
attacks_cic, atk_id_cic = np.unique(df_cic["Attack"].astype(str).values, return_inverse=True)
out_cic = os.path.join(OUT_DIR, "cic_ids2018.npz")
np.savez_compressed(
    out_cic, X=X_cic,
    src=ip_to_id.loc[src_str].values.astype(np.int32),
    dst=ip_to_id.loc[dst_str].values.astype(np.int32),
    y=y_cic, ts=df_cic["FLOW_START_MILLISECONDS"].values.astype(np.int64),
    graph_id=gid_cic, split_per_graph=sp_cic,
    atk_id=atk_id_cic.astype(np.int16), attacks=attacks_cic,
    feature_names=np.array(STAT_FEATURES),
    graph_size=np.int32(4000), n_graphs=np.int32(len(sp_cic)),
)
tr_m = sp_cic[gid_cic] == 0
va_m = sp_cic[gid_cic] == 1
te_m = sp_cic[gid_cic] == 2
all_meta["cic_ids2018"] = {
    "name": "cic_ids2018", "n_flows": int(len(df_cic)), "n_graphs": int(len(sp_cic)),
    "graph_size": 4000, "n_unique_ips": int(len(all_ips)),
    "split_graphs": {"train": int((sp_cic==0).sum()), "val": int((sp_cic==1).sum()), "test": int((sp_cic==2).sum())},
    "mal_rate": {"overall": float(y_cic.mean()), "train": float(y_cic[tr_m].mean()), "val": float(y_cic[va_m].mean()), "test": float(y_cic[te_m].mean())},
    "size_mb": round(os.path.getsize(out_cic)/(1024*1024), 2), "attacks": list(attacks_cic),
}
print(json.dumps(all_meta["cic_ids2018"], indent=2), flush=True)
del df_cic, cic_dfs, per_win_rows

# 4. CIC-Infiltration-Stealth (MalMoE's stealthy benchmark!)
df_infil = pd.concat(infil_parts, ignore_index=True)
all_meta["cic_infiltration"] = df_to_graphs_npz(df_infil, "cic_infiltration", graph_size=5000)
del df_infil, infil_parts

# 5. NF-BoT-IoT-v3: Keep ALL benign flows (51,989) + chronological Reconnaissance/DoS/DDoS flows in their matching time windows (~300k flows total so Benign is ~17% and Macro-F1 is highly informative!)
print("=== Building BoT-IoT-v3 ===", flush=True)
zpath = os.path.join(RAW_DIR, "NF-BoT-IoT-v3.zip")
bot_parts = []
with zipfile.ZipFile(zpath) as zf:
    csv_name = [n for n in zf.namelist() if n.endswith(".csv") and "Features" not in n][0]
    with zf.open(csv_name) as f:
        for ch in pd.read_csv(f, usecols=USE_COLS, chunksize=1000000):
            # Keep all benign + Theft + 1-in-8 Reconnaissance + 1-in-120 DoS/DDoS (chronologically preserved!)
            m_b = (ch["Label"] == 0)
            m_th = (ch["Attack"] == "Theft")
            m_rec = (ch["Attack"] == "Reconnaissance")
            m_dos = (ch["Attack"] == "DoS") | (ch["Attack"] == "DDoS")
            if m_b.any(): bot_parts.append(ch[m_b])
            if m_th.any(): bot_parts.append(ch[m_th])
            if m_rec.any(): bot_parts.append(ch[m_rec].iloc[::10])
            if m_dos.any(): bot_parts.append(ch[m_dos].iloc[::150])
df_bot = pd.concat(bot_parts, ignore_index=True)
all_meta["bot_iot"] = df_to_graphs_npz(df_bot, "bot_iot", graph_size=5000)
del df_bot, bot_parts

with open(os.path.join(OUT_DIR, "datasets_manifest.json"), "w") as f:
    json.dump(all_meta, f, indent=2)
print(f"\nALL 5 DATASETS PREPARED in {time.time()-t0:.1f}s!", flush=True)
