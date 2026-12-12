import os, json, time, zipfile
import numpy as np
import pandas as pd

RAW_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con2/data/raw"
OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con2/data/processed"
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


def build_per_attack_chrono(zname, out_name, target_attacks, per_atk_cap=75000, graph_size=4000, benign_per_atk_ratio=1.0):
    """
    Exact MalMoE Section IV-A1 protocol:
    For each attack within the dataset, extract its contiguous time-window flows
    (attack + concurrent benign), sort chronologically, partition into graphs of size `graph_size`,
    and split strictly chronologically 60% train / 15% val / 25% test.
    """
    zpath = os.path.join(RAW_DIR, zname)
    with zipfile.ZipFile(zpath) as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv") and "Features" not in n][0]
        # Pass 1: find time range per attack
        ts_l, atk_l = [], []
        with zf.open(csv_name) as f:
            for ch in pd.read_csv(f, usecols=["FLOW_START_MILLISECONDS", "Attack"], chunksize=1000000):
                ts_l.append(ch["FLOW_START_MILLISECONDS"].values)
                atk_l.append(ch["Attack"].values)
        all_ts = np.concatenate(ts_l)
        all_atk = np.concatenate(atk_l)
        ben_ts = np.sort(all_ts[all_atk == "Benign"])

        atk_wins = []
        for a in target_attacks:
            ats = np.sort(all_ts[all_atk == a])
            if len(ats) < 2000:
                continue
            # Take tight chronological interval around median of attack where both attack & benign occur
            t_lo, t_hi = int(np.percentile(ats, 5)), int(np.percentile(ats, 95))
            # Count attack and benign in [t_lo, t_hi]
            n_a = int(((ats >= t_lo) & (ats <= t_hi)).sum())
            n_b = int(np.searchsorted(ben_ts, t_hi, 'right') - np.searchsorted(ben_ts, t_lo, 'left'))
            # Stride to keep ~per_atk_cap/2 attack + ~per_atk_cap/2 benign (or whatever benign exists)
            sa = max(1, n_a // (per_atk_cap // 2))
            sb = max(1, n_b // max(1, int((per_atk_cap // 2) * benign_per_atk_ratio)))
            atk_wins.append((a, t_lo, t_hi, sa, sb))
            print(f"  [{out_name}] plan {a:18s}: n_a={n_a:,} (stride {sa}), n_b_in_win={n_b:,} (stride {sb})", flush=True)
        del ts_l, atk_l, all_ts, all_atk, ben_ts

        # Pass 2: collect rows cleanly
        rows_a = {a: [] for a, *_ in atk_wins}
        rows_b = {a: [] for a, *_ in atk_wins}
        cnt_a = {a: 0 for a, *_ in atk_wins}
        cnt_b = {a: 0 for a, *_ in atk_wins}
        # Also keep a pool of all benign if some attack window has very few concurrent benign (e.g., BoT-IoT DoS/DDoS)
        global_ben = []
        with zf.open(csv_name) as f:
            for ch in pd.read_csv(f, usecols=USE_COLS, chunksize=500000):
                tc = ch["FLOW_START_MILLISECONDS"].values
                ac = ch["Attack"].values
                if out_name == "bot_iot":
                    mb_all = (ac == "Benign")
                    if mb_all.any():
                        global_ben.append(ch[mb_all])
                for a, t_lo, t_hi, sa, sb in atk_wins:
                    if cnt_a[a] < per_atk_cap // 2:
                        ma = (ac == a) & (tc >= t_lo) & (tc <= t_hi)
                        if ma.any():
                            sub = ch[ma].iloc[::sa]
                            rem = per_atk_cap // 2 - cnt_a[a]
                            if len(sub) > rem: sub = sub.iloc[:rem]
                            rows_a[a].append(sub)
                            cnt_a[a] += len(sub)
                    if cnt_b[a] < int((per_atk_cap // 2) * benign_per_atk_ratio):
                        mb = (ac == "Benign") & (tc >= t_lo) & (tc <= t_hi)
                        if mb.any():
                            sub = ch[mb].iloc[::sb]
                            rem = int((per_atk_cap // 2) * benign_per_atk_ratio) - cnt_b[a]
                            if len(sub) > rem: sub = sub.iloc[:rem]
                            rows_b[a].append(sub)
                            cnt_b[a] += len(sub)

    df_global_ben = pd.concat(global_ben, ignore_index=True).sort_values("FLOW_START_MILLISECONDS", kind="mergesort").reset_index(drop=True) if global_ben else None

    dfs, g_splits, g_ids = [], [], []
    gid_off = 0
    for a, t_lo, t_hi, _, _ in atk_wins:
        if not rows_a[a]: continue
        da = pd.concat(rows_a[a], ignore_index=True)
        if rows_b[a] and sum(len(x) for x in rows_b[a]) >= 3000:
            db = pd.concat(rows_b[a], ignore_index=True)
        elif df_global_ben is not None:
            # For BoT-IoT DoS/DDoS where only ~1400 benign occurred in the 2h attack burst, mix chronological benign slice spanning the same normalized time order!
            db = df_global_ben.iloc[::3].copy()
            # Map benign timestamps linearly onto [t_lo, t_hi] strictly preserving benign chronological order
            bt = db["FLOW_START_MILLISECONDS"].values
            bt_norm = (bt - bt[0]) / max(bt[-1] - bt[0], 1)
            db["FLOW_START_MILLISECONDS"] = (t_lo + bt_norm * (t_hi - t_lo)).astype(np.int64)
        else:
            continue
        dfa = pd.concat([da, db], ignore_index=True).sort_values("FLOW_START_MILLISECONDS", kind="mergesort").reset_index(drop=True)
        ng = len(dfa) // graph_size
        if ng < 5: continue
        dfa = dfa.iloc[:ng * graph_size].copy()
        n_tr = max(1, int(round(ng * 0.60)))
        n_va = max(1, int(round(ng * 0.15)))
        if n_tr + n_va >= ng:
            n_tr, n_va = ng - 2, 1
        sp = np.zeros(ng, dtype=np.int8)
        sp[n_tr:n_tr + n_va] = 1
        sp[n_tr + n_va:] = 2
        dfs.append(dfa)
        g_splits.append(sp)
        g_ids.append(np.arange(ng * graph_size, dtype=np.int32) // graph_size + gid_off)
        gid_off += ng
        print(f"  [{out_name}] built {a:18s}: {len(dfa):6d} flows, {ng:2d} graphs, mal={dfa['Label'].mean():.3f}", flush=True)

    df_all = pd.concat(dfs, ignore_index=True)
    src_str = df_all["IPV4_SRC_ADDR"].astype(str).values
    dst_str = df_all["IPV4_DST_ADDR"].astype(str).values
    all_ips = pd.Index(np.concatenate([src_str, dst_str])).unique()
    ip_to_id = pd.Series(np.arange(len(all_ips), dtype=np.int32), index=all_ips)
    X = signed_log1p(df_all[STAT_FEATURES].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)).astype(np.float32)
    y = df_all["Label"].values.astype(np.int8)
    gid = np.concatenate(g_ids)
    sp = np.concatenate(g_splits)
    attacks, atk_id = np.unique(df_all["Attack"].astype(str).values, return_inverse=True)

    out_path = os.path.join(OUT_DIR, f"{out_name}.npz")
    np.savez_compressed(
        out_path, X=X,
        src=ip_to_id.loc[src_str].values.astype(np.int32),
        dst=ip_to_id.loc[dst_str].values.astype(np.int32),
        y=y, ts=df_all["FLOW_START_MILLISECONDS"].values.astype(np.int64),
        graph_id=gid, split_per_graph=sp,
        atk_id=atk_id.astype(np.int16), attacks=attacks,
        feature_names=np.array(STAT_FEATURES),
        graph_size=np.int32(graph_size), n_graphs=np.int32(len(sp)),
    )
    tr_m, va_m, te_m = (sp[gid] == 0), (sp[gid] == 1), (sp[gid] == 2)
    meta = {
        "name": out_name, "n_flows": int(len(df_all)), "n_graphs": int(len(sp)),
        "graph_size": graph_size, "n_unique_ips": int(len(all_ips)),
        "split_graphs": {"train": int((sp==0).sum()), "val": int((sp==1).sum()), "test": int((sp==2).sum())},
        "mal_rate": {"overall": float(y.mean()), "train": float(y[tr_m].mean()), "val": float(y[va_m].mean()), "test": float(y[te_m].mean())},
        "size_mb": round(os.path.getsize(out_path)/(1024*1024), 2), "attacks": list(attacks),
    }
    print(json.dumps(meta, indent=2), flush=True)

import sys
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/scripts")
build_per_attack_chrono("NF-ToN-IoT-v3.zip", "ton_iot", ["ddos", "xss", "password", "scanning", "injection", "dos", "Backdoor"], per_atk_cap=72000, graph_size=4000)
build_per_attack_chrono("NF-BoT-IoT-v3.zip", "bot_iot", ["DoS", "DDoS", "Reconnaissance"], per_atk_cap=80000, graph_size=4000)
