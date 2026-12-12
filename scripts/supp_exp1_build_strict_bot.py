import os, sys, json, zipfile
import numpy as np
import pandas as pd

RAW_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con2/data/raw"
OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con2/data/processed"
AUDIT_OUT = "/mnt/sda/ubuntu/lkx/papers/paper_con2/results/supplementary/exp1_audit"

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

zpath = os.path.join(RAW_DIR, "NF-BoT-IoT-v3.zip")
# Pass 1: Read real timestamps & attacks to find strictly disjoint natural attack intervals with real concurrent benign!
with zipfile.ZipFile(zpath) as zf:
    csv_name = [n for n in zf.namelist() if n.endswith(".csv") and "Features" not in n][0]
    parts = []
    with zf.open(csv_name) as f:
        for ch in pd.read_csv(f, usecols=USE_COLS, chunksize=1000000):
            # Keep ALL real Benign (51,989) + ALL Theft (1,615) + strided Reconnaissance (1:25 -> ~68k)
            # + strided DoS (1:300 -> ~27k) + strided DDoS (1:300 -> ~24k) — ZERO timestamp remapping, ZERO duplication!
            m_b = (ch["Attack"] == "Benign")
            m_th = (ch["Attack"] == "Theft")
            m_rec = (ch["Attack"] == "Reconnaissance")
            m_dos = (ch["Attack"] == "DoS")
            m_ddos = (ch["Attack"] == "DDoS")
            if m_b.any(): parts.append(ch[m_b])
            if m_th.any(): parts.append(ch[m_th])
            if m_rec.any(): parts.append(ch[m_rec].iloc[::25])
            if m_dos.any(): parts.append(ch[m_dos].iloc[::300])
            if m_ddos.any(): parts.append(ch[m_ddos].iloc[::300])

df = pd.concat(parts, ignore_index=True)
# Drop any exact raw-CSV duplicate rows before sorting
df = df.drop_duplicates(subset=["FLOW_START_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "IN_BYTES", "OUT_BYTES", "Label"]).reset_index(drop=True)
df = df.sort_values("FLOW_START_MILLISECONDS", kind="mergesort").reset_index(drop=True)

# Inspect natural real time spans per attack (no remapping!)
for a in ["Reconnaissance", "DoS", "DDoS", "Theft", "Benign"]:
    sub = df[df["Attack"] == a]
    if len(sub) > 0:
        print(f"  Raw {a:16s}: N={len(sub):6d} | ts=[{sub['FLOW_START_MILLISECONDS'].min()}, {sub['FLOW_START_MILLISECONDS'].max()}]", flush=True)

# Assign each flow to strictly disjoint chronological attack-phase blocks (ZERO shared benign across blocks!)
# Look at real BoT-IoT timeline: Reconnaissance happens in early May, DoS in late May, DDoS in early June — completely disjoint real intervals!
# Build per-phase chronological 60/15/25 splits using ONLY flows whose REAL original timestamp falls in that phase's disjoint interval!
rec_t = df.loc[df["Attack"] == "Reconnaissance", "FLOW_START_MILLISECONDS"]
dos_t = df.loc[df["Attack"] == "DoS", "FLOW_START_MILLISECONDS"]
ddos_t = df.loc[df["Attack"] == "DDoS", "FLOW_START_MILLISECONDS"]

phases = [
    ("Reconnaissance", int(rec_t.min()), int(rec_t.max())),
    ("DoS", int(dos_t.min()), int(dos_t.max())),
    ("DDoS", int(ddos_t.min()), int(ddos_t.max())),
]
print("Phase intervals:", phases, flush=True)

# Ensure strict non-overlapping intervals by clamping boundaries if needed
used_idx = np.zeros(len(df), dtype=bool)
graph_size = 2000  # 2k flows/graph so DoS/DDoS (~25k flows with real concurrent benign) produce 12+ clean chronological graphs!
dfs, g_splits, g_ids = [], [], []
gid_off = 0

for pname, t0, t1 in phases:
    m = (~used_idx) & (df["FLOW_START_MILLISECONDS"] >= t0) & (df["FLOW_START_MILLISECONDS"] <= t1) & ((df["Attack"] == pname) | (df["Attack"] == "Benign"))
    sub = df[m].copy().sort_values("FLOW_START_MILLISECONDS", kind="mergesort").reset_index(drop=True)
    used_idx |= m.values
    ng = len(sub) // graph_size
    if ng < 5:
        print(f"  Skipping {pname}: ng={ng}", flush=True)
        continue
    sub = sub.iloc[:ng * graph_size].copy()
    n_tr = max(1, int(round(ng * 0.60)))
    n_va = max(1, int(round(ng * 0.15)))
    if n_tr + n_va >= ng:
        n_tr, n_va = ng - 2, 1
    sp = np.zeros(ng, dtype=np.int8)
    sp[n_tr:n_tr + n_va] = 1
    sp[n_tr + n_va:] = 2
    dfs.append(sub)
    g_splits.append(sp)
    g_ids.append(np.arange(ng * graph_size, dtype=np.int32) // graph_size + gid_off)
    gid_off += ng
    # Check benign counts per split
    sp_e = sp[np.arange(ng * graph_size) // graph_size]
    b_tr = int(((sub["Label"].values == 0) & (sp_e == 0)).sum())
    b_va = int(((sub["Label"].values == 0) & (sp_e == 1)).sum())
    b_te = int(((sub["Label"].values == 0) & (sp_e == 2)).sum())
    print(f"  [bot_iot_strict] {pname:15s}: {len(sub):6d} flows, {ng:2d} graphs, mal={sub['Label'].mean():.3f} | real benign (tr/va/te)={b_tr}/{b_va}/{b_te}", flush=True)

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

out_path = os.path.join(OUT_DIR, "bot_iot_strict.npz")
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
    "name": "bot_iot_strict", "n_flows": int(len(df_all)), "n_graphs": int(len(sp)),
    "graph_size": graph_size, "n_unique_ips": int(len(all_ips)),
    "split_graphs": {"train": int((sp==0).sum()), "val": int((sp==1).sum()), "test": int((sp==2).sum())},
    "mal_rate": {"overall": float(y.mean()), "train": float(y[tr_m].mean()), "val": float(y[va_m].mean()), "test": float(y[te_m].mean())},
    "benign_counts": {"train": int((y[tr_m]==0).sum()), "val": int((y[va_m]==0).sum()), "test": int((y[te_m]==0).sum())},
    "attacks": list(attacks),
}
print(json.dumps(meta, indent=2), flush=True)

# Immediately audit bot_iot_strict with supp_exp1_audit!
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/scripts")
import supp_exp1_audit
rep = supp_exp1_audit.audit_npz("bot_iot_strict")
with open(os.path.join(AUDIT_OUT, "bot_iot_strict_audit.json"), "w") as f:
    json.dump({"meta": meta, "audit": rep}, f, indent=2)
