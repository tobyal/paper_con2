"""Full streaming audit of LITNET-2020 ALLinONE.zip (allFlows.csv)."""
import zipfile, json, time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

t0 = time.time()
zpath = "data/raw/realworld/litnet2020/ALLinONE.zip"
usecols = ["ts_year", "ts_month", "ts_day", "ts_hour", "ts_min", "ts_second",
           "sa", "da", "sp", "dp", "pr", "ipkt", "ibyt", "attack_t", "attack_a"]

total_rows = 0
attack_t_cnt = Counter()
attack_a_cnt = Counter()
by_date = defaultdict(lambda: Counter())
by_minute = defaultdict(lambda: [0, 0])  # ts_minute -> [total, mal]
seen_keys_label = {}  # hash -> attack_a (or -1 if conflict), sampled or full? Check memory: ~45M rows -> use 64-bit hash array per chunk!
key_hashes = []
key_labels = []
ips_by_date = defaultdict(set)

with zipfile.ZipFile(zpath, "r") as zf:
    with zf.open("allFlows.csv") as f:
        for ci, chunk in enumerate(pd.read_csv(f, usecols=usecols, chunksize=1_000_000, low_memory=False)):
            n = len(chunk)
            total_rows += n
            at = chunk["attack_t"].astype(str)
            aa = pd.to_numeric(chunk["attack_a"], errors="coerce").fillna(0).astype(np.int8)
            attack_t_cnt.update(at.value_counts().to_dict())
            attack_a_cnt.update(aa.value_counts().to_dict())

            # Build YYYY-MM-DD and epoch minute
            y = pd.to_numeric(chunk["ts_year"], errors="coerce").fillna(0).astype(np.int64)
            mo = pd.to_numeric(chunk["ts_month"], errors="coerce").fillna(1).astype(np.int64)
            da = pd.to_numeric(chunk["ts_day"], errors="coerce").fillna(1).astype(np.int64)
            hr = pd.to_numeric(chunk["ts_hour"], errors="coerce").fillna(0).astype(np.int64)
            mi = pd.to_numeric(chunk["ts_min"], errors="coerce").fillna(0).astype(np.int64)
            se = pd.to_numeric(chunk["ts_second"], errors="coerce").fillna(0).astype(np.int64)

            dt = pd.to_datetime(
                {"year": y, "month": mo, "day": da, "hour": hr, "minute": mi, "second": se},
                errors="coerce"
            )
            epoch_s = (dt.astype("int64") // 10**9).to_numpy()
            epoch_min = epoch_s // 60

            # Aggregate by date
            date_str = dt.dt.strftime("%Y-%m-%d").fillna("INVALID")
            for d_val, grp in chunk.assign(_date=date_str, _aa=aa, _at=at).groupby("_date"):
                by_date[d_val]["total"] += len(grp)
                by_date[d_val]["mal"] += int((grp["_aa"] > 0).sum())
                for k, v in grp["_at"].value_counts().items():
                    by_date[d_val][f"t:{k}"] += int(v)
                if len(ips_by_date[d_val]) < 50000:
                    ips_by_date[d_val].update(grp["sa"].dropna().astype(str).head(2000).tolist())

            # Aggregate by minute
            u_min, inv = np.unique(epoch_min, return_inverse=True)
            tot_m = np.bincount(inv)
            mal_m = np.bincount(inv, weights=(aa.to_numpy() > 0).astype(np.int64)).astype(np.int64)
            for m_ts, tc, mc in zip(u_min, tot_m, mal_m):
                if m_ts > 0:
                    by_minute[int(m_ts)][0] += int(tc)
                    by_minute[int(m_ts)][1] += int(mc)

            # Exact 64-bit hash of flow tuple (ts, sa, da, sp, dp, pr, ipkt, ibyt)
            h_df = pd.DataFrame({
                "ts": epoch_s,
                "sa": chunk["sa"].astype(str),
                "da": chunk["da"].astype(str),
                "sp": chunk["sp"].astype(str),
                "dp": chunk["dp"].astype(str),
                "pr": chunk["pr"].astype(str),
                "ipkt": chunk["ipkt"].astype(str),
                "ibyt": chunk["ibyt"].astype(str),
            })
            hv = pd.util.hash_pandas_object(h_df, index=False).to_numpy(dtype=np.uint64)
            key_hashes.append(hv)
            key_labels.append((aa.to_numpy() > 0).astype(np.int8))

            if (ci + 1) % 5 == 0:
                print(f"  processed {total_rows:,} rows ({time.time()-t0:.1f}s)...", flush=True)

print(f"Done reading {total_rows:,} rows in {time.time()-t0:.1f}s!", flush=True)

# Duplicate & label conflict audit
all_h = np.concatenate(key_hashes)
all_y = np.concatenate(key_labels)
order = np.argsort(all_h, kind="mergesort")
sh = all_h[order]
sy = all_y[order]
same_next = (sh[:-1] == sh[1:])
n_dup_rows = int(same_next.sum())
# Find unique hashes with label conflict
diff_mask = np.concatenate([[True], ~same_next])
grp_ids = np.cumsum(diff_mask) - 1
n_unique_flows = int(grp_ids[-1] + 1)
min_y = np.minimum.reduceat(sy, np.flatnonzero(diff_mask))
max_y = np.maximum.reduceat(sy, np.flatnonzero(diff_mask))
n_conflict_keys = int((min_y != max_y).sum())

# Continuous episode segmentation (gap > 10 minutes = new episode!)
mins_sorted = sorted(by_minute.keys())
episodes = []
if mins_sorted:
    cur_start = mins_sorted[0]
    cur_end = mins_sorted[0]
    cur_tot = by_minute[cur_start][0]
    cur_mal = by_minute[cur_start][1]
    for m in mins_sorted[1:]:
        if m - cur_end > 10:
            episodes.append((cur_start, cur_end, cur_tot, cur_mal))
            cur_start = m
            cur_end = m
            cur_tot = by_minute[m][0]
            cur_mal = by_minute[m][1]
        else:
            cur_end = m
            cur_tot += by_minute[m][0]
            cur_mal += by_minute[m][1]
    episodes.append((cur_start, cur_end, cur_tot, cur_mal))

ep_summary = []
for idx, (s_m, e_m, tot, mal) in enumerate(episodes):
    ep_summary.append({
        "episode": idx,
        "start_utc": str(pd.to_datetime(s_m * 60, unit="s")),
        "end_utc": str(pd.to_datetime(e_m * 60, unit="s")),
        "duration_min": int(e_m - s_m + 1),
        "n_flows": int(tot),
        "n_mal": int(mal),
        "mal_rate": round(mal / max(tot, 1), 5),
    })

dates_sorted = sorted(by_date.keys())
date_summary = {d: dict(by_date[d]) for d in dates_sorted}
ip_overlap = {}
for i in range(len(dates_sorted) - 1):
    d1, d2 = dates_sorted[i], dates_sorted[i + 1]
    s1, s2 = ips_by_date[d1], ips_by_date[d2]
    ip_overlap[f"{d1}->{d2}"] = round(len(s1 & s2) / max(min(len(s1), len(s2)), 1), 4)

audit = {
    "dataset": "LITNET-2020 (ALLinONE.zip / allFlows.csv)",
    "total_rows": int(total_rows),
    "unique_flow_tuples": n_unique_flows,
    "exact_duplicate_rows": n_dup_rows,
    "exact_duplicate_pct": round(100.0 * n_dup_rows / max(total_rows, 1), 4),
    "label_conflict_unique_flows": n_conflict_keys,
    "attack_a_counts": {str(k): int(v) for k, v in attack_a_cnt.items()},
    "attack_t_counts": {str(k): int(v) for k, v in attack_t_cnt.items()},
    "n_continuous_episodes_gap10m": len(ep_summary),
    "episodes": ep_summary,
    "by_date": date_summary,
    "adjacent_date_src_ip_overlap": ip_overlap,
}
out_path = "results/supplementary/exp8_realworld_temporal/litnet2020_audit.json"
with open(out_path, "w") as f:
    json.dump(audit, f, indent=2)

print("\n=== LITNET-2020 AUDIT SUMMARY ===")
print(f"Total rows: {total_rows:,} | Unique tuples: {n_unique_flows:,} | Exact dup rows: {n_dup_rows:,} ({audit['exact_duplicate_pct']:.2f}%) | Label conflicts: {n_conflict_keys:,}")
print("attack_a:", audit["attack_a_counts"])
print("attack_t:", audit["attack_t_counts"])
print(f"\nContinuous episodes (gap > 10 min): {len(ep_summary)}")
for ep in ep_summary[:25]:
    print(f"  Ep {ep['episode']:2d}: {ep['start_utc']} .. {ep['end_utc']} ({ep['duration_min']:5d} min) | flows={ep['n_flows']:10,d} | mal={ep['n_mal']:9,d} ({100*ep['mal_rate']:5.2f}%)")
