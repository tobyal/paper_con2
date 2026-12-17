"""Rebuild Table A/B/C from per-protocol JSON. No GPU, data files or ML libraries needed."""
import csv
import json
from collections import Counter
from decimal import Decimal as D
from statistics import mean, stdev

from exp9_common import (BASE, DATASETS, FAIR, METHODS, METRICS, NEW, OUT, PROTOS, RAW,
                         ROOT, SEEDS, STRICT, SUPP, check, raw_file, read, sha, validate_metrics,
                         validate_run, verify)

REF = {"MalMoE": ("0.8046", "0.7677"), "GraphMETRO_Aligned": ("0.8284", "0.7967"),
       "ResMLP_AllFeats": ("0.8712", "0.8318"), "SENSE-MoE": ("0.8801", "0.8288")}
SHORT = ("P0", "P1", "P2", "P3", "P4", *PROTOS[5:])
SEEN, UNSEEN = PROTOS[1:4], PROTOS[4:]


def fmt(x):
    return f"{x:.4f}"


def csv_file(name, headers, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(headers)
        w.writerows(rows)


def md(headers, rows, labels=1):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(headers), line([":---"] * labels + ["---:"] * (len(headers) - labels)),
                      *map(line, rows)])


def load():
    verify("inputs.sha256")
    if (OUT / "raw.sha256").exists():
        verify("raw.sha256")
    audit = read(OUT / "data_audit.json")
    check(set(audit) == set(DATASETS), "Wrong audit datasets")
    expected = {raw_file(m, d, s) for m in BASE for d in NEW for s in SEEDS}
    found = set(RAW.glob("*.json"))
    check(expected == found, f"Missing or unexpected results: {expected ^ found}")
    exp1 = SUPP / "exp1_audit"
    fp5 = exp1 / "indepbg_5ds_3seed.json"
    other = read(fp5)
    check(set(other) == set(NEW), "Wrong Exp 1 datasets")
    source, values, changes, runs, ckpts = {}, {}, [], [], set()
    code = {k: sha(ROOT / "src" / (k + ".py")) for k in ("baselines", "eval_harness", "supp_eval_utils")}

    def add(m, ds, seed, path, key, row):
        idx = (m, ds, seed)
        check(idx not in source, f"Duplicate source: {idx}")
        validate_metrics(row)
        source[idx] = (path.relative_to(ROOT).as_posix(), key)
        for p in PROTOS:
            values[idx + (p,)] = {k: D(str(row[p][k])) for k in METRICS}

    for ds in DATASETS:
        info = audit[ds]
        check(info["label_flip_checked"] and info["pool_source"] in ("val", "val+train"), ds)
        for seed in SEEDS:
            run_id = f"{ds}_seed{seed}"
            if ds == STRICT:
                f1 = exp1 / f"{run_id}.json"
                a, prefix = read(f1), ""
                for m in BASE:
                    add(m, ds, seed, f1, m, a[m])
            else:
                f1 = fp5
                a, prefix = other[ds][f"seed{seed}"], f"{ds}/seed{seed}/"
                hist = ROOT / "results" / "baselines" / f"baselines_{run_id}.json"
                old = read(hist)
                for m in BASE:
                    file = raw_file(m, ds, seed)
                    r = read(file)
                    validate_run(r, m, ds, seed, info["dataset_sha256"])
                    check(r["code_sha256"] == code, file)
                    check(r["total_and_evaluated"] == info["total_and_evaluated"] and
                          r["bg_size"] == info["bg_size"], f"Graph counts differ: {file}")
                    check(r["ckpt_sha256"] not in ckpts, f"Duplicate checkpoint: {file}")
                    ckpts.add(r["ckpt_sha256"])
                    add(m, ds, seed, file, "metrics", r["metrics"])
                    runs.append((m, ds, seed))
                    validate_metrics(old[m], PROTOS[:5])
                    for p in PROTOS[:5]:
                        row = [m, ds, seed, p]
                        for k in METRICS:
                            before = D(str(old[m][p][k]))
                            after = values[m, ds, seed, p][k]
                            row.extend([before, after, after - before])
                        changes.append(row)
            add("MalMoE", ds, seed, f1, prefix + "MalMoE", a["MalMoE"])
            f5 = SUPP / "exp5_fairness" / f"exp5_{run_id}.json"
            b = read(f5)
            for m in FAIR:
                add(m, ds, seed, f5, m, b[m])
            f7 = SUPP / "exp7_decisive_routing" / f"exp7_{run_id}.json"
            c = read(f7)
            check(c["dataset"] == ds and c["seed"] == seed and
                  c["ckpt_path"].endswith(f"/SENSE_MoE_{run_id}.pt"), f7)
            sense = c["routers"]["SENSE_Router"]
            add("SENSE-MoE", ds, seed, f7, "routers/SENSE_Router", sense)
            for p in PROTOS:
                for k in METRICS:
                    check(a["SENSE_MoE"][p][k] == sense[p][k], ("Exp 1 vs 7", ds, seed, p, k))
    target = {(m, ds, sd, p) for m in METHODS for ds in DATASETS for sd in SEEDS for p in PROTOS}
    check(set(values) == target and len(changes) == 225 and len(runs) == 45, "Incomplete grid")
    return values, source, changes, runs


def main():
    v, source, changes, runs = load()

    def avg(m, pp=PROTOS, metric="macro_f1", ds=DATASETS, seeds=SEEDS):
        return mean(v[m, d, s, p][metric] for d in ds for s in seeds for p in pp)

    def per_seed(m, d, s, pp=PROTOS, k="macro_f1"):
        return avg(m, pp, k, (d,), (s,))

    ha = ["Method", "P0", "Seen Drift", "Unseen Drift", "Overall Macro-F1", "Overall ACC"]
    hb = ["Method", *SHORT]
    hc = ["Dataset", "Method", "Overall_mean", "Overall_std", "Unseen_mean", "Unseen_std"]
    hnew = ["Dataset", "Method", "Seed", *SHORT, "Overall Macro-F1", "Unseen Macro-F1", "Overall ACC"]
    ta, tb, tc, c_md, tnew, refs = [], [], [], [], [], {}
    for m in METHODS:
        results = (avg(m, PROTOS[:1]), avg(m, SEEN), avg(m, UNSEEN), avg(m), avg(m, metric="acc"))
        ta.append([m, *map(fmt, results)])
        tb.append([m, *(fmt(avg(m, (p,))) for p in PROTOS)])
        if m in REF:
            actual = (fmt(results[3]), fmt(results[2]))
            refs[m] = dict(reference=REF[m], calculated=actual, match=REF[m] == actual)
    for ds in DATASETS:
        for m in METHODS:
            row = [ds, m]
            for pp in (PROTOS, UNSEEN):
                x = [per_seed(m, ds, s, pp) for s in SEEDS]
                row.extend((fmt(mean(x)), fmt(stdev(x))))
            tc.append(row)
            c_md.append([ds, m, row[2] + " ± " + row[3], row[4] + " ± " + row[5]])
    for m, d, s in runs:
        tnew.append([d, m, s, *(fmt(v[m, d, s, p]["macro_f1"]) for p in PROTOS),
                     fmt(per_seed(m, d, s)), fmt(per_seed(m, d, s, UNSEEN)),
                     fmt(per_seed(m, d, s, k="acc"))])
    rows = [[m, d, s, p, *(fmt(v[m, d, s, p][k]) for k in METRICS), *source[m, d, s]]
            for m in METHODS for d in DATASETS for s in SEEDS for p in PROTOS]
    csv_file("all_protocols", ["Method", "Dataset", "Seed", "Protocol", *METRICS, "File", "Key"], rows)
    csv_file("table_a", ha, ta)
    csv_file("table_b", hb, tb)
    csv_file("table_c", hc, tc)
    csv_file("exp9_runs", hnew, tnew)
    csv_file("p0_p4_comparison", ["Method", "Dataset", "Seed", "Protocol",
             *(k + "_" + t for k in METRICS for t in ("old", "new", "delta"))],
             [r[:4] + list(map(fmt, r[4:])) for r in changes])
    diff = {}
    for m in BASE:
        diff[m] = {}
        subset = [r for r in changes if r[0] == m]
        for j, k in enumerate(METRICS):
            ix = 6 + 3 * j
            extreme = max(subset, key=lambda r: abs(r[ix]))
            diff[m][k] = dict(n=len(subset), exact=sum(r[ix] == 0 for r in subset),
                              mean_old=fmt(mean(r[ix-2] for r in subset)),
                              mean_new=fmt(mean(r[ix-1] for r in subset)),
                              mean_delta=fmt(mean(r[ix] for r in subset)),
                              mae=fmt(mean(abs(r[ix]) for r in subset)),
                              max_abs=fmt(abs(extreme[ix])), worst=extreme[1:4],
                              old=fmt(extreme[ix-2]), new=fmt(extreme[ix-1]))
    report = dict(records=len(rows), per_method=Counter(r[0] for r in rows),
                  source_runs=Counter(path.split("/")[2] for path, key in source.values()),
                  new_independent=len(runs)*2, exp1_exp7_matching_records=126,
                  historical_comparisons=len(changes), comparison=diff, references=refs)
    (OUT / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    parts = ["# SENSE-MoE · 六基准统一评测", "每个基准含 42、100、202 三个训练种子。"
             "表中除 ACC 外均为 Macro-F1。Seen 为 P1–P3，Unseen 为 P4、P5_IndepBG 和 P6_IndepBG。"
             "Overall 对七协议等权平均。各基准、种子同权，表 C 报告三个种子的均值 ± 样本标准差。",
             "## Table A　总体性能", md(ha, ta), "## Table B　逐协议 Macro-F1", md(hb, tb),
             "## Table C　逐基准 Macro-F1", md(["Dataset", "Method", "Overall", "Unseen Drift"], c_md, 2),
             "## Exp 9　新增 45 次训练的逐种子结果", md(hnew, tnew, 2)]
    (OUT / "tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(md(ha, ta))
    print(json.dumps(refs, indent=2))
    print(f"Validated {len(rows)} records, {len(changes)} comparisons, {len(runs)} new runs.")


if __name__ == "__main__":
    main()
