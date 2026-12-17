"""Independently cross-check exported CSV cells by tracing the long table to raw JSON."""
import csv
from functools import lru_cache
from itertools import product
from math import isclose, sqrt
from statistics import fmean

from exp9_common import (BASE, DATASETS, METHODS, METRICS, NEW, OUT, PROTOS, ROOT, SEEDS,
                         STRICT, check, read, verify)


def table(file):
    with (OUT / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def equal(text, expected):
    check(len(text.partition(".")[2]) == 4, f"Precision: {text}")
    check(isclose(float(text), expected, rel_tol=0, abs_tol=0.000050000001), (text, expected))


@lru_cache(None)
def load_json(name):
    return read(ROOT / name)


def main():
    verify("inputs.sha256")
    verify("raw.sha256")
    rows = table("all_protocols.csv")
    keys = {(r["Method"], r["Dataset"], int(r["Seed"]), r["Protocol"]) for r in rows}
    check(keys == set(product(METHODS, DATASETS, SEEDS, PROTOS)) and len(rows) == 1008, "Grid")
    origins = {}
    for r in rows:
        m, ds, seed, p = r["Method"], r["Dataset"], int(r["Seed"]), r["Protocol"]
        file, key = r["File"], r["Key"]
        src = load_json(file)
        for segment in key.split("/"):
            src = src[segment]
        for metric in METRICS:
            check(float(r[metric]) == src[p][metric], (m, ds, seed, p, metric))
        origins.setdefault((m, ds, seed), set()).add((file, key))
        if m in BASE and ds in NEW:
            check(file.endswith(f"/raw/{m}_{ds}_seed{seed}.json") and key == "metrics", file)
        elif m in BASE or m == "MalMoE":
            if ds == STRICT:
                check(file.endswith(f"/exp1_audit/{ds}_seed{seed}.json") and key == m, file)
            else:
                check(file.endswith("/exp1_audit/indepbg_5ds_3seed.json") and key == f"{ds}/seed{seed}/{m}", file)
        elif m == "SENSE-MoE":
            check(file.endswith(f"/exp7_decisive_routing/exp7_{ds}_seed{seed}.json") and
                  key == "routers/SENSE_Router", file)
        else:
            check(file.endswith(f"/exp5_fairness/exp5_{ds}_seed{seed}.json") and key == m, file)
    check(all(len(s) == 1 for s in origins.values()), "Mixed training instances")
    count = 0
    for file in ("table_a.csv", "table_b.csv", "table_c.csv", "exp9_runs.csv"):
        records = table(file)
        if file == "exp9_runs.csv":
            expected = set(product(BASE, NEW, SEEDS))
        elif file == "table_c.csv":
            expected = set(product(METHODS, DATASETS, [0]))
        else:
            expected = set(product(METHODS, [None], [0]))
        found = {(r["Method"], r.get("Dataset"), int(r.get("Seed", 0))) for r in records}
        check(found == expected and len(found) == len(records), file)
        for row in records:
            group = [r for r in rows if all(r[k] == row[k] for k in ("Method", "Dataset", "Seed") if k in row)]
            for k, val in row.items():
                if k in ("Dataset", "Seed", "Method"):
                    continue
                metric = "acc" if k == "Overall ACC" else "macro_f1"
                prefixes = ("P",)
                if k.startswith("P"):
                    prefixes = (k[:2] + "_",)
                elif k.startswith("Seen"):
                    prefixes = ("P1_", "P2_", "P3_")
                elif k.startswith("Unseen"):
                    prefixes = ("P4_", "P5_", "P6_")
                items = [r for r in group if r["Protocol"].startswith(prefixes)]
                value = fmean(float(r[metric]) for r in items)
                if k.endswith("_std"):
                    scores = [fmean(float(r[metric]) for r in items if int(r["Seed"]) == s) for s in SEEDS]
                    value = sqrt(sum((x - value)**2 for x in scores) / (len(scores) - 1))
                equal(val, value)
                count += 1
    print(f"OK: {len(origins)} model runs, {len(rows)} protocols, {len(rows)*len(METRICS)} raw metrics, {count} table cells")


if __name__ == "__main__":
    main()
