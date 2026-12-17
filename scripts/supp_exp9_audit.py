"""Audit selected datasets and replay the exact drift sequences without training."""
import hashlib
import json
import sys
from copy import copy
import numpy as np

from exp9_common import DATASETS, OUT, PROTOS, RNG, ROOT, STRICT, SUPP, check, read, verify

sys.path.insert(0, str(ROOT / "src"))
import eval_harness as harness
import supp_eval_utils as ev

harness.DATA_DIR = str(ROOT / "data" / "processed")


def audit_dataset(ds, digest):
    data = harness.load_dataset_graphs(ds)
    exp1 = SUPP / "exp1_audit"
    hist = (read(exp1 / "bot_iot_strict_audit.json")["audit"] if ds == STRICT
            else read(exp1 / "data_leakage_audit_original.json")[ds])
    check(hist["dataset"] == ds and data["meta"]["feat_dim"] == 42, ds)
    sizes, flow_counts, graph_ids = {}, {}, set()
    for split in ("train", "val", "test"):
        graphs = data[split]
        sizes[split] = len(graphs)
        flow_counts[split] = sum(len(g.y) for g in graphs)
        check(flow_counts[split] == hist["splits"][split]["n_flows"], (ds, split))
        for g in graphs:
            check(g.graph_id not in graph_ids and np.isfinite(g.X).all(), (ds, split, g.graph_id))
            graph_ids.add(g.graph_id)
    val, tr = data["val"], data["train"]
    pool = ev.extract_independent_bg_pool(val, tr)
    benign = np.concatenate([g.X[g.y == 0] for g in val])
    nval = len(benign)
    if nval < 5000:
        benign = np.concatenate([benign] + [g.X[g.y == 0] for g in tr])
    if len(benign) > 50000:
        benign = benign[np.random.default_rng(12345).choice(len(benign), 50000, replace=False)]
    check(np.array_equal(pool, benign), f"Unexpected background pool: {ds}")
    counts, branches = {}, {}
    for p in PROTOS:
        rng = np.random.default_rng(RNG[p])
        other_rng = np.random.default_rng(RNG[p])
        total = evaluated = up = down = 0
        for g in data["test"]:
            if p in PROTOS[5:]:
                out = ev.apply_indep_bg_drift(g, p, pool, rng)
                # With fixed features, endpoints and RNG, labels must not affect construction.
                probe = copy(g)
                probe.y = 1 - g.y
                other = ev.apply_indep_bg_drift(probe, p, pool, other_rng)
                for k in ("X", "src", "dst", "num_nodes", "eval_mask"):
                    check(np.array_equal(getattr(out, k), getattr(other, k)), (ds, p, k))
                check(np.array_equal(out.y[out.eval_mask], 1 - other.y[other.eval_mask]), (ds, p))
                n = len(g.y)
                if len(out.y) > n:
                    up += 1
                    check(np.array_equal(out.eval_mask, np.arange(len(out.y)) < n), (ds, p, "mask"))
                    for k in ("src", "dst", "y"):
                        check(np.array_equal(getattr(out, k)[:n], getattr(g, k)), (ds, p, k))
                    if p == PROTOS[5]:
                        check(np.array_equal(out.X[:n], g.X), (ds, p, "X"))
                else:
                    down += 1
                    check(p == PROTOS[6] and out.eval_mask.all(), (ds, p, "downsample"))
            else:
                out = harness.apply_drift_to_graph(g, p, rng)
            total += len(out.y)
            evaluated += int(out.eval_mask.sum())
        counts[p] = [total, evaluated]
        if p in PROTOS[5:]:
            branches[p] = dict(up=up, down=down)
    check(counts[PROTOS[5]][1] == flow_counts["test"], ds)
    return dict(dataset_sha256=digest, graphs=sizes, flows=flow_counts, val_benign=nval,
                pool_source="val" if nval >= 5000 else "val+train", bg_size=len(pool),
                pool_sha256=hashlib.sha256(pool.tobytes()).hexdigest(), label_flip_checked=True,
                total_and_evaluated=counts, branches=branches)


if __name__ == "__main__":
    verify("inputs.sha256")
    digests = verify("datasets.sha256")
    audit = {}
    for ds in DATASETS:
        audit[ds] = audit_dataset(ds, digests[f"data/processed/{ds}.npz"])
        print(ds, audit[ds]["val_benign"], audit[ds]["bg_size"], audit[ds]["branches"], flush=True)
    dest = OUT / "data_audit.json"
    content = json.dumps(audit, indent=2) + "\n"
    if dest.exists():
        check(read(dest) == audit, "Audit changed since last run")
    else:
        dest.write_text(content)
