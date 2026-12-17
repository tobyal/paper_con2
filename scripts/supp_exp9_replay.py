"""Audit the GPU runs with a second evaluator using the saved weights. No fitting."""
import argparse
import csv
import json
import torch

from exp9_common import (BASE, METRICS, NEW, OUT, PROTOS, SEEDS, check, raw_file, read, sha,
                         validate_run, verify)
from supp_exp9_complete_baselines import CKPTS, b, harness, predictor


def replay(ds, seed, method, data, digest, device):
    path = raw_file(method, ds, seed)
    run = read(path)
    validate_run(run, method, ds, seed, digest)
    ckpt = CKPTS / (path.stem + ".pt")
    check(run["ckpt_sha256"] == sha(ckpt), path)
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    check(all(run[k] == v for k, v in saved["meta"].items()), path)
    check(saved["calibration"] == run["calibration"], path)
    cls = b.EGraphSAGEModel if method == BASE[1] else b.NetVigilUnsupModel
    model = cls(data["meta"]["feat_dim"], hidden_dim=128)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    pred = predictor(method, model, device, saved["calibration"])
    metrics = harness.evaluate_predictor_on_suite(pred, data["test"], seed=2026, protocols=PROTOS[:5])
    diff = {p: {k: round(metrics[p][k] - run["metrics"][p][k], 4) for k in METRICS}
            for p in PROTOS[:5]}
    return dict(method=method, dataset=ds, seed=seed, device=str(device), source_sha256=sha(path),
                checkpoint_sha256=sha(ckpt), delta=diff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--available-only", action="store_true", help="Allow runs still in progress")
    a = ap.parse_args()
    device = torch.device(f"cuda:{a.gpu}")
    verify("inputs.sha256")
    digests = verify("datasets.sha256")
    cache = OUT / "replay"
    cache.mkdir(exist_ok=True)
    rows = []
    for ds in NEW:
        data = None
        for seed in SEEDS:
            for m in BASE[1:]:
                path = raw_file(m, ds, seed)
                if a.available_only and not path.exists():
                    continue
                dest = cache / path.name
                if not dest.exists():
                    if data is None:
                        data = harness.load_dataset_graphs(ds)
                    result = replay(ds, seed, m, data, digests[f"data/processed/{ds}.npz"], device)
                    temp = dest.with_suffix(".tmp")
                    temp.write_text(json.dumps(result, indent=2) + "\n")
                    temp.replace(dest)
                result = read(dest)
                check(result["source_sha256"] == sha(path), dest)
                check(result["checkpoint_sha256"] == sha(CKPTS / (path.stem + ".pt")), dest)
                for p, delta in result["delta"].items():
                    rows.append([m, ds, seed, p, *(f"{delta[k]:.4f}" for k in METRICS)])
    print("Checked", len(rows), "fixed-checkpoint protocol records")
    if not a.available_only:
        check(len(rows) == 150, "Incomplete neural baseline replay")
        with (OUT / "checkpoint_replay.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["Method", "Dataset", "Seed", "Protocol", *(k + "_delta" for k in METRICS)])
            w.writerows(rows)
        for j, k in enumerate(METRICS):
            errors = [abs(float(row[4+j])) for row in rows]
            print(k, "exact", errors.count(0), "max_abs", max(errors))


if __name__ == "__main__":
    main()
