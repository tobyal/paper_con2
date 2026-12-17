"""Train each missing baseline once, then run seven protocols on that same predictor."""
import argparse
import fcntl
import inspect
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
import torch

from exp9_common import (BASE, NEW, OUT, PROTOS, RAW, RNG, ROOT, SEEDS, check, raw_file,
                         read, sha, validate_run, verify)

sys.path.insert(0, str(ROOT / "src"))
import baselines as b
import eval_harness as harness
import supp_eval_utils as ev

harness.DATA_DIR = str(ROOT / "data" / "processed")
CKPTS = OUT / "ckpts"


def publish(path, writer):
    """Publish a complete file only. Caller holds this run's exclusive lock."""
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    writer(tmp)
    check(not path.exists(), f"Already exists: {path}")
    os.replace(tmp, path)


def fit(method, data, device, seed):
    tr, va, dim = data["train"], data["val"], data["meta"]["feat_dim"]
    if method == BASE[0]:
        return b.train_netbeacon_rf(tr, seed=seed), None, None
    if method == BASE[1]:
        model = b.train_single_gnn_baseline("e_graphsage", tr, va, dim, device, seed=seed)
        return model, None, None
    model, pred = b.train_netvigil_unsup(tr, va, dim, device, seed=seed)
    params = inspect.getclosurevars(pred).nonlocals
    cal = dict(split="val", best_th=float(params["best_th"]), scale=float(params["scale"]))
    return model, pred, cal


def predictor(method, model, device, cal):
    @torch.no_grad()
    def predict(g):
        if method == BASE[0]:
            p = model.predict_proba(g.X)
            return p[:, 1] if p.shape[1] == 2 else np.zeros(len(g.X), dtype=np.float32)
        s, t, x = (torch.as_tensor(a, device=device) for a in (g.src, g.dst, g.X))
        if method == BASE[1]:
            out = model(s, t, x, g.num_nodes)
            logits = out[0] if isinstance(out, tuple) else out
            return torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        # Only for interrupted runs, with the original validation parameters.
        err = model.recon_error(s, t, x, g.num_nodes).cpu().numpy()
        z = np.clip((err - cal["best_th"]) / cal["scale"], -20., 20.)
        return 1. / (1. + np.exp(-z))
    return predict


def run(method, ds, seed, data, pool, device, digest):
    path = raw_file(method, ds, seed)
    rf = method == BASE[0]
    ckpt = CKPTS / (path.stem + (".joblib" if rf else ".pt"))
    meta = dict(method=method, dataset=ds, seed=seed, dataset_sha256=digest,
                code_sha256={k: sha(ROOT / "src" / (k + ".py"))
                             for k in ("baselines", "eval_harness", "supp_eval_utils")})
    with (CKPTS / (path.stem + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            existing = read(path)
            validate_run(existing, method, ds, seed, digest)
            check(existing["code_sha256"] == meta["code_sha256"], "Core code changed")
            print("SKIP", path.stem, flush=True)
            return
        start = time.monotonic()
        resumed = ckpt.exists()
        print("RESUME" if resumed else "TRAIN", path.stem, device, flush=True)
        if resumed:
            # Only load this run's own trusted, locally generated checkpoints.
            saved = joblib.load(ckpt) if rf else torch.load(ckpt, map_location="cpu", weights_only=True)
            check(saved["meta"] == meta, f"Checkpoint mismatch: {ckpt}")
            cal, train_s = saved["calibration"], saved["train_s"]
            if rf:
                model = saved["model"]
            else:
                cls = b.EGraphSAGEModel if method == BASE[1] else b.NetVigilUnsupModel
                model = cls(data["meta"]["feat_dim"], hidden_dim=128)
                model.load_state_dict(saved["model"])
                model.to(device).eval()
            pred = None
        else:
            model, pred, cal = fit(method, data, device, seed)
            train_s = round(time.monotonic() - start, 3)
            saved = dict(meta=meta, train_s=train_s, calibration=cal,
                         model=model if rf else model.state_dict())
            if rf:
                publish(ckpt, lambda p: joblib.dump(saved, p, compress=3))
            else:
                publish(ckpt, lambda p: torch.save(saved, p))
        predict = pred if pred is not None else predictor(method, model, device, cal)
        edge_counts = []

        def observed(g):
            edge_counts.append((len(g.y), int(g.eval_mask.sum())))
            return predict(g)

        metrics = ev.evaluate_with_indep_bg(observed, data["test"], pool, seed=2026, indep_only=True)
        n = len(data["test"])
        check(list(metrics) == list(PROTOS) and len(edge_counts) == n * 7, "Suite mismatch")
        counts = {p: np.sum(edge_counts[i*n:(i+1)*n], axis=0).tolist()
                  for i, p in enumerate(PROTOS)}
        result = dict(**meta, eval_seed=2026, rng=RNG, calibration=cal, metrics=metrics,
                      total_and_evaluated=counts, bg_size=len(pool), train_s=train_s,
                      ckpt_sha256=sha(ckpt), resumed=resumed, device=str(device),
                      runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                                   numpy=np.__version__, sklearn=sklearn.__version__,
                                   cuda=torch.version.cuda, gpu=None if rf else torch.cuda.get_device_name(device)),
                      completed_utc=datetime.now(timezone.utc).isoformat())
        validate_run(result, method, ds, seed, digest)
        publish(path, lambda p: p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n"))
        print("DONE", path.stem, [metrics[p]["macro_f1"] for p in PROTOS], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=NEW, default=NEW)
    ap.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    ap.add_argument("--methods", nargs="+", choices=BASE, default=BASE)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    check(tuple(harness.PROTOCOLS[:5]) == PROTOS[:5], "Baseline suite changed")
    verify("inputs.sha256")
    digests = verify("datasets.sha256")
    for d in (RAW, CKPTS):
        d.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        data = harness.load_dataset_graphs(ds)
        pool = ev.extract_independent_bg_pool(data["val"], data["train"])
        for seed in a.seeds:
            for method in a.methods:
                device = torch.device("cpu" if method == BASE[0] else f"cuda:{a.gpu}")
                run(method, ds, seed, data, pool, device, digests[f"data/processed/{ds}.npz"])


if __name__ == "__main__":
    main()
