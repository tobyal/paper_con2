"""Shared experiment identifiers and provenance checks. Standard library only."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "results" / "supplementary"
OUT = SUPP / "exp9_complete_baselines"
RAW = OUT / "raw"
STRICT = "bot_iot_strict"
DATASETS = ("unsw_nb15", "ton_iot", "cic_ids2018", STRICT, "cic_infiltration", "ton_iot_crossday")
NEW = tuple(d for d in DATASETS if d != STRICT)
SEEDS = (42, 100, 202)
BASE = ("NetBeacon_RF", "E_GraphSAGE", "NetVigil_Unsup")
FAIR = ("MalMoE_ParamMatched", "GraphMETRO_Aligned", "ResMLP_AllFeats")
METHODS = (*BASE, "MalMoE", *FAIR, "SENSE-MoE")
PROTOS = ("P0_IID", "P1_StatDrift", "P2_ScaleDown", "P3_JointDrift", "P4_Unseen_MultScale",
          "P5_IndepBG", "P6_IndepBG")
METRICS = ("macro_f1", "acc", "mal_f1", "roc_auc", "pr_auc")
RNG = {p: 2026 + i * 100 for i, p in enumerate(PROTOS)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(manifest):
    hashes = {}
    for line in (OUT / manifest).read_text().splitlines():
        digest, name = line.split(None, 1)
        check(sha(ROOT / name) == digest, f"Hash mismatch: {name}")
        hashes[name] = digest
    return hashes


def raw_file(method, dataset, seed):
    return RAW / f"{method}_{dataset}_seed{seed}.json"


def validate_metrics(rows, protocols=PROTOS):
    for p in protocols:
        for k in METRICS:
            v = rows[p][k]
            check(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1, (p, k, v))


def validate_run(run, method, ds, seed, digest):
    for k, v in dict(method=method, dataset=ds, seed=seed, eval_seed=2026, rng=RNG,
                     dataset_sha256=digest).items():
        check(run[k] == v, (k, run[k], v))
    check(set(run["metrics"]) == set(PROTOS), "Unexpected protocols")
    validate_metrics(run["metrics"])
    if method == BASE[2]:
        c = run["calibration"]
        check(c["split"] == "val" and math.isfinite(c["best_th"]) and c["scale"] >= 1e-4,
              "Missing validation calibration")
