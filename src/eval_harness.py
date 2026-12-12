import os, json
import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, average_precision_score

DATA_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con2/data/processed"

ALL_DATASETS = [
    "unsw_nb15",
    "ton_iot",
    "cic_ids2018",
    "bot_iot",
    "cic_infiltration",
]

PROTOCOLS = [
    "P0_IID",
    "P1_StatDrift",
    "P2_ScaleDown",
    "P3_JointDrift",
    "P4_Unseen_MultScale",
    "P5_Unseen_ScaleUp",
    "P6_Unseen_Compound",
]

class FlowGraph:
    """Single chronological time-window flow graph G = (V, E, F)."""
    def __init__(self, src, dst, X, y, num_nodes, eval_mask=None, graph_id=0):
        self.src = src            # int64 [E]
        self.dst = dst            # int64 [E]
        self.X = X                # float32 [E, D] (standardized using TRAIN stats only)
        self.y = y                # int64 [E]
        self.num_nodes = int(num_nodes)
        # eval_mask: boolean mask [E] selecting original target edges (used in ScaleUp so background surge edges are context only)
        self.eval_mask = eval_mask if eval_mask is not None else np.ones(len(y), dtype=bool)
        self.graph_id = int(graph_id)

def _reindex_graph(src, dst):
    """Map arbitrary global IP IDs inside one graph window to compact 0..N-1."""
    uniq, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
    e = len(src)
    return inv[:e].astype(np.int64), inv[e:].astype(np.int64), len(uniq)

def load_dataset_graphs(name):
    """Load dataset, fit StandardScaler strictly on train split, return dict(train, val, test, meta)."""
    path = os.path.join(DATA_DIR, f"{name}.npz")
    d = np.load(path, allow_pickle=True)
    X_all = d["X"].astype(np.float32)
    src_all = d["src"].astype(np.int64)
    dst_all = d["dst"].astype(np.int64)
    y_all = d["y"].astype(np.int64)
    gid_all = d["graph_id"].astype(np.int64)
    sp_per_g = d["split_per_graph"].astype(np.int8)
    n_graphs = int(d["n_graphs"])

    # Fit scaler STRICTLY on train split (split == 0)
    tr_edge_mask = (sp_per_g[gid_all] == 0)
    mu = X_all[tr_edge_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = X_all[tr_edge_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.where(sd < 1e-6, 1.0, sd)

    X_std = np.clip((X_all - mu) / sd, -10.0, 10.0).astype(np.float32)

    splits = {0: [], 1: [], 2: []}
    # Group by graph_id efficiently
    order = np.argsort(gid_all, kind="mergesort")
    gid_s = gid_all[order]
    boundaries = np.searchsorted(gid_s, np.arange(n_graphs + 1))

    for g in range(n_graphs):
        idx = order[boundaries[g]:boundaries[g + 1]]
        if len(idx) == 0:
            continue
        s, t, n_nodes = _reindex_graph(src_all[idx], dst_all[idx])
        fg = FlowGraph(s, t, X_std[idx], y_all[idx], n_nodes, graph_id=g)
        splits[int(sp_per_g[g])].append(fg)

    meta = {
        "name": name,
        "feat_dim": int(X_all.shape[1]),
        "n_train_graphs": len(splits[0]),
        "n_val_graphs": len(splits[1]),
        "n_test_graphs": len(splits[2]),
        "train_pos_rate": float(y_all[tr_edge_mask].mean()),
        "scaler_mean": mu,
        "scaler_std": sd,
    }
    return {"train": splits[0], "val": splits[1], "test": splits[2], "meta": meta}

def apply_drift_to_graph(g: FlowGraph, protocol: str, rng: np.random.Generator) -> FlowGraph:
    """Deterministic drift generator for protocols P0..P6."""
    src, dst, X, y = g.src.copy(), g.dst.copy(), g.X.copy(), g.y.copy()
    E, D = X.shape
    eval_mask = np.ones(E, dtype=bool)

    if protocol == "P0_IID":
        return FlowGraph(src, dst, X, y, g.num_nodes, eval_mask, g.graph_id)

    elif protocol == "P1_StatDrift":
        # Exact MalMoE Drift 1: additive per-graph bias + Gaussian noise
        b = rng.uniform(-1.2, 1.2, size=(1, D)).astype(np.float32)
        sigma = rng.uniform(0.2, 1.2, size=(1, D)).astype(np.float32)
        X = X + b + rng.normal(0.0, 1.0, size=(E, D)).astype(np.float32) * sigma
        return FlowGraph(src, dst, X, y, g.num_nodes, eval_mask, g.graph_id)

    elif protocol == "P2_ScaleDown":
        # Exact MalMoE Drift 2: random edge dropping (nighttime 3x-6.7x volume drop)
        keep_prob = float(rng.uniform(0.15, 0.35))
        keep = rng.random(E) <= keep_prob
        if keep.sum() < 50:
            keep[:min(50, E)] = True
        s, t, nn = _reindex_graph(src[keep], dst[keep])
        return FlowGraph(s, t, X[keep], y[keep], nn, np.ones(keep.sum(), dtype=bool), g.graph_id)

    elif protocol == "P3_JointDrift":
        # Exact MalMoE Drift 1+2: simultaneous flow stat shift + scale-down
        b = rng.uniform(-1.0, 1.0, size=(1, D)).astype(np.float32)
        sigma = rng.uniform(0.2, 1.0, size=(1, D)).astype(np.float32)
        X = X + b + rng.normal(0.0, 1.0, size=(E, D)).astype(np.float32) * sigma
        keep_prob = float(rng.uniform(0.15, 0.35))
        keep = rng.random(E) <= keep_prob
        if keep.sum() < 50:
            keep[:min(50, E)] = True
        s, t, nn = _reindex_graph(src[keep], dst[keep])
        return FlowGraph(s, t, X[keep], y[keep], nn, np.ones(keep.sum(), dtype=bool), g.graph_id)

    elif protocol == "P4_Unseen_MultScale":
        # Unseen Drift A: multiplicative congestion / traffic shaping + asymmetric bias + jitter
        scale = np.exp(rng.uniform(-0.9, 0.9, size=(1, D))).astype(np.float32)
        bias = rng.uniform(-0.8, 0.8, size=(1, D)).astype(np.float32)
        noise = rng.normal(0.0, 0.35, size=(E, D)).astype(np.float32)
        X = X * scale + bias + noise
        return FlowGraph(src, dst, X, y, g.num_nodes, eval_mask, g.graph_id)

    elif protocol == "P5_Unseen_ScaleUp":
        # Unseen Drift B: 3x-5x daytime flash-crowd traffic surge (scale-up, NEVER seen in edge-drop aug!)
        # Adds realistic background traffic burst to existing hosts while evaluating strictly on original E edges.
        mult = int(rng.integers(3, 6))  # 3x, 4x, or 5x total volume
        n_extra = (mult - 1) * E
        # Draw background context flows from existing benign flows (or all flows if few benign) with light jitter
        ben_idx = np.where(y == 0)[0]
        pool = ben_idx if len(ben_idx) >= 50 else np.arange(E)
        pick = rng.choice(pool, size=n_extra, replace=True)
        # Keep topology realistic: 80% attach to existing endpoints in proportion to activity (preferential traffic surge), 20% random pairs
        extra_src = src[pick].copy()
        extra_dst = dst[pick].copy()
        rewire = rng.random(n_extra) < 0.20
        if rewire.any():
            extra_dst[rewire] = rng.integers(0, g.num_nodes, size=int(rewire.sum()))
        extra_X = X[pick] + rng.normal(0.0, 0.10, size=(n_extra, D)).astype(np.float32)
        extra_y = np.zeros(n_extra, dtype=np.int64)

        all_src = np.concatenate([src, extra_src])
        all_dst = np.concatenate([dst, extra_dst])
        all_X = np.concatenate([X, extra_X], axis=0)
        all_y = np.concatenate([y, extra_y])
        em = np.zeros(E + n_extra, dtype=bool)
        em[:E] = True
        return FlowGraph(all_src, all_dst, all_X, all_y, g.num_nodes, em, g.graph_id)

    elif protocol == "P6_Unseen_Compound":
        # Unseen Drift C: compound multiplicative congestion + random scale UP (3-5x) or DOWN (0.15-0.35x)
        scale = np.exp(rng.uniform(-0.8, 0.8, size=(1, D))).astype(np.float32)
        bias = rng.uniform(-0.8, 0.8, size=(1, D)).astype(np.float32)
        noise = rng.normal(0.0, 0.35, size=(E, D)).astype(np.float32)
        X = X * scale + bias + noise
        if rng.random() < 0.5:
            # Scale up 3x-5x
            mult = int(rng.integers(3, 6))
            n_extra = (mult - 1) * E
            ben_idx = np.where(y == 0)[0]
            pool = ben_idx if len(ben_idx) >= 50 else np.arange(E)
            pick = rng.choice(pool, size=n_extra, replace=True)
            extra_src = src[pick].copy()
            extra_dst = dst[pick].copy()
            rewire = rng.random(n_extra) < 0.20
            if rewire.any():
                extra_dst[rewire] = rng.integers(0, g.num_nodes, size=int(rewire.sum()))
            extra_X = X[pick] + rng.normal(0.0, 0.10, size=(n_extra, D)).astype(np.float32)
            extra_y = np.zeros(n_extra, dtype=np.int64)
            all_src = np.concatenate([src, extra_src])
            all_dst = np.concatenate([dst, extra_dst])
            all_X = np.concatenate([X, extra_X], axis=0)
            all_y = np.concatenate([y, extra_y])
            em = np.zeros(E + n_extra, dtype=bool)
            em[:E] = True
            return FlowGraph(all_src, all_dst, all_X, all_y, g.num_nodes, em, g.graph_id)
        else:
            # Scale down 0.15-0.35
            keep_prob = float(rng.uniform(0.15, 0.35))
            keep = rng.random(E) <= keep_prob
            if keep.sum() < 50:
                keep[:min(50, E)] = True
            s, t, nn = _reindex_graph(src[keep], dst[keep])
            return FlowGraph(s, t, X[keep], y[keep], nn, np.ones(keep.sum(), dtype=bool), g.graph_id)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

def build_drifted_suite(graphs, protocol, seed=2026):
    rng = np.random.default_rng(seed)
    return [apply_drift_to_graph(g, protocol, rng) for g in graphs]

def compute_metrics(y_true, probs, threshold=0.5):
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = (probs >= threshold).astype(np.int64)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    mal_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, probs))
        pr_auc = float(average_precision_score(y_true, probs))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")
    return {
        "macro_f1": round(macro_f1, 4),
        "mal_f1": round(mal_f1, 4),
        "acc": round(acc, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
    }

def evaluate_predictor_on_suite(predict_fn, test_graphs, seed=2026, protocols=PROTOCOLS):
    """
    predict_fn(graph: FlowGraph) -> np.ndarray of malicious probabilities [E]
    Returns per-protocol metrics and clean aggregates.
    """
    results = {}
    for p_idx, proto in enumerate(protocols):
        drifted = build_drifted_suite(test_graphs, proto, seed=seed + 100 * p_idx)
        ys, ps = [], []
        for g in drifted:
            pr = predict_fn(g)
            ys.append(g.y[g.eval_mask])
            ps.append(pr[g.eval_mask])
        y_all = np.concatenate(ys)
        p_all = np.concatenate(ps)
        results[proto] = compute_metrics(y_all, p_all)

    def _avg(keys, metric):
        vals = [results[k][metric] for k in keys if k in results]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    malmoe_drifts = ["P1_StatDrift", "P2_ScaleDown", "P3_JointDrift"]
    unseen_drifts = ["P4_Unseen_MultScale", "P5_Unseen_ScaleUp", "P6_Unseen_Compound"]
    all_drifts = malmoe_drifts + unseen_drifts

    results["SUMMARY"] = {
        "IID_macro_f1": results.get("P0_IID", {}).get("macro_f1", 0.0),
        "MalMoE_drift_macro_f1": _avg(malmoe_drifts, "macro_f1"),
        "Unseen_drift_macro_f1": _avg(unseen_drifts, "macro_f1"),
        "All_drift_macro_f1": _avg(all_drifts, "macro_f1"),
        "Overall_macro_f1": _avg(list(protocols), "macro_f1"),
        "IID_mal_f1": results.get("P0_IID", {}).get("mal_f1", 0.0),
        "All_drift_mal_f1": _avg(all_drifts, "mal_f1"),
        "Overall_mal_f1": _avg(list(protocols), "mal_f1"),
        "All_drift_acc": _avg(all_drifts, "acc"),
        "Overall_acc": _avg(list(protocols), "acc"),
    }
    return results
