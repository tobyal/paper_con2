"""
Supplementary evaluation utilities (strictly additive — NEVER modifies locked src/eval_harness.py!).
Implements:
  - P5_IndepBG & P6_IndepBG: Scale-up flash-crowd surge using an INDEPENDENT background flow pool
    drawn strictly from non-test (val/train) benign flows, with ZERO access to test graph labels `y`!
  - Multi-intensity drift sweep generators for Experiment 4.
"""
import numpy as np
from eval_harness import FlowGraph, _reindex_graph, apply_drift_to_graph, compute_metrics, PROTOCOLS

def extract_independent_bg_pool(val_graphs, train_graphs=None, max_pool=50000):
    """Extract benign flow feature vectors strictly from non-test splits (zero test label access!)."""
    xs = []
    for g in val_graphs:
        bm = (g.y == 0)
        if bm.any():
            xs.append(g.X[bm])
    if train_graphs is not None and sum(len(x) for x in xs) < 5000:
        for g in train_graphs:
            bm = (g.y == 0)
            if bm.any():
                xs.append(g.X[bm])
    if not xs:
        # Fallback if val has no benign
        xs = [val_graphs[0].X]
    pool = np.concatenate(xs, axis=0).astype(np.float32)
    if len(pool) > max_pool:
        rng = np.random.default_rng(12345)
        pool = pool[rng.choice(len(pool), size=max_pool, replace=False)]
    return pool

def apply_indep_bg_drift(g: FlowGraph, protocol: str, bg_pool: np.ndarray, rng: np.random.Generator) -> FlowGraph:
    """
    P5_IndepBG / P6_IndepBG:
      Background burst edges are sampled from `bg_pool` (completely independent of test graph `g` and
      NEVER touching test labels `g.y`!). Endpoints attach preferentially to existing graph activity
      (80% sampled from existing unlabeled edges' src/dst, 20% random dst rewiring).
    """
    src, dst, X, y = g.src.copy(), g.dst.copy(), g.X.copy(), g.y.copy()
    E, D = X.shape

    if protocol == "P5_IndepBG":
        mult = int(rng.integers(3, 6))
        n_extra = (mult - 1) * E
        # Sample background FEATURES strictly from independent non-test benign pool!
        bg_pick = rng.integers(0, len(bg_pool), size=n_extra)
        extra_X = bg_pool[bg_pick] + rng.normal(0.0, 0.10, size=(n_extra, D)).astype(np.float32)
        # Sample attachment endpoints strictly from unlabeled edge distribution (NO y access!)
        e_pick = rng.integers(0, E, size=n_extra)
        extra_src = src[e_pick].copy()
        extra_dst = dst[e_pick].copy()
        rewire = rng.random(n_extra) < 0.20
        if rewire.any():
            extra_dst[rewire] = rng.integers(0, g.num_nodes, size=int(rewire.sum()))
        extra_y = np.zeros(n_extra, dtype=np.int64)
        em = np.zeros(E + n_extra, dtype=bool)
        em[:E] = True
        return FlowGraph(
            np.concatenate([src, extra_src]),
            np.concatenate([dst, extra_dst]),
            np.concatenate([X, extra_X], axis=0),
            np.concatenate([y, extra_y]),
            g.num_nodes, em, g.graph_id
        )

    elif protocol == "P6_IndepBG":
        scale = np.exp(rng.uniform(-0.8, 0.8, size=(1, D))).astype(np.float32)
        bias = rng.uniform(-0.8, 0.8, size=(1, D)).astype(np.float32)
        noise = rng.normal(0.0, 0.35, size=(E, D)).astype(np.float32)
        X_d = X * scale + bias + noise
        if rng.random() < 0.5:
            mult = int(rng.integers(3, 6))
            n_extra = (mult - 1) * E
            bg_pick = rng.integers(0, len(bg_pool), size=n_extra)
            # Background traffic passes through the same drifted link (same congestion scale+bias!)
            extra_X = bg_pool[bg_pick] * scale + bias + rng.normal(0.0, 0.35, size=(n_extra, D)).astype(np.float32)
            e_pick = rng.integers(0, E, size=n_extra)
            extra_src = src[e_pick].copy()
            extra_dst = dst[e_pick].copy()
            rewire = rng.random(n_extra) < 0.20
            if rewire.any():
                extra_dst[rewire] = rng.integers(0, g.num_nodes, size=int(rewire.sum()))
            extra_y = np.zeros(n_extra, dtype=np.int64)
            em = np.zeros(E + n_extra, dtype=bool)
            em[:E] = True
            return FlowGraph(
                np.concatenate([src, extra_src]),
                np.concatenate([dst, extra_dst]),
                np.concatenate([X_d, extra_X], axis=0),
                np.concatenate([y, extra_y]),
                g.num_nodes, em, g.graph_id
            )
        else:
            keep_prob = float(rng.uniform(0.15, 0.35))
            keep = rng.random(E) <= keep_prob
            if keep.sum() < 50:
                keep[:min(50, E)] = True
            s, t, nn = _reindex_graph(src[keep], dst[keep])
            return FlowGraph(s, t, X_d[keep], y[keep], nn, np.ones(keep.sum(), dtype=bool), g.graph_id)
    else:
        return apply_drift_to_graph(g, protocol, rng)

def evaluate_with_indep_bg(predict_fn, test_graphs, bg_pool, seed=2026, *, indep_only=False):
    """Exp 9 can request just seven raw protocol records, skipping legacy background sampling."""
    all_protos = list(PROTOCOLS[:5] if indep_only else PROTOCOLS) + ["P5_IndepBG", "P6_IndepBG"]
    results = {}
    for p_idx, proto in enumerate(all_protos):
        # Use same deterministic RNG offsets for P5_IndepBG (index 5) and P6_IndepBG (index 6)
        if proto == "P5_IndepBG":
            rng = np.random.default_rng(seed + 500)
            drifted = [apply_indep_bg_drift(g, proto, bg_pool, rng) for g in test_graphs]
        elif proto == "P6_IndepBG":
            rng = np.random.default_rng(seed + 600)
            drifted = [apply_indep_bg_drift(g, proto, bg_pool, rng) for g in test_graphs]
        else:
            rng = np.random.default_rng(seed + 100 * p_idx)
            drifted = [apply_drift_to_graph(g, proto, rng) for g in test_graphs]
        ys, ps = [], []
        for g in drifted:
            pr = predict_fn(g)
            ys.append(g.y[g.eval_mask])
            ps.append(pr[g.eval_mask])
        results[proto] = compute_metrics(np.concatenate(ys), np.concatenate(ps))

    if indep_only:
        return results

    def _avg(keys, m="macro_f1"):
        return round(float(np.mean([results[k][m] for k in keys])), 4)

    indep_protos = ["P0_IID", "P1_StatDrift", "P2_ScaleDown", "P3_JointDrift", "P4_Unseen_MultScale", "P5_IndepBG", "P6_IndepBG"]
    results["SUMMARY"] = {
        "IID_macro_f1": results["P0_IID"]["macro_f1"],
        "MalMoE_drift_macro_f1": _avg(["P1_StatDrift", "P2_ScaleDown", "P3_JointDrift"]),
        "Unseen_orig_macro_f1": _avg(["P4_Unseen_MultScale", "P5_Unseen_ScaleUp", "P6_Unseen_Compound"]),
        "Unseen_indep_macro_f1": _avg(["P4_Unseen_MultScale", "P5_IndepBG", "P6_IndepBG"]),
        "Overall_orig_macro_f1": _avg(PROTOCOLS),
        "Overall_indep_macro_f1": _avg(indep_protos),
    }
    return results
