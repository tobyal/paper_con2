# SENSE-MoE: Shift-Calibrated Orthogonal Invariant Mixture-of-Experts for Graph-Drift-Resilient Encrypted Malicious Traffic Detection

Research codebase, zero-leakage multi-drift benchmark suite, full 5-seed experimental logs, 108-run ablation suite, and $O(|E|)$ GPU hash-accelerated inference engine built upon a first-principles audit of **MalMoE** (*IEEE INFOCOM 2026*, `arXiv:2602.10157`).

> Full Chinese research report: [`SENSE_MOE_MALMOE_RESEARCH_REPORT.md`](./SENSE_MOE_MALMOE_RESEARCH_REPORT.md)

> **Exp 9 · Table I** — [Unified results across six benchmarks and three seeds](./results/supplementary/exp9_complete_baselines/tables.md) use the corrected BoT-IoT split and independent background traffic for P5/P6. The [report](./EXP9_BASELINE_COMPLETION_REPORT.md) documents the baseline reruns and historical differences. The five-seed results below use the original protocols.

## Key Highlights (6 Official NetFlow v3 Benchmarks × 7 Drift Protocols × 5 Seeds)

| Method | IID (P0) | MalMoE Drift (P1–P3) | Unseen Drift (P4–P6) | All Drift (P1–P6) | **Overall Macro-F1** | **Overall ACC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NetVigil (NSDI'24, Unsup) | 0.7177 | 0.4532 | 0.4637 | 0.4585 | 0.4955 | 0.6377 |
| NetBeacon (USENIX Sec'23, RF) | 0.8504 | 0.5495 | 0.5859 | 0.5678 | 0.6081 | 0.6614 |
| E-GraphSAGE (NOMS'22) | 0.7659 | 0.6822 | 0.7044 | 0.6933 | 0.7036 | 0.7261 |
| MalMoE (INFOCOM'26) | 0.7763 | 0.7283 | 0.7386 | 0.7334 | 0.7396 | 0.7504 |
| AVG-DEG-AUG | 0.7712 | 0.7453 | 0.7354 | 0.7403 | 0.7447 | 0.7578 |
| SoftMoE / GraphMETRO (NeurIPS'24) | 0.7835 | 0.7543 | 0.7471 | 0.7507 | 0.7554 | 0.7663 |
| **SENSE-MoE (Ours)** | **0.8761** | **0.8929** | **0.8504** | **0.8716** | **0.8722** | **0.8841** |

- **Zero-Retraining $O(|E|)$ GPU Hash Inference (`FastSENSEMoE`)**: Replaces $O(|E|\log|E|)$ sorting with a 2-row GPU Count-Min Sketch + exact reciprocal-weight unique-degree identity ($q_u = \sum 1/m_e$), algebraic Layer-1 factorization, batched 4-expert `torch.bmm`, and Triton Inductor fusion — reaching **`8.92M flows/s`** (50k window, `5.60 ms`) and **`10.20M flows/s`** (200k window, `19.61 ms`) on RTX A6000 with **0.0000 Macro-F1 degradation** (`0.8900` vs `0.8900`).

## Repository Layout

- `src/eval_harness.py` — Immutable, zero-leakage chronological loader & 7-protocol drift harness (`P0_IID` .. `P6_Unseen_Compound`).
- `src/baselines.py` — Faithful PyTorch/sklearn implementations of `MalMoE`, `MalMoE (w/o AUG)`, `E-GraphSAGE`, `AVG-DEG-AUG`, `SoftMoE/GraphMETRO`, `NetBeacon (RF)`, and `NetVigil`.
- `src/invmoe_v3.py` — Locked `SENSE-MoE` architecture (4 strictly orthogonal experts + independent val early stopping + val temperature/prior calibration + 5-scalar analytic Wasserstein-2 evidence router).
- `src/fast_sense_moe.py` — Drop-in $O(|E|)$ GPU hash topology + batched-BMM + Inductor inference engine (`FastSENSEMoE`).
- `scripts/` — End-to-end data prep (`prepare_datasets.py`, `fix_ton_bot_splits.py`), 5-seed benchmark launcher (`run_5seed_wave.sh`), 108-run ablation launcher (`run_ablations_6w.sh`), mechanistic/throughput audits (`audit_and_summarize.py`, `bench_fast_sense_moe.py`).
- `results/` — Complete verified raw JSON outputs for all 5-seed main runs (`final_main/`, `baselines/`), all 108 ablation runs (`final_ablations/`), and aggregated statistical/calibration/throughput audits (`audits/`).
- `SENSE_MOE_MALMOE_RESEARCH_REPORT.md` — Complete research report with all tables, paired t-tests, ablation analysis, routing/calibration audits, and acceleration benchmarks.

## Quick Reproduction

```bash
# 1. Prepare chronological NF-v3 graph datasets (download official UQ NetFlow v3 zips into data/raw/)
python scripts/prepare_datasets.py
python scripts/fix_ton_bot_splits.py

# 2. Run 5-seed main benchmarks (SENSE-MoE + all 7 baselines across 6 datasets)
bash scripts/run_5seed_wave.sh

# 3. Run 9-factor single-variable ablation suite (4 datasets x 3 seeds = 108 runs)
bash scripts/run_ablations_6w.sh

# 4. Run statistical summary, shift-calibration audit, and O(|E|) hash acceleration benchmark
python scripts/audit_and_summarize.py
python scripts/bench_fast_sense_moe.py
```
