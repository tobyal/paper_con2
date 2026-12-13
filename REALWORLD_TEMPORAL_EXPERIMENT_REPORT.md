# Experiment 8: Real-World Natural Graph Drift Evaluation (`UGR'16` & `LITNET-2020`)

> **Central Scientific Question:** *Does the Expert–Router Robustness Gap persist under natural graph drifts in real operational networks?*
>
> **Bottom-Line Verdict:** **Yes — with well-defined operational scope and an explicit boundary condition.**
> 1. On **`UGR'16`** (132 continuous hours of real Tier-3 ISP backbone traffic crossing Weekday → Weekend → Next-Week Monday/Tuesday and a week-archive boundary; 527 real 30-second graphs, 22.90M flows, zero synthetic test drift), **the Expert–Router Robustness Gap genuinely persists**: while the four frozen experts remain strong (`Oracle Macro-F1 = 0.9999 ± 0.0000`), both learned routers suffer real-world negative transfer — `MalMoE` degrades to `0.9663 ± 0.0287` overall (collapsing to **`0.8206 ± 0.1126`** on the Monday afternoon business-peak block and **`0.7837 ± 0.1196`** in the Medium-drift low-SNR regime), and even unconstrained **`Evidence_MLP_Router`** on the *exact same frozen experts and 16D drift evidence* underperforms trivial `Calibrated_Uniform_Fusion` (`0.9937` vs `0.9955` overall; `0.9388` vs `0.9788` on Monday afternoon; `DisAcc = 0.9182` vs `0.9462`) by collapsing `93%` weight onto `Phys`. Locked **`SENSE-MoE`** cleanly mitigates this gap, beating `MalMoE` (`+3.19 pts`, 3/3 seeds), `Evidence_MLP_Router` (`+0.45 pts`, 3/3 seeds; `+6.41 pts` disagreement accuracy), `Calibrated_Uniform_Fusion` (`+0.27 pts`, 3/3 seeds; `+3.61 pts` disagreement accuracy; `+7.86 pts` in the Medium-drift bucket), and `Calibrated_Shift_Only` (`+0.38 pts`, 3/3 seeds), reaching **`0.9982 ± 0.0010`** overall and **`0.9975 ± 0.0006`** on the Monday afternoon surge.
> 2. **Honest Non-MoE & Scope Caveat on `UGR'16`:** The monolithic non-MoE baseline `ResMLP_AllFeats` (trained on all four SENSE feature manifolds) ties `SENSE-MoE` on overall `UGR'16` Macro-F1 (`0.9981 ± 0.0010` vs `0.9982 ± 0.0010`, `W/L = 2/1` for `SENSE-MoE`), outperforming `SENSE-MoE` in the ultra-sparse Medium-drift bucket (`0.9671` vs `0.9495`) while trailing on Monday afternoon (`0.9880 ± 0.0083` vs `0.9975 ± 0.0006`) and Low-drift windows (`0.9857` vs `0.9946`). Thus, under moderate natural drift without severe structural/statistical corruption, monolithic multi-manifold features are already competitive; MoE routing's distinct value lies in **preventing learned-gate collapse inside modular MoE architectures** and **handling severe unseen drift regimes** (Experiment 7).
> 3. **Honest Negative / Boundary-Condition Audit on `LITNET-2020`:** Full audit of all `39,603,674` rows in `ALLinONE.zip` confirms it is **not continuous traffic**, but 11 discontinuous 6–12 minute single-attack-type snapshots across 10 months, containing `4,437,820` (`11.21%`) exact duplicate rows and 19 rule-based label-generation leakage columns (`64..82`). Once exact duplicates and label-leakage columns are strictly removed and chronological splitting is enforced, Test consists of **100% zero-day unseen attack families** (`tcp_land`, `tcp_red_w`, `icmp_smf`, `icmp_f`), causing **all 4 supervised experts and even `Oracle_Router` to score `Malicious F1 = 0.0001 ± 0.0001`**. This directly establishes the prerequisite boundary of drift-calibrated routing: *routing cannot create detection signal when no expert generalizes to completely unseen zero-day attack semantics.*

---

## 1. Data Provenance, Integrity Audit, and Experimental Protocol

All raw archives were downloaded from official repositories/mirrors, bit-for-bit SHA-256 verified, and streamed through strict leakage, duplication, continuity, and IP-anonymization audits before any model training. No test-time synthetic perturbation, no online retraining, no random cross-time splitting, and no timestamp remapping were performed.

### 1.1 Data Provenance & Audit Manifest

| Dataset | Official Source / Archive | Bytes | SHA-256 Prefix | Audited Raw Rows | Continuity & Nature | Exact Duplicates Removed | Excluded Leakage / Uncertain Columns or Rows |
|---|---|---:|---|---:|---|---:|---|
| **`UGR'16`** | `mehedi107/ugr-16` mirror (`july_week5_csv.tar.gz` + `august_week1_csv.tar.gz`) | `7,709,006,531` + `12,079,340,169` | `69ad4f8d56d6` + `1650d31d6ee5` | `539,490,894` (Jul W5, 108h) + `182,408,685` (Aug W1 first 36h) | **Continuous real Tier-3 ISP backbone + controlled attacks** (132 unbroken hours `2016-07-28 00:00 .. 2016-08-02 12:00`; 527/528 = 99.81% 15m-stride 30s slots present; only 1 empty seam slot `2016-08-01 00:00:00`) | `8,566` (`0.037%` of 22.98M selected rows; 0 conflicts) | Excluded `66,707` heuristic/uncertain rows (`blacklist`: `57,111`; `anomaly-spam`: `9,596`); IPs strictly for graph construction; timestamps strictly for windowing/splitting |
| **`LITNET-2020`** | Official GitHub LFS `Grigaliunas/electronics9050800` (`ALLinONE.zip`) | `1,229,455,926` | `443ddfa4e1ce` | `39,603,674` | **Discontinuous episodic snapshots** (11 operational 6–12 min attack-injection captures across 10 months `2019-03 .. 2020-01` separated by multi-day to 7-month gaps; **NOT continuous traffic**) | `4,437,820` (`11.21%` exact dups from `SMURF_FLOWS` + `ICMP_FLOOD_FLOWS` overlapping `2020-01-31 15:28..15:39`; 0 label conflicts) | Strictly excluded 19 rule-based label-generation leakage cols (`64..82`, e.g., `icmp_dst_ip_b .. udp_src_p_0`), `ID`, timestamps, router `_in/out`, BGP `sas/das`; dropped sparse `2020-01-21` capture (6.7k flows, missing background) via pre-defined `>=1,000 flows/30s` rule |

### 1.2 Key Audit Findings (Methodological Transparency)

1. **`UGR'16` IP Anonymization Consistency Across Week Archives:** Daily source-IP Jaccard overlap across consecutive days is `0.2822` (`07-28→29`), `0.3160` (`07-29→30`), `0.3062` (`07-30→31`), **`0.2607` (`07-31→08-01`, across the `july_week5`→`august_week1` archive boundary)**, and `0.2799` (`08-01→02`). The consistent `26%–32%` daily overlap confirms that CryptoPAn IP anonymization keys remain consistent across the week boundary.
2. **`UGR'16` Weak-Label Nature (`background` ≠ Guaranteed Benign Ground Truth):** As documented in the UGR'16 paper (Maciá-Fernández et al., *Computers & Security* 2018), `background` represents real operational ISP traffic without exhaustive benign verification, whereas `dos`, `scan11`, `scan44`, and `nerisbotnet` are controlled injected attacks. Therefore, nominal FPR values reported on `UGR'16` represent **false-alarm rates against weakly labeled ISP background** (some flagged `background` flows during traffic spikes may be unannotated real anomalies). Furthermore, this experiment is an **offline chronological replay** of archived ISP NetFlow traces, not an online production deployment.
3. **`LITNET-2020` Discontinuity & Zero-Day Attack Partitioning:** Each operational capture episode in `ALLinONE.zip` injects a disjoint attack type. Enforcing a leak-free chronological Train/Val/Test split therefore produces **zero attack-class overlap** between Train (`udp_f, udp_reaper_w, udp_0, tcp_syn_f, smtp_b, http_f`), Val (`tcp_w32_w`), and Test (`tcp_land, tcp_red_w, icmp_smf, icmp_f`). We strictly refuse to disguise these discontinuous episodes as continuous traffic or perform non-chronological cross-time mixing.

### 1.3 Chronological Splits, Graph Construction & Feature Sets

Both datasets use **exact 30-second real-timestamp directed flow graphs** (`src_ip → dst_ip`, keeping 100% of real flows inside each selected 30s window). On `UGR'16`, a deterministic 15-minute wall-clock stride (`MM ∈ {00, 15, 30, 45}`, `SS ∈ 00..29`) yields 527 full 30-second graphs spanning 132 continuous hours (`22.90M` flows).

| Dataset | Split | Real UTC Time Span | 30s Windows | Total Flows | Malicious Flows (`%`) | Attack Composition | Input Features (`D`) |
|---|---|---|---:|---:|---:|---|---:|
| **`UGR'16`** | **Train** | `2016-07-28 00:00 .. 2016-07-29 23:45` (Thu–Fri) | 192 | `9,077,062` | `80,988` (`0.892%`) | `dos` (41.8k), `scan44` (30.8k), `scan11` (6.0k), `nerisbotnet` (2.3k) | `D = 22` (`td, sp, dp, sp_wk, dp_wk, pr_{tcp,udp,icmp,other}, flag_{u,a,p,r,s,f}, fwd, stos, ipkt, ibyt, bytes_per_pkt, pkts_per_sec, bytes_per_sec`) |
| **`UGR'16`** | **Val** | `2016-07-30 00:00 .. 2016-07-30 23:45` (Sat) | 96 | `3,836,218` | `36,905` (`0.962%`) | `dos` (23.8k), `scan11` (12.0k), `nerisbotnet` (1.1k) | Same `D = 22` |
| **`UGR'16`** | **Test** | `2016-07-31 00:00 .. 2016-08-02 11:45` (Sun–Tue noon) | 239 | `9,987,507` | `73,161` (`0.733%`) | `dos` (67.7k), `nerisbotnet` (3.4k), `scan11` (2.0k) | Same `D = 22` |
| **`LITNET-2020`** | **Train** | `2019-03-06 21:13 .. 2020-01-16 09:34` (6 episodes) | 111 | `17,897,511` | `1,698,949` (`9.493%`) | `tcp_syn_f` (1.58M), `udp_f` (93.6k), `http_f` (23.0k), `udp_reaper_w`, `smtp_b`, `udp_0` | `D = 21` (universal NetFlow v9 stats: `td, sp, dp, sp_wk, dp_wk, pr_{tcp,udp,icmp,other}, flags, tos, ipkt, ibyt, opkt, obyt, bytes_per_pkt, pkts_per_sec, bytes_per_sec, pkt_ratio`) |
| **`LITNET-2020`** | **Val** | `2020-01-25 03:43 .. 2020-01-25 03:49` (1 episode) | 13 | `3,119,385` | `24,291` (`0.779%`) | `tcp_w32_w` (24.3k) | Same `D = 21` |
| **`LITNET-2020`** | **Test** | `2020-01-30 12:13 .. 2020-01-31 15:39` (3 episodes) | 37 | `14,068,756` | `1,379,080` (`9.802%`) | `tcp_red_w` (1.26M), `icmp_smf` (59.4k), `tcp_land` (52.4k), `icmp_f` (11.5k) — **100% unseen** | Same `D = 21` |

### 1.4 Methods & Fairness Controls

- **Exact 6 Compared Methods + Oracle** across **3 random seeds (`42, 100, 202`)**: `MalMoE` (seed method, graph-aware hard gate), `ResMLP_AllFeats` (strong non-MoE model consuming all 4 SENSE feature manifolds), and 4 routers sharing **identical frozen expert weights and clean-validation temperature-calibrated probabilities**: `Calibrated_Uniform_Fusion`, `Evidence_MLP_Router` (unconstrained 2-layer MLP taking the exact same 16D drift/outlier/confidence/prior evidence as SENSE), `Calibrated_Shift_Only` (2-scalar monotone graph-shift router), and locked `SENSE-MoE` (5-scalar monotone router), plus `Oracle_Router` (per-flow `argmin CE` upper bound for analysis only).
- All normalization/reference stats, expert weights, temperatures, routing parameters, and natural drift bucket thresholds were determined **strictly from Train and Validation sets** (zero test leakage). Existing training augmentations (`_augment_s1`, `_augment_s2_generic`, `_build_val_bundle`) were preserved unchanged; zero synthetic perturbation was applied during testing.

---

## 2. Primary Real-World Continuous ISP Evaluation: `UGR'16`

### A. Natural Graph Drift Observation (`UGR'16`)

`UGR'16` exhibits authentic circadian, weekday-to-weekend, and operational-burst graph drift across the 132-hour timeline (`Train` reference = Thu–Fri `Jul 28–29`):

| Split / Day | Windows | Mean Flows / 30s | Mean Active Nodes / 30s | Mean Bytes/Pkt | Mean Mal `%` | Mean `delta_graph [Flow, Phys, Rel, Topo]` | `delta_max` (Mean / P90 / Max) |
|---|---:|---:|---:|---:|---:|---|---|
| **Train (Thu–Fri, Jul 28–29)** | 192 | `47,276` | `12,212` | `184.2` | `0.58%` | `[0.38, 0.40, 0.17, 0.41]` | `0.48 / 0.71 / 2.29` |
| — Thu `2016-07-28` | 96 | `47,994` | `12,241` | `183.8` | `0.89%` | `[0.40, 0.43, 0.17, 0.43]` | `0.51` |
| — Fri `2016-07-29` | 96 | `46,558` | `12,183` | `184.6` | `0.27%` | `[0.35, 0.37, 0.16, 0.39]` | `0.44` |
| **Val (Sat, Jul 30)** | 96 | `39,961` (`-15.5%`) | `11,211` (`-8.2%`) | `176.1` | `0.67%` | `[0.41, 0.41, 0.19, 0.42]` | `0.50 / 0.83 / 2.12` |
| **Test (Sun–Tue noon, Jul 31–Aug 2)** | 239 | `41,789` | `11,251` | `175.2` | `0.57%` | `[0.42, 0.43, 0.18, 0.43]` | `0.50 / 0.71 / 3.54` |
| — Sun `2016-07-31` (Weekend trough) | 96 | `38,183` (`-19.2%`) | `10,882` (`-10.9%`) | `171.7` | `1.04%` | `[0.44, 0.44, 0.19, 0.43]` | `0.51` |
| — Mon `2016-08-01` (Next-week rebound + surge) | 95 | `45,377` | `11,514` | `181.6` | `0.25%` | `[0.40, 0.42, 0.18, 0.47]` | `0.51` (peak **`3.54`** at `14:15`) |
| — Tue `2016-08-02` (H00–11) | 48 | `41,899` | `11,471` | `169.7` | `0.24%` | `[0.43, 0.44, 0.18, 0.37]` | `0.48` |

Key natural operational events observed in Test:
1. **Weekend Scale Contraction (`Jul 31`)**: Average 30s flow volume drops `-19.2%` (`38.2k` vs `47.3k`) and active hosts drop `-10.9%`, accompanied by a `-6.8%` drop in `bytes_per_pkt`.
2. **Next-Week Business-Peak Surge (`2016-08-01 14:15:00`, `gid=440`)**: A spontaneous real ISP operational burst reaches **`178,842 flows/30s` (`3.78×` Train mean)** with `BPP = 88.2` (`-52%`), triggering **`delta_graph = [2.40, 2.46, 0.71, 3.54]` (`delta_max = 3.536`)** — completely absent from Train/Val (`max = 2.29`).

---

### B. Detection Performance over Time (`UGR'16`, 3 Seeds: `42, 100, 202`)

#### B.1 Overall Natural Test Performance (239 Windows, `9,987,507` Flows, `73,161` Malicious)

| Method | Macro-F1 | Malicious F1 | PR-AUC | Nominal FPR *(weak bg)* | Disagreement Acc | Correct-Expert Weight |
|---|---:|---:|---:|---:|---:|---:|
| `MalMoE` *(seed)* | `0.9663 ± 0.0287` | `0.9332 ± 0.0569` | `0.9946 ± 0.0001` | `0.0011 ± 0.0010` | — | — |
| `ResMLP_AllFeats` *(non-MoE)* | `0.9981 ± 0.0010` | `0.9963 ± 0.0019` | `0.9990 ± 0.0014` | `0.00003 ± 0.00001` | — | — |
| `Calibrated_Uniform_Fusion` | `0.9955 ± 0.0014` | `0.9911 ± 0.0028` | `0.9994 ± 0.0002` | `0.00007 ± 0.00001` | `0.9462 ± 0.0208` | `0.7115 ± 0.0132` |
| `Evidence_MLP_Router` *(learned)* | `0.9937 ± 0.0026` | `0.9874 ± 0.0051` | `0.9977 ± 0.0028` | `0.00009 ± 0.00004` | `0.9182 ± 0.0404` | `0.9152 ± 0.0416` |
| `Calibrated_Shift_Only` | `0.9944 ± 0.0018` | `0.9890 ± 0.0035` | `0.9993 ± 0.0002` | `0.00010 ± 0.00003` | `0.9349 ± 0.0231` | `0.7086 ± 0.0231` |
| **`SENSE-MoE` *(locked)*** | **`0.9982 ± 0.0010`** | **`0.9964 ± 0.0020`** | **`0.9998 ± 0.0001`** | **`0.00002 ± 0.00003`** | **`0.9823 ± 0.0047`** | `0.8560 ± 0.0363` |
| *`Oracle_Router` (upper bound)* | *`0.9999 ± 0.0000`* | *`0.9998 ± 0.0001`* | *`1.0000 ± 0.0000`* | *`0.00000`* | *`1.0000`* | *`1.0000`* |

*Individual Calibrated Frozen Experts on `UGR'16` Test:* `Flow = 0.9406 ± 0.0294` (`FPR = 0.0017`), `Rel = 0.9735 ± 0.0039` (`FPR = 0.0008`), `Phys = 0.9931 ± 0.0023` (`FPR = 0.0001`), `Topo = 0.9976 ± 0.0008` (`FPR = 0.0001`).

**Paired Seed-by-Seed Comparisons (`A − B`, Macro-F1 points):**
- `SENSE-MoE − MalMoE`: **`+3.189 ± 2.912 pts`** (`W/L = 3/0`; per-seed `[+1.65, +7.27, +0.65]`)
- `SENSE-MoE − Evidence_MLP_Router`: **`+0.454 ± 0.335 pts`** (`W/L = 3/0`; per-seed `[+0.07, +0.89, +0.41]`, **`+6.41 pts` DisAcc**)
- `SENSE-MoE − Calibrated_Shift_Only`: **`+0.376 ± 0.205 pts`** (`W/L = 3/0`; per-seed `[+0.25, +0.67, +0.21]`, **`+4.74 pts` DisAcc**)
- `SENSE-MoE − Calibrated_Uniform_Fusion`: **`+0.269 ± 0.192 pts`** (`W/L = 3/0`; per-seed `[+0.09, +0.54, +0.18]`, **`+3.61 pts` DisAcc**)
- `Evidence_MLP_Router − Calibrated_Uniform_Fusion`: **`−0.185 ± 0.153 pts`** (`W/L = 1/2`; **net negative transfer**, `-2.80 pts` DisAcc!)
- `SENSE-MoE − ResMLP_AllFeats`: **`+0.007 ± 0.187 pts`** (`W/L = 2/1`; per-seed `[-0.24, +0.21, +0.04]` — **statistical tie overall**)

#### B.2 Pre-Defined 12-Hour Chronological Time Blocks (Zero Model-Based Window Filtering)

All 5 pre-defined calendar half-day blocks satisfy strict class support (`>=100` mal and `>=100` background):

| Pre-Defined Time Block | Wins | Flows (`Mal`) | `MalMoE` | `ResMLP_AllFeats` | `Uniform` | `Evidence_MLP` | `Shift_Only` | **`SENSE-MoE`** | *`Oracle`* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2016-07-31_H00-11` *(Sun AM)* | 48 | `1.74M` (`7,086`) | `0.9788 ± 0.0072` | **`0.9929 ± 0.0030`** | `0.9745 ± 0.0038` | `0.9760 ± 0.0095` | `0.9728 ± 0.0058` | `0.9909 ± 0.0081` | *`0.9996`* |
| `2016-07-31_H12-23` *(Sun PM)* | 48 | `1.92M` (`47,558`) | `0.9987 ± 0.0012` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.9998 ± 0.0001` | `0.9997 ± 0.0001` | `0.9999 ± 0.0000` | *`1.0000`* |
| `2016-08-01_H00-11` *(Mon AM)* | 47 | `1.80M` (`7,094`) | `0.9846 ± 0.0084` | **`0.9973 ± 0.0015`** | `0.9961 ± 0.0004` | `0.9955 ± 0.0026` | `0.9946 ± 0.0013` | `0.9966 ± 0.0009` | *`0.9996`* |
| **`2016-08-01_H12-23` *(Mon PM peak + `gid=440` surge)*** | 48 | `2.51M` (`4,334`) | `0.8206 ± 0.1126` | `0.9880 ± 0.0083` | `0.9788 ± 0.0282` | `0.9388 ± 0.0657` | `0.9731 ± 0.0281` | **`0.9975 ± 0.0006`** | *`1.0000`* |
| `2016-08-02_H00-11` *(Tue AM)* | 48 | `2.01M` (`7,089`) | `0.9356 ± 0.0663` | **`0.9983 ± 0.0014`** | `0.9962 ± 0.0003` | `0.9966 ± 0.0020` | `0.9940 ± 0.0012` | `0.9962 ± 0.0009` | *`0.9996`* |

**Striking Real-World Operational Evidence (`2016-08-01_H12-23`):** During the next-week Monday afternoon business peak (highest volume block `2.51M` flows, low attack rate `0.17%`, containing the `178,842`-flow ISP surge), the four frozen experts remain **perfect (`Oracle = 1.0000`)**. Yet:
- `MalMoE` collapses to **`0.8206 ± 0.1126`** (`Mal-F1 = 0.6427 ± 0.2238`, `FPR = 0.00289`, triggering `1,082–16,518` FPs on `gid=440` alone!);
- `Evidence_MLP_Router` suffers severe negative transfer to **`0.9388 ± 0.0657`** (`Mal-F1 = 0.8778`, `PR-AUC = 0.9174`, `-4.00 pts` below trivial `Uniform`!);
- **`SENSE-MoE`** achieves **`0.9975 ± 0.0006`** (`Mal-F1 = 0.9949 ± 0.0013`, `FPR = 0.000017`) — **+17.69 pts over `MalMoE`, +5.87 pts over `Evidence_MLP`, +1.87 pts over `Uniform`, and +0.95 pts over `ResMLP_AllFeats` with 14× lower cross-seed variance!**

---

### C. Routing Robustness under Natural Drift (`UGR'16`)

Using natural drift thresholds derived **strictly from Train+Val `delta_max` percentiles (50th = `0.4121`, 85th = `0.6456`, zero Test leakage)**, all 239 test windows partition cleanly into three well-populated drift regimes:

| Drift Bucket (`Train+Val` Thresholds) | Method | Macro-F1 | Oracle Gap (`F1 − Orac`) | Disagreement Acc | Correct-Exp Weight | Mean Routing Weights `[Flow, Phys, Rel, Topo]` |
|---|---|---:|---:|---:|---:|---|
| **Low Drift** (`dMax < 0.4121`) <br> *103 wins, 4.35M flows, 6,133 mal (`0.14%`)* | `MalMoE` | `0.9606 ± 0.0144` | `-0.0388` | — | — | — |
| | `ResMLP_AllFeats` | `0.9857 ± 0.0088` | `-0.0136` | — | — | — |
| | `Calibrated_Uniform` | `0.9799 ± 0.0194` | `-0.0195` | `0.9606 ± 0.0380` | `0.7162` | `[0.250, 0.250, 0.250, 0.250]` |
| | `Evidence_MLP_Router` | `0.9485 ± 0.0476` | **`-0.0509`** | `0.9016 ± 0.0809` | `0.8935` | **`[0.002, 0.933, 0.001, 0.064]`** *(collapsed!)* |
| | `Calibrated_Shift_Only` | `0.9785 ± 0.0202` | `-0.0209` | `0.9583 ± 0.0398` | `0.7110` | `[0.235, 0.231, 0.290, 0.244]` |
| | **`SENSE-MoE`** | **`0.9946 ± 0.0012`** | **`-0.0048`** | **`0.9902 ± 0.0011`** | `0.8561` | **`[0.105, 0.215, 0.224, 0.456]`** |
| | *`Oracle_Router`* | *`0.9993 ± 0.0002`* | *`0.0000`* | *`1.0000`* | *`1.0000`* | *`[0.167, 0.268, 0.000, 0.565]`* |
| **Medium Drift** (`0.4121 ≤ dMax < 0.6456`) <br> *108 wins, 4.28M flows, 1,252 mal (`0.03%`, ultra-low SNR)* | `MalMoE` | `0.7837 ± 0.1196` | **`-0.2138`** | — | — | — |
| | `ResMLP_AllFeats` | **`0.9671 ± 0.0168`** | `-0.0305` | — | — | — |
| | `Calibrated_Uniform` | `0.8709 ± 0.0151` | `-0.1266` | `0.9094 ± 0.0198` | `0.6964` | `[0.250, 0.250, 0.250, 0.250]` |
| | `Evidence_MLP_Router` | `0.8936 ± 0.0276` | `-0.1040` | `0.9159 ± 0.0530` | `0.9210` | `[0.002, 0.928, 0.001, 0.069]` |
| | `Calibrated_Shift_Only` | `0.8689 ± 0.0258` | `-0.1287` | `0.9096 ± 0.0122` | `0.6914` | `[0.223, 0.223, 0.315, 0.239]` |
| | **`SENSE-MoE`** | `0.9495 ± 0.0414` | **`-0.0481`** | **`0.9766 ± 0.0143`** | `0.8504` | **`[0.101, 0.209, 0.243, 0.447]`** |
| | *`Oracle_Router`* | *`0.9976 ± 0.0014`* | *`0.0000`* | *`1.0000`* | *`1.0000`* | *`[0.165, 0.266, 0.000, 0.569]`* |
| **High Drift** (`dMax ≥ 0.6456`) <br> *28 wins, 1.36M flows, 65,776 mal (`4.85%`, high-volume attack waves)* | `MalMoE` | `0.9738 ± 0.0253` | `-0.0262` | — | — | — |
| | `ResMLP_AllFeats` | `0.9999 ± 0.0001` | `-0.0001` | — | — | — |
| | `Calibrated_Uniform` | `0.9998 ± 0.0000` | `-0.0002` | `0.9861 ± 0.0070` | `0.7317` | `[0.250, 0.250, 0.250, 0.250]` |
| | `Evidence_MLP_Router` | `0.9997 ± 0.0001` | `-0.0003` | `0.9825 ± 0.0077` | `0.9755` | `[0.002, 0.813, 0.002, 0.183]` |
| | `Calibrated_Shift_Only` | `0.9988 ± 0.0003` | `-0.0012` | `0.9148 ± 0.0453` | `0.7305` | `[0.218, 0.214, 0.434, 0.133]` |
| | **`SENSE-MoE`** | `0.9995 ± 0.0001` | `-0.0004` | `0.9657 ± 0.0272` | `0.8620` | `[0.109, 0.224, 0.380, 0.286]` |
| | *`Oracle_Router`* | *`1.0000 ± 0.0000`* | *`0.0000`* | *`1.0000`* | *`1.0000`* | *`[0.150, 0.248, 0.000, 0.603]`* |

**Mechanistic Diagnosis (Why `SENSE-MoE` Beats Both `Evidence_MLP` and `Shift_Only`):**
1. **Unconstrained Gate Collapse (`Evidence_MLP_Router`)**: Despite seeing the exact same 16D drift/confidence/prior evidence, `Evidence_MLP_Router` overfits to validation correlations and assigns **`92.8%–93.3%` weight to `Phys`** while starving the strongest expert **`Topo` (`6.4%–6.9%`)**. Whenever `Phys` makes sporadic false positives in low-SNR operational windows (`Low` & `2016-08-01_H12-23`), the collapsed gate has no backup, dropping `DisAcc` to `0.9016` and causing `-3.14 pts` negative transfer relative to `Uniform` in `Low` drift (`-4.00 pts` on Monday afternoon).
2. **Why `Shift_Only` Falls Short Here**: Unlike Exp 7's extreme synthetic drifts where graph-shift magnitude dominates, natural ISP traffic has moderate `delta_graph` (`0.4–0.6`) alongside significant heterogeneity in intrinsic expert reliability (`Flow = 0.941`, `Rel = 0.974` vs `Topo = 0.998`). Ignoring `val_prior` and edge-level confidence/outlier signals causes `Shift_Only` to give noisy `Flow` and `Rel` `~52%–65%` weight (`DisAcc = 0.9096` in `Med`), whereas full **`SENSE-MoE`** aligns closely with Oracle (`W = [0.10, 0.21, 0.24, 0.45]` vs Oracle `[0.17, 0.27, 0.00, 0.57]`), cutting Oracle Gap in `Med` by **62% vs `Uniform`** (`-4.81` vs `-12.66 pts`) and **78% vs `MalMoE`** (`-21.38 pts`), and raising `DisAcc` to **`0.9766–0.9902`**!
3. **Transparent Negative Case (`ValBundle` Extreme Spike Bucket — `gid=440` alone):** Under the alternative `ValBundle` thresholds (`Low < 1.08 <= Med < 2.70 <= High`), the `High` bucket isolates the single `0`-attack `178,842`-flow surge (`gid=440`, `delta_max = 3.54`). Because `Topo` spikes (`dG = 3.54`) while `Rel` shifts least (`dG = 0.71`), both `SENSE-MoE` and `Shift_Only` concentrate `88.5%–89.0%` weight onto `Rel`, flagging `21–32` background flows (`FPR = 0.012%–0.018%`) vs `0–2` for `Uniform`/`ResMLP` (`FPR <= 0.001%`) and **`1,082–16,518` FPs (`FPR = 0.61%–9.24%`) for `MalMoE`**. Because `n_mal = 0` makes `Macro-F1` a discontinuous step function (`1.0` for `0` FP, `0.500` for `>=1` FP), `SENSE-MoE` records `0.500` on that lone zero-attack window vs `0.833` for `Uniform`/`ResMLP` — demonstrating that excessive graph-shift downweighting of `Topo` on extreme benign bursts remains a real (though low-FPR, `0.015%`) failure mode.

---

## 3. Episodic Operational Network Audit & Boundary-Condition Evaluation: `LITNET-2020`

### A. Natural Graph Drift Observation (`LITNET-2020`)

Although discontinuous across 10 months, `LITNET-2020` exhibits substantial natural operational scale and topology shifts across capture episodes:

| Split (Episodes) | Wins | Mean Flows / 30s | Mean Active Nodes / 30s | Mean Bytes/Pkt | Mean `delta_graph [F, P, R, T]` | `delta_max` (Mean / P90 / Max) |
|---|---:|---:|---:|---:|---|---|
| **Train** (`2019-03 .. 2020-01-16`, 6 eps) | 111 | `161,239` | `50,167` | `195.6` | `[0.89, 0.88, 0.43, 0.85]` | `1.02 / 1.73 / 4.86` |
| **Val** (`2020-01-25 03h`, `tcp_w32_w`) | 13 | `239,953` (`1.49×`) | `93,470` (`1.86×`) | `89.8` | `[1.25, 1.16, 0.36, 1.21]` | `1.32 / 1.72 / 1.75` |
| **Test** (`2020-01-30..31`, 3 eps) | 37 | `380,237` (`2.36×`) | `179,355` (`3.58×`) | `167.8` | `[1.16, 1.14, 0.61, 1.53]` | `1.66 / 3.15 / 3.22` |
| — `Ep1`: `2020-01-30 12h` (`tcp_land`) | 13 | `310,209` | `64,783` | `238.1` | `[0.65, 0.59, 0.43, 0.92]` | `0.97` |
| — `Ep2`: `2020-01-30 20h` (`tcp_red_w`) | 13 | `433,595` | `394,866` (`7.87×`) | `68.5` | `[1.75, 1.81, 0.77, 2.85]` | **`2.85`** |
| — `Ep3`: `2020-01-31 15h` (`icmp_smf+f`) | 11 | `399,937` | `60,063` | `201.9` | `[1.07, 1.00, 0.62, 0.69]` | `1.07` |

### B & C. Supervised Detection Failure Under 100% Zero-Day Unseen Attack Families (3 Seeds)

| Method (`LITNET-2020`, 37 wins, `14.07M` flows, `1.38M` mal) | Macro-F1 | Malicious F1 | PR-AUC | FPR | Disagreement Acc | Correct-Exp Weight |
|---|---:|---:|---:|---:|---:|---:|
| `MalMoE` | `0.4724 ± 0.0008` | `0.0000 ± 0.0000` | `0.0804 ± 0.0155` | `0.0074 ± 0.0031` | — | — |
| `ResMLP_AllFeats` | `0.4741 ± 0.0001` | `0.0000 ± 0.0000` | `0.0705 ± 0.0185` | `0.0006 ± 0.0004` | — | — |
| `Calibrated_Uniform_Fusion` | `0.4742 ± 0.0000` | `0.0000 ± 0.0000` | `0.0599 ± 0.0039` | `0.0000 ± 0.0000` | `0.9996 ± 0.0003` | `0.7491 ± 0.0004` |
| `Evidence_MLP_Router` | `0.4739 ± 0.0002` | `0.0000 ± 0.0000` | `0.0851 ± 0.0098` | `0.0014 ± 0.0007` | `0.8665 ± 0.1044` | `0.8624 ± 0.1051` |
| `Calibrated_Shift_Only` | `0.4733 ± 0.0013` | `0.0000 ± 0.0000` | `0.0593 ± 0.0040` | `0.0037 ± 0.0052` | `0.8600 ± 0.1919` | `0.6084 ± 0.1364` |
| `SENSE-MoE` | `0.4734 ± 0.0012` | `0.0000 ± 0.0000` | `0.0589 ± 0.0033` | `0.0035 ± 0.0046` | `0.8697 ± 0.1712` | `0.7201 ± 0.1323` |
| *`Oracle_Router` (upper bound)* | *`0.4743 ± 0.0001`* | *`0.0001 ± 0.0001`* | *`0.7577 ± 0.2132`* | *`0.0000 ± 0.0000`* | *`1.0000`* | *`1.0000`* |

*Individual Experts:* `Flow = 0.4737`, `Phys = 0.4742`, `Rel = 0.4726`, `Topo = 0.4722` (all `Mal-F1 <= 0.0001`). Across all 3 test episodes (`Ep1_LAND`, `Ep2_RedWorm`, `Ep3_ICMP_Smurf`), every supervised method and Oracle obtain `TPR ≈ 0.000`. In the High-drift `RedWorm` bucket (`Train+Val` `dMax >= 1.61`, 11 wins, `22.3%` mal), `SENSE-MoE` (`W_Rel = 0.842`) and `Shift_Only` (`W_Rel = 0.713`) slightly amplify `Rel`'s `0.66%` benign FPR on seed 42 (`FPR = 1.0%` vs `0.0%` for `Uniform`), while `MalMoE` exhibits the highest overall FPR (`0.74%`, peaking at `2.31%` on `Ep3_ICMP_Smurf`).

**Scientific Conclusion for `LITNET-2020`:** We explicitly **do not** count `LITNET-2020` as a positive temporal routing benchmark. Instead, it provides two rigorous negative findings for the paper's Audit and Limitations sections:
1. **Dataset Suitability Audit:** Without label-rule leakage (`cols 64..82`) or cross-time random splitting, `ALLinONE.zip` cannot evaluate supervised temporal drift routing because each capture injects a completely unseen attack family.
2. **Scope Boundary of Drift-Calibrated Routing:** MoE routing mitigates **drift-induced failure among capable experts** (`Oracle >> degraded experts`); it cannot substitute for open-set/zero-shot anomaly detection when **every expert fails** (`Oracle Mal-F1 ≈ 0.000`).

---

## 4. Final Answer & Paper Positioning

> **Question:** *Does the Expert–Router Robustness Gap persist under natural graph drifts in real operational networks?*

**Answer:** **Yes, under realistic operational drift where supervised experts retain signal (`UGR'16`), with clear, honest boundaries (`LITNET-2020` and `ResMLP_AllFeats`).**

1. **External Validity Confirmed (`UGR'16`):** Across 132 continuous hours of real Tier-3 ISP traffic (`22.90M` flows) with zero synthetic test perturbation, both `MalMoE` (`0.9663` overall; `0.8206` on Mon PM; `0.7837` in Med-drift) and unconstrained `Evidence_MLP_Router` (`0.9937` overall; `0.9388` on Mon PM; `0.9485` in Low-drift) exhibit genuine routing degradation and negative transfer relative to simple `Calibrated_Uniform_Fusion` (`0.9955`), even when `Oracle = 0.9999`. Locked `SENSE-MoE` eliminates this learned-router collapse (`0.9982` overall, `0.9975 ± 0.0006` on Mon PM, `DisAcc = 0.9823`, winning 3/3 seeds over `MalMoE`, `Evidence_MLP`, `Uniform`, and `Shift_Only`).
2. **Complete Paper Narrative Ready for Writing:**
   - **Controlled Unseen Drift (Exps 1–7):** Proves the *Expert–Router Robustness Gap* sharply across 6 benchmarks (`SENSE`/`Shift_Only` beat `Evidence_MLP` 18/0/0 on Unseen-Orig & Worst-Drift-Orig; `+7` to `+10 pts` over learned gates).
   - **Real Operational Network Drift (Exp 8):** Confirms external validity on continuous ISP traffic (`UGR'16`) while honestly delineating two boundaries: *(a)* monolithic `ResMLP_AllFeats` matches `SENSE-MoE` under moderate natural drift (`0.9981` vs `0.9982`), whereas `SENSE-MoE` provides modular stability during sudden operational bursts (`Mon PM: 0.9975 ± 0.0006` vs `0.9880 ± 0.0083`); *(b)* under 100% zero-day unseen attack semantics (`LITNET-2020`), all supervised experts and Oracle fail (`Mal-F1 = 0.000`), defining the exact domain boundary of drift-calibrated routing.
3. **Experimental Phase Complete:** All planned experiments (Main + Supplementary Exps 1–6 + Decisive Exp 7 + Real-World Exp 8) are complete, verified, and archived. No further experimental expansion is needed; the project is ready to transition directly into formal paper writing.

---

## 5. Saved Artifacts & Reproducibility Manifest

- **Code:**
  - `scripts/supp_exp8_audit_litnet.py` (streaming 39.60M-row LITNET-2020 integrity & leakage audit)
  - `scripts/supp_exp8_build_litnet.py` (deduplicated, leakage-free 30s-window LITNET-2020 graph builder)
  - `scripts/supp_exp8_build_ugr16.py` (continuous 132-hour UGR'16 30s-window builder & cross-week IP-anonymization auditor)
  - `scripts/supp_exp8_realworld_temporal.py` (exact 6-method + Oracle 3-seed chronological evaluation harness)
  - `scripts/supp_exp8_analyze.py` (3-seed Part A/B/C aggregator)
- **Raw Audit & Results (`results/supplementary/exp8_realworld_temporal/`):**
  - `ugr16_manifest.json`, `ugr16_july_week5_audit.txt`, `ugr16_aug1_prefix_audit.txt`, `ugr16_audit.json`, `ugr16_windows_meta.json`
  - `litnet2020_audit.json`, `litnet2020_windows_meta.json`
  - `exp8_ugr16_realworld_seed{42,100,202}.json`, `exp8_litnet2020_realworld_seed{42,100,202}.json`
  - `exp8_summary_3seed.json`, `exp8_analysis_stdout.txt`

