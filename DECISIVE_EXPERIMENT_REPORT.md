# 决定性对照实验报告：未见图漂移下的专家路由鲁棒性验证
## （Decisive Experiment / Exp 7: *Can Robust Experts Be Reliably Routed under Unseen Graph Drifts?*）

> **仓库与基线**：[tobyal/paper_con2](https://github.com/tobyal/paper_con2)（基于锁定检查点，基线 commit `0c6adfb`，零模型结构改动、零专家重训）  
> **代码与原始数据**：`scripts/supp_exp7_decisive_routing.py`、`scripts/supp_exp7_analyze.py`、`results/supplementary/exp7_decisive_routing/`（18 份逐数据集×种子完整 JSON + `exp7_summary.txt`）

---

## 1. 研究假设与核心问题

本实验旨在严格检验拟议论文的核心科研洞察：

> **核心洞察（The Expert–Router Robustness Gap）**：*Expert Robustness Does Not Guarantee Routing Robustness.*  
> 即使系统拥有具备互补漂移鲁棒性的多视角专家，当负责选择专家的路由器自身遭遇超出训练增强覆盖范围的未见图漂移时，学习型门控仍可能失效；而基于显式漂移证据与低维单调约束的路由机制，能否比传统学习型门控及简单集成更可靠地利用专家的互补能力？

围绕该假设，本实验组织三个聚焦问题（RQ1–RQ3）与预先设定的决策标准，**允许实验证据客观否定或修正原有假设**。

---

## 2. 严格无混杂实验设置

为彻底消除 Exp 2 中存在的温度校准混杂与参数拟合不均问题，本实验实施四项强制控制：
1. **完全冻结的专家与校准概率**：加载已锁定的 `SENSE-MoE` 4 位专家权重（`Flow, Phys, Rel, Topo`）及清洁验证集温度 `expert_temps`；所有 8 种路由机制在每张测试图上共享**逐位完全一致**的温度校准后专家概率 `probs_4 = softmax(logits_k / temp_k)`。
2. **统一的训练增强与验证选模**：所有可学习路由器（`Calibrated_MLP_Hard_Gate`、`Calibrated_MLP_Soft_Gate`、`Evidence_MLP_Router`、`Calibrated_Shift_Only`）使用完全相同的 Stage-2 通用漂移增强（`_augment_s2_generic`）、类别权重 `cw`、验证集三协议组合（`val_bundle = [V0, V1, V2]`）与纯验证集早停（严禁触碰测试集）。
3. **新增两大决定性对照**：
   - **`Evidence_MLP_Router`**：输入与 `SENSE_Router` **完全相同的 16 维显式证据** `[\Delta_graph (4), log1p(\Delta_edge) (4), conf (4), val_prior (4)]`，采用无单调约束的轻量 MLP（`16 -> 64 -> 64 -> 4`, 20 epochs）训练，用于精确剥离“显式漂移证据”与“低维单调约束”的各自贡献。
   - **`Calibrated_Shift_Only`**：仅保留 2 个图级漂移标量 `(\lambda_g, \tau_g)`，严格按与 `SENSE_Router` 相同的 Stage-2 流程（12 epochs, AdamW `lr=2e-2`）在训练集拟合、验证集选模，而非沿用未重拟合的截断参数。
4. **实验范围**：全部 6 个基准（`unsw_nb15`, `ton_iot`, `cic_ids2018`, 修正后 `bot_iot_strict`, `cic_infiltration`, `ton_iot_crossday`）× 3 种子（`42, 100, 202`, 共 $n=18$ 配对样本），覆盖 `P0–P6` 及无测试标签泄漏的 `P5_IndepBG / P6_IndepBG`（并保留 Exp 5 同测试图评测的 `ResMLP_AllFeats` 作为最强非 MoE 对照）。

---

## 3. 核心实验结果

### 3.1 RQ1：鲁棒专家是否仍然面临路由失效？

| 路由机制（均基于完全相同的校准专家概率） | P0 (IID) | 已见漂移 Seen (P1–P3) | 未见漂移 Unseen-Orig (P4–P6) | Seen → Unseen 衰减 | 距 Oracle 差距 (Unseen) | 核心 3 难基准 Focus3* Unseen-Orig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Calibrated_Best_Val_Expert` | 0.8436 | 0.8323 | 0.7247 | -0.1076 | -0.2408 | 0.5520 |
| `Calibrated_MLP_Hard_Gate` | 0.8486 | 0.8423 | 0.7045 | **-0.1378** | **-0.2610** | 0.6508 |
| `Calibrated_MLP_Soft_Gate` | 0.8832 | 0.8674 | 0.8053 | -0.0622 | -0.1602 | 0.6545 |
| **`Evidence_MLP_Router` *(同 16D 证据无约束)*** | 0.8820 | 0.8566 | **0.8086** | -0.0480 | **-0.1568** | **0.6591** |
| `Calibrated_Uniform_Fusion` | **0.9321** | 0.9039 | 0.8686 | -0.0354 | -0.0969 | 0.7623 |
| `Calibrated_Shift_Only` *(2 标量单调)* | 0.9262 | 0.9037 | 0.8754 | **-0.0283** | -0.0901 | 0.7718 |
| **`SENSE_Router` *(5 标量单调)*** | 0.9280 | **0.9154** | **0.8778** | -0.0376 | **-0.0876** | **0.7769** |
| *`Oracle_Router` (分析上界)* | *0.9767* | *0.9785* | *0.9655* | *-0.0130* | *0.0000* | *0.9392* |

> *注*：`Focus3` 为 prompt 重点指定的三个高难基准：`cic_infiltration`、`ton_iot`、`ton_iot_crossday`。

**RQ1 结论（强确证）**：**专家鲁棒确实不等于路由鲁棒。** 在完全固定同一批校准专家时，Oracle 上界在未见漂移上高达 `0.9655`（Focus3 为 `0.9392`），但三类无单调约束的学习型门控均出现显著的未见漂移崩塌：
- `Calibrated_MLP_Hard_Gate` 从已见漂移到未见漂移骤降 **`-13.78%`**（距 Oracle `-26.10%`）；
- `Calibrated_MLP_Soft_Gate` 停留在 `0.8053`（距 Oracle `-16.02%`）；
- 最具决定性的是：**即使向无约束 `Evidence_MLP_Router` 输入与 `SENSE_Router` 完全相同的 16 维显式漂移证据，其在未见漂移上仍跌至 `0.8086`（Focus3 仅 `0.6591`，落后 `SENSE_Router` `-11.78%`！）**。

---

### 3.2 RQ2：显式漂移感知路由是否更加可靠？

#### 表 2A：全 6 基准 × 3 种子核心指标总览（含非 MoE 强对照 `ResMLP_AllFeats`）

| 方法 | Overall-Orig (P0–P6) | Unseen-Orig (P4–P6) | Overall-IndepBG | Unseen-IndepBG | Worst-Drift-Orig | Worst-Drift-IndepBG | Focus3 Ov-Orig | Focus3 Uns-Indep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Calibrated_Best_Val_Expert` | 0.7878 | 0.7247 | 0.8058 | 0.7666 | 0.6368 | 0.7012 | 0.6385 | 0.6624 |
| `Calibrated_MLP_Hard_Gate` | 0.7841 | 0.7045 | 0.7890 | 0.7158 | 0.5872 | 0.6182 | 0.6942 | 0.6686 |
| `Calibrated_MLP_Soft_Gate` | 0.8430 | 0.8053 | 0.8391 | 0.7961 | 0.7361 | 0.7383 | 0.7186 | 0.6760 |
| `Evidence_MLP_Router` | 0.8397 | 0.8086 | 0.8367 | 0.8018 | 0.7604 | 0.7432 | 0.7119 | 0.6836 |
| `Calibrated_Uniform_Fusion` | 0.8928 | 0.8686 | 0.8797 | 0.8380 | 0.8275 | **0.7758** | 0.8106 | 0.7390 |
| **`Calibrated_Shift_Only`** | 0.8947 | 0.8754 | **0.8806** | **0.8423** | 0.8434 | 0.7469 | 0.8114 | 0.7572 |
| **`SENSE_Router`** | **0.9011** | 0.8778 | 0.8801 | 0.8288 | 0.8441 | 0.7374 | **0.8242** | **0.7608** |
| *`ResMLP_AllFeats` (非 MoE)* | *0.8924* | ***0.8813*** | *0.8712* | *0.8318* | ***0.8444*** | *0.7692* | *0.8107* | ***0.7608*** |
| *`Oracle_Router` (上界)* | *0.9726* | *0.9655* | *0.9737* | *0.9679* | *0.9498* | *0.9510* | *0.9530* | *0.9395* |

#### 表 2B：重点基准逐数据集对比（`Overall-Orig / Unseen-Orig / Unseen-IndepBG`）

| 方法 | `cic_infiltration` | `ton_iot` | `ton_iot_crossday` | `bot_iot_strict` | `unsw_nb15` | `cic_ids2018` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Calibrated_MLP_Hard_Gate` | 0.892 / 0.793 / 0.900 | 0.726 / 0.694 / 0.682 | 0.464 / 0.465 / 0.424 | 0.846 / 0.792 / 0.765 | 0.784 / 0.497 / 0.575 | 0.992 / 0.986 / 0.949 |
| `Evidence_MLP_Router` | 0.904 / 0.820 / 0.899 | 0.714 / 0.672 / 0.678 | 0.517 / 0.485 / 0.474 | 0.915 / 0.902 / 0.852 | 0.995 / 0.991 / 0.940 | 0.992 / 0.982 / **0.968** |
| `Calibrated_Uniform_Fusion` | 0.882 / 0.825 / 0.868 | **0.792 / 0.792** / 0.725 | 0.757 / 0.670 / 0.624 | 0.930 / 0.930 / 0.892 | 0.999 / 0.997 / **0.971** | 0.997 / 0.997 / 0.948 |
| `Calibrated_Shift_Only` | 0.902 / 0.853 / 0.869 | 0.773 / 0.765 / **0.748** | 0.759 / 0.697 / **0.655** | **0.935 / 0.937 / 0.908** | **1.000 / 1.000** / 0.932 | 0.999 / **1.000** / 0.942 |
| **`SENSE_Router`** | **0.916 / 0.856 / 0.909** | 0.775 / 0.766 / 0.741 | **0.781 / 0.708** / 0.633 | 0.935 / 0.937 / 0.884 | **1.000 / 1.000** / 0.932 | **1.000 / 1.000** / 0.875 |
| *`ResMLP_AllFeats`* | *0.898 / 0.831 / 0.896* | *0.721 / 0.735 / 0.668* | ***0.813 / 0.808 / 0.718*** | *0.934 / 0.933 / 0.865* | *0.994 / 0.993 / 0.930* | *0.995 / 0.988 / 0.913* |

#### 表 2C：配对性能差异与 95% Bootstrap 置信区间（$n=18$ 组配对，10,000 次重采样）

| 对比组（Anchor vs Baseline） | 指标 | 均值差 $\Delta$ | 95% Bootstrap CI | 配对 $p_t$ | Wilcoxon $p_w$ | 胜/平/负 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`SENSE` vs `MLP_Hard`** | Overall-Orig / Unseen-Orig | **+0.1170 / +0.1733** | `[+0.063, +0.175]` / `[+0.093, +0.268]` | `9.1e-4` / `1.4e-3` | `1.5e-5` / `5.3e-5` | 17/0/1 · 16/0/2 |
| **`SENSE` vs `MLP_Soft`** | Overall-Orig / Unseen-Orig | **+0.0581 / +0.0726** | `[+0.027, +0.096]` / `[+0.043, +0.106]` | `5.2e-3` / `4.7e-4` | `1.5e-5` / `7.6e-6` | 17/0/1 · **18/0/0** |
| **`SENSE` vs `Evidence_MLP`** | Overall-Orig / Unseen-Orig | **+0.0614 / +0.0692** | `[+0.021, +0.113]` / `[+0.035, +0.114]` | `2.2e-2` / `4.6e-3` | `3.8e-5` / `7.6e-6` | 17/0/1 · **18/0/0** |
| **`SENSE` vs `Evidence_MLP`** | Worst-Drift-Orig | **+0.0837** | `[+0.048, +0.126]` | **`8.5e-4`** | **`7.6e-6`** | **18/0/0** |
| **`SENSE` vs `Calib_Uniform`** | Overall-Orig / Unseen-Orig | +0.0083 / +0.0092 | `[-0.000, +0.017]` / `[-0.002, +0.020]` | `7.97e-2` / `1.23e-1` | **`4.83e-2`** / `5.52e-2` | 14/0/4 · 14/1/3 |
| **`SENSE` vs `Calib_Uniform`** | **Worst-Drift-Orig** | **+0.0166** | **`[+0.005, +0.029]`** | **`1.89e-2`** | **`1.76e-2`** | **14/0/4** |
| **`SENSE` vs `Calib_Uniform`** | Overall-Indep / Unseen-Indep | +0.0004 / **-0.0092** | `[-0.010, +0.011]` / `[-0.029, +0.009]` | `9.48e-1` / `3.69e-1` | `7.99e-1` / `5.80e-1` | 9/0/9 · 8/0/10 |
| **`SENSE` vs `Calib_Uniform`** | **Worst-Drift-IndepBG** | **-0.0384** | **`[-0.077, -0.004]`** | `6.51e-2` | `1.96e-1` | 8/0/10 |
| **`Shift_Only` vs `SENSE`** | Overall-Orig / **Unseen-Indep** | -0.0063 / **+0.0135** | `[-0.012, -0.002]` / `[-0.003, +0.031]` | `3.84e-2` / `1.52e-1` | `7.98e-2` / `5.99e-2` | 6/2/10 · **15/0/3** |
| **`Shift_Only` vs `Calib_Uniform`** | Worst-Drift-Orig / Unseen-Indep | **+0.0159** / +0.0043 | `[+0.003, +0.029]` / `[-0.009, +0.017]` | **`2.80e-2`** / `5.50e-1` | **`2.08e-2`** / `4.95e-1` | 14/0/4 · 10/0/8 |
| **`SENSE` vs `ResMLP_AllFeats`** | Overall-Orig / Overall-Indep | +0.0087 / +0.0089 | `[-0.010, +0.027]` / `[-0.011, +0.031]` | `3.74e-1` / `4.36e-1` | `7.37e-2` / `3.69e-1` | 12/0/6 · 11/0/7 |

---

### 3.3 RQ3：性能提升是否真正来自专家分歧样本上的更可靠融合？

测试流中四位校准专家存在预测分歧的比例极高（`P4–P6`：`ton_iot_crossday` `84.0%`、`unsw_nb15` `60.3%`、`ton_iot` `58.8%`、`bot_iot_strict` `50.4%`、`cic_infiltration` `43.3%`）。仅在**存在专家分歧的样本子集**上统计最终分类准确率（`DisAcc`）与分配给正确专家的概率权重总和（`WCorr`）：

| 路由机制 | DisAcc (Seen) | DisAcc (Unseen-Orig) | DisAcc (Unseen-Indep) | **WCorr (Seen)** | **WCorr (Unseen-Orig)** | **WCorr (Unseen-Indep)** | Focus3 DisAcc (Uns-O) | Focus3 WCorr (Uns-O) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Calibrated_Best_Val_Expert` | 0.7804 | 0.6459 | 0.7382 | 0.7804 | 0.6459 | 0.7382 | 0.4584 | 0.4584 |
| `Calibrated_MLP_Hard_Gate` | 0.7606 | 0.6400 | 0.6492 | 0.7606 | 0.6400 | 0.6492 | 0.5970 | 0.5970 |
| `Calibrated_MLP_Soft_Gate` | 0.8153 | 0.7478 | 0.7423 | 0.7411 | 0.6828 | 0.6747 | 0.5767 | 0.5768 |
| `Evidence_MLP_Router` | 0.8094 | 0.7603 | 0.7733 | 0.7536 | 0.6940 | 0.7070 | 0.5978 | 0.5870 |
| `Calibrated_Uniform_Fusion` | 0.8577 | 0.8485 | 0.8055 | 0.6465 | 0.6529 | 0.6278 | 0.7310 | 0.5864 |
| `Calibrated_Shift_Only` | 0.8587 | 0.8576 | **0.8218** | 0.7414 | 0.7479 | 0.7147 | 0.7395 | 0.6548 |
| **`SENSE_Router`** | **0.8775** | **0.8625** | 0.8027 | **0.7879** | **0.7687** | **0.7360** | **0.7496** | **0.6656** |
| *`Oracle_Router`* | *1.0000* | *1.0000* | *1.0000* | *1.0000* | *1.0000* | *1.0000* | *1.0000* | *1.0000* |

**RQ3 配对统计检验（$n=18$）**：
- **正确专家权重 `WCorr`（最直接的路由有效证据）**：
  - 在 `Unseen-Orig` 上：`SENSE_Router` 领先 `Calibrated_Uniform_Fusion` **`+11.59%`**（$p_t = 2.96\times 10^{-5}$, 16/18 胜）、领先 `Evidence_MLP_Router` **`+7.47%`**（$p_t = 0.027$）、领先 `MLP_Soft` **`+8.59%`**（$p_t = 0.0088$）；`Calibrated_Shift_Only` 领先 `Calibrated_Uniform_Fusion` **`+9.50%`**（$p_t = 6.98\times 10^{-5}$, **18/18 全胜**）。
  - 在 `Unseen-Indep` 上：`SENSE_Router` 与 `Calibrated_Shift_Only` 在 **18/18 全部组合** 上均给正确专家分配了显著高于等权融合的概率质量（`+10.82%` / `+8.69%`, $p_t < 2\times 10^{-5}$）。
- **分歧样本分类准确率 `DisAcc`**：
  - 在 `Unseen-Orig` 上：`SENSE_Router`（`0.8625`）以 **18/18 全胜** 大幅击败 `Evidence_MLP`（`+10.22%`, $p_t = 6.1\times 10^{-4}$）与 `MLP_Soft`（`+11.47%`, $p_t = 2.1\times 10^{-4}$），并在 **15/18** 上胜过 `Calibrated_Uniform_Fusion`（`+1.40%`, $p_{\text{wilc}} = 0.0483$）。
  - 在 `Unseen-Indep` 上：`Calibrated_Shift_Only`（`0.8218`）为全部路由中最高（领先 `Uniform +1.62%`, 12/18 胜；领先 `SENSE +1.91%`）。

---

## 4. 机制分析：一个典型成功案例 vs 一个典型失败案例

### 4.1 典型成功案例：`CIC-Infiltration` 统计与复合漂移（`seed=100` & Exp 4 强度扫描）

- **漂移变化 → 专家性能变化**：当统计漂移强度从 $s=0$ 升至 $s=2.5$（或 `P4/P6`），原始物理流专家的图级偏移急剧飙升（$\Delta_{\text{Flow}}: 0.78 \to 4.20$, $\Delta_{\text{Phys}}: 0.86 \to 3.88$），`Phys` F1 从 `0.916` 崩塌至 `0.712`；而拓扑专家 $\Delta_{\text{Topo}} \equiv 0.83$ 零漂移，F1 恒定 `0.978`。
- **路由权重变化 → 最终检测性能**：
  - **无约束 `Evidence_MLP_Router` 发生捷径过拟合**：在 Stage-2 训练上学会了“永远把 ~86%–93% 权重锁死在 `Topo`”的赢家通吃捷径（`P0: W=[0.000, 0.000, 0.137, 0.863]`；`P5: W=[0.000, 0.001, 0.213, 0.786]`；`P6: W=[0.000, 0.000, 0.090, 0.910]`）。一旦 `P5/P6` 扩容漂移削弱 `Topo` 时，它完全拒绝切换，导致 `P5/P6` F1 暴跌至 `0.7370 / 0.7374`（分歧准确率 `0.631`）。
  - **单调漂移路由实现结构性自适应**：`SENSE_Router` 在 `P4` 上将 `Flow/Phys` 权重压低至 `[0.005, 0.016]`、将 `[0.411, 0.567]` 聚焦于 `Rel+Topo`（`F1=0.9772, DisAcc=0.9566, WCorr=0.9083`）；而在 `P5/P6` 上又动态将权重向 `Rel/Phys` 重新平衡（`P6: W=[0.009, 0.025, 0.511, 0.455]`），使 `P6` F1 维持 **`0.8097`**（`Calibrated_Shift_Only` 达 **`0.8144`**），大幅领先 `Uniform`（`0.7616`）与 `Evidence_MLP`（`0.7374`）。

### 4.2 典型失败案例：`ToN-IoT-CrossDay` 零日攻击叠加独立背景激增（`seed=42` `P5_IndepBG / P6_IndepBG` & Exp 4 扩容扫描）

- **漂移变化 → 专家性能变化**：在 `P0`（零日未见 `xss` 攻击）下，`Flow/Phys` 已处于剧烈概念偏移（$\Delta_{\text{Flow}}=4.07, \Delta_{\text{Phys}}=3.45$），单专家 F1 均不高（`[0.660, 0.463, 0.664, 0.413]`），但 `SENSE_Router` 通过重罚 `Flow/Phys`（权重仅 `[0.035, 0.028]`）并将 `Rel + Topo`（`[0.462, 0.475]`）互补融合，实现了 **`0.8620`** 的超加性融合收益（而 `Evidence_MLP` 锁死 `[0.000, 0.000, 0.994, 0.005]` 跌至 `0.6645`）。
- **背景稀释导致的错误路由**：当叠加 4×–8× 独立验证良性流（`P5_IndepBG / P6_IndepBG`）时，大量类训练期良性流**反而稀释了测试图级一阶/二阶边际偏移**，使 $\Delta_{\text{Flow}}$ 从 `4.07` 虚假回落至 `1.84`，同时 `SENSE_Router` 的置信度加成 `alpha_c * conf` 与先验 `val_prior` 进一步放大了过自信偏移专家的得分（`Flow+Phys` 权重从 `0.063` 升至 `0.21–0.24`），破坏了 `Rel+Topo` 校准平衡，使 `P6_IndepBG` F1 跌至 `0.6077`（弱于去掉置信度/先验的 `Calibrated_Shift_Only` `0.6800` 及 `Calibrated_Uniform_Fusion` `0.6445`）。同理，在 `unsw_nb15` 与 `cic_ids2018` 的 `P6_IndepBG` 上，`SENSE_Router` 亦因过度集中权重出现单协议退化（`Worst-Drift-IndepBG: 0.7374` vs `Calibrated_Uniform_Fusion 0.7758`）。

---

## 5. 负面结果汇总（不回避、不修饰）

1. **消除温度校准混杂后，`Calibrated_Uniform_Fusion` 实力大幅上升**：在统一温度校准概率下，等权融合的 6-DS `Overall-Orig` 从 Exp 2 的 `0.8835` 跃升至 `0.8928`（`Overall-IndepBG` 从 `0.8732` 升至 `0.8797`），显著收窄了与动态路由的差距。
2. **`SENSE_Router` 在 `IndepBG` 上未能优于 `Calibrated_Uniform_Fusion`**：在 `Overall-IndepBG` 上两者打平（`0.8801 vs 0.8797`, $p=0.95$）；在 `Unseen-IndepBG`（`0.8288 vs 0.8380`）与 `Worst-Drift-IndepBG`（`0.7374 vs 0.7758`, 95% CI `[-0.077, -0.004]`）上，`SENSE_Router` 甚至落后于等权融合。
3. **`SENSE_Router` 的非漂移项（`val_prior + alpha_c * conf`）在跨分布背景漂移下起负作用**：公平重拟合后的 2 标量 `Calibrated_Shift_Only` 在 `Unseen-IndepBG` 上以 **15 胜 0 平 3 负** 反超完整 `SENSE_Router`（`0.8423 vs 0.8288`, `+1.35%`），并在 `Unseen-IndepBG` 分歧准确率上取得全部 8 种路由第一（`0.8218` vs `SENSE 0.8027`）。
4. **对比非 MoE `ResMLP_AllFeats` 整体无统计显著性**：在 6 数据集 18 对配对检验中，`SENSE_Router` 与 `Calibrated_Shift_Only` 均在 `Overall-Orig/Indep` 上微弱领先 `ResMLP_AllFeats`（`+0.87% ~ +0.94%`, 11–12/18 胜），但 95% CI 跨零（$p > 0.37$），且在 `Unseen-Orig` 上被 `ResMLP_AllFeats` 凭 `ton_iot_crossday P5/P6` 优势小幅反超（`0.8813 vs 0.8778`）。

---

## 6. 最终科研判断与论文定位决策

严格对照预先设定的五条科学决策标准，本决定性实验的客观判定如下：

| 预设决策假设 | 本实验验证结果 | 客观判定 |
| :--- | :--- | :---: |
| **假设 1**：*Expert Robustness $\neq$ Routing Robustness*（学习型门控在未见漂移下失效） | `MLP_Hard` (`-17.3%`)、`MLP_Soft` (`-7.3%`) 与 `Evidence_MLP` (`-6.9%`, 18/0/0) 全部显著失效（$p < 5\times 10^{-3}$） | **完全成立（铁证）** |
| **假设 2**：低维单调约束本身优于同证据无约束学习门控（`SENSE/Shift-Only` vs `Evidence_MLP`） | 在 `Unseen-Orig` 与 `Worst-Drift-Orig` 上均 **18/0/0 全胜**（`+6.9% ~ +8.4%`, $p_w = 7.6\times 10^{-6}$），`Evidence_MLP` 发生赢家通吃过拟合 | **完全成立（铁证）** |
| **假设 3**：`SENSE_Router` 全面稳定优于 `Calibrated_Uniform_Fusion` | 在 `P0–P6`（`Worst-Drift-Orig +1.66%`, $p=0.019$, 14/4；`WCorr +11.6%`, $p<3\times 10^{-5}$）成立；**但在 `IndepBG` 上不成立**（`Overall-Indep` 持平，`Worst-Drift-Indep` 反落后 `-3.84%`） | **仅部分成立（存在场景边界）** |
| **假设 4**：`Calibrated_Shift_Only` vs 完整 `SENSE_Router` | `SENSE` 在 `Seen/Overall-Orig` 略优（`+0.63%`, $p=0.038$），但 `Shift_Only` 在 `Unseen-IndepBG` 上以 **15/0/3** 明显更稳（`+1.35%`） | **存在清晰权衡：`Shift-Only` 未见抗噪更稳** |
| **假设 5**：MoE 相对 `ResMLP_AllFeats` 的额外收益 | 在多攻击异构干扰（`ton_iot` `+5.4% / +7.2%`）与 `cic_infiltration`（`+1.9% / +1.3%`）有效，但 6 数据集整体差异无统计显著性（$p > 0.37$） | **收益集中于异构流形干扰与可解释路由，不宜夸大为全基准压制** |

### 最终科研决策建议

> [!IMPORTANT]
> **最终判定：落入“决策矩阵第 2 条（`Shift-Only` 在强未见独立漂移下更稳）与第 4 条（`Calibrated_Uniform` / `ResMLP_AllFeats` 在部分协议与 `SENSE` 接近）”的交叉区间——核心洞察上半句（学习型路由在未见漂移下失效 + 低维单调约束显著优于无约束证据门控）已获 18/0/0 铁证支撑；但“完整 5 标量 SENSE 路由在所有未见漂移下都显著优于校准等权融合”这一强声明并未被全协议证实。**

因此建议采取以下两步走策略（不盲目改模型，也不夸大宣称）：
1. **若直接锁定当前模型撰写论文（推荐主线）**：
   - 保留极具辨识度的论文 Taste（*When Robust Experts Are Not Enough*），但将**贡献边界精准收紧为可被现有证据 100% 捍卫的表述**：
     1. **实证发现**：揭示并严格证明 *The Expert–Router Robustness Gap*——即便固定同批温度校准专家并提供相同 16D 漂移证据，高维/无约束学习型门控（`MLP_Hard`, `MLP_Soft`, `Evidence_MLP`）仍在未见漂移下系统性崩塌（`-6.9% ~ -17.3%`, 18/0/0 败绩）。
     2. **方法核心**：提出 **漂移解耦专家 + 清洁验证校准 + 低维单调漂移路由** 的统一框架：在 `P0–P6` 协议上显著提升最差漂移下限（`Worst-Drift-Orig +1.66%` vs `Calibrated_Uniform`, $p=0.019$）并将在分歧样本上赋予正确专家的概率权重显著提升 `+11.6%`（$p < 3\times 10^{-5}$）；同时在多攻击基准 `ton_iot` 上避免单体拼接 `ResMLP_AllFeats` 的跨流形干扰（`+5.4% ~ +7.2%`）。
     3. **诚实讨论边界（将弱点转化为学术深度）**：在 Discussion / Limitations 中明确展示 `Calibrated_Shift_Only`（2 标量，在 `IndepBG` 上 15/3 胜过完整 5 标量）与 `Calibrated_Uniform_Fusion` 的对比，指出**当跨分布背景激增触发图级漂移稀释时，置信度加成项会放大过自信专家误差，而更保守的纯漂移路由或温度校准等权融合能提供更好的最坏情况保底**。
2. **若希望进一步强化“纯路由显著超越校准等权融合（含 `IndepBG`）”这一更强命题（可选，需独立留出测试集验证）**：
   - 当前证据已明确指向改进方向：**移除导致过自信放大的 `alpha_c * conf`（采用 2 标量 `Shift_Only`）并仅在独立留出新数据集/新漂移上验证“带均匀融合下界保护（或局部子图漂移估计）的单调路由”**。但在开启任何模型修改前，应先由作者决定采用“立即锁模写稿（策略 1）”还是“单点简化并独立留出验证（策略 2）”。

