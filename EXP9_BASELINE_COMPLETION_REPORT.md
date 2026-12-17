# Exp 9　SENSE-MoE 传统基线独立背景评测

2026-12-17 · 论文 Table I 数据交接 · 基准提交 `1a2287a`

## 结论与使用范围

**可用于论文 Table I 的统一三种子主表。** 已补齐 90 条独立背景评测。8 个方法 × 6 个基准 × 3 个种子 × 7 个协议共有 1,008 条记录，未发现缺项、重复项、旧版 BoT-IoT 结果或旧 P5/P6 混入。四个参照方法的八个核对值均一致。

SENSE-MoE 的 Overall Macro-F1 为 **0.8801**，Overall ACC 为 **0.8915**，两项均居首。Unseen Drift Macro-F1 为 **0.8288**，低于 ResMLP_AllFeats 的 **0.8318**。建议表注写清传统基线在五个基准上按原配方重新训练，历史图模型分数未逐项复现。引用时应整体采用本表，避免和历史五种子表拼接。

## 一、接管与实验来源

原仓库为 `paper_con2`，分支 `main`，接管时工作区干净。已审阅 README、研究报告、补充实验报告、决定性对照报告和真实时序报告，以及原训练、评测、汇总代码。Exp 8 使用 UGR’16 和 LITNET-2020，未纳入本表。原主实验的五种子、旧 BoT-IoT 和旧背景协议汇总也未纳入。

实验在 `paper_con2_fig` 独立完成。现有六份 NPZ 通过 `data/processed` 下的链接读取，未重新下载、预处理或划分。沿用 Conda 环境 `lkx_torch2.1`，Python 3.10.17、PyTorch 2.3.1+cu118、CUDA 运行时 11.8、NumPy 2.2.6、scikit-learn 1.6.1、SciPy 1.15.3。服务器有 4 张 RTX A6000，驱动 595.84，神经网络任务分配在 GPU 0、1，随机森林使用原配置的 16 个 CPU 工作线程。

在原仓库的 217 份 .pt 文件及其他训练产物中，未找到五个待补基准上这三种基线的可用权重与校准参数。历史基线脚本只写指标。因此每个方法、基准、训练种子组合训练一次，共 45 次。新模型、校准参数、输入与代码哈希均已保存。没有重训 SENSE-MoE、MalMoE 或其他对照模型。

| 数据来源 | 采用范围 | 协议记录数 |
| :--- | :--- | ---: |
| Exp 1 | 六基准 MalMoE，另含 bot_iot_strict 的 3 个传统基线 | 189 |
| Exp 5 | MalMoE_ParamMatched、GraphMETRO_Aligned、ResMLP_AllFeats | 378 |
| Exp 7 | 固定专家的 SENSE_Router，表中记作 SENSE-MoE | 126 |
| Exp 9 | 另外五个基准的 3 个传统基线，每次训练提供完整七协议 | 315 |

Exp 1 的严格版 BoT-IoT 已有 9 组完整传统基线，直接复用 63 条协议记录。Exp 1 与 Exp 7 的 SENSE-MoE 逐项交叉核对，126 条协议记录的五个指标均相同。所有来源按单个模型实例取齐七协议，仅用旧基线 JSON 核对 P0–P4。

## 二、评测口径

- 使用 42 维特征及原始时间窗口。只在训练集拟合标准化统计量，沿用原载入器的裁剪。未改变按攻击类别划分的基准，也未将所有基准概括为全局严格时序。
- NetBeacon_RF 保留 100 棵树、最大深度 20、最小叶子 5、训练样本上限 150,000。E_GraphSAGE 保留 35 个 epoch，按原验证集三协议得分选模。NetVigil_Unsup 保留 20 个 epoch，仅对训练良性边计算重构损失，用干净验证集上第 5 至 98 百分位的 40 个候选阈值校准。未用测试集调参或选模。
- 训练种子为 42、100、202。评测按协议从 2026 起分别加 0、100、200、300、400、500、600。P5_IndepBG 使用 2526，P6_IndepBG 使用 2626。每协议在全部窗口间顺序使用同一随机数发生器。
- 原始 `evaluate_with_indep_bg` 默认还运行旧 P5/P6。Exp 9 调用时显式传入新增的可选参数 `indep_only=True`，跳过两项及依赖它们的历史摘要。原始函数的默认行为、漂移生成、模型、掩码和 `compute_metrics` 均保留。未改写历史实验结果。
- 每协议拼接所有窗口经 `eval_mask` 筛选后的边，再计算 Macro-F1 与 ACC。先按每个协议原始 JSON 的四位小数读取，计算过程不使用已取整的 SUMMARY。Seen 取 P1–P3，Unseen 取 P4 和两项 IndepBG，Overall 等权平均七协议。六基准与三种子等权。表 C 在每个种子内部先平均协议，再计算三个种子的均值和样本标准差（分母 2）。表格最终保留四位小数，恰好居中时取偶。

### 背景池与掩码审计

| 基准 | 训练 / 验证 / 测试流数 | 验证良性 | 入池 | P5 总边 / 计分边 | P6 总边 / 计分边 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| unsw_nb15 | 360,000 / 90,000 / 150,000 | 80,770 | 50,000 | 590,000 / 150,000 | 427,180 / 112,180 |
| ton_iot | 308,000 / 84,000 / 112,000 | 41,185 | 41,185 | 460,000 / 112,000 | 176,581 / 56,581 |
| cic_ids2018 | 376,000 / 92,000 / 156,000 | 40,670 | 40,670 | 608,000 / 156,000 | 262,284 / 82,284 |
| bot_iot_strict | 82,000 / 22,000 / 36,000 | 7,302 | 7,302 | 136,000 / 36,000 | 47,792 / 17,792 |
| cic_infiltration | 265,000 / 65,000 / 115,000 | 31,954 | 31,954 | 470,000 / 115,000 | 314,482 / 84,482 |
| ton_iot_crossday | 360,000 / 90,000 / 150,000 | 29,779 | 29,779 | 620,000 / 150,000 | 352,431 / 102,431 |

六个验证集均有至少 5,000 条良性流，未触发训练集补充。UNSW 按原种子 12345 无放回截取 50,000 条。对全部测试图固定特征、端点和随机数，翻转标签重建两个协议，特征、端点、节点数和评价掩码均未改变。该检查不参与计分。扩容仅评价原始边，P6 缩容仅评价保留下来的原始边。各次新评测记录的总边和计分边与独立重放一致。

## 三、历史一致性与可复现边界

| 方法 | 指标 | 逐项相同 | 历史均值 | 本次均值 | 平均绝对差 | 最大绝对差 | 最大差异项（历史 → 本次） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| NetBeacon_RF | macro_f1 | 75/75 | 0.6131 | 0.6131 | 0.0000 | 0.0000 | — |
| NetBeacon_RF | acc | 75/75 | 0.6763 | 0.6763 | 0.0000 | 0.0000 | — |
| E_GraphSAGE | macro_f1 | 2/75 | 0.7863 | 0.7793 | 0.0275 | 0.1636 | unsw_nb15 · 42 · P1_StatDrift (0.7461 → 0.9097) |
| E_GraphSAGE | acc | 2/75 | 0.8102 | 0.8034 | 0.0213 | 0.1074 | ton_iot_crossday · 202 · P1_StatDrift (0.6864 → 0.5790) |
| NetVigil_Unsup | macro_f1 | 48/75 | 0.4624 | 0.4584 | 0.0058 | 0.1088 | unsw_nb15 · 100 · P4_Unseen_MultScale (0.1917 → 0.0829) |
| NetVigil_Unsup | acc | 49/75 | 0.5859 | 0.5799 | 0.0073 | 0.1261 | unsw_nb15 · 42 · P4_Unseen_MultScale (0.5951 → 0.4690) |

每行比较 5 个基准 × 3 个种子 × P0–P4，共 75 项。随机森林的 ROC-AUC 和 PR-AUC 分别有 8 和 16 项不同，最大绝对差分别为 0.0041 和 0.0017。二者均未进入论文主表。

### 固定新权重，重放原评测器

| 指标 | 与 Exp 9 相同 | 最大绝对差 |
| :--- | ---: | ---: |
| macro_f1 | 150/150 | 0.0000 |
| acc | 150/150 | 0.0000 |
| mal_f1 | 150/150 | 0.0000 |
| roc_auc | 150/150 | 0.0000 |
| pr_auc | 150/150 | 0.0000 |

用保存的 30 份神经网络权重及 NetVigil 原校准参数调用 `evaluate_predictor_on_suite`，仅重放 P0–P4。此次核验不训练、不选模、也不替换任何表内值。锁定提交 `9c99477` 至当前提交的基线、载入评测器和基线启动代码无变动。训练实现含 CUDA `index_add_`，当前环境未强制确定性算法。它可能影响训练轨迹，但历史权重、逐轮训练状态及当时的完整运行时快照缺失，无法唯一归因。不能把本次训练描述为逐项复现原神经网络实验。

### 既有方法核对

| 方法 | 给定 Overall / Unseen | 重算 Overall / Unseen | 核对 |
| :--- | ---: | ---: | ---: |
| MalMoE | 0.8046 / 0.7677 | 0.8046 / 0.7677 | 一致 |
| GraphMETRO_Aligned | 0.8284 / 0.7967 | 0.8284 / 0.7967 | 一致 |
| ResMLP_AllFeats | 0.8712 / 0.8318 | 0.8712 / 0.8318 | 一致 |
| SENSE-MoE | 0.8801 / 0.8288 | 0.8801 / 0.8288 | 一致 |

## 四、论文性能表

表中除 Overall ACC 外均为 Macro-F1。表 C 以均值 ± 样本标准差列示。

## Table A　总体性能

| Method | P0 | Seen Drift | Unseen Drift | Overall Macro-F1 | Overall ACC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| NetBeacon_RF | 0.8832 | 0.6039 | 0.6356 | 0.6574 | 0.7090 |
| E_GraphSAGE | 0.8583 | 0.7689 | 0.6533 | 0.7321 | 0.7683 |
| NetVigil_Unsup | 0.7085 | 0.4455 | 0.4245 | 0.4741 | 0.6100 |
| MalMoE | 0.8747 | 0.8181 | 0.7677 | 0.8046 | 0.8219 |
| MalMoE_ParamMatched | 0.8819 | 0.8352 | 0.7711 | 0.8144 | 0.8312 |
| GraphMETRO_Aligned | 0.8725 | 0.8455 | 0.7967 | 0.8284 | 0.8469 |
| ResMLP_AllFeats | 0.9168 | 0.8954 | 0.8318 | 0.8712 | 0.8801 |
| SENSE-MoE | 0.9280 | 0.9154 | 0.8288 | 0.8801 | 0.8915 |

## Table B　逐协议 Macro-F1

| Method | P0 | P1 | P2 | P3 | P4 | P5_IndepBG | P6_IndepBG |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NetBeacon_RF | 0.8832 | 0.4528 | 0.8810 | 0.4780 | 0.5204 | 0.8832 | 0.5031 |
| E_GraphSAGE | 0.8583 | 0.7259 | 0.8466 | 0.7341 | 0.7755 | 0.5536 | 0.6308 |
| NetVigil_Unsup | 0.7085 | 0.3220 | 0.6927 | 0.3218 | 0.3407 | 0.5898 | 0.3430 |
| MalMoE | 0.8747 | 0.7944 | 0.8665 | 0.7933 | 0.8344 | 0.7236 | 0.7451 |
| MalMoE_ParamMatched | 0.8819 | 0.8136 | 0.8732 | 0.8189 | 0.8455 | 0.7179 | 0.7501 |
| GraphMETRO_Aligned | 0.8725 | 0.8366 | 0.8627 | 0.8373 | 0.8511 | 0.7743 | 0.7646 |
| ResMLP_AllFeats | 0.9168 | 0.8904 | 0.9073 | 0.8885 | 0.9047 | 0.7880 | 0.8026 |
| SENSE-MoE | 0.9280 | 0.9107 | 0.9229 | 0.9126 | 0.9202 | 0.8063 | 0.7600 |

## Table C　逐基准 Macro-F1

| Dataset | Method | Overall | Unseen Drift |
| :--- | :--- | ---: | ---: |
| unsw_nb15 | NetBeacon_RF | 0.8806 ± 0.0065 | 0.9262 ± 0.0110 |
| unsw_nb15 | E_GraphSAGE | 0.9149 ± 0.0235 | 0.8772 ± 0.0399 |
| unsw_nb15 | NetVigil_Unsup | 0.4770 ± 0.0451 | 0.4196 ± 0.0987 |
| unsw_nb15 | MalMoE | 0.9714 ± 0.0018 | 0.9414 ± 0.0061 |
| unsw_nb15 | MalMoE_ParamMatched | 0.9622 ± 0.0106 | 0.9183 ± 0.0254 |
| unsw_nb15 | GraphMETRO_Aligned | 0.9515 ± 0.0060 | 0.8888 ± 0.0140 |
| unsw_nb15 | ResMLP_AllFeats | 0.9673 ± 0.0069 | 0.9301 ± 0.0171 |
| unsw_nb15 | SENSE-MoE | 0.9708 ± 0.0103 | 0.9320 ± 0.0241 |
| ton_iot | NetBeacon_RF | 0.5182 ± 0.0050 | 0.4734 ± 0.0068 |
| ton_iot | E_GraphSAGE | 0.6944 ± 0.0161 | 0.6555 ± 0.0171 |
| ton_iot | NetVigil_Unsup | 0.5072 ± 0.0061 | 0.4727 ± 0.0150 |
| ton_iot | MalMoE | 0.7185 ± 0.0246 | 0.6888 ± 0.0235 |
| ton_iot | MalMoE_ParamMatched | 0.7364 ± 0.0043 | 0.7198 ± 0.0050 |
| ton_iot | GraphMETRO_Aligned | 0.7723 ± 0.0043 | 0.7609 ± 0.0076 |
| ton_iot | ResMLP_AllFeats | 0.6927 ± 0.0736 | 0.6682 ± 0.0751 |
| ton_iot | SENSE-MoE | 0.7644 ± 0.0179 | 0.7408 ± 0.0205 |
| cic_ids2018 | NetBeacon_RF | 0.6110 ± 0.0005 | 0.5496 ± 0.0006 |
| cic_ids2018 | E_GraphSAGE | 0.8302 ± 0.0238 | 0.6433 ± 0.0393 |
| cic_ids2018 | NetVigil_Unsup | 0.5662 ± 0.0065 | 0.4461 ± 0.0200 |
| cic_ids2018 | MalMoE | 0.9220 ± 0.0173 | 0.8568 ± 0.0446 |
| cic_ids2018 | MalMoE_ParamMatched | 0.9152 ± 0.0246 | 0.8233 ± 0.0635 |
| cic_ids2018 | GraphMETRO_Aligned | 0.9960 ± 0.0014 | 0.9942 ± 0.0014 |
| cic_ids2018 | ResMLP_AllFeats | 0.9621 ± 0.0135 | 0.9128 ± 0.0311 |
| cic_ids2018 | SENSE-MoE | 0.9460 ± 0.0305 | 0.8747 ± 0.0712 |
| bot_iot_strict | NetBeacon_RF | 0.7899 ± 0.0100 | 0.7570 ± 0.0072 |
| bot_iot_strict | E_GraphSAGE | 0.7783 ± 0.0333 | 0.6912 ± 0.0535 |
| bot_iot_strict | NetVigil_Unsup | 0.5548 ± 0.0061 | 0.4829 ± 0.0149 |
| bot_iot_strict | MalMoE | 0.8149 ± 0.0196 | 0.7428 ± 0.0484 |
| bot_iot_strict | MalMoE_ParamMatched | 0.8125 ± 0.0302 | 0.7352 ± 0.0492 |
| bot_iot_strict | GraphMETRO_Aligned | 0.8267 ± 0.0139 | 0.7533 ± 0.0059 |
| bot_iot_strict | ResMLP_AllFeats | 0.9044 ± 0.0241 | 0.8652 ± 0.0495 |
| bot_iot_strict | SENSE-MoE | 0.9120 ± 0.0062 | 0.8838 ± 0.0104 |
| cic_infiltration | NetBeacon_RF | 0.5812 ± 0.0136 | 0.5696 ± 0.0173 |
| cic_infiltration | E_GraphSAGE | 0.6845 ± 0.0320 | 0.5616 ± 0.0508 |
| cic_infiltration | NetVigil_Unsup | 0.3955 ± 0.0134 | 0.3801 ± 0.0222 |
| cic_infiltration | MalMoE | 0.8605 ± 0.0159 | 0.8276 ± 0.0326 |
| cic_infiltration | MalMoE_ParamMatched | 0.8566 ± 0.0097 | 0.8011 ± 0.0212 |
| cic_infiltration | GraphMETRO_Aligned | 0.8868 ± 0.0037 | 0.8223 ± 0.0071 |
| cic_infiltration | ResMLP_AllFeats | 0.9254 ± 0.0016 | 0.8958 ± 0.0015 |
| cic_infiltration | SENSE-MoE | 0.9388 ± 0.0112 | 0.9086 ± 0.0276 |
| ton_iot_crossday | NetBeacon_RF | 0.5634 ± 0.0151 | 0.5375 ± 0.0188 |
| ton_iot_crossday | E_GraphSAGE | 0.4904 ± 0.0446 | 0.4911 ± 0.0334 |
| ton_iot_crossday | NetVigil_Unsup | 0.3437 ± 0.0000 | 0.3455 ± 0.0000 |
| ton_iot_crossday | MalMoE | 0.5402 ± 0.0532 | 0.5488 ± 0.0269 |
| ton_iot_crossday | MalMoE_ParamMatched | 0.6036 ± 0.1165 | 0.6291 ± 0.1395 |
| ton_iot_crossday | GraphMETRO_Aligned | 0.5373 ± 0.0524 | 0.5607 ± 0.0322 |
| ton_iot_crossday | ResMLP_AllFeats | 0.7752 ± 0.0342 | 0.7184 ± 0.0115 |
| ton_iot_crossday | SENSE-MoE | 0.7487 ± 0.0558 | 0.6331 ± 0.1004 |

## 五、结果解读

**总体优势。** SENSE-MoE 的 Overall Macro-F1 比三个传统基线中总体最高的 E_GraphSAGE 高 0.1480，比 MalMoE、MalMoE_ParamMatched 和 GraphMETRO_Aligned 分别高 0.0755、0.0657 和 0.0517。相比 ResMLP_AllFeats，Overall 高 0.0089。差值在汇总值取整前计算。原补充报告 Exp 5 的配对检验未支持相对 ResMLP 的显著优势，本表仅描述均值排名。

**漂移表现。** SENSE-MoE 在 P0–P4 均值领先。P5 的最高值属于 NetBeacon_RF（0.8832）。该模型按单边特征分类，P5 不改原始边特征，新增背景边不计分，因而其 P5 与 P0 一致。SENSE-MoE 在 P5 上领先 ResMLP 0.0183，在 P6 上落后 0.0427，最终 Unseen 均值落后 0.0029。

**基准差异。** SENSE-MoE 在 bot_iot_strict 和 cic_infiltration 的 Overall 居首。与 ResMLP 相比，ton_iot 的 Overall 优势较大（0.7644 对 0.6927）。ton_iot_crossday 则出现反向差异，尤其是 P6（0.5490 对 0.7208）。这些结果支持报告总体优势及跨日复合漂移的局限，不支持声称所有未见漂移均领先。

**末位差异。** 旧报告部分逐基准值采用先取整各次 SUMMARY 再平均的方式。例如 ResMLP 的 ton_iot Overall 在旧表为 0.6928，本表由 21 条协议记录直接平均，得到 0.6927。SENSE-MoE 的 ton_iot_crossday 同理，旧表为 0.7486，本表为 0.7487。按原始协议值统一计算可避免二次舍入。

## 六、复现与文件索引

下列命令在仓库根目录执行，需要原始六份预处理 NPZ 和实验环境。已完成的组合会先校验再跳过。若只有权重、没有指标，训练脚本会从本次权重恢复。重放需要另行提供对应的检查点。Git 仓库只包含评测记录，重建下方表格无需数据集或模型。

```bash
conda activate lkx_torch2.1
PY=python
"$PY" scripts/supp_exp9_audit.py
"$PY" scripts/supp_exp9_complete_baselines.py --gpu 0
"$PY" scripts/supp_exp9_replay.py --gpu 0
```

在本地或服务器项目根目录，使用 Python 3.10 及以上版本即可从已保存的结果重建表格并核对。权重重放差异已随附。

```bash
python scripts/supp_exp9_summarize.py
python scripts/supp_exp9_check_tables.py
python scripts/supp_exp9_report.py
```

所有表和审计文件均位于 [Exp 9 结果目录](results/supplementary/exp9_complete_baselines/)。

- [主表 A](results/supplementary/exp9_complete_baselines/table_a.csv) · [逐协议 B](results/supplementary/exp9_complete_baselines/table_b.csv) · [逐基准 C](results/supplementary/exp9_complete_baselines/table_c.csv) · [Markdown 合集](results/supplementary/exp9_complete_baselines/tables.md)
- [1,008 条协议记录与 JSON 路径](results/supplementary/exp9_complete_baselines/all_protocols.csv) · [新训练结果](results/supplementary/exp9_complete_baselines/exp9_runs.csv) · [原始 JSON](results/supplementary/exp9_complete_baselines/raw/)
- [历史 P0–P4 差异](results/supplementary/exp9_complete_baselines/p0_p4_comparison.csv) · [固定权重重放](results/supplementary/exp9_complete_baselines/checkpoint_replay.csv) · [数据审计](results/supplementary/exp9_complete_baselines/data_audit.json) · [校验摘要](results/supplementary/exp9_complete_baselines/checks.json)
- `environment.json` 和 `*.sha256` 记录环境与文件校验值。`original_code.sha256` 对应实验开始前的提交 `1a2287a`。服务器 `ckpts/` 保存 15 个森林与 30 个神经网络检查点。原始数据与检查点不参与本地汇总。

## 附录　新增 45 次训练的逐种子结果

| Dataset | Method | Seed | P0 | P1 | P2 | P3 | P4 | P5_IndepBG | P6_IndepBG | Overall Macro-F1 | Unseen Macro-F1 | Overall ACC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unsw_nb15 | NetBeacon_RF | 42 | 0.9997 | 0.6619 | 0.9997 | 0.7235 | 0.9020 | 0.9997 | 0.8893 | 0.8823 | 0.9303 | 0.9389 |
| unsw_nb15 | E_GraphSAGE | 42 | 0.9992 | 0.9097 | 0.9990 | 0.9926 | 0.9886 | 0.7441 | 0.7661 | 0.9142 | 0.8329 | 0.9780 |
| unsw_nb15 | NetVigil_Unsup | 42 | 0.9613 | 0.0829 | 0.9644 | 0.0944 | 0.4209 | 0.6959 | 0.4838 | 0.5291 | 0.5335 | 0.5878 |
| unsw_nb15 | NetBeacon_RF | 100 | 0.9995 | 0.6617 | 0.9994 | 0.7114 | 0.8852 | 0.9995 | 0.8567 | 0.8733 | 0.9138 | 0.9337 |
| unsw_nb15 | E_GraphSAGE | 100 | 0.9995 | 0.8076 | 0.9993 | 0.7716 | 0.9097 | 0.9141 | 0.8409 | 0.8918 | 0.8882 | 0.9548 |
| unsw_nb15 | NetVigil_Unsup | 100 | 0.9624 | 0.0829 | 0.9464 | 0.0845 | 0.0829 | 0.9263 | 0.0821 | 0.4525 | 0.3638 | 0.4718 |
| unsw_nb15 | NetBeacon_RF | 202 | 0.9996 | 0.6723 | 0.9996 | 0.7274 | 0.9151 | 0.9996 | 0.8891 | 0.8861 | 0.9346 | 0.9420 |
| unsw_nb15 | E_GraphSAGE | 202 | 0.9993 | 0.8870 | 0.9990 | 0.9552 | 0.9969 | 0.8843 | 0.8497 | 0.9388 | 0.9103 | 0.9808 |
| unsw_nb15 | NetVigil_Unsup | 202 | 0.9569 | 0.0829 | 0.9378 | 0.0845 | 0.0829 | 0.9192 | 0.0821 | 0.4495 | 0.3614 | 0.4706 |
| ton_iot | NetBeacon_RF | 42 | 0.8257 | 0.2644 | 0.8033 | 0.3190 | 0.3353 | 0.8257 | 0.2514 | 0.5178 | 0.4708 | 0.5424 |
| ton_iot | E_GraphSAGE | 42 | 0.7867 | 0.5877 | 0.7613 | 0.6882 | 0.7263 | 0.6664 | 0.5239 | 0.6772 | 0.6389 | 0.6871 |
| ton_iot | NetVigil_Unsup | 42 | 0.6619 | 0.4155 | 0.6337 | 0.4172 | 0.4155 | 0.6270 | 0.4278 | 0.5141 | 0.4901 | 0.7120 |
| ton_iot | NetBeacon_RF | 100 | 0.8245 | 0.2707 | 0.8022 | 0.3227 | 0.3574 | 0.8245 | 0.2616 | 0.5234 | 0.4812 | 0.5469 |
| ton_iot | E_GraphSAGE | 100 | 0.8124 | 0.6207 | 0.7885 | 0.6926 | 0.7083 | 0.6709 | 0.5847 | 0.6969 | 0.6546 | 0.7092 |
| ton_iot | NetVigil_Unsup | 100 | 0.6654 | 0.4155 | 0.6275 | 0.4172 | 0.4155 | 0.5485 | 0.4278 | 0.5025 | 0.4639 | 0.6875 |
| ton_iot | NetBeacon_RF | 202 | 0.8251 | 0.2564 | 0.8030 | 0.3041 | 0.3319 | 0.8251 | 0.2478 | 0.5133 | 0.4683 | 0.5396 |
| ton_iot | E_GraphSAGE | 202 | 0.8174 | 0.6320 | 0.8044 | 0.6916 | 0.7270 | 0.6862 | 0.6058 | 0.7092 | 0.6730 | 0.7295 |
| ton_iot | NetVigil_Unsup | 202 | 0.6644 | 0.4155 | 0.6452 | 0.4172 | 0.4155 | 0.5492 | 0.4278 | 0.5050 | 0.4642 | 0.7154 |
| cic_ids2018 | NetBeacon_RF | 42 | 0.9984 | 0.3170 | 0.9985 | 0.3130 | 0.3167 | 0.9984 | 0.3316 | 0.6105 | 0.5489 | 0.6954 |
| cic_ids2018 | E_GraphSAGE | 42 | 0.9994 | 0.9539 | 0.9974 | 0.9588 | 0.9627 | 0.4209 | 0.6729 | 0.8523 | 0.6855 | 0.8697 |
| cic_ids2018 | NetVigil_Unsup | 42 | 0.9663 | 0.3494 | 0.9589 | 0.3539 | 0.3494 | 0.6023 | 0.3367 | 0.5596 | 0.4295 | 0.6681 |
| cic_ids2018 | NetBeacon_RF | 100 | 0.9985 | 0.3183 | 0.9985 | 0.3151 | 0.3172 | 0.9985 | 0.3345 | 0.6115 | 0.5501 | 0.6959 |
| cic_ids2018 | E_GraphSAGE | 100 | 0.9996 | 0.9123 | 0.9997 | 0.9000 | 0.8729 | 0.3164 | 0.6342 | 0.8050 | 0.6078 | 0.8311 |
| cic_ids2018 | NetVigil_Unsup | 100 | 0.9739 | 0.3494 | 0.9673 | 0.3539 | 0.3494 | 0.6357 | 0.3367 | 0.5666 | 0.4406 | 0.6753 |
| cic_ids2018 | NetBeacon_RF | 202 | 0.9985 | 0.3172 | 0.9985 | 0.3134 | 0.3169 | 0.9985 | 0.3337 | 0.6110 | 0.5497 | 0.6956 |
| cic_ids2018 | E_GraphSAGE | 202 | 0.9996 | 0.9541 | 0.9993 | 0.9710 | 0.9542 | 0.3164 | 0.6388 | 0.8333 | 0.6365 | 0.8591 |
| cic_ids2018 | NetVigil_Unsup | 202 | 0.9536 | 0.3494 | 0.9454 | 0.3539 | 0.3494 | 0.7190 | 0.3367 | 0.5725 | 0.4684 | 0.6795 |
| cic_infiltration | NetBeacon_RF | 42 | 0.7555 | 0.4138 | 0.7549 | 0.3995 | 0.4445 | 0.7555 | 0.4680 | 0.5702 | 0.5560 | 0.6397 |
| cic_infiltration | E_GraphSAGE | 42 | 0.9366 | 0.6384 | 0.8813 | 0.6086 | 0.7271 | 0.3685 | 0.4729 | 0.6619 | 0.5228 | 0.7062 |
| cic_infiltration | NetVigil_Unsup | 42 | 0.5080 | 0.3168 | 0.4588 | 0.3176 | 0.3168 | 0.4363 | 0.3313 | 0.3837 | 0.3615 | 0.4925 |
| cic_infiltration | NetBeacon_RF | 100 | 0.7546 | 0.4745 | 0.7536 | 0.4253 | 0.4810 | 0.7546 | 0.5315 | 0.5964 | 0.5890 | 0.6495 |
| cic_infiltration | E_GraphSAGE | 100 | 0.9404 | 0.7272 | 0.8882 | 0.6344 | 0.7791 | 0.5481 | 0.5301 | 0.7211 | 0.6191 | 0.7452 |
| cic_infiltration | NetVigil_Unsup | 100 | 0.5196 | 0.3168 | 0.4718 | 0.3176 | 0.3168 | 0.4749 | 0.3313 | 0.3927 | 0.3743 | 0.4962 |
| cic_infiltration | NetBeacon_RF | 202 | 0.7546 | 0.4242 | 0.7538 | 0.4150 | 0.4715 | 0.7546 | 0.4650 | 0.5770 | 0.5637 | 0.6424 |
| cic_infiltration | E_GraphSAGE | 202 | 0.9369 | 0.6632 | 0.8835 | 0.5819 | 0.7466 | 0.3749 | 0.5069 | 0.6706 | 0.5428 | 0.7125 |
| cic_infiltration | NetVigil_Unsup | 202 | 0.5250 | 0.3168 | 0.4972 | 0.3176 | 0.3168 | 0.5658 | 0.3313 | 0.4101 | 0.4046 | 0.5163 |
| ton_iot_crossday | NetBeacon_RF | 42 | 0.7828 | 0.4190 | 0.7862 | 0.3922 | 0.4156 | 0.7828 | 0.4773 | 0.5794 | 0.5586 | 0.6332 |
| ton_iot_crossday | E_GraphSAGE | 42 | 0.4738 | 0.5025 | 0.4821 | 0.4978 | 0.5045 | 0.4563 | 0.4866 | 0.4862 | 0.4825 | 0.5487 |
| ton_iot_crossday | NetVigil_Unsup | 42 | 0.3474 | 0.3472 | 0.3377 | 0.3373 | 0.3472 | 0.3474 | 0.3420 | 0.3437 | 0.3455 | 0.5238 |
| ton_iot_crossday | NetBeacon_RF | 100 | 0.7733 | 0.3998 | 0.7776 | 0.3824 | 0.3828 | 0.7733 | 0.4393 | 0.5612 | 0.5318 | 0.6215 |
| ton_iot_crossday | E_GraphSAGE | 100 | 0.4067 | 0.4781 | 0.4196 | 0.4426 | 0.4681 | 0.4181 | 0.5027 | 0.4480 | 0.4630 | 0.5303 |
| ton_iot_crossday | NetVigil_Unsup | 100 | 0.3474 | 0.3472 | 0.3377 | 0.3373 | 0.3472 | 0.3474 | 0.3420 | 0.3437 | 0.3455 | 0.5238 |
| ton_iot_crossday | NetBeacon_RF | 202 | 0.7612 | 0.3822 | 0.7650 | 0.3716 | 0.3764 | 0.7612 | 0.4292 | 0.5495 | 0.5223 | 0.6145 |
| ton_iot_crossday | E_GraphSAGE | 202 | 0.5428 | 0.5418 | 0.5497 | 0.5396 | 0.5290 | 0.5329 | 0.5221 | 0.5368 | 0.5280 | 0.5782 |
| ton_iot_crossday | NetVigil_Unsup | 202 | 0.3473 | 0.3472 | 0.3377 | 0.3373 | 0.3472 | 0.3475 | 0.3420 | 0.3437 | 0.3456 | 0.5238 |
