# Exp 12　SENSE-MoE 逐专家消融的独立背景漂移评测

**结论**　Table III(b) 所需的 45 个历史模型全部恢复，90 组独立背景评测已补齐，无缺失或排除。完整模型在原始环境、已见漂移和流统计漂移上的三基准均值最高。单独扩图时移除 Rel 的均值最高，复合漂移时移除 Flow 的均值最高。各专家对不同环境的贡献有明显差异。

## Table III(b). Contribution of Individual Experts

| Variant | Original | Seen Drift | Flow Statistic Drift | Graph Expansion | Combined Drift |
| :--- | ---: | ---: | ---: | ---: | ---: |
| w/o Flow | 0.9242 | 0.9276 | 0.9325 | 0.7868 | 0.7962 |
| w/o Phys | 0.9315 | 0.9264 | 0.9339 | 0.7945 | 0.7916 |
| w/o Rel | 0.8252 | 0.8726 | 0.8858 | 0.8352 | 0.7574 |
| w/o Topo | 0.8695 | 0.8334 | 0.8378 | 0.7417 | 0.7100 |
| SENSE-MoE | 0.9396 | 0.9297 | 0.9347 | 0.7932 | 0.7458 |

指标为 Macro-F1。Original 使用 P0，Seen Drift 对 P1、P2、P3 等权平均，Flow Statistic Drift 使用 P4，Graph Expansion 使用 P5_IndepBG，Combined Drift 使用 P6_IndepBG。表中 P5、P6 均专指独立背景版本。每个协议先在单个基准和种子内拼接所有窗口的计分边，按原函数计算指标，再对三个基准和训练种子 42、100、202 的九种组合等权平均。计算使用原函数返回的四位小数，聚合过程不再中间取整。

[主表 CSV](results/supplementary/exp12_ablation_indepbg/table_iii_b.csv) · [分基准](results/supplementary/exp12_ablation_indepbg/by_dataset.csv) · [分种子](results/supplementary/exp12_ablation_indepbg/by_seed.csv) · [全部五项指标](results/supplementary/exp12_ablation_indepbg/all_protocols.csv)

## 1　专家贡献与原始检测能力

### 1.1　完整模型减去消融模型

以下数值均为 Macro-F1 百分点。正值表示保留该专家时完整模型更高，负值表示移除后表现更好。差值在均值显示前计算。

| 移除专家 | P0 | Seen | P4 | P5 | P6 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Flow | +1.53 | +0.21 | +0.22 | +0.64 | -5.04 |
| Phys | +0.81 | +0.33 | +0.08 | -0.12 | -4.58 |
| Rel | +11.44 | +5.71 | +4.89 | -4.19 | -1.16 |
| Topo | +7.00 | +9.63 | +9.69 | +5.16 | +3.58 |

### 1.2　各模型相对自身 P0 的下降

下降幅度等于 100 ×（自身 P0 − 当前条件）。负值表示相对自身原始环境有所提高。P0 基础能力差异较大，应同时阅读绝对分数。

| 变体 | Seen | P4 | P5 | P6 |
| :--- | ---: | ---: | ---: | ---: |
| w/o Flow | -0.34 | -0.83 | +13.74 | +12.80 |
| w/o Phys | +0.50 | -0.24 | +13.70 | +13.99 |
| w/o Rel | -4.74 | -6.06 | -0.99 | +6.78 |
| w/o Topo | +3.61 | +3.17 | +12.78 | +15.95 |
| SENSE-MoE | +0.99 | +0.49 | +14.63 | +19.38 |

### 1.3　扣除 P0 差距后的相对变化

每格等于消融模型的下降幅度减去完整模型的下降幅度，也等于 1.1 中该列的差距减去 P0 差距。正值表示移除后相对自身 P0 的损失更大。这个分解用于辨别基础能力差异，无法单独识别路由的因果效应。

| 移除专家 | P0 | Seen | P4 | P5 | P6 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Flow | +0.00 | -1.32 | -1.32 | -0.89 | -6.58 |
| Phys | +0.00 | -0.48 | -0.73 | -0.93 | -5.39 |
| Rel | +0.00 | -5.73 | -6.55 | -15.63 | -12.60 |
| Topo | +0.00 | +2.63 | +2.69 | -1.85 | -3.42 |

### 1.4　逐基准差值与配对方向

各基准列为三个种子上完整模型减去消融模型的平均百分点。胜平负比较对应的九个基准与种子组合，按照存档精度计平局。重复种子共享测试数据，不把这些计数解释为显著性检验。

| 协议 | 移除专家 | unsw_nb15 | cic_infiltration | ton_iot_crossday | 完整胜 / 平 / 负 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| P4 | Flow | +0.00 | -0.03 | +0.68 | 3 / 3 / 3 |
| P4 | Phys | +0.00 | +0.10 | +0.16 | 5 / 3 / 1 |
| P4 | Rel | -0.01 | -0.33 | +15.01 | 3 / 0 / 6 |
| P4 | Topo | +0.00 | +7.66 | +21.42 | 6 / 3 / 0 |
| P5 | Flow | +5.34 | -0.05 | -3.37 | 4 / 0 / 5 |
| P5 | Phys | -0.01 | -5.38 | +5.02 | 2 / 2 / 5 |
| P5 | Rel | +0.01 | +2.50 | -15.09 | 6 / 0 / 3 |
| P5 | Topo | -0.01 | +17.82 | -2.35 | 4 / 2 / 3 |
| P6 | Flow | -9.52 | -0.38 | -5.23 | 2 / 0 / 7 |
| P6 | Phys | -8.90 | -4.73 | -0.10 | 2 / 0 / 7 |
| P6 | Rel | +1.03 | +3.17 | -7.69 | 6 / 0 / 3 |
| P6 | Topo | -8.44 | +17.15 | +2.03 | 6 / 0 / 3 |

[各模型下降幅度](results/supplementary/exp12_ablation_indepbg/drop_from_original_pp.csv) · [逐专家变化与配对计数](results/supplementary/exp12_ablation_indepbg/expert_contributions.csv)

## 2　对 IV-C 的解释

1. **Topo 对流统计漂移的贡献最清楚。** P4 下移除 Topo 后由 0.9347 降至 0.8378，下降 9.69 个百分点，九组中完整模型 6 胜 3 平。P0 已有 7.00 个百分点的基础差距，扣除该差距后仍有 2.69 个百分点的额外损失。P4 的主要差距来自 ton_iot_crossday 和 cic_infiltration，unsw_nb15 上两者接近满分。
2. **Flow 的扩图收益取决于基准。** P5 下移除 Flow 使均值下降 0.64 个百分点。完整模型在 unsw_nb15 上领先 5.34 个百分点，在 cic_infiltration 上差距接近零，在 ton_iot_crossday 上落后 3.37 个百分点。完整模型九组中仅赢四组。其 P0 优势为 1.53 个百分点，扩图后优势收窄，证据不足以支持 Flow 普遍改善扩图鲁棒性。
3. **Rel 主要改善基础检测和部分统计漂移环境。** 在 P0、Seen 和 P4 下移除 Rel 分别使均值下降 11.44、5.71 和 4.89 个百分点，主要来自 ton_iot_crossday。该基准 P0 的差距达 34.77 个百分点，到 P5 时方向反转，移除 Rel 反而领先 15.09 个百分点。P5 下完整模型九组中赢六组，但总均值仍落后，主要原因是 ton_iot_crossday 的两个种子。该基准移除 Rel 后，seed 42 下降 9.48 个百分点，seed 100 和 202 分别提升 20.60 和 34.14 个百分点。w/o Rel 相对自身 P0 的 P5 分数提高 0.99 个百分点，解读时需同时考虑其较低的 P0。
4. **Phys 的作用较小且有相反方向。** P0 和 Seen 下保留 Phys 的平均优势为 0.81 和 0.33 个百分点。P5 下它在 ton_iot_crossday 上贡献 5.02 个百分点，在 cic_infiltration 上则低 5.38 个百分点，两者抵消后移除 Phys 的总均值略高。P4 的平均差距只有 0.08 个百分点。
5. **复合漂移改变了专家排序。** P6 下移除 Flow、Phys、Rel 分别提高 5.04、4.58、1.16 个百分点。前两种消融在九组中各赢七组。移除 Topo 使 P6 平均下降 3.58 个百分点，主要来自 cic_infiltration 的 17.15 个百分点，unsw_nb15 则朝相反方向变化。P6 同时包含扩图和删边，不宜把差距归结为添加背景这一种操作。

**对论文核心观点的支持范围。** Topo 在 P4 上的结果支持保留对流统计变化较稳健的表示。完整模型在 P5 和 P6 相对 P0 分别下降 14.63 和 19.38 个百分点，均为五个变体中最大。部分专家在这两种环境下出现贡献反转，说明仅凭增加专家数量无法保证效果。这里比较的是单独训练、独立校准的历史模型，移除专家还会改变其余专家与路由的训练过程。实验可以说明专家的贡献随环境而变，无法单独证明鲁棒路由优于其他路由策略，路由层结论需结合已有路由对照。建议保留全部五行以及不利结果，避免写成四专家在所有条件下均最优。

## 3　模型与历史结果核验

- **环境**　代码基线 `9abdc1eba3f3`，Python 3.10.17，PyTorch 2.3.1+cu118，CUDA 11.8，NumPy 2.2.6，scikit-learn 1.6.1，NVIDIA RTX A6000。FP32、关闭 TF32，使用 `eval()`、`torch.inference_mode()` 和原始 `predict_probs`。
- **来源**　检查了主仓库与同级工作目录中的历史权重和补充实验记录。36 个消融模型来自 `results/final_ablations/ckpts/`，9 个完整模型来自 `results/final_main/ckpts/`。按归档文件名和 `run_ablations_6w.sh`、`run_invmoe_v3.py` 的参数恢复 active_experts。该配置是 Python 属性，未单独保存在 state_dict 中。输入维度 42，隐藏维度 128，dropout 0.1，概率融合，四个消融均来自各自的独立权重。未调用训练、标定或参考统计量拟合入口。
- **加载检查**　全部 45 份权重的 ZIP CRC 通过、SHA-256 互异。逐张量核对形状、类型、有限性及加载后内容。5 个路由标量、温度、验证先验、各专家参数及 24 个推理所需的参考统计缓冲区全部存在。另核对存档参数量、验证 F1、温度及先验。42 份完整键集严格匹配。三个 seed 42 完整模型缺少 `ref_dg_mean`、`ref_dg_std`，当前 `compute_unified_shifts` 直接使用原始漂移量，推理路径未引用这两个缓冲区。只允许此项历史版本差异，未重新拟合或填造历史值。
- **历史复评**　先完成全部 45 × 5 个 P0–P4 结果，再生成独立背景协议。逐一比对 Macro-F1、ACC、Malicious F1、ROC-AUC、PR-AUC，1,125 / 1,125 个值与原始模型 JSON 完全相同。前 3 列共 15 个均值与提供的参考值一致。没有使用容差放行任何差异。
- **完整模型复核**　完整模型全部实测。按 Exp 9 的文件映射核对 Exp 7 原始 `routers/SENSE_Router` 记录及输入哈希，9 个模型 × 7 协议 × 5 指标共 315 项全部一致。P5、P6 均值为 0.7932 和 0.7458。未用 Exp 9 指标替换复评值。

[历史逐项比较](results/supplementary/exp12_ablation_indepbg/p0_p4_comparison.csv) · [完整模型与 Exp 9 比较](results/supplementary/exp12_ablation_indepbg/full_exp9_comparison.csv) · [均值核对](results/supplementary/exp12_ablation_indepbg/history_means.csv) · [排除清单](results/supplementary/exp12_ablation_indepbg/exclusions.csv) · [审计](results/supplementary/exp12_ablation_indepbg/summary_audit.json)

## 4　独立背景协议与输入一致性

使用 Exp 9 已核验的三个 NPZ 和原始划分，按 `eval_harness.load_dataset_graphs` 的原有规则用训练集计算输入标准化量。未改动源文件或模型的校准参数。三个验证集均有足够良性流量，`extract_independent_bg_pool` 未用到训练集回退分支，池大小和哈希均与 Exp 9 一致。测试集标签仅随原边保留用于计分，不用于背景特征抽样或端点构造。

| 基准 | 协议 | 验证集背景池 | 窗口数 | 3× / 4× / 5× | 缩图 | 总输入 | 参与评分 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| unsw_nb15 | P5_IndepBG | 50000 | 30 | 11 / 10 / 9 | 0 | 590,000 | 150,000 |
| unsw_nb15 | P6_IndepBG | 50000 | 30 | 6 / 5 / 9 | 10 | 427,180 | 112,180 |
| cic_infiltration | P5_IndepBG | 31954 | 23 | 7 / 7 / 9 | 0 | 470,000 | 115,000 |
| cic_infiltration | P6_IndepBG | 31954 | 23 | 5 / 4 / 6 | 8 | 314,482 | 84,482 |
| ton_iot_crossday | P5_IndepBG | 29779 | 30 | 7 / 12 / 11 | 0 | 620,000 | 150,000 |
| ton_iot_crossday | P6_IndepBG | 29779 | 30 | 6 / 6 / 5 | 13 | 352,431 | 102,431 |

表中每个基准仅计一次。P5 的 83 个窗口共输入 1,680,000 条流，原始端点和特征逐项不变，仅对 415,000 条原始流计分。P6 对流特征施加乘性缩放、偏置和噪声，同时扩图或随机删边，共输入 1,094,093 条流，对 299,093 条保留的原始流计分。

评测种子固定为 2026，按协议编号每级增加 100，P5、P6 分别为 2526 和 2626。按现有 `apply_indep_bg_drift` 生成核对样本，正式计分由 `evaluate_with_indep_bg(..., indep_only=True)` 完成。旧版 P5、P6 没有进入此次评测。对 P0–P4，复用同一模型在第一阶段的逐图预测，先验证图和掩码哈希再由原函数重新计分。P5、P6 均重新前向。所有模型逐图核验输入、标签与计分掩码一致。581 张图的端点、特征和节点数也与 Exp 10 记录的 Exp 9 回放输入逐一匹配。

[协议规模](results/supplementary/exp12_ablation_indepbg/protocol_audit.csv) · [逐图哈希](results/supplementary/exp12_ablation_indepbg/graph_audit.json) · [环境与代码校验值](results/supplementary/exp12_ablation_indepbg/environment.json)

## 附表 A　逐基准 Macro-F1

| 基准 | 变体 | P0 | Seen | P4 | P5 | P6 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| unsw_nb15 | w/o Flow | 0.9999 | 0.9998 | 0.9999 | 0.9460 | 0.8920 |
| unsw_nb15 | w/o Phys | 0.9999 | 0.9998 | 0.9999 | 0.9995 | 0.8858 |
| unsw_nb15 | w/o Rel | 0.9999 | 0.9995 | 1.0000 | 0.9993 | 0.7865 |
| unsw_nb15 | w/o Topo | 0.9999 | 0.9997 | 0.9999 | 0.9995 | 0.8812 |
| unsw_nb15 | SENSE-MoE | 0.9999 | 0.9997 | 0.9999 | 0.9994 | 0.7968 |
| cic_infiltration | w/o Flow | 0.9771 | 0.9587 | 0.9763 | 0.8589 | 0.8954 |
| cic_infiltration | w/o Phys | 0.9741 | 0.9570 | 0.9750 | 0.9121 | 0.9389 |
| cic_infiltration | w/o Rel | 0.9794 | 0.9609 | 0.9793 | 0.8334 | 0.8599 |
| cic_infiltration | w/o Topo | 0.9232 | 0.8668 | 0.8994 | 0.6801 | 0.7201 |
| cic_infiltration | SENSE-MoE | 0.9748 | 0.9569 | 0.9760 | 0.8583 | 0.8916 |
| ton_iot_crossday | w/o Flow | 0.7957 | 0.8242 | 0.8214 | 0.5556 | 0.6013 |
| ton_iot_crossday | w/o Phys | 0.8204 | 0.8225 | 0.8266 | 0.4718 | 0.5500 |
| ton_iot_crossday | w/o Rel | 0.4963 | 0.6574 | 0.6781 | 0.6728 | 0.6260 |
| ton_iot_crossday | w/o Topo | 0.6855 | 0.6337 | 0.6140 | 0.5455 | 0.5287 |
| ton_iot_crossday | SENSE-MoE | 0.8441 | 0.8325 | 0.8282 | 0.5220 | 0.5490 |

## 附表 B　逐模型、种子和协议的原始 Macro-F1

点击种子可查看相应模型的原始 JSON。每份文件同时保留其余四项指标、评测随机种子与权重路径。

| 变体 | 基准 | 种子 | P0 | P1 | P2 | P3 | P4 | P5 | P6 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w/o Flow | unsw_nb15 | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_unsw_nb15_seed42.json) | 0.9999 | 0.9999 | 0.9998 | 0.9998 | 0.9999 | 0.9155 | 0.9112 |
| w/o Flow | unsw_nb15 | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_unsw_nb15_seed100.json) | 0.9999 | 0.9999 | 0.9998 | 0.9998 | 0.9999 | 0.9697 | 0.9230 |
| w/o Flow | unsw_nb15 | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_unsw_nb15_seed202.json) | 0.9999 | 0.9999 | 0.9997 | 0.9997 | 0.9999 | 0.9529 | 0.8419 |
| w/o Flow | cic_infiltration | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_cic_infiltration_seed42.json) | 0.9741 | 0.9739 | 0.9472 | 0.9428 | 0.9729 | 0.8648 | 0.9240 |
| w/o Flow | cic_infiltration | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_cic_infiltration_seed100.json) | 0.9789 | 0.9780 | 0.9537 | 0.9518 | 0.9783 | 0.9052 | 0.9080 |
| w/o Flow | cic_infiltration | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_cic_infiltration_seed202.json) | 0.9783 | 0.9783 | 0.9522 | 0.9508 | 0.9776 | 0.8066 | 0.8541 |
| w/o Flow | ton_iot_crossday | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_ton_iot_crossday_seed42.json) | 0.8191 | 0.8560 | 0.8225 | 0.8644 | 0.8603 | 0.7975 | 0.7424 |
| w/o Flow | ton_iot_crossday | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_ton_iot_crossday_seed100.json) | 0.8234 | 0.8334 | 0.8513 | 0.8493 | 0.8392 | 0.4992 | 0.5573 |
| w/o Flow | ton_iot_crossday | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Flow_ton_iot_crossday_seed202.json) | 0.7446 | 0.7499 | 0.8411 | 0.7501 | 0.7648 | 0.3702 | 0.5042 |
| w/o Phys | unsw_nb15 | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_unsw_nb15_seed42.json) | 0.9999 | 0.9999 | 0.9997 | 0.9996 | 0.9999 | 0.9993 | 0.8809 |
| w/o Phys | unsw_nb15 | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_unsw_nb15_seed100.json) | 0.9999 | 0.9999 | 0.9999 | 0.9995 | 0.9999 | 0.9996 | 0.8824 |
| w/o Phys | unsw_nb15 | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_unsw_nb15_seed202.json) | 0.9998 | 0.9999 | 0.9998 | 0.9997 | 0.9999 | 0.9996 | 0.8940 |
| w/o Phys | cic_infiltration | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_cic_infiltration_seed42.json) | 0.9724 | 0.9741 | 0.9422 | 0.9425 | 0.9728 | 0.8833 | 0.9131 |
| w/o Phys | cic_infiltration | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_cic_infiltration_seed100.json) | 0.9747 | 0.9766 | 0.9463 | 0.9507 | 0.9754 | 0.9295 | 0.9479 |
| w/o Phys | cic_infiltration | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_cic_infiltration_seed202.json) | 0.9752 | 0.9770 | 0.9493 | 0.9539 | 0.9769 | 0.9235 | 0.9557 |
| w/o Phys | ton_iot_crossday | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_ton_iot_crossday_seed42.json) | 0.8292 | 0.8495 | 0.8323 | 0.8339 | 0.8548 | 0.6569 | 0.6620 |
| w/o Phys | ton_iot_crossday | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_ton_iot_crossday_seed100.json) | 0.8168 | 0.7892 | 0.8084 | 0.8051 | 0.7997 | 0.3864 | 0.5170 |
| w/o Phys | ton_iot_crossday | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Phys_ton_iot_crossday_seed202.json) | 0.8153 | 0.8187 | 0.8376 | 0.8281 | 0.8254 | 0.3721 | 0.4711 |
| w/o Rel | unsw_nb15 | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_unsw_nb15_seed42.json) | 0.9999 | 1.0000 | 0.9999 | 0.9978 | 1.0000 | 0.9992 | 0.7379 |
| w/o Rel | unsw_nb15 | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_unsw_nb15_seed100.json) | 0.9999 | 1.0000 | 0.9999 | 0.9993 | 1.0000 | 0.9993 | 0.7995 |
| w/o Rel | unsw_nb15 | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_unsw_nb15_seed202.json) | 0.9999 | 1.0000 | 0.9998 | 0.9992 | 1.0000 | 0.9994 | 0.8221 |
| w/o Rel | cic_infiltration | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_cic_infiltration_seed42.json) | 0.9787 | 0.9791 | 0.9499 | 0.9505 | 0.9791 | 0.8364 | 0.9142 |
| w/o Rel | cic_infiltration | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_cic_infiltration_seed100.json) | 0.9811 | 0.9793 | 0.9541 | 0.9499 | 0.9793 | 0.8546 | 0.8815 |
| w/o Rel | cic_infiltration | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_cic_infiltration_seed202.json) | 0.9785 | 0.9796 | 0.9547 | 0.9510 | 0.9796 | 0.8091 | 0.7839 |
| w/o Rel | ton_iot_crossday | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_ton_iot_crossday_seed42.json) | 0.4135 | 0.5295 | 0.4904 | 0.6996 | 0.5627 | 0.6468 | 0.5823 |
| w/o Rel | ton_iot_crossday | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_ton_iot_crossday_seed100.json) | 0.5374 | 0.6797 | 0.6083 | 0.8323 | 0.7393 | 0.6969 | 0.6790 |
| w/o Rel | ton_iot_crossday | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Rel_ton_iot_crossday_seed202.json) | 0.5381 | 0.6668 | 0.6051 | 0.8051 | 0.7324 | 0.6748 | 0.6166 |
| w/o Topo | unsw_nb15 | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_unsw_nb15_seed42.json) | 0.9999 | 0.9999 | 0.9997 | 0.9995 | 0.9999 | 0.9993 | 0.8058 |
| w/o Topo | unsw_nb15 | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_unsw_nb15_seed100.json) | 0.9999 | 0.9997 | 0.9997 | 0.9997 | 0.9999 | 0.9996 | 0.9509 |
| w/o Topo | unsw_nb15 | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_unsw_nb15_seed202.json) | 0.9999 | 0.9998 | 0.9997 | 0.9995 | 0.9999 | 0.9996 | 0.8868 |
| w/o Topo | cic_infiltration | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_cic_infiltration_seed42.json) | 0.9209 | 0.8497 | 0.8878 | 0.8347 | 0.8927 | 0.7052 | 0.7298 |
| w/o Topo | cic_infiltration | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_cic_infiltration_seed100.json) | 0.9297 | 0.8690 | 0.8915 | 0.8606 | 0.9020 | 0.7515 | 0.7168 |
| w/o Topo | cic_infiltration | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_cic_infiltration_seed202.json) | 0.9189 | 0.8696 | 0.8768 | 0.8617 | 0.9036 | 0.5836 | 0.7138 |
| w/o Topo | ton_iot_crossday | [42](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_ton_iot_crossday_seed42.json) | 0.6075 | 0.5349 | 0.6184 | 0.5428 | 0.5526 | 0.3193 | 0.4586 |
| w/o Topo | ton_iot_crossday | [100](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_ton_iot_crossday_seed100.json) | 0.6812 | 0.6113 | 0.6837 | 0.6324 | 0.6180 | 0.5032 | 0.5620 |
| w/o Topo | ton_iot_crossday | [202](results/supplementary/exp12_ablation_indepbg/raw/wo_Topo_ton_iot_crossday_seed202.json) | 0.7679 | 0.6378 | 0.7753 | 0.6665 | 0.6715 | 0.8139 | 0.5655 |
| SENSE-MoE | unsw_nb15 | [42](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_unsw_nb15_seed42.json) | 0.9999 | 0.9999 | 0.9999 | 0.9997 | 0.9999 | 0.9991 | 0.8078 |
| SENSE-MoE | unsw_nb15 | [100](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_unsw_nb15_seed100.json) | 0.9999 | 0.9999 | 0.9998 | 0.9995 | 0.9999 | 0.9996 | 0.8629 |
| SENSE-MoE | unsw_nb15 | [202](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_unsw_nb15_seed202.json) | 0.9999 | 0.9999 | 0.9997 | 0.9994 | 0.9999 | 0.9996 | 0.7197 |
| SENSE-MoE | cic_infiltration | [42](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_cic_infiltration_seed42.json) | 0.9728 | 0.9737 | 0.9438 | 0.9416 | 0.9730 | 0.8640 | 0.9171 |
| SENSE-MoE | cic_infiltration | [100](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_cic_infiltration_seed100.json) | 0.9750 | 0.9775 | 0.9474 | 0.9508 | 0.9772 | 0.8852 | 0.9286 |
| SENSE-MoE | cic_infiltration | [202](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_cic_infiltration_seed202.json) | 0.9765 | 0.9781 | 0.9482 | 0.9513 | 0.9778 | 0.8258 | 0.8291 |
| SENSE-MoE | ton_iot_crossday | [42](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_ton_iot_crossday_seed42.json) | 0.8620 | 0.8504 | 0.8658 | 0.8541 | 0.8564 | 0.7416 | 0.6077 |
| SENSE-MoE | ton_iot_crossday | [100](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_ton_iot_crossday_seed100.json) | 0.8561 | 0.8102 | 0.8535 | 0.8192 | 0.8181 | 0.4909 | 0.5792 |
| SENSE-MoE | ton_iot_crossday | [202](results/supplementary/exp12_ablation_indepbg/raw/SENSE_MoE_ton_iot_crossday_seed202.json) | 0.8141 | 0.8010 | 0.8417 | 0.7962 | 0.8101 | 0.3334 | 0.4602 |

## 附表 C　权重检查清单

掩码依次对应 Flow、Phys、Rel、Topo。1 表示原训练配置启用。† 标记上述两个未参与推理的缓冲区缺失。完整相对路径与哈希见[权重清单](results/supplementary/exp12_ablation_indepbg/checkpoint_inventory.csv)，路由及校准参数见[加载记录](results/supplementary/exp12_ablation_indepbg/inventory.json)。

| 变体 | 基准 | 种子 | 掩码 | 权重文件 | 字节数 | SHA-256 前缀 | 校验与加载 |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| w/o Flow | unsw_nb15 | 42 | 0111 | `wo_Flow_unsw_nb15_seed42.pt` | 841542 | `ee0264c2ba15` | 通过 |
| w/o Flow | unsw_nb15 | 100 | 0111 | `wo_Flow_unsw_nb15_seed100.pt` | 841636 | `1069a64bdd60` | 通过 |
| w/o Flow | unsw_nb15 | 202 | 0111 | `wo_Flow_unsw_nb15_seed202.pt` | 841636 | `9a998c0c668d` | 通过 |
| w/o Flow | cic_infiltration | 42 | 0111 | `wo_Flow_cic_infiltration_seed42.pt` | 842648 | `35de62f0483b` | 通过 |
| w/o Flow | cic_infiltration | 100 | 0111 | `wo_Flow_cic_infiltration_seed100.pt` | 842742 | `41aa8d26281a` | 通过 |
| w/o Flow | cic_infiltration | 202 | 0111 | `wo_Flow_cic_infiltration_seed202.pt` | 842742 | `6eb126192093` | 通过 |
| w/o Flow | ton_iot_crossday | 42 | 0111 | `wo_Flow_ton_iot_crossday_seed42.pt` | 842648 | `0a2c6f46003c` | 通过 |
| w/o Flow | ton_iot_crossday | 100 | 0111 | `wo_Flow_ton_iot_crossday_seed100.pt` | 842742 | `b3a13542e05a` | 通过 |
| w/o Flow | ton_iot_crossday | 202 | 0111 | `wo_Flow_ton_iot_crossday_seed202.pt` | 842742 | `c07aed41cb6e` | 通过 |
| w/o Phys | unsw_nb15 | 42 | 1011 | `wo_Phys_unsw_nb15_seed42.pt` | 841542 | `73238e880d1b` | 通过 |
| w/o Phys | unsw_nb15 | 100 | 1011 | `wo_Phys_unsw_nb15_seed100.pt` | 841636 | `6f3c208feea1` | 通过 |
| w/o Phys | unsw_nb15 | 202 | 1011 | `wo_Phys_unsw_nb15_seed202.pt` | 841636 | `e58f8fc0d27f` | 通过 |
| w/o Phys | cic_infiltration | 42 | 1011 | `wo_Phys_cic_infiltration_seed42.pt` | 842648 | `98f9b2bf56d4` | 通过 |
| w/o Phys | cic_infiltration | 100 | 1011 | `wo_Phys_cic_infiltration_seed100.pt` | 842742 | `9f79578b60a1` | 通过 |
| w/o Phys | cic_infiltration | 202 | 1011 | `wo_Phys_cic_infiltration_seed202.pt` | 842742 | `c057eef895a0` | 通过 |
| w/o Phys | ton_iot_crossday | 42 | 1011 | `wo_Phys_ton_iot_crossday_seed42.pt` | 842648 | `6d235c42da32` | 通过 |
| w/o Phys | ton_iot_crossday | 100 | 1011 | `wo_Phys_ton_iot_crossday_seed100.pt` | 842742 | `5f4c8db5e35c` | 通过 |
| w/o Phys | ton_iot_crossday | 202 | 1011 | `wo_Phys_ton_iot_crossday_seed202.pt` | 842742 | `19611b688890` | 通过 |
| w/o Rel | unsw_nb15 | 42 | 1101 | `wo_Rel_unsw_nb15_seed42.pt` | 841448 | `a3f46eb9c6b2` | 通过 |
| w/o Rel | unsw_nb15 | 100 | 1101 | `wo_Rel_unsw_nb15_seed100.pt` | 841542 | `067ca807cef4` | 通过 |
| w/o Rel | unsw_nb15 | 202 | 1101 | `wo_Rel_unsw_nb15_seed202.pt` | 841542 | `014bddad61ba` | 通过 |
| w/o Rel | cic_infiltration | 42 | 1101 | `wo_Rel_cic_infiltration_seed42.pt` | 842170 | `1a3b4d36473f` | 通过 |
| w/o Rel | cic_infiltration | 100 | 1101 | `wo_Rel_cic_infiltration_seed100.pt` | 842648 | `20618b1e1d26` | 通过 |
| w/o Rel | cic_infiltration | 202 | 1101 | `wo_Rel_cic_infiltration_seed202.pt` | 842648 | `4fd57be389fa` | 通过 |
| w/o Rel | ton_iot_crossday | 42 | 1101 | `wo_Rel_ton_iot_crossday_seed42.pt` | 842170 | `21d2e74e6ab1` | 通过 |
| w/o Rel | ton_iot_crossday | 100 | 1101 | `wo_Rel_ton_iot_crossday_seed100.pt` | 842648 | `6d87bab53d02` | 通过 |
| w/o Rel | ton_iot_crossday | 202 | 1101 | `wo_Rel_ton_iot_crossday_seed202.pt` | 842648 | `178d17bc4443` | 通过 |
| w/o Topo | unsw_nb15 | 42 | 1110 | `wo_Topo_unsw_nb15_seed42.pt` | 841542 | `e09eedce6843` | 通过 |
| w/o Topo | unsw_nb15 | 100 | 1110 | `wo_Topo_unsw_nb15_seed100.pt` | 841636 | `65256e5bcb52` | 通过 |
| w/o Topo | unsw_nb15 | 202 | 1110 | `wo_Topo_unsw_nb15_seed202.pt` | 841636 | `eaf2bfdbe127` | 通过 |
| w/o Topo | cic_infiltration | 42 | 1110 | `wo_Topo_cic_infiltration_seed42.pt` | 842648 | `94e0cc95d2e5` | 通过 |
| w/o Topo | cic_infiltration | 100 | 1110 | `wo_Topo_cic_infiltration_seed100.pt` | 842742 | `11e39fd290bf` | 通过 |
| w/o Topo | cic_infiltration | 202 | 1110 | `wo_Topo_cic_infiltration_seed202.pt` | 842742 | `7fff4836f4ac` | 通过 |
| w/o Topo | ton_iot_crossday | 42 | 1110 | `wo_Topo_ton_iot_crossday_seed42.pt` | 842648 | `9817ebf752ab` | 通过 |
| w/o Topo | ton_iot_crossday | 100 | 1110 | `wo_Topo_ton_iot_crossday_seed100.pt` | 842742 | `0939e136a4eb` | 通过 |
| w/o Topo | ton_iot_crossday | 202 | 1110 | `wo_Topo_ton_iot_crossday_seed202.pt` | 842742 | `09ceb8fed2eb` | 通过 |
| SENSE-MoE | unsw_nb15 | 42 | 1111 | `SENSE_MoE_unsw_nb15_seed42.pt` | 841122 | `a536fda1be99` | 通过† |
| SENSE-MoE | unsw_nb15 | 100 | 1111 | `SENSE_MoE_unsw_nb15_seed100.pt` | 841888 | `418ed3564d0a` | 通过 |
| SENSE-MoE | unsw_nb15 | 202 | 1111 | `SENSE_MoE_unsw_nb15_seed202.pt` | 841888 | `b654d5c25c18` | 通过 |
| SENSE-MoE | cic_infiltration | 42 | 1111 | `SENSE_MoE_cic_infiltration_seed42.pt` | 842150 | `a872ceab329f` | 通过† |
| SENSE-MoE | cic_infiltration | 100 | 1111 | `SENSE_MoE_cic_infiltration_seed100.pt` | 842930 | `c43b6ab5efd0` | 通过 |
| SENSE-MoE | cic_infiltration | 202 | 1111 | `SENSE_MoE_cic_infiltration_seed202.pt` | 842930 | `9cf357cd1ffc` | 通过 |
| SENSE-MoE | ton_iot_crossday | 42 | 1111 | `SENSE_MoE_ton_iot_crossday_seed42.pt` | 842150 | `297e767fa0d8` | 通过† |
| SENSE-MoE | ton_iot_crossday | 100 | 1111 | `SENSE_MoE_ton_iot_crossday_seed100.pt` | 842930 | `47e677daa5d1` | 通过 |
| SENSE-MoE | ton_iot_crossday | 202 | 1111 | `SENSE_MoE_ton_iot_crossday_seed202.pt` | 842930 | `d89d8f622d61` | 通过 |

## 复核方法

在项目根目录从已有 JSON 重建表格和报告，只需要 Python 标准库。

```bash
python scripts/supp_exp12_summarize.py
python scripts/supp_exp12_verify.py
python scripts/supp_exp12_report.py
```

从头推理需要原服务器的三个 NPZ、历史权重、原模型 JSON、Exp 7、9 和 10 的核验文件。使用不含旧 Exp 12 输出的独立项目副本。先运行下列前两条，再执行上面的汇总流程和服务器端核验。没有可用消融权重时，仅保留清单。

```bash
python scripts/supp_exp12_ablation_indepbg.py inventory
CUDA_VISIBLE_DEVICES=2 python scripts/supp_exp12_ablation_indepbg.py evaluate
# After rebuilding the tables
python scripts/supp_exp12_verify.py --server
```
