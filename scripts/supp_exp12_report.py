"""Render the Chinese Exp 12 report from the verified evaluation records."""
from supp_exp12_summarize import (OUT,DATA,PROTOS,COLUMNS,NAMES,TAGS,read,check)
from supp_exp12_verify import ROOT,rows,verify


def md(headers,body,left=1):
    def line(vals):
        return "| "+" | ".join(str(x) for x in vals)+" |"
    return "\n".join([line(headers),line([":---"]*left+["---:"]*(len(headers)-left)),*map(line,body)])


def render():
    verify(False)
    path=OUT.relative_to(ROOT).as_posix()
    a=read(OUT/"summary_audit.json")
    e=read(OUT/"environment.json")
    inv=read(OUT/"inventory.json")
    graph=read(OUT/"graph_audit.json")
    check(a["old_comparisons"]=={"exact":1125} and a["exp9_comparisons"]=={"exact":315},"Review differences")
    main=rows("table_iii_b.csv")
    by_ds=rows("by_dataset.csv")
    contr=rows("expert_contributions.csv")
    changes={(x["variant"],x["condition"]):x for x in contr}
    flow,phys,rel,topo,full=[NAMES[t] for t in TAGS]
    def c(model,idx,field="full_minus_ablation_pp",signed=False):
        v=float(changes[model,COLUMNS[idx]][field])
        return f"{v:+.2f}" if signed else f"{abs(v):.2f}"
    def row_at(model,idx):
        return next(z[COLUMNS[idx]] for z in main if z["Variant"]==model)
    def main_table(data):
        return md(["Variant",*COLUMNS],[[r["Variant"],*[r[k] for k in COLUMNS]] for r in data])
    def delta_table(field):
        return md(["移除专家","P0","Seen","P4","P5","P6"],[
            [v[4:],*[c(v,i,field,True) for i in range(5)]] for v in (flow,phys,rel,topo)])
    label=["P0","Seen","P4","P5","P6"]
    drops=rows("drop_from_original_pp.csv")
    cross={ (x["Variant"],x["seed"]):float(x[COLUMNS[3]]) for x in rows("by_seed.csv") if x["dataset"]==DATA[2] }
    rel_gaps=[100*(cross[rel,s]-cross[full,s]) for s in ("42","100","202")]
    drop_table=md(["变体",*label[1:]],[[r["Variant"],*[f"{float(r[k]):+.2f}" for k in COLUMNS[1:]]] for r in drops])
    detail=md(["协议","移除专家",*DATA,"完整胜 / 平 / 负"],[
        [label[i],z["variant"][4:],*[f"{float(z[d]):+.2f}" for d in DATA],
         " / ".join(z[k] for k in ("full_wins","ties","ablation_wins"))]
        for i in range(2,5) for z in contr if z["condition"]==COLUMNS[i]],2)
    individual=md(["基准","变体",*label],[[z["dataset"],z["Variant"],*[z[k] for k in COLUMNS]] for z in by_ds],2)
    protocol=md(["基准","协议","验证集背景池","窗口数","3× / 4× / 5×","缩图","总输入","参与评分"],[
        [z["dataset"],z["protocol"],z["pool_size"],z["graphs"]," / ".join(z[k] for k in ("up3","up4","up5")),
         z["down"],f"{int(z['inputs']):,}",f"{int(z['scored']):,}"] for z in rows("protocol_audit.csv")
         if z["protocol"] in PROTOS[5:]],2)
    inputs=rows("checkpoint_inventory.csv")
    listing=md(["变体","基准","种子","掩码","权重文件","字节数","SHA-256 前缀","校验与加载"],[
        [NAMES[x["variant"]],x["dataset"],x["seed"],"".join(str(int(v)) for v in x["active_experts"]),
         "`"+x["checkpoint"].split("/")[-1]+"`",x["bytes"],"`"+x["sha256"][:12]+"`",
         "通过†" if x["unused_missing"] else "通过"] for x in inv["entries"]],5)
    check(len(inputs)==len(inv["entries"])==45,"file count")
    all_metrics=md(["变体","基准","种子","P0","P1","P2","P3","P4","P5","P6"],[
        [NAMES[x["variant"]],x["dataset"],f"[{x['seed']}]({path}/raw/{x['id']}.json)",
         *[f"{metrics[p]['macro_f1']:.4f}" for p in PROTOS]]
        for x in inv["entries"] for metrics in [read(OUT/"raw"/(x["id"]+".json"))["metrics"]]],2)
    total5,total6=[tuple(sum(graph["data"][d]["total_and_evaluated"][p][i] for d in DATA) for i in (0,1))
                   for p in PROTOS[5:]]
    by_id=lambda k:next(r for r in drops if r["Variant"]==k)
    best=[max(main,key=lambda z:float(z[col]))["Variant"] for col in COLUMNS]
    check(best==[full,full,full,rel,flow],"Revisit findings for changed results")
    text=f"""# Exp 12　SENSE-MoE 逐专家消融的独立背景漂移评测

**结论**　Table III(b) 所需的 45 个历史模型全部恢复，90 组独立背景评测已补齐，无缺失或排除。完整模型在原始环境、已见漂移和流统计漂移上的三基准均值最高。单独扩图时移除 Rel 的均值最高，复合漂移时移除 Flow 的均值最高。各专家对不同环境的贡献有明显差异。

## Table III(b). Contribution of Individual Experts

{main_table(main)}

指标为 Macro-F1。Original 使用 P0，Seen Drift 对 P1、P2、P3 等权平均，Flow Statistic Drift 使用 P4，Graph Expansion 使用 P5_IndepBG，Combined Drift 使用 P6_IndepBG。表中 P5、P6 均专指独立背景版本。每个协议先在单个基准和种子内拼接所有窗口的计分边，按原函数计算指标，再对三个基准和训练种子 42、100、202 的九种组合等权平均。计算使用原函数返回的四位小数，聚合过程不再中间取整。

[主表 CSV]({path}/table_iii_b.csv) · [分基准]({path}/by_dataset.csv) · [分种子]({path}/by_seed.csv) · [全部五项指标]({path}/all_protocols.csv)

## 1　专家贡献与原始检测能力

### 1.1　完整模型减去消融模型

以下数值均为 Macro-F1 百分点。正值表示保留该专家时完整模型更高，负值表示移除后表现更好。差值在均值显示前计算。

{delta_table("full_minus_ablation_pp")}

### 1.2　各模型相对自身 P0 的下降

下降幅度等于 100 ×（自身 P0 − 当前条件）。负值表示相对自身原始环境有所提高。P0 基础能力差异较大，应同时阅读绝对分数。

{drop_table}

### 1.3　扣除 P0 差距后的相对变化

每格等于消融模型的下降幅度减去完整模型的下降幅度，也等于 1.1 中该列的差距减去 P0 差距。正值表示移除后相对自身 P0 的损失更大。这个分解用于辨别基础能力差异，无法单独识别路由的因果效应。

{delta_table("relative_to_original_pp")}

### 1.4　逐基准差值与配对方向

各基准列为三个种子上完整模型减去消融模型的平均百分点。胜平负比较对应的九个基准与种子组合，按照存档精度计平局。重复种子共享测试数据，不把这些计数解释为显著性检验。

{detail}

[各模型下降幅度]({path}/drop_from_original_pp.csv) · [逐专家变化与配对计数]({path}/expert_contributions.csv)

## 2　对 IV-C 的解释

1. **Topo 对流统计漂移的贡献最清楚。** P4 下移除 Topo 后由 {row_at(full,2)} 降至 {row_at(topo,2)}，下降 {c(topo,2)} 个百分点，九组中完整模型 6 胜 3 平。P0 已有 {c(topo,0)} 个百分点的基础差距，扣除该差距后仍有 {c(topo,2,"relative_to_original_pp")} 个百分点的额外损失。P4 的主要差距来自 ton_iot_crossday 和 cic_infiltration，unsw_nb15 上两者接近满分。
2. **Flow 的扩图收益取决于基准。** P5 下移除 Flow 使均值下降 {c(flow,3)} 个百分点。完整模型在 unsw_nb15 上领先 {c(flow,3,DATA[0])} 个百分点，在 cic_infiltration 上差距接近零，在 ton_iot_crossday 上落后 {c(flow,3,DATA[2])} 个百分点。完整模型九组中仅赢四组。其 P0 优势为 {c(flow,0)} 个百分点，扩图后优势收窄，证据不足以支持 Flow 普遍改善扩图鲁棒性。
3. **Rel 主要改善基础检测和部分统计漂移环境。** 在 P0、Seen 和 P4 下移除 Rel 分别使均值下降 {c(rel,0)}、{c(rel,1)} 和 {c(rel,2)} 个百分点，主要来自 ton_iot_crossday。该基准 P0 的差距达 {c(rel,0,DATA[2])} 个百分点，到 P5 时方向反转，移除 Rel 反而领先 {c(rel,3,DATA[2])} 个百分点。P5 下完整模型九组中赢六组，但总均值仍落后，主要原因是 ton_iot_crossday 的两个种子。该基准移除 Rel 后，seed 42 下降 {abs(rel_gaps[0]):.2f} 个百分点，seed 100 和 202 分别提升 {rel_gaps[1]:.2f} 和 {rel_gaps[2]:.2f} 个百分点。w/o Rel 相对自身 P0 的 P5 分数提高 {abs(float(by_id(rel)[COLUMNS[3]])):.2f} 个百分点，解读时需同时考虑其较低的 P0。
4. **Phys 的作用较小且有相反方向。** P0 和 Seen 下保留 Phys 的平均优势为 {c(phys,0)} 和 {c(phys,1)} 个百分点。P5 下它在 ton_iot_crossday 上贡献 {c(phys,3,DATA[2])} 个百分点，在 cic_infiltration 上则低 {c(phys,3,DATA[1])} 个百分点，两者抵消后移除 Phys 的总均值略高。P4 的平均差距只有 {c(phys,2)} 个百分点。
5. **复合漂移改变了专家排序。** P6 下移除 Flow、Phys、Rel 分别提高 {c(flow,4)}、{c(phys,4)}、{c(rel,4)} 个百分点。前两种消融在九组中各赢七组。移除 Topo 使 P6 平均下降 {c(topo,4)} 个百分点，主要来自 cic_infiltration 的 {c(topo,4,DATA[1])} 个百分点，unsw_nb15 则朝相反方向变化。P6 同时包含扩图和删边，不宜把差距归结为添加背景这一种操作。

**对论文核心观点的支持范围。** Topo 在 P4 上的结果支持保留对流统计变化较稳健的表示。完整模型在 P5 和 P6 相对 P0 分别下降 {float(by_id(full)[COLUMNS[3]]):.2f} 和 {float(by_id(full)[COLUMNS[4]]):.2f} 个百分点，均为五个变体中最大。部分专家在这两种环境下出现贡献反转，说明仅凭增加专家数量无法保证效果。这里比较的是单独训练、独立校准的历史模型，移除专家还会改变其余专家与路由的训练过程。实验可以说明专家的贡献随环境而变，无法单独证明鲁棒路由优于其他路由策略，路由层结论需结合已有路由对照。建议保留全部五行以及不利结果，避免写成四专家在所有条件下均最优。

## 3　模型与历史结果核验

- **环境**　代码基线 `{e['git'][:12]}`，Python {e['python']}，PyTorch {e['torch']}，CUDA {e['cuda']}，NumPy {e['numpy']}，scikit-learn {e['sklearn']}，{e['gpu']}。FP32、关闭 TF32，使用 `eval()`、`torch.inference_mode()` 和原始 `predict_probs`。
- **来源**　检查了主仓库与同级工作目录中的历史权重和补充实验记录。36 个消融模型来自 `results/final_ablations/ckpts/`，9 个完整模型来自 `results/final_main/ckpts/`。按归档文件名和 `run_ablations_6w.sh`、`run_invmoe_v3.py` 的参数恢复 active_experts。该配置是 Python 属性，未单独保存在 state_dict 中。输入维度 42，隐藏维度 128，dropout 0.1，概率融合，四个消融均来自各自的独立权重。未调用训练、标定或参考统计量拟合入口。
- **加载检查**　全部 45 份权重的 ZIP CRC 通过、SHA-256 互异。逐张量核对形状、类型、有限性及加载后内容。5 个路由标量、温度、验证先验、各专家参数及 24 个推理所需的参考统计缓冲区全部存在。另核对存档参数量、验证 F1、温度及先验。42 份完整键集严格匹配。三个 seed 42 完整模型缺少 `ref_dg_mean`、`ref_dg_std`，当前 `compute_unified_shifts` 直接使用原始漂移量，推理路径未引用这两个缓冲区。只允许此项历史版本差异，未重新拟合或填造历史值。
- **历史复评**　先完成全部 45 × 5 个 P0–P4 结果，再生成独立背景协议。逐一比对 Macro-F1、ACC、Malicious F1、ROC-AUC、PR-AUC，{a['old_comparisons']['exact']:,} / 1,125 个值与原始模型 JSON 完全相同。前 3 列共 15 个均值与提供的参考值一致。没有使用容差放行任何差异。
- **完整模型复核**　完整模型全部实测。按 Exp 9 的文件映射核对 Exp 7 原始 `routers/SENSE_Router` 记录及输入哈希，9 个模型 × 7 协议 × 5 指标共 {a['exp9_comparisons']['exact']} 项全部一致。P5、P6 均值为 {row_at(full,3)} 和 {row_at(full,4)}。未用 Exp 9 指标替换复评值。

[历史逐项比较]({path}/p0_p4_comparison.csv) · [完整模型与 Exp 9 比较]({path}/full_exp9_comparison.csv) · [均值核对]({path}/history_means.csv) · [排除清单]({path}/exclusions.csv) · [审计]({path}/summary_audit.json)

## 4　独立背景协议与输入一致性

使用 Exp 9 已核验的三个 NPZ 和原始划分，按 `eval_harness.load_dataset_graphs` 的原有规则用训练集计算输入标准化量。未改动源文件或模型的校准参数。三个验证集均有足够良性流量，`extract_independent_bg_pool` 未用到训练集回退分支，池大小和哈希均与 Exp 9 一致。测试集标签仅随原边保留用于计分，不用于背景特征抽样或端点构造。

{protocol}

表中每个基准仅计一次。P5 的 83 个窗口共输入 {total5[0]:,} 条流，原始端点和特征逐项不变，仅对 {total5[1]:,} 条原始流计分。P6 对流特征施加乘性缩放、偏置和噪声，同时扩图或随机删边，共输入 {total6[0]:,} 条流，对 {total6[1]:,} 条保留的原始流计分。

评测种子固定为 2026，按协议编号每级增加 100，P5、P6 分别为 2526 和 2626。按现有 `apply_indep_bg_drift` 生成核对样本，正式计分由 `evaluate_with_indep_bg(..., indep_only=True)` 完成。旧版 P5、P6 没有进入此次评测。对 P0–P4，复用同一模型在第一阶段的逐图预测，先验证图和掩码哈希再由原函数重新计分。P5、P6 均重新前向。所有模型逐图核验输入、标签与计分掩码一致。{graph['exp10_matched']} 张图的端点、特征和节点数也与 Exp 10 记录的 Exp 9 回放输入逐一匹配。

[协议规模]({path}/protocol_audit.csv) · [逐图哈希]({path}/graph_audit.json) · [环境与代码校验值]({path}/environment.json)

## 附表 A　逐基准 Macro-F1

{individual}

## 附表 B　逐模型、种子和协议的原始 Macro-F1

点击种子可查看相应模型的原始 JSON。每份文件同时保留其余四项指标、评测随机种子与权重路径。

{all_metrics}

## 附表 C　权重检查清单

掩码依次对应 Flow、Phys、Rel、Topo。1 表示原训练配置启用。† 标记上述两个未参与推理的缓冲区缺失。完整相对路径与哈希见[权重清单]({path}/checkpoint_inventory.csv)，路由及校准参数见[加载记录]({path}/inventory.json)。

{listing}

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
"""
    mdfile=ROOT/"EXP12_ABLATION_INDEPBG_REPORT.md"
    mdfile.write_text(text,encoding="utf-8")
    (OUT/"table_iii_b.md").write_text("## Table III(b). Contribution of Individual Experts\n\n"+
        main_table(main)+"\n\nMacro-F1 · P0 / P1–P3 / P4 / P5_IndepBG / P6_IndepBG · 3 datasets × 3 seeds.\n",encoding="utf-8")


if __name__=="__main__":
    render()
