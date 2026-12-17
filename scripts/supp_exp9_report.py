"""Build the handover report from the checked tables, metadata and replay records."""
import csv
from collections import Counter
from decimal import Decimal
from statistics import mean

from exp9_common import BASE, DATASETS, OUT, PROTOS, ROOT, SEEDS, SUPP, check, read
from supp_exp9_summarize import md, fmt


def interpretation(rows, checks):
    sense, res = "SENSE-MoE", "ResMLP_AllFeats"

    def avg(m, pp=PROTOS, ds=None, k="macro_f1"):
        return mean(Decimal(r[k]) for r in rows if r["Method"] == m and r["Protocol"] in pp
                    and (ds is None or r["Dataset"] == ds))

    def gap(m, pp=PROTOS):
        return fmt(avg(sense, pp) - avg(m, pp))

    def pair(d, pp=PROTOS):
        return " 对 ".join(fmt(avg(m, pp, d)) for m in (sense, res))

    # Only illustrate the source of historical rounding discrepancies. Never used in A/B/C.
    old1 = read(SUPP / "exp1_audit" / "indepbg_5ds_3seed.json")
    old_cross = fmt(mean(Decimal(str(old1["ton_iot_crossday"][f"seed{s}"]["SENSE_MoE"]
                                     ["SUMMARY"]["Overall_indep_macro_f1"])) for s in SEEDS))
    old_ton = fmt(mean(Decimal(str(read(SUPP / "exp5_fairness" / f"exp5_ton_iot_seed{s}.json")
                                   [res]["SUMMARY"]["Overall_indep_macro_f1"])) for s in SEEDS))
    check(len(rows) == 1008 and all(a["match"] for a in checks["references"].values()), "Check references")
    conclusion = f"""**可用于论文 Table I 的统一三种子主表。** 已补齐 {checks['new_independent']} 条独立背景评测。8 个方法 × 6 个基准 × 3 个种子 × 7 个协议共有 {len(rows):,} 条记录，未发现缺项、重复项、旧版 BoT-IoT 结果或旧 P5/P6 混入。四个参照方法的八个核对值均一致。

SENSE-MoE 的 Overall Macro-F1 为 **{fmt(avg(sense))}**，Overall ACC 为 **{fmt(avg(sense, k='acc'))}**，两项均居首。Unseen Drift Macro-F1 为 **{fmt(avg(sense, PROTOS[4:]))}**，低于 ResMLP_AllFeats 的 **{fmt(avg(res, PROTOS[4:]))}**。建议表注写清传统基线在五个基准上按原配方重新训练，历史图模型分数未逐项复现。引用时应整体采用本表，避免和历史五种子表拼接。"""
    analysis = f"""**总体优势。** SENSE-MoE 的 Overall Macro-F1 比三个传统基线中总体最高的 E_GraphSAGE 高 {gap(BASE[1])}，比 MalMoE、MalMoE_ParamMatched 和 GraphMETRO_Aligned 分别高 {gap('MalMoE')}、{gap('MalMoE_ParamMatched')} 和 {gap('GraphMETRO_Aligned')}。相比 ResMLP_AllFeats，Overall 高 {gap(res)}。差值在汇总值取整前计算。原补充报告 Exp 5 的配对检验未支持相对 ResMLP 的显著优势，本表仅描述均值排名。

**漂移表现。** SENSE-MoE 在 P0–P4 均值领先。P5 的最高值属于 NetBeacon_RF（{fmt(avg(BASE[0], PROTOS[5:6]))}）。该模型按单边特征分类，P5 不改原始边特征，新增背景边不计分，因而其 P5 与 P0 一致。SENSE-MoE 在 P5 上领先 ResMLP {gap(res, PROTOS[5:6])}，在 P6 上落后 {fmt(avg(res, PROTOS[6:])-avg(sense, PROTOS[6:]))}，最终 Unseen 均值落后 {fmt(avg(res, PROTOS[4:])-avg(sense, PROTOS[4:]))}。

**基准差异。** SENSE-MoE 在 bot_iot_strict 和 cic_infiltration 的 Overall 居首。与 ResMLP 相比，ton_iot 的 Overall 优势较大（{pair('ton_iot')}）。ton_iot_crossday 则出现反向差异，尤其是 P6（{pair('ton_iot_crossday', PROTOS[6:])}）。这些结果支持报告总体优势及跨日复合漂移的局限，不支持声称所有未见漂移均领先。

**末位差异。** 旧报告部分逐基准值采用先取整各次 SUMMARY 再平均的方式。例如 ResMLP 的 ton_iot Overall 在旧表为 {old_ton}，本表由 21 条协议记录直接平均，得到 {fmt(avg(res, ds='ton_iot'))}。SENSE-MoE 的 ton_iot_crossday 同理，旧表为 {old_cross}，本表为 {fmt(avg(sense, ds='ton_iot_crossday'))}。按原始协议值统一计算可避免二次舍入。"""
    return conclusion, analysis


def main():
    checks = read(OUT / "checks.json")
    audit = read(OUT / "data_audit.json")
    env = read(OUT / "environment.json")
    tables = (OUT / "tables.md").read_text(encoding="utf-8")
    tables = tables[tables.index("## Table A"):]
    principal, extra = tables.split("## Exp 9　", 1)
    with (OUT / "checkpoint_replay.csv").open(newline="") as f:
        replay = list(csv.DictReader(f))
    with (OUT / "all_protocols.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
        origins = Counter(r["File"].split("/")[2] for r in rows)
    conclusion, analysis = interpretation(rows, checks)
    counts = []
    for d in DATASETS:
        info = audit[d]
        edges = info["total_and_evaluated"]
        counts.append([d, " / ".join(f'{info["flows"][k]:,}' for k in ("train", "val", "test")),
                       f'{info["val_benign"]:,}', f'{info["bg_size"]:,}',
                       *[" / ".join(f"{x:,}" for x in edges[p]) for p in PROTOS[5:]]])
    consistency = []
    for m in BASE:
        for k in ("macro_f1", "acc"):
            stat = checks["comparison"][m][k]
            worst = "—" if stat["exact"] == stat["n"] else (
                " · ".join(map(str, stat["worst"])) + f' ({stat["old"]} → {stat["new"]})')
            consistency.append([m, k, f'{stat["exact"]}/{stat["n"]}', stat["mean_old"],
                                stat["mean_new"], stat["mae"], stat["max_abs"], worst])
    refs = [[m, " / ".join(a["reference"]), " / ".join(a["calculated"]),
             "一致" if a["match"] else "有差异"] for m, a in checks["references"].items()]
    replay_stats = []
    for k in ("macro_f1", "acc", "mal_f1", "roc_auc", "pr_auc"):
        absolute = [abs(float(row[k + "_delta"])) for row in replay]
        replay_stats.append([k, f"{absolute.count(0)}/{len(absolute)}", f"{max(absolute):.4f}"])
    rf = checks["comparison"][BASE[0]]
    text = f"""# Exp 9　SENSE-MoE 传统基线独立背景评测

2026-12-17 · 论文 Table I 数据交接 · 基准提交 `{env['git_head'][:7]}`

## 结论与使用范围

{conclusion}

## 一、接管与实验来源

原仓库为 `{env['source']}`，分支 `main`，接管时工作区干净。已审阅 README、研究报告、补充实验报告、决定性对照报告和真实时序报告，以及原训练、评测、汇总代码。Exp 8 使用 UGR’16 和 LITNET-2020，未纳入本表。原主实验的五种子、旧 BoT-IoT 和旧背景协议汇总也未纳入。

实验在 `{env['working']}` 独立完成。现有六份 NPZ 通过 `data/processed` 下的链接读取，未重新下载、预处理或划分。沿用 Conda 环境 `{env['conda_env']}`，Python {env['python']}、PyTorch {env['packages']['torch']}、CUDA 运行时 11.8、NumPy {env['packages']['numpy']}、scikit-learn {env['packages']['scikit-learn']}、SciPy {env['packages']['scipy']}。服务器有 4 张 RTX A6000，驱动 595.84，神经网络任务分配在 GPU 0、1，随机森林使用原配置的 16 个 CPU 工作线程。

在原仓库的 {sum(env['weights_by_folder'].values())} 份 .pt 文件及其他训练产物中，未找到五个待补基准上这三种基线的可用权重与校准参数。历史基线脚本只写指标。因此每个方法、基准、训练种子组合训练一次，共 45 次。新模型、校准参数、输入与代码哈希均已保存。没有重训 SENSE-MoE、MalMoE 或其他对照模型。

| 数据来源 | 采用范围 | 协议记录数 |
| :--- | :--- | ---: |
| Exp 1 | 六基准 MalMoE，另含 bot_iot_strict 的 3 个传统基线 | {origins['exp1_audit']} |
| Exp 5 | MalMoE_ParamMatched、GraphMETRO_Aligned、ResMLP_AllFeats | {origins['exp5_fairness']} |
| Exp 7 | 固定专家的 SENSE_Router，表中记作 SENSE-MoE | {origins['exp7_decisive_routing']} |
| Exp 9 | 另外五个基准的 3 个传统基线，每次训练提供完整七协议 | {origins['exp9_complete_baselines']} |

Exp 1 的严格版 BoT-IoT 已有 9 组完整传统基线，直接复用 63 条协议记录。Exp 1 与 Exp 7 的 SENSE-MoE 逐项交叉核对，126 条协议记录的五个指标均相同。所有来源按单个模型实例取齐七协议，仅用旧基线 JSON 核对 P0–P4。

## 二、评测口径

- 使用 42 维特征及原始时间窗口。只在训练集拟合标准化统计量，沿用原载入器的裁剪。未改变按攻击类别划分的基准，也未将所有基准概括为全局严格时序。
- NetBeacon_RF 保留 100 棵树、最大深度 20、最小叶子 5、训练样本上限 150,000。E_GraphSAGE 保留 35 个 epoch，按原验证集三协议得分选模。NetVigil_Unsup 保留 20 个 epoch，仅对训练良性边计算重构损失，用干净验证集上第 5 至 98 百分位的 40 个候选阈值校准。未用测试集调参或选模。
- 训练种子为 42、100、202。评测按协议从 2026 起分别加 0、100、200、300、400、500、600。P5_IndepBG 使用 2526，P6_IndepBG 使用 2626。每协议在全部窗口间顺序使用同一随机数发生器。
- 原始 `evaluate_with_indep_bg` 默认还运行旧 P5/P6。Exp 9 调用时显式传入新增的可选参数 `indep_only=True`，跳过两项及依赖它们的历史摘要。原始函数的默认行为、漂移生成、模型、掩码和 `compute_metrics` 均保留。未改写历史实验结果。
- 每协议拼接所有窗口经 `eval_mask` 筛选后的边，再计算 Macro-F1 与 ACC。先按每个协议原始 JSON 的四位小数读取，计算过程不使用已取整的 SUMMARY。Seen 取 P1–P3，Unseen 取 P4 和两项 IndepBG，Overall 等权平均七协议。六基准与三种子等权。表 C 在每个种子内部先平均协议，再计算三个种子的均值和样本标准差（分母 2）。表格最终保留四位小数，恰好居中时取偶。

### 背景池与掩码审计

{md(["基准", "训练 / 验证 / 测试流数", "验证良性", "入池", "P5 总边 / 计分边", "P6 总边 / 计分边"], counts)}

六个验证集均有至少 5,000 条良性流，未触发训练集补充。UNSW 按原种子 12345 无放回截取 50,000 条。对全部测试图固定特征、端点和随机数，翻转标签重建两个协议，特征、端点、节点数和评价掩码均未改变。该检查不参与计分。扩容仅评价原始边，P6 缩容仅评价保留下来的原始边。各次新评测记录的总边和计分边与独立重放一致。

## 三、历史一致性与可复现边界

{md(["方法", "指标", "逐项相同", "历史均值", "本次均值", "平均绝对差", "最大绝对差", "最大差异项（历史 → 本次）"], consistency, 2)}

每行比较 5 个基准 × 3 个种子 × P0–P4，共 75 项。随机森林的 ROC-AUC 和 PR-AUC 分别有 {75-rf['roc_auc']['exact']} 和 {75-rf['pr_auc']['exact']} 项不同，最大绝对差分别为 {rf['roc_auc']['max_abs']} 和 {rf['pr_auc']['max_abs']}。二者均未进入论文主表。

### 固定新权重，重放原评测器

{md(["指标", "与 Exp 9 相同", "最大绝对差"], replay_stats)}

用保存的 30 份神经网络权重及 NetVigil 原校准参数调用 `evaluate_predictor_on_suite`，仅重放 P0–P4。此次核验不训练、不选模、也不替换任何表内值。锁定提交 `9c99477` 至当前提交的基线、载入评测器和基线启动代码无变动。训练实现含 CUDA `index_add_`，当前环境未强制确定性算法。它可能影响训练轨迹，但历史权重、逐轮训练状态及当时的完整运行时快照缺失，无法唯一归因。不能把本次训练描述为逐项复现原神经网络实验。

### 既有方法核对

{md(["方法", "给定 Overall / Unseen", "重算 Overall / Unseen", "核对"], refs)}

## 四、论文性能表

表中除 Overall ACC 外均为 Macro-F1。表 C 以均值 ± 样本标准差列示。

{principal.strip()}

## 五、结果解读

{analysis}

## 六、复现与文件索引

下列命令在仓库根目录执行，需要原始六份预处理 NPZ 和实验环境。已完成的组合会先校验再跳过。若只有权重、没有指标，训练脚本会从本次权重恢复。重放需要另行提供对应的检查点。Git 仓库只包含评测记录，重建下方表格无需数据集或模型。

```bash
conda activate {env['conda_env']}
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
- `environment.json` 和 `*.sha256` 记录环境与文件校验值。`original_code.sha256` 对应实验开始前的提交 `{env['git_head'][:7]}`。服务器 `ckpts/` 保存 15 个森林与 30 个神经网络检查点。原始数据与检查点不参与本地汇总。

## 附录　{extra.strip()}
"""
    (ROOT / "EXP9_BASELINE_COMPLETION_REPORT.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
