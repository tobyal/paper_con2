"""Regenerate the Chinese report from Exp 11 tables. No data loading or inference."""
from supp_exp11_summarize import ROOT, OUT, STAGES, PEAK, rows, load, check


def table(head, values, left=1):
    def line(xs):
        return "| " + " | ".join(str(x) for x in xs) + " |"
    return "\n".join([line(head),line([":---"]*left+["---:"]*(len(head)-left)),*map(line,values)])


def fmt(value, n=2):
    return f"{float(value):,.{n}f}"


def report():
    a = load("efficiency_audit.json")
    check(a["verified"],"Run the summary first")
    c = a["capacity"]
    e = a["environment"]
    g, model, loadinfo = e["gpu"],e["model"],e["load"]
    mem = e["memory"]
    counts = a["raw_counts"]
    big = a["largest_graph"]
    slow = a["max_observation"]
    other = a["august_1_12_to_18_utc"]
    uniform = a["means_of_three_by_window"]
    data = rows("raw_timings.csv")
    summary = rows("efficiency_summary.csv")
    by_block = rows("efficiency_by_time_block.csv")
    by_rep = rows("efficiency_by_repeat.csv")
    all_times = {r["stage"]:r for r in summary}
    t = all_times["total"]
    peak = next(r for r in by_block if r["block"]==PEAK)
    p = all_times["preprocess"]
    inf = all_times["inference"]
    check(max(summary[:-1],key=lambda z:float(z["mean_ms"]))["stage"]=="preprocess","Recheck bottleneck")
    fraction = 100*float(p["cumulative_s"])/float(t["cumulative_s"])
    def timed(z):
        return [fmt(z[k]) for k in ("mean_ms","p95_ms","max_ms","cpu_peak_rss_mb","gpu_peak_allocated_mb")]
    main = table(["Processing Stage","Mean Time (ms)","P95 Time (ms)","Max Time (ms)",
                  "Peak CPU Memory (MB)","Peak GPU Memory (MB)"],
                 [[z["processing_stage"],*timed(z)] for z in summary])
    more = table(["阶段","中位数 ms","吞吐量 flows/s","平均耗时占比","新增显存 MB"],
                 [[z["processing_stage"],fmt(z["median_ms"]),fmt(z["flows_s"],0),
                   fmt(100*float(z["cumulative_s"])/float(t["cumulative_s"]))+"%",fmt(z["gpu_extra_mb"])] for z in summary])
    cap = table(["Metric","Result"],[
        ["Number of Test Graphs",c["windows"]],["Total Number of Flows",fmt(c["flows"],0)],
        ["Average Flows per Graph",fmt(c["flows"]/c["windows"])],
        ["Maximum Flows per Graph",fmt(c["max_flows"],0)],
        ["Overall Processing Throughput",fmt(t["flows_s"],0)+" flows/s"],
        ["Average Processing Time",fmt(t["mean_ms"])+" ms"],
        ["Median Processing Time",fmt(t["median_ms"])+" ms"],
        ["P95 Processing Time",fmt(t["p95_ms"])+" ms"],
        ["Maximum Processing Time",fmt(t["max_ms"])+" ms"],
        ["Processing Time of the Largest Graph",fmt(big["total_mean_ms"])+" ms（三轮均值）"],
        ["Windows Exceeding 30 Seconds",f"{c['windows_exceeding_30s']} / {c['windows']}（{c['exceeding_pct']:.2f}%）"],
        ["Mean / 30 s",fmt(c["mean_budget_pct"],3)+"%"],["P95 / 30 s",fmt(c["p95_budget_pct"],3)+"%"],
        ["Max / 30 s",fmt(c["max_budget_pct"],3)+"%"]])
    blocks = table(["UTC 时段","窗口","流量","平均 ms","P95 ms","最大 ms","flows/s","超时窗口"],
                   [[z["block"],z["windows"],fmt(z["flows"],0),fmt(z["total_mean_ms"]),fmt(z["total_p95_ms"]),
                     fmt(z["total_max_ms"]),fmt(z["total_flows_s"],0),z["windows_exceeding_30s"]] for z in by_block])
    repeat = table(["轮次","窗口","有效流数","累计秒","平均 ms","P95 ms","最大 ms","flows/s"],
                   [[z["repeat"],z["windows"],fmt(z["flows"],0),fmt(z["total_cumulative_s"]),fmt(z["total_mean_ms"]),
                     fmt(z["total_p95_ms"]),fmt(z["total_max_ms"]),fmt(z["total_flows_s"],0)] for z in by_rep])
    largest = table(["轮次","预处理 ms","建图 ms","推理 ms","总耗时 ms","占 30 秒"],
                    [[r["repeat"],*[fmt(int(r[s+"_ns"])/1e6) for s in STAGES],
                      fmt(int(r["total_ns"])/3e8,3)+"%"] for r in data if int(r["graph_id"])==big["graph_id"]])
    dates = [a["test_start"],a["test_end"]]
    status = "共享" if not g["idle"] or loadinfo["other_active"] else "空闲"
    labels = "全部在 30 秒内完成处理" if c["deadline_misses"]==0 else f"有 {c['deadline_misses']} 次处理超时"
    extras = [int(r["gpu_reserved_bytes"]) for r in data]
    times = [int(r["before_rss_bytes"]) for r in data]
    note = ("其他任务会影响 GPU 排队和同步时间。本结果反映该服务器上的共享负载，不能视为独占设备基准或最坏时延上界。"
            if status=="共享" else "进程采样不能排除采样间隔内的短时竞争。")
    path = "results/supplementary/exp11_ugr16_efficiency"
    diff = a.get("output_check")
    stability = ""
    if diff:
        stability = f"""### 非计时数值复核

正式计时中，三轮返回的概率数组逐字节完全相同的窗口数为 {a['repeat_identical_probability_hash_windows']} / 239。每轮重建的特征、端点和标签均逐字节相同。哈希无法量化概率差异，因此在计时结束后另行重建全部窗口，使用同一权重对每张图执行两次完整前向。两次都从主机图开始，重新计算专家表示和路由。这些复核不参与任何效率统计。

在 {diff['flows']:,} 条流的非计时复核中，概率绝对差均值为 {diff['mean_abs_diff']:.3g}，最大为 {diff['max_abs_diff']:.3g}。有 {diff['above_1e_minus_5']:,} 条的差值大于 0.00001，跨越 0.5 阈值的有 {diff['threshold_crossings']:,} 条。该复核只描述这两次前向，不能据此还原正式三轮间的逐流差值。详见[数值复核]({path}/output_check.csv)。
"""
    text = f"""# Exp 11　SENSE-MoE 在 UGR’16 真实网络流量上的处理效率

**结论**　从已采集的窗口 CSV 记录到 CPU 收到检测概率，精确版 SENSE-MoE 每秒处理 **{fmt(t['flows_s'],0)} 条有效流**。每图平均耗时 **{fmt(t['mean_ms'])} ms**，P95 为 **{fmt(t['p95_ms'])} ms**，最大为 **{fmt(t['max_ms'])} ms**。239 个窗口各回放三次，717 次观测{labels}。本次使用{status} RTX A6000。

## Table A　Processing Efficiency on UGR’16

{main}

{more}

流量预处理耗时最多，占总耗时的 **{fraction:.2f}%**。该阶段包含 CSV 解析、筛选、去重、特征提取和标准化，未再对单个算子做耗时归因。模型推理均值 {fmt(inf['mean_ms'])} ms，已包含双向传输。总耗时由外层计时器独立测量，三段与总耗时的差值最大为 {a['max_timer_gap_ns']/1000:.3f} 微秒。各阶段的 P95 和峰值可来自不同窗口，不能相加。

内存采用十进制 MB。CPU 列为回放进程的 RSS 采样峰值，包含解释器、运行库、当前原始字节和分配器保留的内存。外部进程读取 `/proc/PID/statm`，共 {mem['samples']:,} 次，采样间隔中位数 {mem['median_interval_us']/1000:.3f} ms，最大间隔 {mem['max_interval_us']/1000:.3f} ms，可能漏掉瞬时峰值。首次计时前进程 RSS 为 {times[0]/1e6:.2f} MB。GPU 列采用各次重置后的 PyTorch 已分配显存峰值，含模型及常驻工作区，不含其他进程、驱动上下文和未使用缓存。预处理和建图只用 CPU，显存列为常驻量，新增均为 0。全程 CUDA 分配器的最大保留量另计为 {max(extras)/1e6:.2f} MB。CPU 与 GPU 内存分列。

## Table B　Processing Capacity under Real-world Traffic

{cap}

表中只计一次测试集规模。时间分布汇总三轮全部 717 次观测，P95 使用线性插值。每次均从原始记录重新计算。吞吐量按三轮累计 {c['flows']*3:,} 条有效流除以累计 {float(t['cumulative_s']):.6f} 秒计算。按清洗前 CSV 行数计为 {fmt(c['raw_rows_per_s'],0)} 行/秒。各阶段吞吐量的分子统一为最终有效流数。

只要有一轮超过 30 秒就将该窗口计为超时。单次超时 {c['deadline_misses']} / 717。另按每个窗口的三轮平均耗时统计，239 个均值的 P95 为 {uniform['p95_ms']:.2f} ms，最大为 {uniform['max_ms']:.2f} ms。预算来自 30 秒图窗口，15 分钟仅为采样间隔。该设计验证已采集窗口的处理能力，没有覆盖持续在线采集、积压、突发并发或生产环境服务保证。

### 分轮复核

{repeat}

## 高峰时段与最大图

按 Exp 8 的 UTC 自然日半天划分，H00-11 表示 [00:00, 12:00)，H12-23 表示 [12:00, 次日 00:00)。每个时段使用其全部观测。

{blocks}

8 月 1 日后半天共 {peak['windows']} 张图、{fmt(peak['flows'],0)} 条流。平均 {fmt(peak['total_mean_ms'])} ms，P95 为 {fmt(peak['total_p95_ms'])} ms，最大 {fmt(peak['total_max_ms'])} ms，占 30 秒预算的 {fmt(peak['max_budget_pct'],3)}%，超时窗口为 {peak['windows_exceeding_30s']}。单独查看当日 [12:00, 18:00) 的 {other['windows']} 张图，平均 {other['mean_ms']:.2f} ms，P95 为 {other['p95_ms']:.2f} ms，最大 {other['max_ms']:.2f} ms，吞吐量为 {other['flows_s']:,.0f} flows/s。

**最大流量窗口**　{big['start_utc']} UTC，图 {big['graph_id']}，{big['flows']:,} 条流、{big['nodes']:,} 个节点。三轮平均 {big['total_mean_ms']:.2f} ms，最慢 {big['total_max_ms']:.2f} ms。

{largest}

全测试集最慢的一次观测来自图 {slow['graph_id']}（{slow['start_utc']} UTC，第 {slow['repeat']} 轮，{slow['flows']:,} 条流）。该次仍保留在全部统计中。

## 数据、模型与计时边界

- **数据来源**　沿用 Exp 8 测试划分。窗口起点从 {dates[0]} 至 {dates[1]} UTC，每 15 分钟取前 30 秒。跨周归档交界处 2016-08-01 00:00:00 为空，240 个理论时隙中共 239 个有效窗口。未补齐空窗、改变顺序、施加漂移或抽样。
- **核验**　两份原始归档 SHA-256 与 Exp 8 记录逐一相符。共读入 {counts['raw_rows']:,} 行，排除 {counts['excluded']:,} 行不确定标签、{counts['invalid']:,} 行无效时间、{counts['duplicates']:,} 行重复记录，留下 {c['flows']:,} 条。预检和三轮回放逐图核对端点、节点数、特征、标签和顺序。输出概率总数和取值范围均通过检查。标签用于复现历史队列筛选和校验，模型仅接收端点编号、特征和节点数。筛选过程依赖数据集标注，线上系统若没有这些标注，输入规模可能不同。
- **权重**　`{model['checkpoint']}`，seed {model['seed']}，SHA-256 为 `{model['sha256']}`。严格匹配 {model['state_tensors']} 个状态张量和 {model['parameters']:,} 个参数。四路专家输入维度为 {', '.join(map(str,model['dims']))}，温度依次为 {', '.join(fmt(z,5) for z in model['temperatures'])}。按检查点直接使用训练参考统计量、先验和路由参数。未调用 Exp 8 训练入口，未拟合任何参数。只运行精确版 SENSE-MoE。
- **环境**　{e['cpu']}，{g['name']}（GPU {g['gpu']}），驱动 {g['driver']}。Python {e['python']}，PyTorch {e['torch']}，CUDA {e['cuda']}，NumPy {e['numpy']}，pandas {e['pandas']}。PyTorch CPU 线程数 {e['threads']}。FP32 Eager、关闭 TF32、`eval()` 和 `torch.inference_mode()`。原仓库提交 `{e['git'][:12]}`。
- **负载**　每张卡在计时前采样 21 次，按可用显存至少 4 GiB 且平均利用率最低选择一张卡，固定三轮。所选卡起始平均利用率 {g['mean_util_pct']:.2f}%。预热后每秒采样 GPU 进程，{loadinfo['samples']} 次采样中有 {loadinfo['other_active']} 次观察到外部计算进程 SM 活跃。{note}
- **时间范围**　正式回放从 {e['start_utc']} 至 {e['end_utc']}。提前把归档拆成各窗口的原始 CSV，计时前只读取当前窗口的字节。排除记录到达等待、历史归档扫描、文件读取、模型加载、CUDA 初始化、前 20 个窗口预热、哈希核验和结果写盘。CPU 各段和外层总计时均使用 `perf_counter_ns()`。只保留正常处理所需的窗口内数据，不复用已算好的输入或专家结果。

1. **流量预处理**　开始于 CSV 字节的解析，按原有标签规则筛选，校验时间，以秒级时间、两端 IP、端口、协议、包数与字节数的元组去重，使用 Exp 8 的 `extract_features_np` 提取 22 维特征。执行 signed log1p、用 NPZ 原有 `scaler_mean` 和 `scaler_std` 标准化并裁剪至 [−10, 10]。
2. **图构建**　按顺序拼接源、目的 IP，使用 `pd.factorize(sort=False)` 编号。构建有向边、节点数、特征数组和 FlowGraph。保留合法平行边。
3. **模型推理**　计时前清空待执行 CUDA 工作。从主机传入端点和特征，计算四种专家表示、精确拓扑、四路前向、漂移证据、置信度、校准与自适应融合，直至所有概率返回 CPU 并完成 CUDA 同步。未缓存方法专属计算。

{stability}
## 与 Seed 及论文 Table V 的对应关系

MalMoE 原文 Efficiency Evaluation 在 MAWI 的 6,268,116 条流上报告建图与图处理，包含 IP 编号和分批推理。本次测量覆盖这两个阶段，并把解析、筛选、去重和 22 维标准化单列，给出原始窗口到主机概率的总时间。两项实验的数据集、分批方式、设备负载和计时起点不同，无法据此计算跨论文加速比。没有复跑 Seed 或其他对照模型。

建议 IV-F 的 **Table V 采用 Table A 的四行**。表注列明 239 个采样窗口、{c['flows']:,} 条流、三轮串行、{status} A6000，以及总体吞吐量和超时数。容量分析优先列出最大窗口、8 月 1 日高峰时段和最慢单次相对 30 秒预算的占比。完整分轮和分时段数据可保留在补充材料。

## 复核与文件

[Table V 建议表]({path}/table_v.csv) · [Table B 容量数据]({path}/processing_capacity.csv)

[阶段汇总]({path}/efficiency_summary.csv) · [逐窗口]({path}/efficiency_per_window.csv) · [分时段]({path}/efficiency_by_time_block.csv) · [分轮]({path}/efficiency_by_repeat.csv) · [原始计时]({path}/raw_timings.csv) · [GPU 采样]({path}/gpu_load.csv) · [审计]({path}/efficiency_audit.json)

在项目根目录运行以下命令，可从原始计时重建全部统计表和本报告，无需模型或 GPU。

```bash
python scripts/supp_exp11_summarize.py
python scripts/supp_exp11_report.py
python scripts/supp_exp11_verify.py
```

从头重新测量需要原始归档、NPZ、Exp 8 元数据、原检查点及对应服务器环境。请在没有历史 Exp 11 输出的独立项目副本下执行，避免覆盖记录。默认只使用空闲卡。本次运行在选卡时允许共享，复现该条件可在最后一行加 `--allow-shared`。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=$(mktemp -d)
O=results/supplementary/exp11_ugr16_efficiency
bash scripts/supp_exp11_extract.sh "$W/csv"
python scripts/supp_exp11_ugr16_efficiency.py reference
sha256sum data/raw/realworld/ugr16/{{august_week1,july_week5}}_csv.tar.gz data/processed/ugr16_realworld.npz > "$O/source_hashes.sha256"
python scripts/supp_exp11_ugr16_efficiency.py validate --raw-dir "$W/csv"
python scripts/supp_exp11_ugr16_efficiency.py measure --raw-dir "$W/csv"
python scripts/supp_exp11_check_outputs.py "$W/csv"
```
"""
    (ROOT/"EXP11_UGR16_EFFICIENCY_REPORT.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
    report()
