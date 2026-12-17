# Exp 11　SENSE-MoE 在 UGR’16 真实网络流量上的处理效率

**结论**　从已采集的窗口 CSV 记录到 CPU 收到检测概率，精确版 SENSE-MoE 每秒处理 **137,432 条有效流**。每图平均耗时 **304.07 ms**，P95 为 **407.80 ms**，最大为 **1,123.71 ms**。239 个窗口各回放三次，717 次观测全部在 30 秒内完成处理。本次使用共享 RTX A6000。

## Table A　Processing Efficiency on UGR’16

| Processing Stage | Mean Time (ms) | P95 Time (ms) | Max Time (ms) | Peak CPU Memory (MB) | Peak GPU Memory (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Flow Preprocessing | 249.18 | 347.26 | 1,036.32 | 1,204.79 | 9.23 |
| Graph Construction | 7.25 | 10.70 | 30.18 | 1,173.84 | 9.23 |
| Model Inference | 47.63 | 73.18 | 124.28 | 1,080.67 | 492.19 |
| Total | 304.07 | 407.80 | 1,123.71 | 1,204.79 | 492.19 |

| 阶段 | 中位数 ms | 吞吐量 flows/s | 平均耗时占比 | 新增显存 MB |
| :--- | ---: | ---: | ---: | ---: |
| Flow Preprocessing | 233.96 | 167,703 | 81.95% | 0.00 |
| Graph Construction | 6.71 | 5,760,964 | 2.39% | 0.00 |
| Model Inference | 60.48 | 877,363 | 15.66% | 482.96 |
| Total | 289.78 | 137,432 | 100.00% | 482.96 |

流量预处理耗时最多，占总耗时的 **81.95%**。该阶段包含 CSV 解析、筛选、去重、特征提取和标准化，未再对单个算子做耗时归因。模型推理均值 47.63 ms，已包含双向传输。总耗时由外层计时器独立测量，三段与总耗时的差值最大为 1.593 微秒。各阶段的 P95 和峰值可来自不同窗口，不能相加。

内存采用十进制 MB。CPU 列为回放进程的 RSS 采样峰值，包含解释器、运行库、当前原始字节和分配器保留的内存。外部进程读取 `/proc/PID/statm`，共 399,864 次，采样间隔中位数 0.569 ms，最大间隔 9.237 ms，可能漏掉瞬时峰值。首次计时前进程 RSS 为 1015.44 MB。GPU 列采用各次重置后的 PyTorch 已分配显存峰值，含模型及常驻工作区，不含其他进程、驱动上下文和未使用缓存。预处理和建图只用 CPU，显存列为常驻量，新增均为 0。全程 CUDA 分配器的最大保留量另计为 1033.90 MB。CPU 与 GPU 内存分列。

## Table B　Processing Capacity under Real-world Traffic

| Metric | Result |
| :--- | ---: |
| Number of Test Graphs | 239 |
| Total Number of Flows | 9,987,507 |
| Average Flows per Graph | 41,788.73 |
| Maximum Flows per Graph | 178,842 |
| Overall Processing Throughput | 137,432 flows/s |
| Average Processing Time | 304.07 ms |
| Median Processing Time | 289.78 ms |
| P95 Processing Time | 407.80 ms |
| Maximum Processing Time | 1,123.71 ms |
| Processing Time of the Largest Graph | 1,103.92 ms（三轮均值） |
| Windows Exceeding 30 Seconds | 0 / 239（0.00%） |
| Mean / 30 s | 1.014% |
| P95 / 30 s | 1.359% |
| Max / 30 s | 3.746% |

表中只计一次测试集规模。时间分布汇总三轮全部 717 次观测，P95 使用线性插值。每次均从原始记录重新计算。吞吐量按三轮累计 29,962,521 条有效流除以累计 218.016408 秒计算。按清洗前 CSV 行数计为 137,800 行/秒。各阶段吞吐量的分子统一为最终有效流数。

只要有一轮超过 30 秒就将该窗口计为超时。单次超时 0 / 717。另按每个窗口的三轮平均耗时统计，239 个均值的 P95 为 391.53 ms，最大为 1103.92 ms。预算来自 30 秒图窗口，15 分钟仅为采样间隔。该设计验证已采集窗口的处理能力，没有覆盖持续在线采集、积压、突发并发或生产环境服务保证。

### 分轮复核

| 轮次 | 窗口 | 有效流数 | 累计秒 | 平均 ms | P95 ms | 最大 ms | flows/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 239 | 9,987,507 | 72.01 | 301.30 | 410.93 | 1,123.71 | 138,693 |
| 2 | 239 | 9,987,507 | 72.48 | 303.27 | 403.84 | 1,070.81 | 137,795 |
| 3 | 239 | 9,987,507 | 73.52 | 307.63 | 404.97 | 1,117.25 | 135,840 |

## 高峰时段与最大图

按 Exp 8 的 UTC 自然日半天划分，H00-11 表示 [00:00, 12:00)，H12-23 表示 [12:00, 次日 00:00)。每个时段使用其全部观测。

| UTC 时段 | 窗口 | 流量 | 平均 ms | P95 ms | 最大 ms | flows/s | 超时窗口 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2016-07-31_H00-11 | 48 | 1,741,881 | 266.85 | 328.67 | 493.54 | 135,989 | 0 |
| 2016-07-31_H12-23 | 48 | 1,923,716 | 290.92 | 356.01 | 441.23 | 137,763 | 0 |
| 2016-08-01_H00-11 | 47 | 1,803,844 | 281.40 | 375.86 | 422.66 | 136,387 | 0 |
| 2016-08-01_H12-23 | 48 | 2,506,930 | 372.21 | 476.07 | 1,123.71 | 140,318 | 0 |
| 2016-08-02_H00-11 | 48 | 2,011,136 | 308.48 | 404.60 | 475.41 | 135,821 | 0 |

8 月 1 日后半天共 48 张图、2,506,930 条流。平均 372.21 ms，P95 为 476.07 ms，最大 1,123.71 ms，占 30 秒预算的 3.746%，超时窗口为 0。单独查看当日 [12:00, 18:00) 的 24 张图，平均 400.88 ms，P95 为 591.57 ms，最大 1123.71 ms，吞吐量为 142,062 flows/s。

**最大流量窗口**　2016-08-01 14:15:00 UTC，图 440，178,842 条流、12,839 个节点。三轮平均 1103.92 ms，最慢 1123.71 ms。

| 轮次 | 预处理 ms | 建图 ms | 推理 ms | 总耗时 ms | 占 30 秒 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 979.11 | 26.36 | 118.25 | 1,123.71 | 3.746% |
| 2 | 919.90 | 26.62 | 124.28 | 1,070.81 | 3.569% |
| 3 | 1,036.32 | 30.18 | 50.75 | 1,117.25 | 3.724% |

全测试集最慢的一次观测来自图 440（2016-08-01 14:15:00 UTC，第 1 轮，178,842 条流）。该次仍保留在全部统计中。

## 数据、模型与计时边界

- **数据来源**　沿用 Exp 8 测试划分。窗口起点从 2016-07-31 00:00:00 至 2016-08-02 11:45:00 UTC，每 15 分钟取前 30 秒。跨周归档交界处 2016-08-01 00:00:00 为空，240 个理论时隙中共 239 个有效窗口。未补齐空窗、改变顺序、施加漂移或抽样。
- **核验**　两份原始归档 SHA-256 与 Exp 8 记录逐一相符。共读入 10,014,250 行，排除 22,288 行不确定标签、0 行无效时间、4,455 行重复记录，留下 9,987,507 条。预检和三轮回放逐图核对端点、节点数、特征、标签和顺序。输出概率总数和取值范围均通过检查。标签用于复现历史队列筛选和校验，模型仅接收端点编号、特征和节点数。筛选过程依赖数据集标注，线上系统若没有这些标注，输入规模可能不同。
- **权重**　`results/supplementary/exp8_realworld_temporal/ckpts/ugr16_realworld_s42_sense.pt`，seed 42，SHA-256 为 `48f4bf1e4f56d7d9a75ce76bcc73d0eba726a390842496c3b8820dd21e23d6b9`。严格匹配 90 个状态张量和 171,533 个参数。四路专家输入维度为 22, 110, 110, 30，温度依次为 0.82704, 0.97146, 1.15250, 0.70505。按检查点直接使用训练参考统计量、先验和路由参数。未调用 Exp 8 训练入口，未拟合任何参数。只运行精确版 SENSE-MoE。
- **环境**　Intel(R) Xeon(R) Platinum 8352V CPU @ 2.10GHz，NVIDIA RTX A6000（GPU 2），驱动 595.84。Python 3.10.17，PyTorch 2.3.1+cu118，CUDA 11.8，NumPy 2.2.6，pandas 2.2.3。PyTorch CPU 线程数 1。FP32 Eager、关闭 TF32、`eval()` 和 `torch.inference_mode()`。原仓库提交 `33513950c369`。
- **负载**　每张卡在计时前采样 21 次，按可用显存至少 4 GiB 且平均利用率最低选择一张卡，固定三轮。所选卡起始平均利用率 95.10%。预热后每秒采样 GPU 进程，213 次采样中有 213 次观察到外部计算进程 SM 活跃。其他任务会影响 GPU 排队和同步时间。本结果反映该服务器上的共享负载，不能视为独占设备基准或最坏时延上界。
- **时间范围**　正式回放从 2026-12-17T15:55:12.756038+00:00 至 2026-12-17T15:58:59.070021+00:00。提前把归档拆成各窗口的原始 CSV，计时前只读取当前窗口的字节。排除记录到达等待、历史归档扫描、文件读取、模型加载、CUDA 初始化、前 20 个窗口预热、哈希核验和结果写盘。CPU 各段和外层总计时均使用 `perf_counter_ns()`。只保留正常处理所需的窗口内数据，不复用已算好的输入或专家结果。

1. **流量预处理**　开始于 CSV 字节的解析，按原有标签规则筛选，校验时间，以秒级时间、两端 IP、端口、协议、包数与字节数的元组去重，使用 Exp 8 的 `extract_features_np` 提取 22 维特征。执行 signed log1p、用 NPZ 原有 `scaler_mean` 和 `scaler_std` 标准化并裁剪至 [−10, 10]。
2. **图构建**　按顺序拼接源、目的 IP，使用 `pd.factorize(sort=False)` 编号。构建有向边、节点数、特征数组和 FlowGraph。保留合法平行边。
3. **模型推理**　计时前清空待执行 CUDA 工作。从主机传入端点和特征，计算四种专家表示、精确拓扑、四路前向、漂移证据、置信度、校准与自适应融合，直至所有概率返回 CPU 并完成 CUDA 同步。未缓存方法专属计算。

### 非计时数值复核

正式计时中，三轮返回的概率数组逐字节完全相同的窗口数为 0 / 239。每轮重建的特征、端点和标签均逐字节相同。哈希无法量化概率差异，因此在计时结束后另行重建全部窗口，使用同一权重对每张图执行两次完整前向。两次都从主机图开始，重新计算专家表示和路由。这些复核不参与任何效率统计。

在 9,987,507 条流的非计时复核中，概率绝对差均值为 2.7e-10，最大为 8.49e-07。有 0 条的差值大于 0.00001，跨越 0.5 阈值的有 0 条。该复核只描述这两次前向，不能据此还原正式三轮间的逐流差值。详见[数值复核](results/supplementary/exp11_ugr16_efficiency/output_check.csv)。

## 与 Seed 及论文 Table V 的对应关系

MalMoE 原文 Efficiency Evaluation 在 MAWI 的 6,268,116 条流上报告建图与图处理，包含 IP 编号和分批推理。本次测量覆盖这两个阶段，并把解析、筛选、去重和 22 维标准化单列，给出原始窗口到主机概率的总时间。两项实验的数据集、分批方式、设备负载和计时起点不同，无法据此计算跨论文加速比。没有复跑 Seed 或其他对照模型。

建议 IV-F 的 **Table V 采用 Table A 的四行**。表注列明 239 个采样窗口、9,987,507 条流、三轮串行、共享 A6000，以及总体吞吐量和超时数。容量分析优先列出最大窗口、8 月 1 日高峰时段和最慢单次相对 30 秒预算的占比。完整分轮和分时段数据可保留在补充材料。

## 复核与文件

[Table V 建议表](results/supplementary/exp11_ugr16_efficiency/table_v.csv) · [Table B 容量数据](results/supplementary/exp11_ugr16_efficiency/processing_capacity.csv)

[阶段汇总](results/supplementary/exp11_ugr16_efficiency/efficiency_summary.csv) · [逐窗口](results/supplementary/exp11_ugr16_efficiency/efficiency_per_window.csv) · [分时段](results/supplementary/exp11_ugr16_efficiency/efficiency_by_time_block.csv) · [分轮](results/supplementary/exp11_ugr16_efficiency/efficiency_by_repeat.csv) · [原始计时](results/supplementary/exp11_ugr16_efficiency/raw_timings.csv) · [GPU 采样](results/supplementary/exp11_ugr16_efficiency/gpu_load.csv) · [审计](results/supplementary/exp11_ugr16_efficiency/efficiency_audit.json)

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
sha256sum data/raw/realworld/ugr16/{august_week1,july_week5}_csv.tar.gz data/processed/ugr16_realworld.npz > "$O/source_hashes.sha256"
python scripts/supp_exp11_ugr16_efficiency.py validate --raw-dir "$W/csv"
python scripts/supp_exp11_ugr16_efficiency.py measure --raw-dir "$W/csv"
python scripts/supp_exp11_check_outputs.py "$W/csv"
```
