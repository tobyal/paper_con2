"""Generate the Chinese Exp 10 report without any inference or training."""
from statistics import median
from exp10_common import (OUT,ROOT,PROTOS,METHODS,DATASETS,SENSE,MAL,MATCH,METRO,RES,
                          RF,TYPES,read,rows,check)

SCALES=("5000","50000","200000")
P0,P5,P6=PROTOS[0],PROTOS[5],PROTOS[6]


def table(head,body,n=1):
    def line(row):
        return "| "+" | ".join(map(str,row))+" |"
    return "\n".join([line(head),line([":---"]*n+["---:"]*(len(head)-n)),*map(line,body)])


def num(v,places=2):
    return f"{float(v):.{places}f}" if v!="" else "—"


def fmt(r,cols):
    return [num(r[k]) for k in cols.split()]


def report():
    def tag(m):
        return m+(" †" if TYPES[m]=="architecture-only" else "")

    def get(name):
        return rows(OUT/(name+".csv"))
    audit=read(OUT/"efficiency_audit.json")
    overall={(r["method"],r["flows"]):r for r in get("overall_efficiency")}
    a={m:overall[m,"50000"] for m in METHODS}
    p={(r["method"],r["protocol"],r["scope"]):r for r in get("efficiency_by_protocol")}
    route={(r["scope"],r["protocol"]):r for r in get("routing_overhead")}
    devices=rows(OUT/"shared_four_gpu"/"efficiency_by_device.csv")
    shared=rows(OUT/"shared_four_gpu"/"load_summary.csv")
    sampled=get("load_summary")[0]
    shared_overall=rows(OUT/"shared_four_gpu"/"table_v.csv")
    shift=table(["方法","单卡主机 ms","共享主机 ms","单卡 GPU ms","共享 GPU ms"],[[tag(x["method"]),num(a[x["method"]]["host_mean_ms"]),num(x["host_mean_ms"]),num(a[x["method"]]["gpu_mean_ms"]),num(x["gpu_mean_ms"])] for x in shared_overall])
    fast=get("fast_comparison")
    exp6=get("exp6_comparison")
    weights=audit["gpu_workers"]["single0"]["weights"]
    g=weights[SENSE]
    nv=weights["NetVigil_Unsup"]["calibration"]
    def ratio(m,col):
        return float(a[SENSE][col])/float(a[m][col])
    def gain(m):
        return 100*(float(a[SENSE]["exp9_macro_f1"])-float(a[m]["exp9_macro_f1"]))
    def gpu_range(m):
        x=[float(r["mean_ms"]) for r in devices if r["protocol"]=="50000" and r["method"]==m and r["scope"]=="gpu"]
        return f"{min(x):.2f}–{max(x):.2f}"
    def rt(x,k="relative_pct"):
        return float(route["gpu",x][k])
    def d(m,pr,scope="host"):
        return p[m,pr,scope]
    def paired(m):
        return [float(r["latency_growth_ratio"]) for r in get("p0_p5_paired") if r["method"]==m and r["scope"]=="host"]
    perf=table(["方法","参数","路由参数","Macro-F1","主机均值 ms","主机 P95 ms","主机 Mflow/s","GPU 均值 ms","峰值 MB"],
                [[tag(m),f"{int(r['parameters']):,}" if m!=RF else "100 棵树",f"{int(r['routing_parameters']):,}",
                  r["exp9_macro_f1"],*fmt(r,"host_mean_ms host_p95_ms host_mflows_s gpu_mean_ms peak_gpu_mb")]
                 for m,r in a.items()])
    scale=table(["流数","方法","主机均值","主机 P95","主机吞吐","GPU 均值","GPU P95","GPU 吞吐","GPU 峰值 MB"],
                 [[f"{int(n):,}",tag(m),*fmt(overall[m,n],"host_mean_ms host_p95_ms host_mflows_s gpu_mean_ms gpu_p95_ms gpu_mflows_s peak_gpu_mb")]
                  for n in SCALES for m in METHODS],2)
    diff=table(["对照","F1 差值（百分点）","主机时延比","GPU 时延比","峰值显存比","对照分卡 GPU 均值 ms"],
               [[tag(m),f"{gain(m):+.2f}",*[f"{ratio(m,k):.2f}×" for k in ("host_mean_ms","gpu_mean_ms","peak_gpu_mb")],
                 gpu_range(m)] for m in (MAL,MATCH,METRO,RES)])
    byload=table(["卡","采样次数","其他计算进程活跃占比","本任务平均 SM 利用率","50K SENSE 均值","50K MalMoE 均值"],
                 [[r["device"],r["samples"],r["other_active_pct"]+"%",r["mean_worker_sm_pct"]+"%",
                   *[num(next(k["mean_ms"] for k in devices if k["device"]==r["device"] and k["scope"]=="gpu"
                           and k["method"]==m and k["protocol"]=="50000")) for m in (SENSE,MAL)]] for r in shared])
    growth=table(["方法","P0 均值","P5 均值","P5/P0","P5 吞吐","P6 均值","P6/P0","P6 吞吐"],
                 [[tag(m),num(d(m,P0)["mean_ms"]),*fmt(d(m,P5),"mean_ms latency_growth_ratio mflows_s"),
                   *fmt(d(m,P6),"mean_ms latency_growth_ratio mflows_s")] for m in METHODS])
    drift=table(["协议","总输入流","计分流","输入倍数","主机均值","主机 P95","主机吞吐","GPU 均值","GPU P95","GPU 吞吐"],
                [[pr,f"{int(d(SENSE,pr)['flows_once']):,}",f"{int(d(SENSE,pr)['targets_once']):,}",
                  *fmt(d(SENSE,pr),"input_scale_ratio mean_ms p95_ms mflows_s"),*fmt(d(SENSE,pr,"gpu"),"mean_ms p95_ms mflows_s")]
                 for pr in PROTOS])
    ds_rows={(z["dataset"],z["protocol"]):z for z in get("efficiency_by_dataset") if z["method"]==SENSE and z["scope"]=="host"}
    ds_table=table(["基准","窗口数","输入倍数","P0 均值","P5 均值","时延倍数","P5 吞吐"],
                   [[ds,ds_rows[ds,P0]["graphs"],num(ds_rows[ds,P5]["input_scale_ratio"]),num(ds_rows[ds,P0]["mean_ms"]),
                     *fmt(ds_rows[ds,P5],"mean_ms latency_growth_ratio mflows_s")] for ds in DATASETS])
    routes=table(["规模或协议","配对数","均匀融合","SENSE","差值 ms","增幅 %","单对差值中位数","主机差值 ms","主机增幅 %"],
                 [[pr,route["gpu",pr]["n"],*fmt(route["gpu",pr],"uniform_ms sense_ms delta_ms relative_pct median_paired_delta_ms"),
                   *fmt(route["host",pr],"delta_ms relative_pct")] for pr in (*SCALES,*PROTOS)])
    acceleration=table(["流数","Exact ms","Fast ms","加速比","Exact MB","Fast MB"],
                       [[r["flows"],*fmt(r,"exact_ms fast_ms speedup exact_peak_mb fast_peak_mb")] for r in fast if r["scope"]=="gpu"])
    prev=table(["流数","实现","Exp 6 FP32 Eager","Exp 10 FP32 Eager","Exp 6 FP16 Compiled"],
               [[r["flows"],r["method"],*fmt(r,"exp6_eager_ms exp10_eager_ms exp6_compiled_fp16_ms")] for r in exp6],2)
    act=table(["方法","协议","输入倍数","主机均值","主机 P95","主机吞吐","时延倍数","GPU 均值","GPU P95","GPU 吞吐"],
              [[tag(m),pr,*fmt(d(m,pr),"input_scale_ratio mean_ms p95_ms mflows_s latency_growth_ratio"),
                *(fmt(d(m,pr,"gpu"),"mean_ms p95_ms mflows_s") if m!=RF else ["—"]*3)]
               for m in METHODS for pr in (P0,P5,P6)],2)
    # Narrative below refers to these measured values; rebuild when timing inputs change.
    r5=d(SENSE,P5)
    r0=d(SENSE,P0)
    ratios=paired(SENSE)
    verification=read(OUT/"verification.json")
    other_count=verification["shared_run_rows"]
    phase=get("phase_load")
    stage=table(["单卡阶段","开始","结束","采样次数","检出其他进程计算"],[[v["phase"],v["start"][11:19],v["end"][11:19],v["samples"],v["other_active_samples"]] for v in phase])
    sd=rows(OUT/"shared_four_gpu"/"efficiency_by_protocol.csv")
    def shared_p5(scope):
        return next(t for t in sd if t["method"]==SENSE and t["scope"]==scope and t["protocol"]==P5)
    drift_note=f"""单卡复测中，P0 到 P5 的主机吞吐由 {num(r0['mflows_s'],3)} 增至 {num(r5['mflows_s'],3)} Mflow/s。仅计 GPU 推理时延为 P0 的 {num(d(SENSE,P5,'gpu')['latency_growth_ratio'])} 倍。四卡共享轮中，主机与 GPU 时延倍数分别为 {num(shared_p5('host')['latency_growth_ratio'])} 和 {num(shared_p5('gpu')['latency_growth_ratio'])}。P5 输入为 P0 的 {num(r5['input_scale_ratio'])} 倍，这组结果描述了实际窗口上的扩容表现。外部任务、固定调用成本及主机同步都会影响比值，不能由此推断算法具有次线性复杂度。吞吐衡量处理全部输入的速度，未表示单位时间内能评价更多原始目标流。"""
    msg=f"""# Exp 10　SENSE-MoE 效率对比与计算开销

2026-12-17 · paper_con2 · 基准代码 `{audit['gpu_workers']['single0']['git'][:10]}` · 单卡串行与四卡共享负载复核

## 1　结论与 Table V 建议稿

**在 Exp 9 的六基准汇总中，SENSE-MoE 相比 MalMoE 的 Overall Macro-F1 提高 {gain(MAL):.2f} 个百分点。** 在 Exp 10 的 50K 合成图上，两者从主机输入到主机输出的平均时延分别为 {num(a[SENSE]['host_mean_ms'])} ms 和 {num(a[MAL]['host_mean_ms'])} ms，时延比 {ratio(MAL,'host_mean_ms'):.2f}×。仅计 GPU 前向时，时延比为 {ratio(MAL,'gpu_mean_ms'):.2f}×。MalMoE 的计时使用同构网络，未加载训练权重。主表采用同一张卡完整回放的结果，四卡共享负载结果单列。两轮使用同一组 CPU 森林实测。

**背景流量与路由开销。** 在有其他任务竞争的真实窗口回放中，P5 的输入流量为 P0 的 {num(r5['input_scale_ratio'])} 倍，SENSE-MoE 的主机平均时延为 P0 的 {num(r5['latency_growth_ratio'])} 倍。50K 图上启用完整路由相对校准均匀融合的 GPU 时延差为 {rt('50000','delta_ms'):+.2f} ms（{rt('50000'):+.2f}%）。路由仅有 5 个可学习标量，图级统计、逐边证据和置信度仍需要计算。

### Table V　50,000 流的单图推理

{perf}

选择 50K 是因为它是 Exp 6 的中间规模。† 表示 **architecture-only benchmark**，计时使用同构网络的固定初始化权重。其 F1 来自 Exp 9 训练模型，不能将计时实例视作该分数的来源。所有 F1 均直接读取 Exp 9 的 [Table A](results/supplementary/exp9_complete_baselines/table_a.csv)，含六个基准、三个训练种子和七个协议。所有计时均使用单个固定实例。跨 CPU/GPU 只比较主机列。RF 无神经网络参数量和 GPU 指标，路由参数记为 0。

## 2　实验设计和审计

- **硬件与执行方式**。{audit['cpu']['cpu']}，4 张 NVIDIA RTX A6000，驱动 595.84，Python {audit['gpu_workers']['single0']['python']}，PyTorch {audit['gpu_workers']['single0']['torch']}，scikit-learn {audit['cpu']['sklearn']}。首轮每张卡一个进程，卡内串行，卡间并行。GPU 0 在首轮分配任务结束后连续约一分钟空闲，随即在这张卡上串行复测全部神经网络。关闭 TF32，不使用混合精度或编译。CPU 森林独立计时，沿用 16 个工作线程。
- **权重来源**。参考实例固定为 cic_infiltration、seed 42。Exp 9 的 E_GraphSAGE、NetVigil_Unsup 和真实的 NetBeacon_RF 检查点均与对应 JSON 的 SHA-256 相符。森林含 {audit['cpu']['trees']} 棵树、{audit['cpu']['nodes']:,} 个节点。NetVigil 使用原验证阈值 {nv['best_th']:.8f}、尺度 {nv['scale']:.8f}。SENSE-MoE 读取 Exp 6、7 所用 `{g['file']}`，温度为 {', '.join(num(t,4) for t in g['temps'])}。检查点缺少的 `ref_dg_mean` 和 `ref_dg_std` 两个缓冲区在当前推理路径中未使用。其余权重和校准量均已加载。
- **架构核验**。MalMoE 使用 128 维隐层、图级上下文和硬选择，参数匹配版用 176 维隐层及 Exp 5 的单位温度。两个专家均需计算。GraphMETRO_Aligned 沿用 Exp 5 实际代码的 4 个专家，ResMLP_AllFeats 现场生成并拼接 492 维输入，隐层为 216。四者均无匹配的 42 维权重。Exp 8 的 21/22 维模型无法直接复用。全程没有训练、校准拟合、调参或重新计算检测分数。
- **图和计时**。沿用 Exp 6 的 42 维合成图、种子 42 + E、512 个节点和 2,500 / 25,000 / 40,000 条唯一有向边。三种规模各在每卡每方法每种计时范围预热 20 次并测量 100 次。森林各规模单独预热 20 次、测量 100 次。真实回放每卡每方法每种范围开始前再预热 20 次，随后每个窗口每协议测量 3 次。首轮六基准 168 个窗口按原顺序轮转分配，每卡 42 个，单卡复测全覆盖。同一窗口所有方法和协议固定在同一张卡，图哈希跨方法核对。
- **计时范围**。主机计时从已标准化的 CPU 端特征和端点编号开始，到全部输入流的预测概率回到主机为止。包含必要的数据传输和特征构造，不含读取文件、原始 IP 字符串建图、标准化、漂移生成或指标计算。GPU 采用设备常驻原始输入、CUDA Events 及显式同步。两种计时独立执行，不能直接相减估算传输时间。NetVigil 主机路径保留 NumPy 校准，常驻路径在 GPU 完成同一变换。未缓存方法特有的特征、图聚合、专家输出或路由结果。
- **汇总**。时延单位 ms/graph，P95 对单次耗时线性插值。吞吐量为实际输入流数之和除以累计秒数，再除以一百万。没有累计四卡并行吞吐。真实回放按窗口等权，协议比值为均值之比。表格中的吞吐单位为 Mflow/s，时延单位为 ms。峰值显存按单次重置的 PyTorch 分配增量、模型状态字节数及常驻输入估算，单位为十进制 MB，排除其他模型、CUDA 上下文和分配器保留空间。原始增量另存为 `extra_gpu_mb`。

### 两轮测量及负载核查

单卡复测在 GPU 0 上进行了 {sampled['samples']} 次进程采样，其中 {sampled['other_active_samples']} 次检测到其他计算进程活跃。该卡仍有其他进程驻留显存。采样无法排除间隔内的短时活动。主表采用整轮单卡结果，选择依据是同设备、同一组输入和监测到的负载，未按方法或时延择优。5K 和 50K 复测阶段没有采到其他活跃计算进程。外部计算在 200K 阶段末段恢复，真实窗口回放也存在竞争。

{stage}

下表为四卡共享轮的负载。

{byload}

按每约 3 秒的进程采样统计其他计算进程 SM 利用率非零的比例。四卡共享轮中 SENSE-MoE 的 50K GPU 时延分卡均值范围为 {gpu_range(SENSE)} ms。计时包含共享调度等待，尤其会影响多次同步的精确拓扑路径。未按负载筛除任何有效观测。分卡和逐窗口数据适合检查结论对噪声的敏感性。

{shift}

## 3　同尺度性能与效率

{scale}

下表的检测指标来自 Exp 9，时延和显存来自 50K 图。差值和比值均以 SENSE-MoE 为比较主体。显存比大于 1 表示 SENSE-MoE 占用更多。最后一列是四卡共享轮中各卡的均值范围。

{diff}

SENSE-MoE 与参数匹配版、GraphMETRO 和 ResMLP 的参数规模接近。相对 ResMLP，Overall Macro-F1 增加 {gain(RES):.2f} 个百分点，Unseen Drift Macro-F1 低 {100*(float(a[RES]["exp9_unseen"])-float(a[SENSE]["exp9_unseen"])):.2f} 个百分点。50K 图上，SENSE-MoE 的 GPU 时延为 ResMLP 的 {ratio(RES,"gpu_mean_ms"):.2f} 倍，峰值显存低 {(1-ratio(RES,"peak_gpu_mb"))*100:.1f}%。相对参数匹配版和 GraphMETRO，检测收益更大，但两者均更快。若部署优先考虑吞吐，SENSE-MoE 没有优势。

## 4　真实图及独立背景回放

依照 Exp 9，在每个基准内对协议编号 i 使用 2026 + 100 × i 的评测种子。P5、P6 仅使用独立背景版本。按原函数从验证集或训练集提取背景，核对背景池哈希、各协议总流数和计分流数。逐窗口检查 P5 的原始边、特征和掩码。计时函数只接收端点、特征和节点数，不接收标签或计分掩码。

### 4.1　八方法，主机输入到主机输出

{growth}

P5 保持 P0 的全部 719,000 条目标边不变，模型共处理 2,884,000 条输入边。以这 168 对窗口为单位，SENSE-MoE 的主机时延倍数中位数为 {median(ratios):.2f}×，与表中“均值之比”是两种不同的统计量。P6 包含扩容和缩容，无法单独归因于背景增加。

### 4.2　SENSE-MoE 七协议明细

{drift}

### 4.3　P0 与 P5 的逐基准配对

{ds_table}

{drift_note}

## 5　鲁棒路由开销

MalMoE 与参数匹配版分别累加 graph-aware gate 的可学习权重和偏置，得到 60,930 与 92,226。GraphMETRO 的 4 路 gate 为 50,436。SENSE-MoE 的非专家参数为 `raw_lambda_g`、`tau_g`、`raw_eta_e`、`tau_e` 和 `raw_alpha_c`。温度、先验和训练集参考统计量按缓冲区处理。均匀融合不使用可学习路由参数。

每对计时使用同一输入、专家、温度和执行方式，从原图独立前向。Uniform 直接构建四路特征，运行四个专家，进行温度校准并平均概率，跳过漂移、异常证据、熵和权重计算。完整路径调用原始 `predict_probs`。两者相邻执行，并轮换先后顺序。表中前五个耗时相关列为 GPU 常驻输入。差值为完整路径减去均匀融合，增幅以均匀融合的均值为分母，涵盖原融合实现的全部附带操作。负值如实保留。

{routes}

**实际开销与检测收益。** 三种合成图上的路由相对开销依次为 {rt('5000'):.1f}%、{rt('50000'):.1f}% 和 {rt('200000'):.1f}%。Exp 7 的 Calibrated_Uniform_Fusion 和 SENSE_Router 在独立背景口径下 Overall 分别为 0.8797 和 0.8801，差异未达显著（原报告 p=0.95）。Unseen 分别为 0.8380 和 0.8288。相对 MalMoE 的收益包含表示与路由两部分，不能全部归给路由。实测支持“可学习参数少”，不支持“路由没有明显成本”或“路由在独立背景下稳定胜过均匀融合”。

## 6　Exp 6 与 Fast 实现

{acceleration}

Fast 采用现有两行哈希近似拓扑（table_bits=18），使用相同 SENSE-MoE 检查点进行权重打包，未缓存输入相关特征。加速比为 Exact 除以 Fast。单卡 FP32 Eager 下，小图和中图均未加速。200K 的差距较小，且临近结束时出现外部负载。Fast 占用更多显存，未在本次评测中验证其检测分数。主表只使用 Exact 的耗时。

{prev}

以上单位为 ms/graph，三列数值分别对应 Exp 6 与本次的 FP32 Eager，以及仅作背景的 Exp 6 编译半精度结果。沿用原图生成器不保证时延相同，设备竞争与同步等待会改变实测值。原 Exp 6 的编译加速证据保留，不能用编译半精度吞吐替代本表的 FP32 数值。精确拓扑代码包含排序、唯一边查找以及多处主机同步。这里没有进行分算子归因。

MalMoE 论文的 Efficiency Evaluation 在 MAWI 的 6,268,116 条流上分开报告建图 6.08 秒和处理 1.22 秒，包含 IP 映射与批处理。本轮起点是已构造好的主机图，终点是全部概率回到 CPU，无法直接与论文的原始流处理速度比较。

## 7　正文选用建议与复查入口

1. 优先采用 50K 的主表，同时给出运行设备、主机计时边界和 † 脚注。报告相对 MalMoE 的 F1 收益、实际延迟和显存差异。参数匹配版与 ResMLP 可分别说明模型容量和特征表示在比较中的作用。
2. 对背景漂移报告原边不变时的输入倍数、时延倍数与全流吞吐，同时列出多任务竞争。六基准三种子用于性能结论，固定实例回放仅用于效率测量。
3. 分开报告 5 个路由参数与实测开销。Fast 的近似计算和历史编译结果留作工程补充。

原始数据经两个脚本交叉校验，每轮有 {audit['graph_count']:,} 张输入图，单卡汇总包含 {audit['raw_count']:,} 条计时，四卡汇总包含 {other_count:,} 条。两轮复用同一份森林记录，实际不同的计时共 {verification['distinct_measured_calls']:,} 次。所有方法均保留，无训练调用。合成规模的输入倍数和时延倍数以 5K 为基准。

复测需在独立工作副本中使用原服务器环境、六个 NPZ、原 SENSE-MoE 检查点，并将环境变量 `EXP9_CKPTS` 指向 Exp 9 模型目录。`scripts/supp_exp10_run.sh` 在没有历史计时的目录中执行四卡首轮和单卡复测。实际运行时在 GPU 0 空闲后提前启动单卡复测，此时其他卡仍在完成各自任务。

- [Table V](results/supplementary/exp10_efficiency/table_v.csv) · [三规模联合表](results/supplementary/exp10_efficiency/overall_efficiency.csv) · [参数](results/supplementary/exp10_efficiency/parameter_counts.csv)
- [协议表](results/supplementary/exp10_efficiency/efficiency_by_protocol.csv) · [分基准结果](results/supplementary/exp10_efficiency/efficiency_by_dataset.csv) · [逐窗口配对](results/supplementary/exp10_efficiency/p0_p5_paired.csv)
- [路由开销](results/supplementary/exp10_efficiency/routing_overhead.csv) · [Fast 对照](results/supplementary/exp10_efficiency/fast_comparison.csv) · [四卡共享轮](results/supplementary/exp10_efficiency/shared_four_gpu/)
- [原始计时](results/supplementary/exp10_efficiency/raw_timings.csv) · [审计信息](results/supplementary/exp10_efficiency/efficiency_audit.json) · [阶段负载](results/supplementary/exp10_efficiency/phase_load.csv) · [独立验证](results/supplementary/exp10_efficiency/verification.json)

在项目根目录从已记录的每卡计时分片重建表格和报告，使用 Python 3.10+ 和 NumPy。下列命令不调用模型。

```bash
python scripts/supp_exp10_summarize.py
python scripts/supp_exp10_verify.py
python scripts/supp_exp10_report.py
```

## 附表　八方法重点协议完整实测

{act}
"""
    (ROOT/"EXP10_EFFICIENCY_REPORT.md").write_text(msg,encoding="utf-8")


if __name__=="__main__":
    report()
