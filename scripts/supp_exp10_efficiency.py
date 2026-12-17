"""FP32 Eager Exp 10. Run one process per GPU, no training. See supp_exp10_run.sh."""
import argparse
import gc
import os
import platform
import random
import subprocess
import time
from datetime import datetime
import numpy as np
import torch
from exp10_common import (DATASETS, FIELDS, METHODS, SENSE, UNIFORM, FAST, NV, OUT, EXP9,
                          ROOT, check, graphs, networks, read, rows, sha, json_out, write_csv)


def stamp():
    return datetime.now().isoformat(timespec="milliseconds")


def gpu_state(idx):
    return subprocess.check_output(["nvidia-smi","-i",str(idx),
        "--query-gpu=index,uuid,name,driver_version,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm",
        "--format=csv,noheader,nounits"],text=True).strip()


def partition():
    # The complete replay assigns each P0 window and all of its drifts to one physical device.
    bucket={}
    by_graph={}
    for r in rows(OUT/"runs"/"cpu.csv"):
        key=(r["dataset"],r["window"])
        if r["workload"]=="drift":
            bucket.setdefault(key,len(bucket)%4)
        by_graph[(*key,r["protocol"])]=r["graph_sha256"]
    check(len(bucket)==168 and len(by_graph)==1179,"CPU input manifest incomplete")
    return bucket,by_graph


def to_device(inputs):
    return tuple(torch.from_numpy(a).to("cuda") for a in inputs[:3])+(inputs[3],)


@torch.inference_mode()
def worker(idx,single=False):
    check(torch.cuda.device_count()==1,"Set CUDA_VISIBLE_DEVICES to one card")
    folder=OUT/"runs"/(f"single{idx}" if single else f"gpu{idx}")
    folder.mkdir(exist_ok=True)
    bucket,manifest=partition()
    if single:
        bucket=dict.fromkeys(bucket,idx)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    np.random.seed(42)
    device=torch.device("cuda:0")
    name=torch.cuda.get_device_name(0)
    check(name=="NVIDIA RTX A6000",name)
    meta=dict(start=stamp(),index=idx,name=name,pre=gpu_state(idx),pid=os.getpid(),
              torch=str(torch.__version__),cuda=torch.version.cuda,python=platform.python_version(),
              visible=os.environ["CUDA_VISIBLE_DEVICES"],tf32=False,precision="FP32 Eager",
              git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    nets,fn,params,info=networks(device)
    meta.update(params=params,weights=info)
    json_out(folder/"environment.json",meta)
    ev0,ev1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    ev0.record()
    ev1.record()
    torch.cuda.synchronize()
    chunks={}
    checks={}
    drift_warmed=False
    # All scorers receive the same three raw arrays and node count, never labels or a score mask.
    def host(m,x):
        args=to_device(x)
        if m==NV:
            cal=info[NV]["calibration"]
            e=nets[NV].recon_error(*args).cpu().numpy()
            z=np.clip((e-cal["best_th"])/cal["scale"],-20.,20.)
            return 1./(1.+np.exp(-z))
        return fn[m](*args).cpu().numpy()

    for gi,(g,x) in enumerate(graphs()):
        ds,p,w=g["dataset"],g["protocol"],str(g["window"])
        check(manifest[ds,w,p]==g["graph_sha256"],(ds,w,p))
        scale=g["workload"]=="scale"
        if not scale and bucket[ds,w]!=idx:
            continue
        cname="scale_"+p if scale else ds
        dest=folder/(cname+".csv")
        if dest.exists():
            continue
        if cname not in chunks:
            print(stamp(),"start",idx,cname,flush=True)
            chunks[cname]=[]
            gc.collect()
            torch.cuda.empty_cache()
        methods=[*METHODS[1:],UNIFORM]+([FAST] if scale else [])
        dev=to_device(x)
        input_bytes=sum(a.numel()*a.element_size() for a in dev[:3])
        if scale or not drift_warmed:
            # Check operational paths before warming; uniform must bypass shift/confidence entirely.
            mod=nets[SENSE]
            logits,dg,de=mod.forward_experts(*dev)
            expected=mod.route_and_fuse(logits,dg,de,True)[3].mean(1)[:,1]
            observed=fn[UNIFORM](*dev)
            gap=(expected-observed).abs().max().item()
            checks[cname]=dict(uniform_max_abs=gap)
            check(gap<0.001,("uniform",gap))
            del logits,dg,de,observed,expected
            for m in methods:
                y=fn[m](*dev)
                check(y.shape==(g["flows"],) and torch.isfinite(y).all().item(),(m,g))
                check(y.dtype==torch.float32,m)
                del y
                for _ in range(20):
                    fn[m](*dev)
                torch.cuda.synchronize()
                for _ in range(20):
                    host(m,x)
                torch.cuda.synchronize()
            if not scale:
                drift_warmed=True
        # Balanced, adjacent AB/BA pairs. All methods are serial on this GPU.
        gen=random.Random(420000+idx*10000+gi)
        for rep in range(100 if scale else 3):
            pairs=[[m] for m in methods if m not in (SENSE,UNIFORM)]
            pairs.append([SENSE,UNIFORM] if (gi+rep+idx)%2==0 else [UNIFORM,SENSE])
            gen.shuffle(pairs)
            order=[m for group in pairs for m in group]
            for scope in (("gpu","host") if (gi+rep)%2==0 else ("host","gpu")):
                for pos,m in enumerate(order):
                    torch.cuda.synchronize()
                    base=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    if scope=="gpu":
                        ev0.record()
                        y=fn[m](*dev)
                        ev1.record()
                        ev1.synchronize()
                        elapsed=ev0.elapsed_time(ev1)
                    else:
                        t0=time.perf_counter_ns()
                        y=host(m,x)
                        torch.cuda.synchronize()
                        elapsed=(time.perf_counter_ns()-t0)*1.e-6
                    extra=torch.cuda.max_memory_allocated()-base
                    del y
                    check(elapsed>0,(m,g))
                    peak=extra+params[m]["state_bytes"]+(input_bytes if scope=="gpu" else 0)
                    chunks[cname].append(dict(**g,method=m,scope=scope,rep=rep,order=pos,
                           latency_ms=f"{elapsed:.8f}",peak_gpu_mb=f"{peak/1e6:.6f}",extra_gpu_mb=f"{extra/1e6:.6f}"))
        del dev
        if scale:
            write_csv(dest,chunks.pop(cname),FIELDS)
            print(stamp(),"saved",dest.name,flush=True)
        elif p=="P6_IndepBG" and len(chunks[cname])==sum(1 for (d,_),b in bucket.items() if d==ds and b==idx)*7*3*16:
            write_csv(dest,chunks.pop(cname),FIELDS)
            print(stamp(),"saved",dest.name,flush=True)
    check(not chunks,list(chunks))
    meta.update(end=stamp(),post=gpu_state(idx),checks=checks)
    json_out(folder/"environment.json",meta)
    print(stamp(),"complete",idx)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",type=int,required=True,choices=range(4))
    parser.add_argument("--single",action="store_true",help="Separate complete single-device confirmation")
    options=parser.parse_args()
    worker(options.gpu,options.single)
