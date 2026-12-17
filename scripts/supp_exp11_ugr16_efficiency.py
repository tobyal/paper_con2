"""UGR'16, exact SENSE-MoE only. No training or fitting entry point.

Use supp_exp11_extract.sh first. Run 'reference', then 'validate', then
'measure' in separate processes. Only raw per-window CSV bytes are preloaded.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from supp_exp8_build_ugr16 import COLS, CONTROLLED_ATTACKS, FEAT_NAMES, extract_features_np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EXP8 = ROOT / "results/supplementary/exp8_realworld_temporal"
NPZ = ROOT / "data/processed/ugr16_realworld.npz"
META = EXP8 / "ugr16_windows_meta.json"
AUDIT = EXP8 / "ugr16_audit.json"
OUT = ROOT / "results/supplementary/exp11_ugr16_efficiency"
REFERENCE = OUT / "input_reference.json"
STAGES = ("preprocess", "graph", "inference", "total")
clock = time.perf_counter_ns


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for b in iter(lambda: fp.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def array_hash(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def tokens(src, dst, x, y):
    return dict(src=array_hash(src), dst=array_hash(dst), X=array_hash(x), y=array_hash(y))


def reference():
    # Separate process so NPZ arrays cannot be reused in the measured pipeline.
    meta, audit = read(META), read(AUDIT)
    windows = meta.pop("windows")
    require(meta == audit and meta["feat_names"] == FEAT_NAMES and meta["window_sec"] == 30, "Exp 8 metadata")
    with np.load(NPZ, allow_pickle=False) as z:
        require(json.loads(str(z["meta_json"])) == audit, "NPZ metadata")
        ids = np.flatnonzero(z["graph_splits"] == 2).tolist()
        require(ids == [w["graph_id"] for w in windows if w["split"] == "test"], "test split")
        offsets, nodes = z["graph_offsets"], z["graph_num_nodes"]
        src, dst, x, y = (z[k] for k in ("src", "dst", "X", "y"))
        require(x.dtype == np.float32 and x.shape == (len(y), 22), "feature shape")
        scalers = {k: array_hash(z[k]) for k in ("scaler_mean", "scaler_std")}
        records = []
        for i in ids:
            w = windows[i]
            a, b = offsets[i:i+2]
            require(b-a == w["n_flows"] and nodes[i] == w["n_nodes"] and int(y[a:b].sum()) == w["n_mal"], i)
            ts = w["start_utc"]
            records.append(dict(graph_id=i, start_utc=ts, epoch=w["ts_start"], flows=w["n_flows"],
                         nodes=w["n_nodes"], block=ts[:10]+("_H00-11" if int(ts[11:13])<12 else "_H12-23"),
                         file=ts[:10]+"_"+ts[11:13]+ts[14:16]+".csv",
                         sha256=tokens(src[a:b].astype("int64"), dst[a:b].astype("int64"),
                                       x[a:b], y[a:b].astype("int64"))))
    require(len(records)==audit["split_graphs"]["test"]==239, "window count")
    require(sum(r["flows"] for r in records)==audit["split_flows"]["test"]==9987507, "flow count")
    slots = set(range(1469923200,1470139200,900))
    require([r["epoch"] for r in records] == sorted(slots-{1470009600}), "chronology")
    save(REFERENCE, dict(sources=audit["sources"], audit_sha256=digest(AUDIT), meta_sha256=digest(META),
                         scaler_sha256=scalers, windows=records))
    print("NPZ reference verified",len(records),flush=True)


def settings(raw):
    ref = read(REFERENCE)
    windows = ref["windows"]
    require({w["file"] for w in windows} == {p.name for p in raw.glob("*.csv")}, "CSV file set")
    with np.load(NPZ, allow_pickle=False) as z:
        mu, sd = z["scaler_mean"], z["scaler_std"]
    for k, v in zip(("scaler_mean","scaler_std"), (mu, sd)):
        require(v.shape==(22,) and array_hash(v)==ref["scaler_sha256"][k], k)
        v.setflags(write=False)
    require(np.all(sd>0), "bad scaler")
    return windows, mu, sd


def preprocess(payload, mu, sd):
    # As in Exp 8. Labels are used only for the archived cohort definition and audit.
    chunk = pd.read_csv(io.BytesIO(payload), names=COLS, header=None, low_memory=False)
    raw_count = len(chunk)
    labels = chunk["label"].astype(str).str.strip().str.lower()
    keep = (labels == "background") | labels.isin(CONTROLLED_ATTACKS)
    chunk = chunk.loc[keep].reset_index(drop=True)
    labels = labels.loc[keep].reset_index(drop=True)
    excluded = raw_count-len(chunk)
    dt = pd.to_datetime(chunk["ts"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    valid = dt.notna().to_numpy()
    if not valid.all():
        chunk = chunk.loc[valid].reset_index(drop=True)
        labels = labels.loc[valid].reset_index(drop=True)
        dt = dt.loc[valid].reset_index(drop=True)
    epoch = (dt.astype("int64") // 10**9).to_numpy(dtype=np.int64)
    sa, da = chunk["sa"].astype(str), chunk["da"].astype(str)
    keys = pd.DataFrame({"ts": epoch, "sa":sa, "da":da,
                         **{k:chunk[k].astype(str) for k in ("sp","dp","pr","ipkt","ibyt")}})
    h = pd.util.hash_pandas_object(keys, index=False).to_numpy(dtype=np.uint64)
    features = extract_features_np(chunk)
    y = labels.isin(CONTROLLED_ATTACKS).to_numpy(dtype=np.int8)
    _, first = np.unique(h, return_index=True)
    first.sort()
    x = features[first]
    logx = np.sign(x) * np.log1p(np.abs(x))
    x = np.clip((logx-mu[None,:])/sd[None,:], -10., 10.).astype(np.float32)
    counts = dict(raw_rows=raw_count, excluded=excluded, invalid=raw_count-excluded-len(chunk),
                  duplicates=len(chunk)-len(first), first_s=int(epoch.min()), last_s=int(epoch.max()))
    return (sa.iloc[first].to_numpy(dtype=object), da.iloc[first].to_numpy(dtype=object),
            x, y[first]), counts


def graph(parts, gid):
    from eval_harness import FlowGraph
    sa, da, x, y = parts
    codes, ips = pd.factorize(np.concatenate([sa, da]), sort=False)
    e = len(sa)
    s = codes[:e].astype(np.int32)
    t = codes[e:].astype(np.int32)
    return FlowGraph(s.astype(np.int64), t.astype(np.int64), x.astype(np.float32),
                     y.astype(np.int64), len(ips), eval_mask=np.ones(e,dtype=bool), graph_id=gid)


def check_graph(w, g, c):
    require(w["epoch"] <= c["first_s"] <= c["last_s"] < w["epoch"]+30, w["file"])
    require(c["raw_rows"]-c["excluded"]-c["invalid"]-c["duplicates"]==w["flows"]==len(g.X), w["file"])
    require(w["nodes"]==g.num_nodes and g.eval_mask.all(), w["file"])
    h = tokens(g.src,g.dst,g.X,g.y)
    require(w["sha256"]==h,(w["file"],[k for k in h if h[k]!=w["sha256"][k]]))


def validate(raw):
    windows, mu, sd = settings(raw)
    log = []
    for w in windows:
        b = (raw/w["file"]).read_bytes()
        parts, c = preprocess(b, mu, sd)
        g = graph(parts,w["graph_id"])
        check_graph(w,g,c)
        log.append(dict(graph_id=w["graph_id"],raw_sha256=hashlib.sha256(b).hexdigest(),**c))
        if len(log)%40 == 0:
            print("verified",len(log),flush=True)
    save(OUT/"validated_inputs.json",log)
    print("All raw windows match Exp 8 exactly",len(log),flush=True)


def choose_gpu(args):
    # Choose once, before any model inference. No selection on measured speed.
    fields = "index,name,uuid,memory.free,utilization.gpu,driver_version"
    scans = []
    for i in range(21):
        lines = subprocess.check_output(["nvidia-smi","--query-gpu="+fields,
                                         "--format=csv,noheader,nounits"],text=True)
        for line in lines.splitlines():
            idx, name, uid, free, util, driver = (v.strip() for v in line.split(","))
            if name=="NVIDIA RTX A6000" and (args.gpu is None or args.gpu==int(idx)):
                scans.append(dict(sample=i, gpu=int(idx), name=name, uuid=uid, free_mib=int(free),
                                  util_pct=int(util), driver=driver, time_utc=datetime.now(timezone.utc).isoformat()))
        if i<20:
            time.sleep(1)
    eligible = []
    for idx in sorted({s["gpu"] for s in scans}):
        group = [s for s in scans if s["gpu"]==idx]
        if len(group)!=21 or min(s["free_mib"] for s in group)<4096:
            continue
        idle = all(s["util_pct"]==0 for s in group)
        avg = sum(s["util_pct"] for s in group)/len(group)
        if idle or args.allow_shared:
            eligible.append((avg,idx,dict(**group[-1],idle=idle,mean_util_pct=avg)))
    require(eligible, "No idle A6000 with free memory. Retry when idle.")
    chosen = min(eligible)[2]
    write_rows(OUT/"gpu_selection.csv", scans)
    print("Selected",chosen,flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = chosen["uuid"]
    return chosen


def write_rows(path, rows):
    with path.open("x",encoding="utf-8",newline="") as fh:
        w = csv.DictWriter(fh,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fixed_model(torch):
    from invmoe_v3 import InvMoEv3Model
    for seed in (42,100,202):
        ck = EXP8/"ckpts"/f"ugr16_realworld_s{seed}_sense.pt"
        if ck.is_file():
            break
    else:
        raise FileNotFoundError("An original Exp 8 SENSE-MoE checkpoint is required")
    state = torch.load(ck,map_location="cpu",weights_only=True)
    net = InvMoEv3Model(22,hidden_dim=128,dropout=0.1,fuse_mode="prob")
    net.load_state_dict(state,strict=True)
    require(all(torch.isfinite(t).all().item() for t in state.values()), "Nonfinite state")
    info = dict(checkpoint=ck.relative_to(ROOT).as_posix(),seed=seed,sha256=digest(ck),
                temperatures=net.expert_temps.tolist(), prior=net.val_prior.tolist(),
                dims=net.dims, parameters=sum(v.numel() for v in net.parameters()),
                strict=True, state_tensors=len(state))
    return net.eval().requires_grad_(False).to("cuda"), info


def infer(model, g, torch):
    s = torch.as_tensor(g.src, device="cuda", dtype=torch.long)
    t = torch.as_tensor(g.dst, device="cuda", dtype=torch.long)
    x = torch.as_tensor(g.X, device="cuda", dtype=torch.float32)
    result = model.predict_probs(s,t,x,g.num_nodes).cpu().numpy()
    torch.cuda.synchronize()
    return result


def replay(torch, model, w, b, mu, sd):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start = clock()
    t0 = clock()
    parts, counts = preprocess(b,mu,sd)
    t1 = clock()
    g = graph(parts, w["graph_id"])
    del parts
    t2 = clock()
    probabilities = infer(model,g,torch)
    t3 = clock()
    end = clock()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    check_graph(w,g,counts)
    require(probabilities.shape==(w["flows"],) and probabilities.dtype==np.float32 and
            np.isfinite(probabilities).all() and probabilities.min()>=0 and probabilities.max()<=1, w["file"])
    return dict(start_ns=start,p0_ns=t0,p1_ns=t1,p2_ns=t2,p3_ns=t3,end_ns=end,
                preprocess_ns=t1-t0,graph_ns=t2-t1,inference_ns=t3-t2,total_ns=end-start,
                gpu_resident_bytes=resident,gpu_peak_bytes=peak,gpu_reserved_bytes=reserved,
                probability_count=len(probabilities),probability_sha256=array_hash(probabilities),**counts)


# Out-of-process sampling avoids holding the benchmark's Python interpreter lock.
SAMPLER = """
import os,sys,time
pid,done=sys.argv[1:]
page=os.sysconf('SC_PAGE_SIZE')
with open('/proc/'+pid+'/statm','rb',buffering=0) as f:
    while os.getppid()==int(pid) and not os.path.exists(done):
        f.seek(0)
        rss=int(f.read(160).split()[1])*page
        print(time.perf_counter_ns(),rss)
        time.sleep(0.0005)
"""


def memory_stats(records, path):
    samples = np.loadtxt(path,dtype=np.int64)
    ts,rss = samples.T
    require(ts[0] < records[0]["start_ns"] and ts[-1] > records[-1]["end_ns"],"RSS coverage")
    for r in records:
        cuts = [r[k] for k in ("p0_ns","p1_ns","p2_ns","p3_ns")]
        for name,(a,b) in zip(STAGES,[*zip(cuts,cuts[1:]),(r["start_ns"],r["end_ns"])]):
            i,j = np.searchsorted(ts,[a,b])
            require(i<j,("missing RSS",r["graph_id"],name))
            r[name+"_rss_peak_bytes"] = int(max(rss[i:j]))
            r[name+"_rss_samples"] = int(j-i)
        r["before_rss_bytes"] = int(rss[np.searchsorted(ts,r["start_ns"])-1])
    return dict(samples=len(ts), median_interval_us=float(np.median(np.diff(ts))/1000),
                max_interval_us=float(np.diff(ts).max()/1000), sampler="external /proc/PID/statm RSS")


def load_stats(path, pid):
    by_time = {}
    for line in path.read_text().splitlines():
        c = line.split()
        if len(c)<6 or c[0].startswith("#") or not c[2].isdigit() or c[3]!="C":
            continue
        row = by_time.setdefault(c[0],dict(server_time=c[0],own_sm_pct=0,other_sm_pct_sum=0,
                                           other_active=0,other_resident=0))
        sm = int(c[4]) if c[4].isdigit() else 0
        if int(c[2])==pid:
            row["own_sm_pct"]+=sm
        else:
            row["other_sm_pct_sum"]+=sm
            row["other_active"]+=int(sm>0)
            row["other_resident"]+=1
    records = list(by_time.values())
    require(len(records)>1,"GPU monitor missing")
    write_rows(OUT/"gpu_load.csv",records)
    return dict(samples=len(records),other_active=sum(r["other_active"]>0 for r in records),
                interval="nvidia-smi pmon 1 s, after warmup through final measurement")


def measure(args):
    windows, mu, sd = settings(args.raw_dir)
    valid = read(OUT/"validated_inputs.json")
    require([x["graph_id"] for x in valid]==[w["graph_id"] for w in windows],"validation missing")
    scratch = args.raw_dir.parent/"instrumentation"
    scratch.mkdir(mode=0o700)
    require(not (OUT/"raw_timings.csv").exists(),"existing measurement")
    selected = choose_gpu(args)
    import torch
    import eval_harness
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==selected["name"],"GPU binding")
    model,info = fixed_model(torch)
    env = dict(model=info,gpu=selected,shared_allowed=args.allow_shared,
               python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
               numpy=np.__version__, pandas=pd.__version__, threads=torch.get_num_threads(),
               cpu=next(s.split(":",1)[1].strip() for s in open("/proc/cpuinfo") if s.startswith("model name")),
               git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
               mode="FP32 Eager", tf32=False,training=False,refit=False, warmup_windows=20,passes=3)
    files = [Path(__file__),ROOT/"scripts/supp_exp11_extract.sh",ROOT/"scripts/supp_exp8_build_ugr16.py",
             ROOT/"src/invmoe_v3.py",ROOT/"src/invmoe.py",ROOT/"src/eval_harness.py"]
    env["code_sha256"] = {p.resolve().relative_to(ROOT).as_posix():digest(p) for p in files}
    print("Strict checkpoint",info,flush=True)
    with torch.inference_mode():
        for w in windows[:20]:
            replay(torch,model,w,(args.raw_dir/w["file"]).read_bytes(),mu,sd)
        print("Warmed up",flush=True)
        records = []
        done = scratch/"stop"
        with (scratch/"pmon").open("x") as pf, (scratch/"rss").open("x") as rf:
            mon = subprocess.Popen(["stdbuf","-oL","nvidia-smi","pmon","-i",str(selected["gpu"]),
                                    "-s","u","-o","T","-d","1"],stdout=pf)
            sampler = subprocess.Popen([sys.executable,"-S","-c",SAMPLER,str(os.getpid()),str(done)],stdout=rf)
            try:
                time.sleep(1.1)
                require(mon.poll() is None and sampler.poll() is None,"monitor unavailable")
                env["start_utc"] = datetime.now(timezone.utc).isoformat()
                with (scratch/"observations.jsonl").open("x",buffering=1) as stream:
                    for rep in range(1,4):
                        for i,(w,v) in enumerate(zip(windows,valid)):
                            payload = (args.raw_dir/w["file"]).read_bytes()
                            require(hashlib.sha256(payload).hexdigest()==v["raw_sha256"],"raw input changed")
                            data = replay(torch,model,w,payload,mu,sd)
                            del payload
                            require(all(data[k]==v[k] for k in ("raw_rows","excluded","invalid","duplicates")),w)
                            row = dict(repeat=rep,**{k:w[k] for k in ("graph_id","start_utc","block","flows","nodes")},**data)
                            records.append(row)
                            stream.write(json.dumps(row)+"\n")
                            if (i+1)%40==0 or i==len(windows)-1:
                                print(datetime.now().isoformat(),"pass",rep,"windows",i+1,flush=True)
                env["end_utc"] = datetime.now(timezone.utc).isoformat()
                time.sleep(1.05)
            finally:
                done.touch()
                sampler.wait(timeout=15)
                mon.terminate()
                mon.wait(timeout=15)
    env["pid"] = os.getpid()
    save(scratch/"session.json",env)
    del env["pid"]
    env["memory"] = memory_stats(records,scratch/"rss")
    env["load"] = load_stats(scratch/"pmon",os.getpid())
    require(digest(ROOT/info["checkpoint"])==info["sha256"],"checkpoint changed")
    write_rows(OUT/"raw_timings.csv",records)
    save(OUT/"environment.json",env)
    print("Complete",len(records),env["load"],env["memory"],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["reference","validate","measure"])
    parser.add_argument("--raw-dir",type=Path)
    parser.add_argument("--gpu",type=int)
    parser.add_argument("--allow-shared",action="store_true",help="Allow a shared GPU if no idle card is found")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.action=="reference":
        return reference()
    require(args.raw_dir and args.raw_dir.is_dir(), "Expected --raw-dir")
    if args.action=="validate":
        return validate(args.raw_dir)
    return measure(args)


if __name__=="__main__":
    main()
