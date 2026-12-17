"""Exp 10 input replay and inference-only model registry. No model fitting."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from exp9_common import ROOT, SUPP, DATASETS, METHODS, RNG, PROTOS, check, sha, read, verify
OUT = SUPP / "exp10_efficiency"
EXP9 = SUPP / "exp9_complete_baselines"
EXP6 = SUPP / "exp6_system" / "exp6_system_audit.json"
CKROOT = Path(os.getenv("EXP9_CKPTS", EXP9/"ckpts"))
if not CKROOT.is_dir():
    CKROOT = ROOT.parent / "paper_con2_fig" / CKROOT.relative_to(ROOT) if CKROOT == EXP9/"ckpts" else CKROOT
REF = "cic_infiltration"
RF, SAGE, NV, MAL, MATCH, METRO, RES, SENSE = METHODS
UNIFORM, FAST = "Uniform_Fusion", "FastSENSE_hash18"
SIZES = (5000, 50000, 200000)
TYPES = {k: ("architecture-only" if k in (MAL,MATCH,METRO,RES) else "checkpoint") for k in (*METHODS,UNIFORM,FAST)}
ROUTING = {MAL:60930, MATCH:92226, METRO:50436, SENSE:5}
FIELDS = ("workload","dataset","protocol","window","flows","targets","nodes","graph_sha256",
          "method","scope","rep","order","latency_ms","peak_gpu_mb","extra_gpu_mb")
sys.path.insert(0,str(ROOT/"src"))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    temp = path.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def json_out(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def get_ckpt(m):
    import torch
    import joblib
    if m == SENSE:
        path=ROOT/"results"/"final_main"/"ckpts"/f"SENSE_MoE_{REF}_seed42.pt"
    else:
        path=CKROOT/(f"{m}_{REF}_seed42"+(".joblib" if m==RF else ".pt"))
        a=read(EXP9/"raw"/(path.stem+".json"))
        check(a["ckpt_sha256"]==sha(path),path)
    saved=joblib.load(path) if m==RF else torch.load(path,map_location="cpu",weights_only=True)
    if m!=SENSE:
        meta=saved["meta"]
        check((meta["method"],meta["dataset"],meta["seed"])==(m,REF,42),meta)
        check(saved["calibration"]==a["calibration"],m)
    return saved,dict(file=path.name,sha256=sha(path))


def graph_info(workload,ds,p,idx,x,n_targets):
    s,t,a,n=x
    check(a.shape==(len(s),42) and len(s)==len(t),ds)
    dig=hashlib.sha256(str(n).encode())
    for arr in (s,t,a):
        dig.update(memoryview(arr).cast('B'))
    return dict(workload=workload,dataset=ds,protocol=p,window=idx,flows=len(s),
                targets=n_targets,nodes=int(n),graph_sha256=dig.hexdigest())


def graphs():
    import numpy as np
    import eval_harness as h
    from supp_eval_utils import extract_independent_bg_pool, apply_indep_bg_drift
    from supp_exp6_system import make_synthetic_graph
    h.DATA_DIR=str(ROOT/"data"/"processed")
    verify("inputs.sha256")
    verify("datasets.sha256")
    verify("raw.sha256")
    prev=read(EXP6)["part_a_strict_gpu"]
    for e in SIZES:
        s,t,a,n,u=make_synthetic_graph(e,min(e//2,40000),42,seed=42+e,device="cpu")
        check([n,u]==[prev[str(e)]["N"],prev[str(e)]["U"]],e)
        x=(s.numpy(),t.numpy(),a.numpy(),n)
        yield graph_info("scale","synthetic",str(e),0,x,e),x
    audit=read(EXP9/"data_audit.json")
    for ds in DATASETS:
        data=h.load_dataset_graphs(ds)
        pool=extract_independent_bg_pool(data["val"],data["train"])
        check(hashlib.sha256(pool.tobytes()).hexdigest()==audit[ds]["pool_sha256"],ds)
        for p in PROTOS:
            rng=np.random.default_rng(RNG[p])
            total=targets=0
            for g in data["test"]:
                v=(apply_indep_bg_drift(g,p,pool,rng) if p in PROTOS[5:] else h.apply_drift_to_graph(g,p,rng))
                tgt=int(v.eval_mask.sum())
                if p==PROTOS[5]:
                    check(tgt==len(g.X) and v.eval_mask[:tgt].all() and
                          all(np.array_equal(b[:tgt],a) for a,b in ((g.src,v.src),(g.dst,v.dst),(g.X,v.X))),ds)
                total+=len(v.X)
                targets+=tgt
                x=(v.src,v.dst,v.X,v.num_nodes)
                yield graph_info("drift",ds,p,int(g.graph_id),x,tgt),x
            check([total,targets]==audit[ds]["total_and_evaluated"][p],(ds,p,total,targets))


def forest():
    obj,meta=get_ckpt(RF)
    clf=obj["model"]
    check((clf.n_jobs,clf.n_estimators,clf.n_features_in_)==(16,100,42),"Wrong RF")
    meta.update(threads=clf.n_jobs,trees=len(clf.estimators_),nodes=sum(t.tree_.node_count for t in clf.estimators_))
    return clf,meta


def networks(device):
    import torch
    import baselines as b
    import invmoe_v3 as v3
    from invmoe import ResMLP
    from fast_sense_moe import FastSENSEMoE
    from supp_exp5_fairness import GraphMETROAlignedModel
    torch.manual_seed(42)
    nets={MAL:b.MalMoEModel(42,128,use_graph_input=True,hard_select=True),
          MATCH:b.MalMoEModel(42,176,use_graph_input=True,hard_select=True),
          METRO:GraphMETROAlignedModel(42,128,num_experts=4),
          RES:ResMLP(492,hidden_dim=216,out_dim=2,dropout=0.1),
          SAGE:b.EGraphSAGEModel(42,hidden_dim=128), NV:b.NetVigilUnsupModel(42,hidden_dim=128),
          SENSE:v3.InvMoEv3Model(42,hidden_dim=128,fuse_mode="prob")}
    metadata={}
    for m in (SAGE,NV,SENSE):
        weights,metadata[m]=get_ckpt(m)
        if m==SENSE:
            # Same historical checkpoint as Exp 6/7. Only two unused buffers may be absent.
            miss,extra=nets[m].load_state_dict(weights,strict=False)
            check(set(miss)<={"ref_dg_mean","ref_dg_std"} and not extra,(miss,extra))
            metadata[m]["missing_unused_buffers"]=miss
        else:
            nets[m].load_state_dict(weights["model"],strict=True)
        if m==NV:
            cal=weights["calibration"]
            metadata[m]["calibration"]=cal
    sense=nets[SENSE]
    metadata[SENSE].update(temps=sense.expert_temps.tolist(),prior=sense.val_prior.tolist())
    nets[FAST]=FastSENSEMoE(sense,table_bits=18,use_fp16=False)
    nets[UNIFORM]=sense
    for model in nets.values():
        model.to(device).eval()
    prev=read(SUPP/"exp5_fairness"/f"exp5_{REF}_seed42.json")
    params={}
    for m,model in nets.items():
        count=sum(p.numel() for p in model.parameters())
        if m in (MAL,MATCH,METRO):
            route=dict(model.gate.named_parameters())
        elif m==SENSE:
            route=dict(model.named_parameters(recurse=False))
        else:
            route={}
        gate=sum(v.numel() for v in route.values() if v.requires_grad)
        if m in ROUTING:
            check(gate==ROUTING[m],(m,gate))
        if m in (MATCH,METRO,RES):
            check(count==prev[m]["params"],(m,count))
        size=sum(a.numel()*a.element_size() for a in (*model.parameters(),*model.buffers()))
        params[m]=dict(total=count,routing=gate,state_bytes=size,route_components={k:v.numel() for k,v in route.items()})
    # Shared raw-feature constructor only. No embeddings or predictions are cached.
    def uniform(s,t,x,n):
        features=sense.build_expert_inputs(s,t,x,n)
        logits=tuple(net(f) for net,f in zip(sense.experts,features))
        del features
        temps=sense.expert_temps.clamp(0.5,5.)
        p=torch.stack([logits[k]/temps[k] for k in range(4)],dim=1).softmax(-1)
        return p.mean(dim=1).clamp(1e-7,1-1e-7)[:,1]
    def matched(s,t,x,n):
        la,ld,ea,ed=nets[MATCH].forward_experts(s,t,x,n)
        pa,pd=(la/1.).softmax(-1)[:,1],(ld/1.).softmax(-1)[:,1]
        sel=nets[MATCH].forward_gate(ea,ed).argmax(-1)
        return torch.where(sel==0,pa,pd)
    def vigilance(*x):
        z=((nets[NV].recon_error(*x)-cal["best_th"])/cal["scale"]).clamp(-20,20)
        return 1./(1.+torch.exp(-z))
    fn={SAGE:lambda *x:nets[SAGE](*x).softmax(-1)[:,1],NV:vigilance,MAL:nets[MAL].predict_probs,
        MATCH:matched,METRO:lambda *x:nets[METRO](*x)[0][:,1],
        RES:lambda *x:nets[RES](torch.cat(sense.build_expert_inputs(*x),dim=1)).softmax(-1)[:,1],
        SENSE:sense.predict_probs,UNIFORM:uniform,FAST:nets[FAST].predict_probs}
    return nets,fn,params,metadata
