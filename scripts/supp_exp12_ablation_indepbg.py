"""Exp 12. Restore archived independent ablations, audit P0-P4, then evaluate independent background.

Run 'inventory' first, then 'evaluate' on the server. No training or calibration path.
"""
import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import zipfile
from collections import Counter, defaultdict
from statistics import mean

from exp9_common import ROOT, SUPP, SEEDS, PROTOS, METRICS, RNG, check, read, sha, validate_metrics

OUT = SUPP/"exp12_ablation_indepbg"
E9 = SUPP/"exp9_complete_baselines"
DATA = ("unsw_nb15","cic_infiltration","ton_iot_crossday")
EXPERTS = ("Flow","Phys","Rel","Topo")
FULL = "SENSE_MoE"
TAGS = tuple("wo_"+x for x in EXPERTS)+(FULL,)
MASKS = {t:tuple(t!="wo_"+x for x in EXPERTS) for t in TAGS}
UNUSED = {"ref_dg_mean","ref_dg_std"}
sys.path.insert(0,str(ROOT/"src"))


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def write(path,rows):
    rows=list(rows)
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ident(tag,ds,seed):
    return f"{tag}_{ds}_seed{seed}"


def rel(p):
    return Path(os.path.relpath(p,ROOT)).as_posix()


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def restore(record):
    import torch
    from invmoe_v3 import InvMoEv3Model
    path=ROOT/record["checkpoint"]
    check(sha(path)==record["sha256"],"checkpoint hash changed")
    state=torch.load(path,map_location="cpu",weights_only=True)
    tag=record["variant"]
    check(tuple(record["active_experts"])==MASKS[tag],tag)
    net=InvMoEv3Model(42,hidden_dim=128,dropout=.1,active_experts=MASKS[tag],
                     use_shift_sensor=True,use_edge_ood=True,use_val_prior=True,use_temp_cal=True,
                     use_conf_bonus=True,lambda_min=1.,prior_scale=.45,fuse_mode="prob")
    expected=net.state_dict()
    absent=set(expected)-set(state)
    check(not (set(state)-set(expected)) and (not absent or (tag==FULL and absent==UNUSED)),
          ("incompatible keys",absent,set(state)-set(expected)))
    if absent:
        for fn in (net.build_expert_inputs,net.forward_experts,net._compute_raw_shifts,
                   net.compute_unified_shifts,net.route_and_fuse,net.predict_probs):
            check("ref_dg_" not in inspect.getsource(fn),"missing buffers used in forward")
    for k,v in state.items():
        check(v.shape==expected[k].shape and v.dtype==expected[k].dtype and torch.isfinite(v).all().item(),k)
    missing,extra=net.load_state_dict(state,strict=not absent)
    check(set(missing)==absent and not extra, "load mismatch")
    check(all(torch.equal(net.state_dict()[k],v) for k,v in state.items()),"state not preserved")
    check(len([k for k in state if k.startswith(("ref_mu_","ref_lstd_","ref_edge_"))])==24,"reference statistics")
    check(len(list(net.named_parameters(recurse=False)))==5,"routing scalars")
    net.requires_grad_(False).eval()
    return net,dict(state_tensors=len(state),unused_missing=sorted(absent),
                    temperatures=net.expert_temps.tolist(),prior=net.val_prior.tolist(),
                    val_f1s=net.val_f1s.tolist(),router={k:v.item() for k,v in net.named_parameters(recurse=False)},
                    parameters=sum(p.numel() for p in net.parameters()))


def exp9_records():
    refs={}
    hashes={v:k for k,v in (line.split() for line in (E9/"inputs.sha256").read_text().splitlines())}
    with (E9/"all_protocols.csv").open(encoding="utf-8",newline="") as f:
        for z in csv.DictReader(f):
            if z["Method"]!="SENSE-MoE" or z["Dataset"] not in DATA or int(z["Seed"]) not in SEEDS:
                continue
            key=ident(FULL,z["Dataset"],int(z["Seed"]))
            if key not in refs:
                path=ROOT/z["File"]
                check(sha(path)==hashes[z["File"]],path)
                hist=read(path)
                for part in z["Key"].split("/"):
                    hist=hist[part]
                refs[key]=dict(file=z["File"],sha256=hashes[z["File"]],key=z["Key"],
                               metrics={p:{m:hist[p][m] for m in METRICS} for p in PROTOS})
                validate_metrics(refs[key]["metrics"])
            r=refs[key]
            check(r["file"]==z["File"] and r["key"]==z["Key"] and
                  all(float(z[m])==r["metrics"][z["Protocol"]][m] for m in METRICS),key)
    check(len(refs)==9,"Exp 9 references")
    return refs


def inventory():
    import torch
    OUT.mkdir(exist_ok=True,parents=True)
    roots=[ROOT,ROOT.parent/"paper_con2_fig"]
    candidates=defaultdict(list)
    counts=Counter()
    for root in roots:
        if not root.is_dir():
            continue
        for base,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in (".git","__pycache__")]
            for name in files:
                path=Path(base)/name
                if path.suffix in (".pt",".pth",".ckpt",".safetensors") and any(d in name for d in DATA):
                    counts[rel(path.parent)]+=1
                    candidates[name].append(path)
    entries=[]
    refs=exp9_records()
    for tag in TAGS:
        directory=ROOT/"results"/("final_main" if tag==FULL else "final_ablations")
        for ds in DATA:
            for seed in SEEDS:
                key=ident(tag,ds,seed)
                path=directory/"ckpts"/(key+".pt")
                old=directory/(key+".json")
                paths=candidates[path.name]
                if not path.is_file() and len(paths)==1:
                    path=paths[0]
                rec=dict(id=key,variant=tag,dataset=ds,seed=seed,active_experts=MASKS[tag],
                         checkpoint=rel(path),archive=rel(old),alternatives=[rel(p) for p in paths if p!=path],
                         status="missing",bytes=0,sha256="",crc_ok=False,reason="")
                entries.append(rec)
                if old.is_file():
                    h=read(old)[tag]
                    rec["archive_sha256"]=sha(old)
                    rec["historical"]={p:{k:h[p][k] for k in METRICS} for p in PROTOS[:5]}
                    validate_metrics(rec["historical"],PROTOS[:5])
                if not path.is_file():
                    rec["reason"]="No unique matching checkpoint"
                    continue
                try:
                    rec.update(bytes=path.stat().st_size,sha256=sha(path))
                    with zipfile.ZipFile(path) as z:
                        check(z.testzip() is None,"ZIP CRC")
                    rec["crc_ok"]=True
                    net,info=restore(rec)
                    rec.update(info)
                    check("historical" in rec,"no historical metrics")
                    check(info["parameters"]==h["params"],"parameter count")
                    for field,oldkey,n in [("temperatures","expert_temps",3),("prior","val_prior",3),("val_f1s","val_f1s",4)]:
                        check([round(v,n) for v in info[field]]==h[oldkey],oldkey)
                    rec["status"]="loaded"
                except Exception as exc:
                    rec.update(status="invalid",reason=str(exc))
    sums=Counter(e["sha256"] for e in entries if e["sha256"])
    for e in entries:
        if e["sha256"] and sums[e["sha256"]]!=1:
            e.update(status="invalid",reason="duplicate checkpoint")
    manifest=dict(variants=TAGS,order=EXPERTS,search_roots=[rel(p) for p in roots],directories=counts,
                  entries=entries,exp9_full=refs,torch=str(torch.__version__))
    save(OUT/"inventory.json",manifest)
    fields=("id","dataset","seed","variant","active_experts","checkpoint","bytes","sha256","crc_ok","status",
            "state_tensors","unused_missing","reason","archive","archive_sha256")
    write(OUT/"checkpoint_inventory.csv",[{k:r.get(k,"") for k in fields} for r in entries])
    print("Inventory",Counter((e["status"],tuple(e.get("unused_missing",[]))) for e in entries))
    for e in entries:
        if e["status"]!="loaded":
            print(e["id"],e["reason"])


def graph_hash(g):
    # Match the existing Exp 10 graph digest. Also bind labels, evaluation mask and ID.
    h=hashlib.sha256(str(g.num_nodes).encode())
    for a in (g.src,g.dst,g.X):
        h.update(a.tobytes())
    raw=h.hexdigest()
    for a in (g.y,g.eval_mask):
        h.update(a.tobytes())
    h.update(str(g.graph_id).encode())
    return raw,h.hexdigest()


def prepare(d):
    import numpy as np
    import eval_harness as eh
    from supp_eval_utils import extract_independent_bg_pool
    eh.DATA_DIR=str(ROOT/"data/processed")
    check(tuple(eh.PROTOCOLS[:5])==PROTOS[:5],"protocol order")
    a=read(E9/"data_audit.json")[d]
    check(sha(Path(eh.DATA_DIR)/(d+".npz"))==a["dataset_sha256"],d)
    graphs=eh.load_dataset_graphs(d)
    check(graphs["meta"]["feat_dim"]==42,d)
    for sp in ("train","val","test"):
        check(len(graphs[sp])==a["graphs"][sp] and sum(len(g.X) for g in graphs[sp])==a["flows"][sp],sp)
    bg=extract_independent_bg_pool(graphs["val"],graphs["train"])
    check(digest(bg)==a["pool_sha256"] and len(bg)==a["bg_size"],"background hash")
    check(a["pool_source"]=="val" and sum(int((g.y==0).sum()) for g in graphs["val"])==a["val_benign"]>=5000,d)
    a["scalers"]={k:digest(graphs["meta"][k]) for k in ("scaler_mean","scaler_std")}
    return graphs["test"],bg,a


def differences(observed,hist,protos):
    return [{"protocol":p,"metric":k,"reference":hist[p][k],"observed":observed[p][k],
             "delta":round(observed[p][k]-hist[p][k],6)}
            for p in protos for k in METRICS if observed[p][k]!=hist[p][k]]


def trace(gs,g,p,d,i,witness):
    import numpy as np
    original=gs[i]
    n=len(original.X)
    check(g.graph_id==original.graph_id and g.eval_mask.dtype==np.bool_,p)
    if p in PROTOS[5:]:
        if len(g.X)>n:
            check(len(g.X) in (3*n,4*n,5*n) and g.eval_mask[:n].all() and not g.eval_mask[n:].any(),p)
            for name in ("src","dst","y")+(("X",) if p==PROTOS[5] else ()):
                check(np.array_equal(getattr(g,name)[:n],getattr(original,name)),name)
        else:
            check(p==PROTOS[6] and g.eval_mask.all() and len(g.X)<n,p)
    raw,h=graph_hash(g)
    record=dict(id=int(g.graph_id),graph_sha256=raw,with_labels_and_mask=h,
                original=n,all_inputs=len(g.X),scored=int(g.eval_mask.sum()))
    if i==len(witness[d][p]):
        witness[d][p].append(record)
    check(record==witness[d][p][i],(p,d,i,"perturbation mismatch"))
    return h


def evaluate():
    import torch
    import numpy as np
    import sklearn
    import subprocess
    import eval_harness as eh
    from supp_eval_utils import apply_indep_bg_drift,evaluate_with_indep_bg
    check(torch.cuda.device_count()==1,"Use CUDA_VISIBLE_DEVICES with one GPU")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    inventory=read(OUT/"inventory.json")
    entries=[e for e in inventory["entries"] if e["status"]=="loaded"]
    check(any(e["variant"]!=FULL for e in entries),"no ablation checkpoints")
    check(not (OUT/"replay").exists() and not (OUT/"raw").exists(),"Use a new output directory")
    files=[Path(__file__),ROOT/"scripts/exp9_common.py",ROOT/"scripts/run_invmoe_v3.py",
           ROOT/"scripts/run_ablations_6w.sh",ROOT/"src/invmoe_v3.py",ROOT/"src/invmoe.py",
           ROOT/"src/eval_harness.py",ROOT/"src/supp_eval_utils.py",E9/"data_audit.json",E9/"all_protocols.csv"]
    env=dict(git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
             python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
             sklearn=sklearn.__version__,gpu=torch.cuda.get_device_name(0),visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
             protocols=PROTOS,rng=RNG,fuse_mode="prob",precision="FP32",training=False,recalibration=False,
             sha256={rel(f):sha(f) for f in files})
    save(OUT/"environment.json",env)
    tests={d:prepare(d) for d in DATA}
    witness={d:{p:[] for p in PROTOS} for d in DATA}
    bundles={}
    accepted=[]
    def predict(g):
        out=model.predict_probs(torch.as_tensor(g.src,device="cuda"),torch.as_tensor(g.dst,device="cuda"),
                                torch.as_tensor(g.X,device="cuda"),g.num_nodes,mode="invmoe").cpu().numpy()
        check(out.shape==(len(g.X),) and np.isfinite(out).all() and 0<=out.min()<=out.max()<=1,"probabilities")
        return out
    # Complete the entire P0-P4 replay before creating any expansion or compound graphs.
    for e in entries:
        key,d=e["id"],e["dataset"]
        gs,bg,a=tests[d]
        model,meta=restore(e)
        check(all(e[k]==v for k,v in meta.items()),key)
        model.to("cuda")
        cache={}
        obs={}
        with torch.inference_mode():
            for p in PROTOS[:5]:
                ys,ps=[],[]
                for i,g in enumerate(eh.build_drifted_suite(gs,p,seed=RNG[p])):
                    h=trace(gs,g,p,d,i,witness)
                    pred=predict(g)
                    cache[p,i]=(h,pred)
                    ys.append(g.y[g.eval_mask])
                    ps.append(pred[g.eval_mask])
                obs[p]=eh.compute_metrics(np.concatenate(ys),np.concatenate(ps))
        validate_metrics(obs,PROTOS[:5])
        diffs=differences(obs,e["historical"],PROTOS[:5])
        ok=all(abs(x["delta"])<=1e-4 for x in diffs)
        save(OUT/"replay"/(key+".json"),dict(id=key,metrics=obs,differences=diffs,passed=ok))
        print("P0-P4",key, "PASS" if ok else "QUARANTINE",diffs,flush=True)
        if ok:
            accepted.append(key)
            bundles[key]=(model,cache)
    save(OUT/"replay_gate.json",dict(replayed=len(entries),eligible=accepted,unit=0.0001))
    check(accepted,"no eligible models")
    for d,(gs,bg,a) in tests.items():
        for p in PROTOS[5:]:
            rng=np.random.default_rng(RNG[p])
            for i,base in enumerate(gs):
                g=apply_indep_bg_drift(base,p,bg,rng)
                trace(gs,g,p,d,i,witness)
            shift=witness[d][p]
            up=sum(x["all_inputs"]>x["original"] for x in shift)
            check(dict(up=up,down=len(gs)-up)==a["branches"][p],(d,p,"branches"))
        for p in PROTOS:
            check([sum(z[k] for z in witness[d][p]) for k in ("all_inputs","scored")]==a["total_and_evaluated"][p],(d,p))
    # The Exp 10 timing archive also fingerprints the same Exp 9 inputs independently.
    prev=SUPP/"exp10_efficiency"/"runs"/"cpu.csv"
    with prev.open(encoding="utf-8",newline="") as f:
        known={(z["dataset"],z["protocol"],int(z["window"])):z["graph_sha256"] for z in csv.DictReader(f)
               if z["dataset"] in DATA and z["rep"]=="0"}
    for d in DATA:
        for p,recs in witness[d].items():
            for z in recs:
                check(known[d,p,z["id"]]==z["graph_sha256"],(d,p,z["id"],"Exp 10"))
    save(OUT/"graph_audit.json",dict(data={d:v[2] for d,v in tests.items()},windows=witness,
                                     exp10_sha256=sha(prev),exp10_matched=len(known)))
    # Reuse P0-P4 outputs only for this exact model and input hash. The existing harness
    # independently regenerates all seven graph suites, applies its masks and scores them.
    for e in entries:
        key,d=e["id"],e["dataset"]
        if key not in accepted:
            continue
        gs,bg,a=tests[d]
        model,cache=bundles.pop(key)
        num=0
        def run(g):
            nonlocal num
            j,i=divmod(num,len(gs))
            p=PROTOS[j]
            num+=1
            h=trace(gs,g,p,d,i,witness)
            if j<5:
                signature,pred=cache[p,i]
                check(h==signature,key)
                return pred
            return predict(g)
        with torch.inference_mode():
            metrics=evaluate_with_indep_bg(run,gs,bg,seed=2026,indep_only=True)
        check(num==len(gs)*7 and tuple(metrics)==PROTOS,key)
        validate_metrics(metrics)
        replay=read(OUT/"replay"/(key+".json"))
        check(not differences(metrics,replay["metrics"],PROTOS[:5]),"replay changed")
        full_diff=[]
        if e["variant"]==FULL:
            full_diff=differences(metrics,inventory["exp9_full"][key]["metrics"],PROTOS)
        save(OUT/"raw"/(key+".json"),dict(id=key,dataset=d,seed=e["seed"],variant=e["variant"],
              active_experts=e["active_experts"],checkpoint=e["checkpoint"],sha256=e["sha256"],
              eval_seed=2026,rng=RNG,metrics=metrics,full_exp9_differences=full_diff,
              passed=all(abs(z["delta"])<=1e-4 for z in full_diff)))
        print("Independent",key,*[metrics[p]["macro_f1"] for p in PROTOS[5:]],full_diff,flush=True)
    print("Finished",len(accepted),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("step",choices=("inventory","evaluate"))
    args=ap.parse_args()
    if args.step=="inventory":
        inventory()
    else:
        evaluate()


if __name__=="__main__":
    main()
