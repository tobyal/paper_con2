"""Read-only cross-check of the Exp 12 exports. Optionally recheck original server inputs."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean

ROOT=Path(__file__).resolve().parents[1]
O=ROOT/"results/supplementary/exp12_ablation_indepbg"
LABELS=("w/o Flow","w/o Phys","w/o Rel","w/o Topo","SENSE-MoE")
TAGS=("wo_Flow","wo_Phys","wo_Rel","wo_Topo","SENSE_MoE")
DATA=("unsw_nb15","cic_infiltration","ton_iot_crossday")
P=("P0_IID","P1_StatDrift","P2_ScaleDown","P3_JointDrift","P4_Unseen_MultScale","P5_IndepBG","P6_IndepBG")
KEYS=("macro_f1","mal_f1","acc","roc_auc","pr_auc")
COLS=("Original","Seen Drift","Flow Statistic Drift","Graph Expansion","Combined Drift")


def check(ok,context):
    if not ok:
        raise ValueError(context)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(name):
    with (O/name).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def equal(a,b):
    check(math.isclose(float(a),b,abs_tol=0.00005000001),(a,b))


def verify(server):
    audit=read(O/"summary_audit.json")
    for f,h in audit["metric_sha256"].items():
        check(digest(O/f)==h,f)
    check(audit["full_scope"] and audit["table_complete"] and not rows("exclusions.csv"),"incomplete scope")
    inventory=read(O/"inventory.json")
    listed={v["id"]:v for v in inventory["entries"]}
    graph=read(O/"graph_audit.json")
    if server:
        for path,h in read(O/"environment.json")["sha256"].items():
            check(digest(ROOT/path)==h,path)
        for d in DATA:
            check(digest(ROOT/"data/processed"/(d+".npz"))==graph["data"][d]["dataset_sha256"],d)
    records=rows("all_protocols.csv")
    indexes={(v["variant"],v["dataset"],int(v["seed"]),v["protocol"]):v for v in records}
    check(len(indexes)==len(records)==315,"coverage")
    hist,extra,seen_hashes=0,0,set()
    values={}
    for j,(tag,label) in enumerate(zip(TAGS,LABELS)):
        for d in DATA:
            for s in (42,100,202):
                key=f"{tag}_{d}_seed{s}"
                e=listed[key]
                r=read(O/"raw"/(key+".json"))
                check(r["passed"] and r["active_experts"]==[n!=j for n in range(4)],key)
                check(e["checkpoint"].endswith("/"+key+".pt") and r["sha256"]==e["sha256"] and e["crc_ok"],key)
                seen_hashes.add(e["sha256"])
                if server:
                    check(digest(ROOT/e["checkpoint"])==e["sha256"],key)
                    check(digest(ROOT/e["archive"])==e["archive_sha256"],key)
                    h=read(ROOT/e["archive"])[tag]
                else:
                    h=e["historical"]
                if tag=="SENSE_MoE":
                    z=inventory["exp9_full"][key]
                    if server:
                        check(digest(ROOT/z["file"])==z["sha256"],key)
                        source=read(ROOT/z["file"])["routers"]["SENSE_Router"]
                    else:
                        source=z["metrics"]
                m=r["metrics"]
                check(set(m)==set(P),key)
                for i,p in enumerate(P):
                    exported=indexes[label,d,s,p]
                    check(r["rng"][p]==int(exported["eval_rng"])==2026+100*i,key)
                    for metric in KEYS:
                        v=m[p][metric]
                        check(0<=v<=1 and v==float(exported[metric]),(key,p,metric))
                        if i<5:
                            check(v==h[p][metric],(key,p,metric,v,h[p][metric]))
                            hist+=1
                        if tag=="SENSE_MoE":
                            check(abs(v-source[p][metric])<=0.0001000001,(key,p,metric,v,source[p][metric]))
                            extra+=1
                v=[m[p]["macro_f1"] for p in P]
                values[label,d,s]=[v[0],fmean(v[1:4]),*v[4:]]
    check(len(seen_hashes)==45,"weights not distinct")
    def average(label,i,d=None):
        return fmean(v[i] for (k,ds,seed),v in values.items() if k==label and (not d or d==ds))
    for fname,n in [("table_iii_b.csv",5),("by_dataset.csv",15),("by_seed.csv",45),("drop_from_original_pp.csv",5)]:
        result=rows(fname)
        check(len(result)==n,fname)
        for row in result:
            k,d=row["Variant"],row.get("dataset")
            for i,c in enumerate(COLS):
                v=average(k,i,d)
                if "seed" in row:
                    v=values[k,d,int(row["seed"])][i]
                if fname.startswith("drop_"):
                    v=100*(average(k,0)-v)
                equal(row[c],v)
    for x in rows("expert_contributions.csv"):
        k,i=x["variant"],COLS.index(x["condition"])
        diff=average(LABELS[-1],i)-average(k,i)
        equal(x["full_minus_ablation_pp"],100*diff)
        equal(x["relative_to_original_pp"],100*(diff-average(LABELS[-1],0)+average(k,0)))
        for d in DATA:
            equal(x[d],100*(average(LABELS[-1],i,d)-average(k,i,d)))
    print("Verified",len(seen_hashes),"distinct checkpoints,",hist,"P0-P4 values,",extra,"Exp 9 comparisons,",len(records),"records")


if __name__=="__main__":
    verify("--server" in sys.argv)
