"""Exp 12 tables. Rebuild from the archived JSON with only the Python standard library."""
import csv
import json
from collections import Counter
from statistics import mean
from decimal import Decimal
from fractions import Fraction

from supp_exp12_ablation_indepbg import (OUT, DATA, TAGS, FULL, MASKS, SEEDS, PROTOS, METRICS,
                                        RNG, read, check, validate_metrics, ident, sha)

NAMES={k:("SENSE-MoE" if k==FULL else "w/o "+k[3:]) for k in TAGS}
COLUMNS=("Original","Seen Drift","Flow Statistic Drift","Graph Expansion","Combined Drift")
GROUPS=((0,),(1,2,3),(4,),(5,),(6,))
PAIRS=tuple((d,s) for d in DATA for s in SEEDS)


def table(path,rows,cols=None):
    with (OUT/path).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def f4(v):
    return f"{Decimal(v.numerator)/Decimal(v.denominator):.4f}"


def pp(v):
    return f"{float(v)*100:+.4f}"


def score(metrics):
    vals=[Fraction(str(metrics[p]["macro_f1"])) for p in PROTOS if p in metrics]
    return [mean(vals[i] for i in inds) for inds in GROUPS if max(inds)<len(vals)]


def averages(values,tag,pairs):
    return [mean(values[(tag,*pair)][i] for pair in pairs) for i in range(len(values[(tag,*pairs[0])]))]


def comparisons(e,obs,hist,protocols):
    diffs=[]
    for p in protocols:
        for m in METRICS:
            a,b=obs[p][m],hist[p][m]
            delta=round(a-b,6)
            diffs.append(dict(id=e["id"],protocol=p,metric=m,historical=f"{b:.4f}",replay=f"{a:.4f}",
                              delta=f"{delta:+.4f}",status="exact" if delta==0 else
                              "one_unit" if abs(delta)<=1e-4 else "review"))
    return diffs


def run():
    inventory=read(OUT/"inventory.json")
    graph=read(OUT/"graph_audit.json")
    gate=read(OUT/"replay_gate.json")
    env=read(OUT/"environment.json")
    check(tuple(env["protocols"])==PROTOS and env["rng"]==RNG and not env["training"] and
          not env["recalibration"] and env["fuse_mode"]=="prob","settings")
    by_id={e["id"]:e for e in inventory["entries"]}
    check(len(by_id)==45==len(inventory["entries"]),"inventory length")
    check(len({e["sha256"] for e in by_id.values() if e["status"]=="loaded"})==
          sum(e["status"]=="loaded" for e in by_id.values()),"reused file")
    data,archive,legacy,extra,excluded,raw={},{},[],[],[],[]
    for tag in TAGS:
        for ds,seed in PAIRS:
            key=ident(tag,ds,seed)
            e=by_id[key]
            check((e["dataset"],e["seed"],e["variant"])==(ds,seed,tag),key)
            check(tuple(e["active_experts"])==MASKS[tag],key)
            if e["status"]!="loaded":
                excluded.append(dict(id=key,reason=e["status"]+" "+e["reason"]))
                continue
            replay=read(OUT/"replay"/(key+".json"))
            check(replay["id"]==key and set(replay["metrics"])==set(PROTOS[:5]),key)
            validate_metrics(replay["metrics"],PROTOS[:5])
            archive[tag,ds,seed]=score(e["historical"])
            comp=comparisons(e,replay["metrics"],e["historical"],PROTOS[:5])
            legacy.extend(comp)
            ok=all(x["status"]!="review" for x in comp)
            check(replay["passed"]==ok==(key in gate["eligible"]),key)
            if not ok:
                excluded.append(dict(id=key,reason="P0-P4 mismatch"))
                continue
            r=read(OUT/"raw"/(key+".json"))
            check(all(e[k]==r[k] for k in ("id","dataset","seed","variant","sha256","active_experts","checkpoint")),key)
            m=r["metrics"]
            check(tuple(m)==PROTOS and r["rng"]==RNG and r["eval_seed"]==2026,key)
            validate_metrics(m)
            check({p:m[p] for p in PROTOS[:5]}==replay["metrics"],key)
            if tag==FULL:
                diff=comparisons(e,m,inventory["exp9_full"][key]["metrics"],PROTOS)
                extra.extend(diff)
                ok=all(z["status"]!="review" for z in diff)
            check(ok==r["passed"],key)
            for p in PROTOS:
                raw.append(dict(variant=NAMES[tag],dataset=ds,seed=seed,protocol=p,eval_rng=RNG[p],
                                **{k:f"{m[p][k]:.4f}" for k in METRICS},eligible=ok,file="raw/"+key+".json"))
            if ok:
                data[tag,ds,seed]=score(m)
            else:
                excluded.append(dict(id=key,reason="Exp 9 mismatch"))
    common=[pair for pair in PAIRS if all((tag,*pair) in data for tag in TAGS)]
    table("all_protocols.csv",raw)
    table("p0_p4_comparison.csv",legacy)
    if extra:
        table("full_exp9_comparison.csv",extra)
    table("exclusions.csv",excluded,["id","reason"])
    check(common,"No common matched scope; see exclusions.csv")
    val={k:averages(data,k,common) for k in TAGS}
    def row(k,v,fun=f4):
        return dict(Variant=NAMES[k],**{c:fun(x) for c,x in zip(COLUMNS,v)})
    table("table_iii_b.csv",[row(k,val[k]) for k in TAGS])
    table("by_dataset.csv",[dict(dataset=d,**row(k,averages(data,k,[p for p in common if p[0]==d])))
                            for d in DATA if any(p[0]==d for p in common) for k in TAGS])
    table("by_seed.csv",[dict(dataset=d,seed=s,**row(k,data[k,d,s])) for k in TAGS for d,s in common])
    table("drop_from_original_pp.csv",[row(k,[val[k][0]-x for x in val[k]],pp) for k in TAGS])
    changes=[]
    for k in TAGS[:-1]:
        for i,c in enumerate(COLUMNS):
            base=val[FULL][0]-val[k][0]
            delta=val[FULL][i]-val[k][i]
            pairs=[data[FULL,d,s][i]-data[k,d,s][i] for d,s in common]
            check(mean(pairs)==delta,c)
            changes.append(dict(variant=NAMES[k],condition=c,full_minus_ablation_pp=pp(delta),
                                relative_to_original_pp=pp(delta-base),full_wins=sum(x>0 for x in pairs),
                                ties=sum(x==0 for x in pairs),ablation_wins=sum(x<0 for x in pairs),
                                **{d:pp(mean(pairs[j] for j,p in enumerate(common) if p[0]==d))
                                   for d in DATA if any(p[0]==d for p in common)}))
    table("expert_contributions.csv",changes)
    historic=[]
    for k in TAGS:
        old=averages(archive,k,common)
        if k==FULL:
            old=averages({(FULL,d,s):score(inventory["exp9_full"][ident(FULL,d,s)]["metrics"])
                          for d,s in common},FULL,common)
        for i,x in enumerate(old):
            historic.append(dict(variant=NAMES[k],condition=COLUMNS[i],reference=f4(x),
                                 replay=f4(val[k][i]),difference_pp=pp(val[k][i]-x)))
    table("history_means.csv",historic)
    audits=[]
    for d in DATA:
        a=graph["data"][d]
        for p in PROTOS:
            gs=graph["windows"][d][p]
            cnt=[sum(g[k] for g in gs) for k in ("all_inputs","scored")]
            check(cnt==a["total_and_evaluated"][p] and len(gs)==a["graphs"]["test"],(d,p))
            branch=Counter({m:sum(g["all_inputs"]==g["original"]*m for g in gs) for m in (3,4,5)})
            down=sum(g["all_inputs"]<g["original"] for g in gs)
            if p in PROTOS[5:]:
                check(sum(branch.values())+down==len(gs) and all(g["scored"]==min(g["original"],g["all_inputs"]) for g in gs),p)
                check(a["branches"][p]==dict(up=sum(branch.values()),down=down),p)
            audits.append(dict(dataset=d,protocol=p,rng=RNG[p],graphs=len(gs),inputs=cnt[0],scored=cnt[1],
                               up3=branch[3],up4=branch[4],up5=branch[5],down=down,pool_source=a["pool_source"],
                               pool_size=a["bg_size"]))
    table("protocol_audit.csv",audits)
    check(sum(r["graphs"] for r in audits)==graph["exp10_matched"],"Exp 10 graphs")
    summary=dict(inventory=len(by_id),loaded=sum(e["status"]=="loaded" for e in by_id.values()),
                 missing_unused=[k for k,e in by_id.items() if e.get("unused_missing")],
                 eligible=len(data),exclusions=excluded,matched_pairs=common,raw_rows=len(raw),
                 new_rows=sum(r["protocol"] in PROTOS[5:] for r in raw),
                 old_comparisons=Counter(x["status"] for x in legacy),
                 exp9_comparisons=Counter(x["status"] for x in extra),
                 graphs_checked=graph["exp10_matched"],full_scope=len(common)==9,
                 table_complete=len(common)==9 and len(raw)==315,
                 metric_sha256={f.relative_to(OUT).as_posix():sha(f) for f in sorted(OUT.rglob("*.json"))
                                if f.name!="summary_audit.json"})
    (OUT/"summary_audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in summary.items() if k!="metric_sha256"})


if __name__=="__main__":
    run()
