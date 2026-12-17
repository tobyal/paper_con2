"""Export sampled GPU contention without publishing other processes' identities."""
from collections import defaultdict
from statistics import fmean
from exp10_common import OUT, write_csv, read, check


def load_stats(single=False):
    monitor=OUT/"monitor"
    dest=OUT if single else OUT/"shared_four_gpu"
    dest.mkdir(exist_ok=True)
    workers={i:read(OUT/"runs"/("single0" if single else f"gpu{i}")/"environment.json") for i in range(1 if single else 4)}
    samples=defaultdict(lambda:[0,0,0])
    for line in (monitor/"active.log").read_text().splitlines():
        c=line.split()
        if len(c)<6 or c[0].startswith("#") or c[3]!="C" or not c[2].isdigit():
            continue
        i=int(c[1])
        if i not in workers:
            continue
        w=workers[i]
        stamp=c[0]
        if not (w["start"][11:19]<=stamp<=w["end"][11:19]):
            continue
        d=samples[i,stamp]
        sm=int(c[4]) if c[4].isdigit() else 0
        if int(c[2])==w["pid"]:
            d[0]+=sm
        else:
            d[1]+=sm
            d[2]+=int(sm>0)
    exported=[dict(device=f"gpu{i}",time=stamp,worker_sm_pct=a,other_sum_sm_pct=b,other_active_processes=n)
              for (i,stamp),(a,b,n) in sorted(samples.items())]
    write_csv(dest/"device_load.csv",exported)
    rec=[]
    for i in workers:
        subset=[r for r in exported if r["device"]==f"gpu{i}"]
        check(subset,("missing load data",i))
        util=[r["other_sum_sm_pct"] for r in subset]
        rec.append(dict(device=f"gpu{i}",samples=len(subset),other_active_samples=sum(u>0 for u in util),
                        other_active_pct=round(100*fmean(u>0 for u in util),2),
                        mean_worker_sm_pct=round(fmean(r["worker_sm_pct"] for r in subset),2),
                        mean_other_sum_sm_pct=round(fmean(util),2)))
    write_csv(dest/"load_summary.csv",rec)
    phase_stats=[]
    for i in workers:
        stem="single0" if single else f"gpu{i}"
        starts={}
        for line in (monitor/(stem+".log")).read_text().splitlines():
            c=line.split()
            if len(c)<3 or "T" not in c[0]:
                continue
            if c[1]=="start":
                starts[c[3]]=c[0]
            elif c[1]=="saved":
                name=c[2].removesuffix(".csv")
                start=starts[name]
                subset=[r for r in exported if r["device"]==f"gpu{i}" and start[11:19]<=r["time"]<=c[0][11:19]]
                phase_stats.append(dict(device=f"gpu{i}",phase=name,start=start,end=c[0],
                    samples=len(subset),other_active_samples=sum(r["other_sum_sm_pct"]>0 for r in subset)))
    write_csv(dest/"phase_load.csv",phase_stats)
    print(rec)


if __name__=="__main__":
    load_stats()
    load_stats(True)
