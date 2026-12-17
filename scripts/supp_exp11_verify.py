"""Independent check of the published timing tables, using only Python's standard library."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import quantiles, median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/supplementary/exp11_ugr16_efficiency"
STAGES = {"preprocess": ("p0_ns","p1_ns"), "graph": ("p1_ns","p2_ns"),
          "inference": ("p2_ns","p3_ns"), "total": ("start_ns","end_ns")}


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def equal(actual, target):
    check(math.isclose(float(actual),float(target),rel_tol=1e-12,abs_tol=0.0000011),(actual,target))


def stage_check(group, result, s, prefix=""):
    a,b = STAGES[s]
    d = [int(r[b])-int(r[a]) for r in group]
    total = sum(d)
    v = [z/1e6 for z in d]
    equal(result[prefix+"mean_ms"],sum(v)/len(v))
    equal(result[prefix+"median_ms"],median(v))
    equal(result[prefix+"p95_ms"],quantiles(v,n=100,method="inclusive")[94])
    equal(result[prefix+"max_ms"],max(v))
    equal(result[prefix+"cumulative_s"],total/1e9)
    equal(result[prefix+"flows_s"],sum(int(r["probability_count"]) for r in group)/(total/1e9))
    equal(result[prefix+"cpu_peak_rss_mb"],max(int(r[s+"_rss_peak_bytes"]) for r in group)/1e6)
    gpu = "gpu_peak_bytes" if s in ("inference","total") else "gpu_resident_bytes"
    equal(result[prefix+"gpu_peak_allocated_mb"],max(int(r[gpu]) for r in group)/1e6)


def verify():
    audit = json.loads((OUT/"efficiency_audit.json").read_text(encoding="utf-8"))
    for name, value in audit["files_sha256"].items():
        check(hashlib.sha256((OUT/name).read_bytes()).hexdigest()==value,name)
    raw = read("raw_timings.csv")
    check(len(raw)==717 and sum(int(x["flows"]) for x in raw)==29962521,"total flow count")
    for rep in ("1","2","3"):
        part = [x for x in raw if x["repeat"]==rep]
        check([int(x["graph_id"]) for x in part]==list(range(288,527)),rep)
        check(sum(int(x["flows"]) for x in part)==9987507,rep)
    summary = read("efficiency_summary.csv")
    for r in summary:
        stage_check(raw,r,r["stage"])
    condensed = read("table_v.csv")
    check(len(condensed)==4 and all(all(s[k]==v for k,v in z.items()) for z,s in zip(condensed,summary)),"Table V")
    capacity = read("processing_capacity.csv")[0]
    equal(capacity["overall_flows_s"],summary[-1]["flows_s"])
    equal(capacity["average_flows_per_graph"],9987507/239)
    equal(capacity["largest_graph_mean_ms"],sum(int(x["total_ns"]) for x in raw if x["graph_id"]=="440")/3e6)
    checks = 4
    for fname,field,count in [("efficiency_per_window","graph_id",239),("efficiency_by_time_block","block",5),
                              ("efficiency_by_repeat","repeat",3)]:
        results = read(fname+".csv")
        check(len(results)==count and {r[field] for r in results}=={r[field] for r in raw},fname)
        for result in results:
            group = [r for r in raw if r[field]==result[field]]
            flows = {r["graph_id"]:int(r["flows"]) for r in group}
            equal(result["windows"],len(flows))
            equal(result["flows"],sum(flows.values()))
            equal(result["observations"],len(group))
            equal(result["windows_exceeding_30s"],len({r["graph_id"] for r in group if int(r["total_ns"])>30_000_000_000}))
            for s in STAGES:
                stage_check(group,result,s,s+"_")
                checks+=1
    cap = audit["capacity"]
    equal(cap["mean_budget_pct"],sum(int(x["total_ns"]) for x in raw)/len(raw)/3e8)
    equal(cap["p95_budget_pct"],quantiles([int(x["total_ns"]) for x in raw],n=100,method="inclusive")[94]/3e8)
    equal(cap["windows_exceeding_30s"],len({r["graph_id"] for r in raw if int(r["total_ns"])>30_000_000_000}))
    check(audit["largest_graph"]["graph_id"]==440 and audit["largest_graph"]["flows"]==178842,"peak")
    text = (ROOT/"EXP11_UGR16_EFFICIENCY_REPORT.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)",text)
    check(len(links)>=7 and all((ROOT/p).is_file() for p in links),"report links")
    print("OK:",checks,"stage summaries,",len(links),"report links, 239 x 3 original windows")


if __name__=="__main__":
    verify()
