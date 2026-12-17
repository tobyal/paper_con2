"""CPU forest timings. Save all measured graph replays in the order executed."""
from exp10_common import (OUT, REF, RF, FIELDS, graphs, forest, write_csv, json_out, check)
import numpy as np
from time import perf_counter_ns
from datetime import datetime
import platform, sklearn


def main():
    path=OUT/"runs"/"cpu.csv"
    check(not path.exists(),"CPU timing file already present")
    clf,meta=forest()
    meta.update(start=datetime.now().isoformat(),host=platform.node(),sklearn=sklearn.__version__,
                cpu=next(line.split(":",1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")))
    result=[]
    for i,(info,inputs) in enumerate(graphs()):
        a=inputs[2]
        scale=info["workload"]=="scale"
        if scale or i==3:
            for _ in range(20):
                prob=clf.predict_proba(a)[:,1]
            check(np.isfinite(prob).all(),info)
        for j in range(100 if scale else 3):
            begin=perf_counter_ns()
            prob=clf.predict_proba(a)[:,1]
            elapsed=(perf_counter_ns()-begin)*1e-6
            result.append(dict(**info,method=RF,scope="host",rep=j,order=0,latency_ms=f"{elapsed:.8f}",
                               peak_gpu_mb="",extra_gpu_mb=""))
        if scale or i%100==0:
            print(datetime.now().isoformat(),i,info["dataset"],info["protocol"],len(result),flush=True)
    check(len(result)==3828,len(result))
    meta.update(end=datetime.now().isoformat(),rows=len(result),reference=REF)
    write_csv(path,result,FIELDS)
    json_out(OUT/"runs"/"cpu.json",meta)
    print("Done",meta)


if __name__=="__main__":
    main()
