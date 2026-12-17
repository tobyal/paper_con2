"""Untimed numerical repeatability check. No timing records or classification metrics."""
import os
import sys
from pathlib import Path
from supp_exp11_ugr16_efficiency import (OUT, read, save, require, fixed_model, settings, preprocess, graph,
                                        check_graph, infer, write_rows, digest, np)


def main(raw):
    env = read(OUT/"environment.json")
    os.environ["CUDA_VISIBLE_DEVICES"] = env["gpu"]["uuid"]
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net, info = fixed_model(torch)
    require(info["sha256"]==env["model"]["sha256"],"checkpoint mismatch")
    windows,mu,sd = settings(raw)
    rows = []
    with torch.inference_mode():
        for w in windows:
            parts,counts = preprocess((raw/w["file"]).read_bytes(),mu,sd)
            g = graph(parts,w["graph_id"])
            check_graph(w,g,counts)
            # Only the unmodified graph is common to the two complete forwards.
            a = infer(net,g,torch)
            b = infer(net,g,torch)
            require(a.shape==b.shape==(w["flows"],) and np.isfinite(a).all() and np.isfinite(b).all(),w["file"])
            delta = np.abs(a.astype(np.float64)-b)
            rows.append(dict(graph_id=w["graph_id"],flows=w["flows"],sum_abs_diff=float(delta.sum()),
                             max_abs_diff=float(delta.max()),above_1e_minus_5=int((delta>1e-5).sum()),
                             threshold_crossings=int(((a>=.5)!=(b>=.5)).sum())))
            if len(rows)%60==0:
                print(len(rows),"windows checked",flush=True)
    write_rows(OUT/"output_check.csv",rows)
    summary = dict(scope="untimed duplicate exact forward on each independently reconstructed raw graph",
                   checkpoint_sha256=info["sha256"],script_sha256=digest(Path(__file__)),
                   windows=len(rows),flows=sum(r["flows"] for r in rows),
                   max_abs_diff=max(r["max_abs_diff"] for r in rows),
                   mean_abs_diff=sum(r["sum_abs_diff"] for r in rows)/sum(r["flows"] for r in rows),
                   above_1e_minus_5=sum(r["above_1e_minus_5"] for r in rows),
                   threshold_crossings=sum(r["threshold_crossings"] for r in rows))
    save(OUT/"output_check.json",summary)
    print(summary)


if __name__=="__main__":
    main(Path(sys.argv[1]))
