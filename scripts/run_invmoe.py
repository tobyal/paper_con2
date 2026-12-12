import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, evaluate_predictor_on_suite
from invmoe import train_invmoe

def run_invmoe_exp(ds_name, seed, gpu_id, out_dir, tag="InvMoE",
                   use_phys=True, use_rel=True, use_topo=True,
                   use_shift_sensor=True, use_edge_ood=True, fuse_mode="prob",
                   use_s1_aug=True, epochs_s1=35, epochs_s2=20, hidden_dim=128,
                   eval_experts=False):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    data = load_dataset_graphs(ds_name)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"{tag}_{ds_name}_seed{seed}.json")

    t0 = time.time()
    m = train_invmoe(
        tr, va, D, device, seed=seed,
        epochs_s1=epochs_s1, epochs_s2=epochs_s2, hidden_dim=hidden_dim,
        use_phys=use_phys, use_rel=use_rel, use_topo=use_topo,
        use_shift_sensor=use_shift_sensor, use_edge_ood=use_edge_ood,
        fuse_mode=fuse_mode, use_s1_aug=use_s1_aug,
    )
    tr_time = time.time() - t0

    modes = [(tag, "invmoe")]
    if eval_experts:
        modes += [(f"{tag}_PhysOnly", "phys_only"), (f"{tag}_RelOnly", "rel_only"), (f"{tag}_TopoOnly", "topo_only")]

    out = {}
    for mtag, mode in modes:
        def _pred(g, _mode=mode):
            return m.predict_probs(
                torch.as_tensor(g.src, device=device),
                torch.as_tensor(g.dst, device=device),
                torch.as_tensor(g.X, device=device),
                g.num_nodes, mode=_mode
            ).cpu().numpy()
        res = evaluate_predictor_on_suite(_pred, te, seed=2026)
        res["train_time_s"] = round(tr_time, 2)
        res["params"] = int(sum(p.numel() for p in m.parameters()))
        out[mtag] = res
        print(f"[{ds_name}|s{seed}] {mtag:20s} | IID={res['SUMMARY']['IID_macro_f1']:.4f} | MalDrift={res['SUMMARY']['MalMoE_drift_macro_f1']:.4f} | Unseen={res['SUMMARY']['Unseen_drift_macro_f1']:.4f} | AllDrift={res['SUMMARY']['All_drift_macro_f1']:.4f} | Overall={res['SUMMARY']['Overall_macro_f1']:.4f} ({tr_time:.1f}s)", flush=True)

    # Also save model checkpoint for calibration/routing/throughput audits
    ckpt_dir = os.path.join(out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(m.state_dict(), os.path.join(ckpt_dir, f"{tag}_{ds_name}_seed{seed}.pt"))

    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--out_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_con2/results/invmoe_v1")
    ap.add_argument("--tag", default="InvMoE_v1")
    ap.add_argument("--no_phys", action="store_true")
    ap.add_argument("--no_rel", action="store_true")
    ap.add_argument("--no_topo", action="store_true")
    ap.add_argument("--no_shift_sensor", action="store_true")
    ap.add_argument("--no_edge_ood", action="store_true")
    ap.add_argument("--no_s1_aug", action="store_true")
    ap.add_argument("--fuse_mode", default="prob")
    ap.add_argument("--epochs_s1", type=int, default=35)
    ap.add_argument("--epochs_s2", type=int, default=20)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--eval_experts", action="store_true")
    args = ap.parse_args()
    run_invmoe_exp(
        args.dataset, args.seed, args.gpu, args.out_dir, tag=args.tag,
        use_phys=not args.no_phys, use_rel=not args.no_rel, use_topo=not args.no_topo,
        use_shift_sensor=not args.no_shift_sensor, use_edge_ood=not args.no_edge_ood,
        fuse_mode=args.fuse_mode, use_s1_aug=not args.no_s1_aug,
        epochs_s1=args.epochs_s1, epochs_s2=args.epochs_s2, hidden_dim=args.hidden_dim,
        eval_experts=args.eval_experts,
    )
