import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con2/src")
from eval_harness import load_dataset_graphs, evaluate_predictor_on_suite
from invmoe_v3 import train_invmoe_v3

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--out_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_con2/results/invmoe_v3")
    ap.add_argument("--tag", default="InvMoE_v3")
    ap.add_argument("--no_flow", action="store_true")
    ap.add_argument("--no_phys", action="store_true")
    ap.add_argument("--no_rel", action="store_true")
    ap.add_argument("--no_topo", action="store_true")
    ap.add_argument("--no_shift_sensor", action="store_true")
    ap.add_argument("--no_edge_ood", action="store_true")
    ap.add_argument("--no_val_prior", action="store_true")
    ap.add_argument("--no_temp_cal", action="store_true")
    ap.add_argument("--no_conf_bonus", action="store_true")
    ap.add_argument("--no_s1_aug", action="store_true")
    ap.add_argument("--lambda_min", type=float, default=1.0)
    ap.add_argument("--prior_scale", type=float, default=0.45)
    ap.add_argument("--fuse_mode", default="prob")
    ap.add_argument("--epochs_s1", type=int, default=36)
    ap.add_argument("--epochs_s2", type=int, default=12)
    ap.add_argument("--eval_experts", action="store_true")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    data = load_dataset_graphs(args.dataset)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    D = meta["feat_dim"]
    os.makedirs(args.out_dir, exist_ok=True)
    out_file = os.path.join(args.out_dir, f"{args.tag}_{args.dataset}_seed{args.seed}.json")

    active = (not args.no_flow, not args.no_phys, not args.no_rel, not args.no_topo)
    t0 = time.time()
    m = train_invmoe_v3(
        tr, va, D, device, seed=args.seed,
        epochs_s1=args.epochs_s1, epochs_s2=args.epochs_s2,
        active_experts=active,
        use_shift_sensor=not args.no_shift_sensor,
        use_edge_ood=not args.no_edge_ood,
        use_val_prior=not args.no_val_prior,
        use_temp_cal=not args.no_temp_cal,
        use_conf_bonus=not args.no_conf_bonus,
        lambda_min=args.lambda_min,
        prior_scale=args.prior_scale,
        fuse_mode=args.fuse_mode,
        use_s1_aug=not args.no_s1_aug,
    )
    tr_time = time.time() - t0

    modes = [(args.tag, "invmoe")]
    if args.eval_experts:
        modes += [(f"{args.tag}_Flow", "flow"), (f"{args.tag}_Phys", "phys"), (f"{args.tag}_Rel", "rel"), (f"{args.tag}_Topo", "topo")]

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
        res["val_f1s"] = [round(float(v), 4) for v in m.val_f1s.cpu().tolist()]
        res["val_prior"] = [round(float(v), 3) for v in m.val_prior.cpu().tolist()]
        res["expert_temps"] = [round(float(v), 3) for v in m.expert_temps.cpu().tolist()]
        out[mtag] = res
        print(f"[{args.dataset}|s{args.seed}] {mtag:20s} | IID={res['SUMMARY']['IID_macro_f1']:.4f} | MalDrift={res['SUMMARY']['MalMoE_drift_macro_f1']:.4f} | Unseen={res['SUMMARY']['Unseen_drift_macro_f1']:.4f} | AllDrift={res['SUMMARY']['All_drift_macro_f1']:.4f} | Overall={res['SUMMARY']['Overall_macro_f1']:.4f} ({tr_time:.1f}s)", flush=True)

    ckpt_dir = os.path.join(args.out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(m.state_dict(), os.path.join(ckpt_dir, f"{args.tag}_{args.dataset}_seed{args.seed}.pt"))
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

if __name__ == "__main__":
    main()
