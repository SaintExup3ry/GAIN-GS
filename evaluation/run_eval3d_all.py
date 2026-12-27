"""Driver: 3D Gaussian-level instance eval over the 7 Replica scenes (Table 3).
One KDTree assignment per scene; coverage GT set, IoU tau 0.5, floater gate (3x median NN of opacity > 0.5).
Run after eval3d_acc_chamfer.py (Acc / CD are read from its acc_chamfer.json). Writes per-scene
eval3d/metrics_all.json and <model_root>/eval_results.txt (Acc / mIoU / PQ / CD per scene, Office, Room, Mean).
plyfile/numpy/scipy only, seed 42.
"""
import os, glob, json, argparse, numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from evaluation.eval_gaussian3d import (load_pred, load_align, load_gt, instance_metrics,
                             coverage_gt_set)

np.random.seed(42)
SCENES = ["office_0", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]
ROOT = "output/replica"                 # overridden by --model_root
SUFFIX = "_test"                         # overridden by --suffix


def assign_once(model_dir, mesh, info):
    xyz, inst, sem, opac = load_pred(model_dir)
    s, R, t = load_align(model_dir)
    P = (s * (R @ xyz.T).T + t)
    cen, objid, id2 = load_gt(mesh, info)
    d, nn = cKDTree(cen).query(P, k=1)
    gt_near = objid[nn]
    void = (gt_near < len(id2)) & (id2[np.clip(gt_near, 0, len(id2) - 1)] <= 0)
    return inst, opac, d, gt_near, void, id2


def gated_gt(gt_near, void, d, opac, opac_thr):
    gt = gt_near.copy()
    gt[void] = -1
    hi = opac > opac_thr
    med = float(np.median(d[hi])) if hi.any() else float(np.median(d))
    md = 3.0 * med
    gt[d > md] = -1
    return gt, md, float((d > md).mean())


def metric(model_dir, sc):
    inst, opac, d, gt_near, void, id2 = assign_once(
        model_dir, f"data/replica/replica_v1/{sc}/habitat/mesh_semantic.ply",
        f"data/replica/replica_v1/{sc}/habitat/info_semantic.json")
    gt, md, ff = gated_gt(gt_near, void, d, opac, 0.5)
    gt, _ = coverage_gt_set(inst, gt, id2)
    m = instance_metrics(inst, gt, np.ones_like(opac), 0.5); m["floater_frac"] = ff; m["max_dist"] = md
    return m


def main():
    rows = {}
    for sc in SCENES:
        md = f"{ROOT}/{sc}{SUFFIX}"
        m = metric(md, sc)
        os.makedirs(f"{md}/eval3d", exist_ok=True)
        json.dump({"cov_05": {k: v for k, v in m.items() if not isinstance(v, list)}},
                  open(f"{md}/eval3d/metrics_all.json", "w"), indent=2)
        ac = json.load(open(f"{md}/eval3d/acc_chamfer.json"))
        rows[sc] = [ac["point_acc"], m["mIoU"], m["pq"] * 100, ac["mean_chamfer"]]

    lines = [f"[{sc}] Acc={r[0]:.3f} mIoU={r[1]:.3f} PQ={r[2]:.1f} CD={r[3]:.3f}" for sc, r in rows.items()]
    for name, ss in [("Office", SCENES[:4]), ("Room", SCENES[4:]), ("Mean", SCENES)]:
        r = np.mean([rows[sc] for sc in ss], 0)
        lines.append(f"[{name}] Acc={r[0]:.3f} mIoU={r[1]:.3f} PQ={r[2]:.1f} CD={r[3]:.3f}")
    open(f"{ROOT}/eval_results.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_root", default="output/replica")
    ap.add_argument("--suffix", default="_test")
    a = ap.parse_args()
    ROOT, SUFFIX = a.model_root, a.suffix
    main()
