"""3D per-point instance accuracy + per-instance Chamfer distance (Replica).

No GT-side Hungarian matching / per-object mIoU. Instead:
  * each predicted instance is mapped to its DOMINANT GT object (majority vote of the
    GT labels of its Gaussians);
  * point_acc = fraction of valid Gaussians whose dominant-GT(pred) == its own GT;
  * per-instance Chamfer = symmetric Chamfer distance (mesh frame, metres) between a
    predicted instance's Gaussian points and its dominant GT object's mesh points.

GT label per Gaussian = object_id of nearest GT mesh face (opacity-aware floater gate,
void faces ignored, optional --rs_filter to reduced-set objects). align.json from
eval3d_align.py must already exist per model_dir.
"""
import os, json, argparse
import numpy as np
from scipy.spatial import cKDTree
from evaluation.eval_gaussian3d import load_pred, load_align, load_gt, rs_instance_ids

np.random.seed(42)
OPACITY_THR = 0.5
SCENES = ["office_0", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]


def eval_scene(model_dir, mesh, info, rs_root=None, gate=True, weight_mode="none"):
    xyz, inst, sem, opac = load_pred(model_dir)
    s, R, t = load_align(model_dir)
    P = (s * (R @ xyz.T).T + t)                                  # COLMAP -> mesh frame
    cen, objid, id2 = load_gt(mesh, info)
    d, nn = cKDTree(cen).query(P, k=1)
    gt = objid[nn].copy()
    void = (gt < len(id2)) & (id2[np.clip(gt, 0, len(id2) - 1)] <= 0)
    gt[void] = -1
    if gate:                                                     # opacity-aware floater gate
        hi = opac > OPACITY_THR
        med = float(np.median(d[hi])) if hi.any() else float(np.median(d))
        gt[d > 3.0 * med] = -1
    if rs_root:                                                  # reduced-set (m2f) objects only
        gt[~np.isin(gt, rs_instance_ids(rs_root))] = -1

    valid = gt >= 0
    pi, gi = inst[valid], gt[valid]
    w = opac[valid] if weight_mode == "opacity" else np.ones(valid.sum())

    # map each predicted instance -> dominant GT object (weighted majority)
    dom = {}
    for p in np.unique(pi):
        labs = gi[pi == p]; ww = w[pi == p]
        u = np.unique(labs)
        dom[p] = int(u[np.argmax([ww[labs == c].sum() for c in u])])
    pred_gt = np.array([dom[p] for p in pi])
    correct = pred_gt == gi
    point_acc = float(w[correct].sum() / max(w.sum(), 1e-12))

    # per-instance: accuracy (purity vs dominant GT) + symmetric Chamfer
    Pv = P[valid]
    rows = []
    for p in np.unique(pi):
        if p <= 0:
            continue
        g = dom[p]
        sel = pi == p
        A = Pv[sel]                                             # predicted instance Gaussians
        B = cen[objid == g]                                    # GT object face centroids
        if len(A) < 1 or len(B) < 1:
            continue
        lab = gi[sel]; wsel = w[sel]
        acc = float(wsel[lab == g].sum() / max(wsel.sum(), 1e-12))  # purity: frac matching dominant GT
        dA, _ = cKDTree(B).query(A)
        dB, _ = cKDTree(A).query(B)
        cd = float(dA.mean() + dB.mean())
        rows.append(dict(pred_id=int(p), gt_obj=int(g), n_gauss=int(len(A)),
                         acc=round(acc, 4), chamfer=cd))
    mean_cd = float(np.mean([r["chamfer"] for r in rows])) if rows else float("nan")
    return dict(point_acc=point_acc, n_valid=int(valid.sum()), n_inst=len(rows),
                mean_chamfer=mean_cd, instances=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation_root", default="output/replica_best")
    ap.add_argument("--suffix", default="_test")
    ap.add_argument("--rs_filter", action="store_true")
    ap.add_argument("--preprocess_root", default="data/replica_preprocess")
    ap.add_argument("--weight", choices=["none", "opacity"], default="none")
    ap.add_argument("--scene", default=None)
    a = ap.parse_args()
    scenes = [a.scene] if a.scene else SCENES

    print(f"{'scene':10s}{'point_acc':>11}{'n_inst':>8}{'mean_CD(m)':>12}{'n_valid':>10}")
    accs, cds = [], []
    for sc in scenes:
        md = f"{a.ablation_root}/{sc}{a.suffix}"
        rs = f"{a.preprocess_root}/{sc}" if a.rs_filter else None
        r = eval_scene(md, f"data/replica/replica_v1/{sc}/habitat/mesh_semantic.ply",
                       f"data/replica/replica_v1/{sc}/habitat/info_semantic.json", rs, True, a.weight)
        os.makedirs(f"{md}/eval3d", exist_ok=True)
        json.dump(r, open(f"{md}/eval3d/acc_chamfer.json", "w"), indent=2)
        accs.append(r["point_acc"]); cds.append(r["mean_chamfer"])
        print(f"{sc:10s}{r['point_acc']:11.3f}{r['n_inst']:8d}{r['mean_chamfer']:12.4f}{r['n_valid']:10d}")
    print(f"{'MEAN':10s}{np.mean(accs):11.3f}{'':8s}{np.nanmean(cds):12.4f}")
    print("\nper-instance Chamfer saved to <model_dir>/eval3d/acc_chamfer.json")
    print(f"weight={a.weight}, rs_filter={a.rs_filter}, gate=on (3xmedianNN opac>0.5), seed=42")


if __name__ == "__main__":
    main()
