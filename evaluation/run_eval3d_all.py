"""Driver: 3D Gaussian-level instance eval over the 7 Replica scenes.
One KDTree assignment per scene; all (gt_set, tau, weight, gate, opacity-thr) variants in-memory.
Writes per-scene metrics.json + prints final tables. plyfile/numpy/scipy only, seed 42.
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


def gated_gt(gt_near, void, d, opac, opac_thr, gate=True):
    gt = gt_near.copy()
    gt[void] = -1
    if gate:
        hi = opac > opac_thr
        med = float(np.median(d[hi])) if hi.any() else float(np.median(d))
        md = 3.0 * med
        gt[d > md] = -1
        return gt, md, float((d > md).mean())
    return gt, None, 0.0


def main():
    cache = {}
    for sc in SCENES:
        md = f"{ROOT}/{sc}{SUFFIX}"
        cache[sc] = assign_once(md, f"data/replica/replica_v1/{sc}/habitat/mesh_semantic.ply",
                                f"data/replica/replica_v1/{sc}/habitat/info_semantic.json")
        print(f"[assign] {sc} done", flush=True)

    def metric(sc, gt_set, tau, weight, gate=True, opac_thr=0.5):
        inst, opac, d, gt_near, void, id2 = cache[sc]
        gt, md, ff = gated_gt(gt_near, void, d, opac, opac_thr, gate)
        if gt_set == "coverage":
            gt, _ = coverage_gt_set(inst, gt, id2)
        w = opac if weight == "opacity" else np.ones_like(opac)
        m = instance_metrics(inst, gt, w, tau); m["floater_frac"] = ff; m["max_dist"] = md
        return m

    rows = {}
    for sc in SCENES:
        rows[sc] = {
            "cov_05": metric(sc, "coverage", 0.5, "none"),
            "cov_05_wo": metric(sc, "coverage", 0.5, "opacity"),
            "cov_025": metric(sc, "coverage", 0.25, "none"),
            "nv_05": metric(sc, "nonvoid", 0.5, "none"),
            "nv_025": metric(sc, "nonvoid", 0.25, "none"),
            "cov_05_nogate": metric(sc, "coverage", 0.5, "none", gate=False),
            "op03": metric(sc, "coverage", 0.5, "none", opac_thr=0.3),
            "op07": metric(sc, "coverage", 0.5, "none", opac_thr=0.7),
        }
        os.makedirs(f"{ROOT}/{sc}{SUFFIX}/eval3d", exist_ok=True)
        json.dump({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} for k, v in rows[sc].items()},
                  open(f"{ROOT}/{sc}{SUFFIX}/eval3d/metrics_all.json", "w"), indent=2)

    def col(key, field): return [rows[sc][key][field] for sc in SCENES]
    def mean(key, field): return float(np.mean(col(key, field)))

    print("\n===== TABLE 1 — 3D Gaussian-level (primary: coverage @tau=0.5) =====")
    print(f"{'scene':10s}{'cov.mIoU':>9}{'cov.Acc':>9}{'cov.Acc_op':>11}{'cov.PQ':>8} | "
          f"{'nv.mIoU':>8}{'nv.Acc':>8} | {'cov.mIoU@.25':>13}")
    for sc in SCENES:
        r = rows[sc]
        print(f"{sc:10s}{r['cov_05']['mIoU']:9.3f}{r['cov_05']['acc']:9.3f}"
              f"{r['cov_05_wo']['acc']:11.3f}{r['cov_05']['pq']:8.3f} | "
              f"{r['nv_05']['mIoU']:8.3f}{r['nv_05']['acc']:8.3f} | {r['cov_025']['mIoU']:13.3f}")
    print(f"{'MEAN':10s}{mean('cov_05','mIoU'):9.3f}{mean('cov_05','acc'):9.3f}"
          f"{mean('cov_05_wo','acc'):11.3f}{mean('cov_05','pq'):8.3f} | "
          f"{mean('nv_05','mIoU'):8.3f}{mean('nv_05','acc'):8.3f} | {mean('cov_025','mIoU'):13.3f}")

    print("\n===== gate on/off (coverage mIoU@0.5) =====")
    print(f"  gate ON  mean mIoU = {mean('cov_05','mIoU'):.3f}")
    print(f"  gate OFF mean mIoU = {mean('cov_05_nogate','mIoU'):.3f}   (Δ={mean('cov_05','mIoU')-mean('cov_05_nogate','mIoU'):+.3f})")
    print("  per-scene gate floater% :", {sc: round(rows[sc]['cov_05']['floater_frac']*100,1) for sc in SCENES})

    print("\n===== opacity-threshold sanity (coverage mIoU@0.5) =====")
    print(f"  opac_thr 0.3 -> {mean('op03','mIoU'):.3f} | 0.5 -> {mean('cov_05','mIoU'):.3f} | 0.7 -> {mean('op07','mIoU'):.3f}  "
          f"(spread {max(mean('op03','mIoU'),mean('cov_05','mIoU'),mean('op07','mIoU'))-min(mean('op03','mIoU'),mean('cov_05','mIoU'),mean('op07','mIoU')):.3f})")

    print("\nthresholds: opacity_thr=0.5, max_dist=3xmedianNN(opac>0.5), iou tau=0.5 (primary)/0.25, seed=42")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_root", default="output/replica")
    ap.add_argument("--suffix", default="_test")
    a = ap.parse_args()
    ROOT, SUFFIX = a.model_root, a.suffix
    main()
