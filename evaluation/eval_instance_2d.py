"""2D instance-segmentation mIoU: rendered pred_surrogateid vs GT instance maps.

Predicted instance ids and GT instance ids are arbitrary numberings, so we match
them GLOBALLY (over all eval frames of a scene): accumulate a pred-id x gt-id
intersection matrix, take per-pair IoU = I / (area_pred + area_gt - I), and Hungarian-
match pred<->gt. Reports per-GT-instance IoU and the scene mean IoU (unmatched GT -> 0).
id 0 = background in both, excluded from matching. Saves per scene.

Usage:
  python -m evaluation.eval_instance_2d --ablation_root output/replica_GTinst/full --suffix _test
  python -m evaluation.eval_instance_2d --ablation_root output/replica_GTinst/wo_c3 --suffix _test
"""
import os, glob, json, argparse
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

SCENES = ["office_0", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]


def scene_miou(pred_dir, gt_dir, ignore_id=0):
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.png")))
    pairs = []
    pred_ids, gt_ids = set(), set()
    for f in pred_files:
        st = os.path.splitext(os.path.basename(f))[0]
        gpath = os.path.join(gt_dir, st + ".png")
        if not os.path.exists(gpath):
            continue
        p = np.array(Image.open(f)).astype(np.int64)
        g = np.array(Image.open(gpath)).astype(np.int64)
        if p.shape != g.shape:                                   # match GT resolution (nearest)
            p = np.array(Image.fromarray(p.astype(np.int32)).resize(
                (g.shape[1], g.shape[0]), Image.NEAREST)).astype(np.int64)
        pairs.append((p, g))
        pred_ids |= set(np.unique(p).tolist())
        gt_ids |= set(np.unique(g).tolist())
    pred_ids.discard(ignore_id); gt_ids.discard(ignore_id)
    pred_ids, gt_ids = sorted(pred_ids), sorted(gt_ids)
    if not pred_ids or not gt_ids:
        return dict(mIoU=0.0, n_gt=len(gt_ids), n_pred=len(pred_ids), n_frames=len(pairs), per_gt=[])
    Np, Ng = len(pred_ids), len(gt_ids)
    plut = np.full(max(pred_ids) + 1, -1, np.int64); plut[pred_ids] = np.arange(Np)
    glut = np.full(max(gt_ids) + 1, -1, np.int64); glut[gt_ids] = np.arange(Ng)

    I = np.zeros(Np * Ng, np.int64); P = np.zeros(Np, np.int64); G = np.zeros(Ng, np.int64)
    for p, g in pairs:
        pl = plut[np.clip(p, 0, len(plut) - 1)]; pl[p > len(plut) - 1] = -1
        gl = glut[np.clip(g, 0, len(glut) - 1)]; gl[g > len(glut) - 1] = -1
        vp = pl >= 0; vg = gl >= 0
        P += np.bincount(pl[vp], minlength=Np)
        G += np.bincount(gl[vg], minlength=Ng)
        m = vp & vg
        I += np.bincount(pl[m] * Ng + gl[m], minlength=Np * Ng)
    I = I.reshape(Np, Ng)
    union = P[:, None] + G[None, :] - I
    iou = np.where(union > 0, I / np.maximum(union, 1), 0.0)

    ri, ci = linear_sum_assignment(-iou)
    matched = {int(c): (int(r), float(iou[r, c])) for r, c in zip(ri, ci)}
    per_gt = []
    for j, gid in enumerate(gt_ids):
        if j in matched:
            r, v = matched[j]
            per_gt.append(dict(gt_id=gid, pred_id=pred_ids[r], iou=round(v, 4)))
        else:
            per_gt.append(dict(gt_id=gid, pred_id=None, iou=0.0))
    mIoU = float(np.mean([d["iou"] for d in per_gt]))
    return dict(mIoU=round(mIoU, 4), n_gt=Ng, n_pred=Np, n_frames=len(pairs), per_gt=per_gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation_root", default="output/replica_GTinst/full")
    ap.add_argument("--suffix", default="_test")
    ap.add_argument("--gt_root", default="data/replica_preprocess")
    ap.add_argument("--gt_subdir", default="instance")
    ap.add_argument("--pred_subdir", default="eval_render/pred_surrogateid")
    ap.add_argument("--scene", default=None)
    a = ap.parse_args()
    scenes = [a.scene] if a.scene else SCENES

    print(f"{'scene':10s}{'mIoU':>9}{'n_gt':>6}{'n_pred':>8}{'n_frames':>10}")
    mious = []
    for sc in scenes:
        md = f"{a.ablation_root}/{sc}{a.suffix}"
        pred_dir = os.path.join(md, a.pred_subdir)
        gt_dir = os.path.join(a.gt_root, sc, a.gt_subdir)
        if not os.path.isdir(pred_dir) or not os.path.isdir(gt_dir):
            print(f"{sc:10s}  MISSING (pred={os.path.isdir(pred_dir)} gt={os.path.isdir(gt_dir)})")
            continue
        r = scene_miou(pred_dir, gt_dir)
        out = os.path.join(md, "eval_render", "instance_miou.json")
        json.dump(r, open(out, "w"), indent=2)
        mious.append(r["mIoU"])
        print(f"{sc:10s}{r['mIoU']:9.4f}{r['n_gt']:6d}{r['n_pred']:8d}{r['n_frames']:10d}")
    if mious:
        print(f"{'MEAN':10s}{np.mean(mious):9.4f}")
    print(f"\nper-scene per-instance IoU saved to <model_dir>/eval_render/instance_miou.json")


if __name__ == "__main__":
    main()
