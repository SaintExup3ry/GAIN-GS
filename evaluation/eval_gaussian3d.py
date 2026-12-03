"""3D Gaussian-level instance segmentation eval against the Replica GT mesh.

Predicted instance ids live per-Gaussian (`instance_id` in the saved PLY). We align
the Gaussians to the habitat mesh frame (eval3d_align.py -> align.json), assign each
Gaussian a GT instance (`object_id` of nearest GT face, opacity-aware floater gate),
Hungarian-match predicted clusters to GT clusters on Gaussian-membership IoU, and
report 3D mIoU / Acc / PQ. plyfile + numpy + scipy only. Eval-only, deterministic (seed 42).

Steps: 4 (per-Gaussian GT)  5 (match + metrics)  6 (driver/table, see run_eval3d_replica.sh).
"""
import os, glob, json, argparse
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

np.random.seed(42)
OPACITY_THR = 0.5   # high-opacity definition for the opacity-aware max_dist


# ----------------------------- loading -----------------------------
def latest_ply(model_dir):
    plys = sorted(glob.glob(os.path.join(model_dir, "point_cloud", "*.ply")),
                  key=lambda p: int(''.join(c for c in os.path.basename(p) if c.isdigit()) or 0))
    if not plys:
        raise FileNotFoundError(f"no point_cloud/*.ply under {model_dir}")
    return plys[-1]


def load_pred(model_dir):
    v = PlyData.read(latest_ply(model_dir))['vertex']
    xyz = np.stack([np.asarray(v['x']), np.asarray(v['y']), np.asarray(v['z'])], 1).astype(np.float64)
    inst = np.asarray(v['instance_id']).round().astype(np.int64)
    sem = np.asarray(v['semantic_id']).round().astype(np.int64)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(v['opacity']).astype(np.float64)))  # sigmoid(logit)
    return xyz, inst, sem, opacity


def load_align(model_dir):
    a = json.load(open(os.path.join(model_dir, "eval3d", "align.json")))
    return float(a["scale"]), np.array(a["R"]), np.array(a["t"])


def load_gt(mesh_ply, info_json):
    g = PlyData.read(mesh_ply)
    gv = g['vertex']
    gx = np.stack([np.asarray(gv['x']), np.asarray(gv['y']), np.asarray(gv['z'])], 1).astype(np.float64)
    faces = np.stack(g['face']['vertex_indices'])
    centroids = gx[faces].mean(1)
    objid = np.asarray(g['face']['object_id']).astype(np.int64)     # per-face instance id
    info = json.load(open(info_json))
    id2label = np.array(info["id_to_label"])                        # object_id -> semantic class (-1/-2 void)
    return centroids, objid, id2label


def rs_instance_ids(scene_root):
    """Reduced-set (benchmark / m2f-evaluated) GT object_ids for a scene = union of
    ids>0 over rs_instance/*.png. rs_instance shares the raw `instance` numbering
    (verified pixel-exact 1:1) but keeps only the benchmark objects (rest -> 0).
    Used to restrict GT mesh faces so m2f-trained models aren't penalised for objects
    the benchmark/m2f never covers. Returns a sorted int64 array."""
    from PIL import Image
    files = sorted(glob.glob(os.path.join(scene_root, "rs_instance", "*.png")))
    if not files:
        raise FileNotFoundError(f"no rs_instance/*.png under {scene_root}")
    ids = set()
    for f in files:
        ids |= set(np.unique(np.array(Image.open(f))).tolist())
    ids.discard(0)
    return np.array(sorted(ids), dtype=np.int64)


# ----------------------------- Step 4: per-Gaussian GT -----------------------------
def assign_gt(xyz, opacity, align, centroids, objid, id2label, max_dist="auto"):
    s, R, t = align
    P = (s * (R @ xyz.T).T + t)                                     # COLMAP -> mesh frame
    d, nn = cKDTree(centroids).query(P, k=1)
    gt = objid[nn]                                                  # nearest-face object_id per Gaussian
    # opacity-aware floater gate: 3 x median NN over high-opacity Gaussians
    hi = opacity > OPACITY_THR
    med_hi = float(np.median(d[hi])) if hi.any() else float(np.median(d))
    md = 3.0 * med_hi if (max_dist == "auto") else float(max_dist)
    keep = d <= md
    gt_ignored = gt.copy()
    gt_ignored[~keep] = -1                                          # floaters -> ignore
    # void GT faces -> ignore too
    void = (gt < len(id2label)) & (id2label[np.clip(gt, 0, len(id2label) - 1)] <= 0)
    gt_ignored[void] = -1
    floater_frac = float((~keep).mean())
    return P, d, gt_ignored, md, med_hi, floater_frac


# ----------------------------- Step 5: match + metrics -----------------------------
def instance_metrics(pred_inst, gt_inst, weight, iou_thresh):
    """pred_inst, gt_inst: per-Gaussian int ids over the VALID gaussian set (gt>=0).
    weight: per-Gaussian weight (1 or opacity). Returns metrics dict."""
    valid = gt_inst >= 0
    pi, gi, w = pred_inst[valid], gt_inst[valid], weight[valid]
    pos = pi > 0                                                    # foreground predicted clusters only
    pred_ids = np.unique(pi[pos])
    gt_ids = np.unique(gi)
    if len(gt_ids) == 0:
        return dict(mIoU=0.0, acc=0.0, pq=0.0, n_gt=0, n_pred=int(len(pred_ids)), tp=0, matched=[])
    pidx = {p: k for k, p in enumerate(pred_ids)}
    gidx = {gv: k for k, gv in enumerate(gt_ids)}
    # weighted membership sums
    P = np.zeros(len(pred_ids)); G = np.zeros(len(gt_ids))
    I = np.zeros((len(pred_ids), len(gt_ids)))
    for p in pred_ids: P[pidx[p]] = w[pi == p].sum()
    for gv in gt_ids: G[gidx[gv]] = w[gi == gv].sum()
    pos_mask = pos
    for p, gv, ww in zip(pi[pos_mask], gi[pos_mask], w[pos_mask]):
        I[pidx[p], gidx[gv]] += ww
    union = P[:, None] + G[None, :] - I
    iou = np.where(union > 0, I / np.maximum(union, 1e-12), 0.0)
    if iou.size:
        ri, ci = linear_sum_assignment(-iou)
    else:
        ri, ci = np.array([], int), np.array([], int)
    matched = [(pred_ids[r], gt_ids[c], iou[r, c]) for r, c in zip(ri, ci) if iou[r, c] >= iou_thresh]
    tp = len(matched)
    fp = len(pred_ids) - tp
    fn = len(gt_ids) - tp
    matched_gt = {c for _, c, _ in matched}
    # 3D mIoU: mean over GT instances (unmatched -> 0)
    iou_per_gt = {gv: 0.0 for gv in gt_ids}
    for p, gv, v in matched: iou_per_gt[gv] = v
    mIoU = float(np.mean(list(iou_per_gt.values())))
    # Acc: fraction of valid (weighted) Gaussians whose pred maps (via matching) to its GT id
    p2g = {p: gv for p, gv, _ in matched}
    correct = np.array([p2g.get(p, -999) == gv for p, gv in zip(pi, gi)])
    acc = float(w[correct].sum() / max(w.sum(), 1e-12))
    sq = float(np.mean([v for _, _, v in matched])) if tp else 0.0
    rq = tp / max(tp + 0.5 * fp + 0.5 * fn, 1e-12)
    pq = sq * rq
    return dict(mIoU=mIoU, acc=acc, pq=pq, sq=sq, rq=rq, n_gt=int(len(gt_ids)),
                n_pred=int(len(pred_ids)), tp=tp, fp=fp, fn=fn)


def coverage_gt_set(pred_inst, gt_inst, id2label):
    """Operational coverage: a GT class is 'covered' if the method puts foreground
    Gaussians on some object of that class; keep non-void objects of covered classes."""
    valid = gt_inst >= 0
    gi, pi = gt_inst[valid], pred_inst[valid]
    covered_classes = set()
    for o in np.unique(gi):
        cls = int(id2label[o]) if o < len(id2label) else -1
        fg_frac = (pi[gi == o] > 0).mean()
        if fg_frac >= 0.3:                                          # object received foreground coverage
            covered_classes.add(cls)
    keep_obj = np.array([(o < len(id2label) and int(id2label[o]) in covered_classes)
                         for o in np.arange(int(gt_inst.max()) + 1 if gt_inst.max() >= 0 else 1)])
    mask = np.zeros_like(gt_inst, dtype=bool)
    pos = gt_inst >= 0
    mask[pos] = keep_obj[gt_inst[pos]]
    out = gt_inst.copy(); out[~mask] = -1
    return out, sorted(covered_classes)


# ----------------------------- granularity (Checkpoint B) -----------------------------
def count_2d_pseudo_instances(scene_root, splits_json=None, inst_dir="m2f_instance"):
    from PIL import Image
    files = sorted(glob.glob(os.path.join(scene_root, inst_dir, "*.png")))
    if splits_json and os.path.exists(splits_json):
        sp = json.load(open(splits_json))
        train = set(sp.get("train", sp.get("train_ids", [])))
        if train:
            def stem(f): return os.path.splitext(os.path.basename(f))[0]
            tf = [f for f in files if stem(f) in train or stem(f).split('_')[-1] in {str(x) for x in train}]
            if tf: files = tf
    ids = set()
    for f in files:
        ids |= set(np.unique(np.array(Image.open(f))).tolist())
    ids.discard(0)
    return len(ids), len(files)


def granularity_row(scene, model_dir, mesh_ply, info_json, scene_root):
    _, objid, id2label = load_gt(mesh_ply, info_json)
    nonvoid = sorted(int(o) for o in np.unique(objid) if o < len(id2label) and id2label[o] > 0)
    n_gt = len(nonvoid)
    n_2d, n_files = count_2d_pseudo_instances(scene_root, os.path.join(scene_root, "splits.json"))
    _, inst, _, _ = load_pred(model_dir)
    n_ours = int(len(np.unique(inst[inst > 0])))
    return dict(scene=scene, n_gt_nonvoid=n_gt, n_2d_pseudo=n_2d, n_2d_files=n_files, n_ours=n_ours)


# ----------------------------- main -----------------------------
def run_scene(model_dir, mesh_ply, info_json, gt_set, iou_thresh, weight_mode, max_dist, rs_scene_root=None):
    xyz, inst, sem, opac = load_pred(model_dir)
    align = load_align(model_dir)
    centroids, objid, id2label = load_gt(mesh_ply, info_json)
    P, d, gt_nonvoid, md, med_hi, floater_frac = assign_gt(xyz, opac, align, centroids, objid, id2label, max_dist)
    if rs_scene_root:                                              # restrict GT to reduced-set objects (m2f)
        rs_ids = rs_instance_ids(rs_scene_root)
        gt_nonvoid[~np.isin(gt_nonvoid, rs_ids)] = -1
    os.makedirs(os.path.join(model_dir, "eval3d"), exist_ok=True)
    np.save(os.path.join(model_dir, "eval3d", "gaussian_gt.npy"), gt_nonvoid)

    if gt_set == "coverage":
        gt_use, covered = coverage_gt_set(inst, gt_nonvoid, id2label)
    else:
        gt_use, covered = gt_nonvoid, None
    w = opac if weight_mode == "opacity" else np.ones_like(opac)
    m = instance_metrics(inst, gt_use, w, iou_thresh)
    m.update(dict(model_dir=model_dir, gt_set=gt_set, iou_thresh=iou_thresh, weight=weight_mode,
                  max_dist=md, median_nn_hi_opacity=med_hi, opacity_thr=OPACITY_THR,
                  floater_frac=floater_frac, n_covered_classes=(len(covered) if covered else None)))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--gt_mesh", required=True)
    ap.add_argument("--info_json", required=True)
    ap.add_argument("--scene_root", default=None, help="data/replica_preprocess/<scene> (for 2D pseudo count)")
    ap.add_argument("--gt_set", choices=["nonvoid", "coverage"], default="nonvoid")
    ap.add_argument("--rs_scene_root", default=None,
                    help="data/replica_preprocess/<scene>: restrict GT mesh faces to the reduced-set "
                         "(rs_instance) object ids, for m2f-trained models")
    ap.add_argument("--iou_thresh", type=float, default=0.5)
    ap.add_argument("--weight", choices=["none", "opacity"], default="none")
    ap.add_argument("--max_dist", default="auto")
    ap.add_argument("--mode", choices=["metric", "granularity"], default="metric")
    args = ap.parse_args()
    if args.mode == "granularity":
        sc = os.path.basename(args.model_dir).replace("_abl", "")
        print(json.dumps(granularity_row(sc, args.model_dir, args.gt_mesh, args.info_json, args.scene_root)))
    else:
        out = run_scene(args.model_dir, args.gt_mesh, args.info_json, args.gt_set,
                        args.iou_thresh, args.weight, args.max_dist, args.rs_scene_root)
        os.makedirs(os.path.join(args.model_dir, "eval3d"), exist_ok=True)
        tag = f"{args.gt_set}_iou{args.iou_thresh}_w{args.weight}"
        json.dump(out, open(os.path.join(args.model_dir, "eval3d", f"metrics_{tag}.json"), "w"), indent=2)
        print(json.dumps({k: out[k] for k in ["gt_set", "iou_thresh", "weight", "mIoU", "acc", "pq",
              "n_gt", "n_pred", "tp", "fp", "fn", "max_dist", "floater_frac"]}, indent=2))
