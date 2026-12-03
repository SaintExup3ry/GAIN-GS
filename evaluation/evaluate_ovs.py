"""
LERF-style per-object segmentation evaluation (IoU / Acc), ported from
semanticfoam/test.py (render_set + map_objects_to_classes).

Unlike semanticfoam (which renders predictions on the fly with a classifier),
this reads the instance-id maps already rendered by render.py:
    <model_path>/eval_render/pred_surrogateid/<frame>.png   (0 = background)
and the ground-truth per-object masks shipped with the LERF scene:
    <source_path>/segmentation_labels/masks/<obj_id>/<frame>.png

Predicted instance ids are arbitrary (not aligned to GT object ids), so we use
the first test frame as a "prompt" to map each GT object -> predicted id(s),
exactly as semanticfoam does. RGB metrics (PSNR/SSIM/LPIPS) are not recomputed
here; they are read from the eval_iter_<N>.json that training already wrote.

Usage:
    python -m evaluation.evaluate_ovs -m <model_path> -s ./data/lerf/<scene>
"""
import os
import glob
import json
from argparse import ArgumentParser

import cv2
import numpy as np
from PIL import Image


# ---- ported from semanticfoam/utils/test_utils.py ----------------------------

def load_masks(mask_root):
    """{frame: {obj_id: bool_mask}} from a tree of {obj_id}/{frame}.png files."""
    frame_dict = {}
    for obj_id in sorted(d for d in os.listdir(mask_root)
                         if os.path.isdir(os.path.join(mask_root, d))):
        obj_dir = os.path.join(mask_root, obj_id)
        for fname in sorted(os.listdir(obj_dir)):
            if not fname.lower().endswith(".png"):
                continue
            frame = os.path.splitext(fname)[0]
            mask = cv2.imread(os.path.join(obj_dir, fname), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                frame_dict.setdefault(frame, {})[obj_id] = mask > 128
    return frame_dict


def map_objects_to_classes(pred_prompt, prompt_labels, thr=0.5):
    """Map each GT object id -> list of predicted instance id(s) using one frame.

    A predicted id is assigned to an object if more than `thr` of all its pixels
    in the frame fall inside the object's GT mask; otherwise fall back to the id
    that covers the object most.
    """
    H, W = pred_prompt.shape
    uniq, counts = np.unique(pred_prompt, return_counts=True)
    total = dict(zip(uniq, counts))
    obj_map = {}
    for oid, mask in prompt_labels.items():
        resized = cv2.resize(mask.astype(np.uint8), (W, H),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        vals, cts = np.unique(pred_prompt[resized], return_counts=True)
        pred_counts = dict(zip(vals, cts))
        pred_counts.pop(0, None)  # never map an object to background id 0
        if not pred_counts:
            obj_map[oid] = []
            print(f"[PROMPT] object {oid} -> [] (only background)")
            continue
        dom = [int(cls) for cls, cnt in pred_counts.items()
               if cnt / total.get(cls, 1) > thr]
        if not dom:
            dom = [int(max(pred_counts, key=pred_counts.get))]
        obj_map[oid] = dom
        print(f"[PROMPT] object {oid} -> {dom}")
    return obj_map


def compute_iou(gt, pred):
    inter = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def compute_acc(gt, pred):
    if np.sum(gt) == 0:
        return 1.0
    return float(np.logical_and(gt, pred).sum()) / float(np.sum(gt))


# ------------------------------------------------------------------------------

def _norm_frame(fname):
    """pred filename -> frame key matching the GT mask stems.
    Handles both 'frame_00001.png' and 'frame_00001.jpg.png'."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    root, ext = os.path.splitext(stem)
    if ext.lower() in (".jpg", ".jpeg", ".png"):
        stem = root
    return stem


def read_rgb_metrics(model_path):
    """Pick PSNR/SSIM/LPIPS from the highest-iteration eval_iter_<N>.json."""
    jsons = glob.glob(os.path.join(model_path, "eval_iter_*.json"))
    if not jsons:
        return None
    def it(p):
        try:
            return int(os.path.splitext(p)[0].rsplit("_", 1)[1])
        except ValueError:
            return -1
    latest = max(jsons, key=it)
    with open(latest) as f:
        d = json.load(f)
    return {"iteration": d.get("iteration"),
            "psnr": d.get("psnr"), "ssim": d.get("ssim"), "lpips": d.get("lpips"),
            "source": os.path.basename(latest)}


def main():
    parser = ArgumentParser(description="LERF per-object IoU/Acc evaluation")
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("-s", "--source_path", required=True,
                        help="scene dir containing segmentation_labels/masks/")
    parser.add_argument("--prompt_thr", type=float, default=0.5)
    args = parser.parse_args()

    pred_dir = os.path.join(args.model_path, "eval_render", "pred_surrogateid")
    mask_root = os.path.join(args.source_path, "segmentation_labels", "masks")
    if not os.path.isdir(pred_dir):
        raise SystemExit(f"[ERROR] no rendered instance maps: {pred_dir}\n"
                         f"        run render.py first.")
    if not os.path.isdir(mask_root):
        raise SystemExit(f"[ERROR] no GT masks: {mask_root}")

    # predicted instance maps, keyed by frame
    preds = {_norm_frame(p): p for p in
             sorted(glob.glob(os.path.join(pred_dir, "*.png")))}
    all_masks = load_masks(mask_root)

    # test frames = rendered frames that also have GT masks
    test_frames = sorted(f for f in preds if f in all_masks)
    if not test_frames:
        raise SystemExit("[ERROR] no overlap between rendered frames and GT masks")
    print(f"[INFO] {len(preds)} rendered, {len(all_masks)} GT frames, "
          f"{len(test_frames)} matched")

    def load_pred(frame):
        return np.array(Image.open(preds[frame])).astype(np.int64)

    # prompt frame -> object/id mapping.
    # GT masks are sparse per object (a frame only has masks for objects
    # annotated there), so the first test frame may miss some objects. Pick the
    # test frame with the most GT objects (earliest on ties) so every object
    # gets mapped -- ideally a frame containing all of them.
    n_obj_total = len({oid for m in all_masks.values() for oid in m})
    prompt = max(test_frames, key=lambda f: len(all_masks[f]))
    print(f"[PROMPT] using frame {prompt} "
          f"({len(all_masks[prompt])}/{n_obj_total} objects)")
    obj_map = map_objects_to_classes(load_pred(prompt), all_masks[prompt],
                                     thr=args.prompt_thr)

    obj_ious = {oid: [] for oid in obj_map}
    obj_accs = {oid: [] for oid in obj_map}

    for frame in test_frames:
        pred = load_pred(frame)
        H, W = pred.shape
        fg = (pred != 0)  # predicted-foreground gate (matches semanticfoam)
        for oid, gt_mask in all_masks[frame].items():
            cls_ids = obj_map.get(oid)
            if not cls_ids:
                continue
            gt = cv2.resize(gt_mask.astype(np.uint8), (W, H),
                            interpolation=cv2.INTER_NEAREST).astype(bool) & fg
            pm = np.isin(pred, cls_ids) & fg
            obj_ious[oid].append(compute_iou(gt, pm))
            obj_accs[oid].append(compute_acc(gt, pm))

    avg_iou = {k: float(np.mean(v)) for k, v in obj_ious.items() if v}
    avg_acc = {k: float(np.mean(v)) for k, v in obj_accs.items() if v}
    mean_iou = float(np.mean(list(avg_iou.values()))) if avg_iou else 0.0
    mean_acc = float(np.mean(list(avg_acc.values()))) if avg_acc else 0.0

    rgb = read_rgb_metrics(args.model_path)

    scene = os.path.basename(os.path.normpath(args.source_path))
    out_path = os.path.join(args.model_path, "segmentation_metrics.txt")
    with open(out_path, "w") as f:
        f.write(f"Scene: {scene}\n")
        f.write(f"Test frames: {len(test_frames)} (prompt: {prompt})\n\n")
        for k in sorted(avg_iou):
            f.write(f"object {k}: IoU={avg_iou[k]:.4f}, Acc={avg_acc[k]:.4f}\n")
        f.write(f"\nMean IoU: {mean_iou:.4f}\nMean Acc: {mean_acc:.4f}\n")
        if rgb:
            f.write(f"\nRGB ({rgb['source']}, iter {rgb['iteration']}): "
                    f"PSNR={rgb['psnr']:.4f}, SSIM={rgb['ssim']:.4f}, "
                    f"LPIPS={rgb['lpips']:.4f}\n")

    print("\n=== FINAL METRICS ===")
    print(f"Mean IoU: {mean_iou:.4f}  Mean Acc: {mean_acc:.4f}")
    summary = f"[{scene}] mIoU={mean_iou:.4f} mAcc={mean_acc:.4f}"
    if rgb:
        summary += (f" PSNR={rgb['psnr']:.4f} SSIM={rgb['ssim']:.4f} "
                    f"LPIPS={rgb['lpips']:.4f}")
    print(summary)
    print(f"(written to {out_path})")
    print("=====================")


if __name__ == "__main__":
    main()
