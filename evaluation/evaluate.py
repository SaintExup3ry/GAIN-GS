import sys
sys.path.append(".")
import re
import gzip
import json
import os
import pickle
import shutil
from collections import defaultdict, Counter
from pprint import pprint
import math
import numpy as np
import scipy
from scipy import stats
import argparse
from pathlib import Path
from utils.metrics import ConfusionMatrix
from utils.panoptic_quality import panoptic_quality
from tqdm import tqdm
from PIL import Image
import torch

RESOURCES_DIR = Path(__file__).resolve().parent.parent / "resources"

def read_and_resize_labels(path, size):
    image = Image.open(path)
    return np.array(image.resize(size, Image.NEAREST))

def read_and_resize_labels_npy(path, size):
    image = np.load(path)
    image = Image.fromarray(image.astype(np.int16))
    return np.array(image.resize(size, Image.NEAREST))

def get_thing_semantics(sc_classes='reduced'):
    thing_semantics = [False]
    for cllist in [x.strip().split(',') for x in (RESOURCES_DIR / f"scannet_{sc_classes}_things.csv").read_text().strip().splitlines()]:
        thing_semantics.append(bool(int(cllist[1])))
    return thing_semantics

def calculate_iou_folders(path_pred, path_target, image_size, pred_offset=0):
    num_semantic_classes = 1 + len((RESOURCES_DIR / "scannet_reduced_to_coco.csv").read_text().strip().splitlines())
    val_set = json.loads(Path(path_target.parent / "splits.json").read_text())['test']
    val_paths = [y for y in sorted(list(path_pred.iterdir()), key=lambda x: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x.stem)]) if y.stem in val_set]
    faulty_gt_classes = [0]
    train_cm = ConfusionMatrix(num_classes=num_semantic_classes, ignore_class=[])
    for p in val_paths:
        img_pred = read_and_resize_labels(p, image_size) + pred_offset
        img_target = read_and_resize_labels(path_target / p.name, image_size)
        valid_mask = ~np.isin(img_target, faulty_gt_classes)
        train_cm.add_batch(img_pred[valid_mask], img_target[valid_mask], return_miou=False)
    return train_cm.get_miou()

def calculate_panoptic_quality_folders(path_pred_sem, path_pred_inst, path_target_sem, path_target_inst, image_size):
    is_thing = get_thing_semantics()
    val_set = json.loads(Path(path_target_sem.parent / "splits.json").read_text())['test']
    faulty_gt = [0]
    things = set([i for i in range(len(is_thing)) if is_thing[i]])
    stuff = set([i for i in range(len(is_thing)) if not is_thing[i]])
    val_paths = [y for y in sorted(list(path_pred_sem.iterdir()), key=lambda x: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x.stem)]) if y.stem in val_set]
    pred, target = [], []
    for p in val_paths:
        img_target_sem = read_and_resize_labels((path_target_sem / p.name), image_size)
        valid_mask = ~np.isin(img_target_sem, faulty_gt)
        img_pred_sem = torch.from_numpy(read_and_resize_labels(p, image_size)[valid_mask]).unsqueeze(-1).long()
        img_target_sem = torch.from_numpy(img_target_sem[valid_mask]).unsqueeze(-1).long()
        img_pred_inst = torch.from_numpy(read_and_resize_labels((path_pred_inst / p.name), image_size)[valid_mask]).unsqueeze(-1).long()
        img_target_inst = torch.from_numpy(read_and_resize_labels((path_target_inst / p.name), image_size)[valid_mask]).unsqueeze(-1).long()
        pred_ = torch.cat([img_pred_sem, img_pred_inst], dim=1).reshape(-1, 2)
        target_ = torch.cat([img_target_sem, img_target_inst], dim=1).reshape(-1, 2)
        pred.append(pred_)
        target.append(target_)
    pq, sq, rq = panoptic_quality(torch.cat(pred, dim=0).cuda(), torch.cat(target, dim=0).cuda(), things, stuff, allow_unknown_preds_category=True)
    return pq.item(), sq.item(), rq.item()

def calculate_panoptic_quality_semantic_only(path_pred_sem, path_target_sem, path_target_inst, image_size):
    """Upper-bound PQ assuming perfect instance prediction: use GT instance as pred instance."""
    is_thing = get_thing_semantics()
    val_set = json.loads(Path(path_target_sem.parent / "splits.json").read_text())['test']
    faulty_gt = [0]
    things = set([i for i in range(len(is_thing)) if is_thing[i]])
    stuff = set([i for i in range(len(is_thing)) if not is_thing[i]])
    val_paths = [y for y in sorted(list(path_pred_sem.iterdir()), key=lambda x: int(x.stem)) if y.stem in val_set]
    pred, target = [], []
    for p in tqdm(val_paths):
        img_target_sem = read_and_resize_labels((path_target_sem / p.name), image_size)
        valid_mask = ~np.isin(img_target_sem, faulty_gt)
        img_pred_sem = torch.from_numpy(read_and_resize_labels(p, image_size)[valid_mask]).long().unsqueeze(-1)
        img_target_sem = torch.from_numpy(img_target_sem[valid_mask]).long().unsqueeze(-1)
        img_target_inst = torch.from_numpy(read_and_resize_labels((path_target_inst / p.name), image_size)[valid_mask].astype(np.int64)).unsqueeze(-1)
        # Perfect instance: pred_inst = target_inst
        pred_ = torch.cat([img_pred_sem, img_target_inst], dim=1).reshape(-1, 2)
        target_ = torch.cat([img_target_sem, img_target_inst], dim=1).reshape(-1, 2)
        pred.append(pred_)
        target.append(target_)
    pq, sq, rq = panoptic_quality(torch.cat(pred, dim=0).cuda(), torch.cat(target, dim=0).cuda(), things, stuff, allow_unknown_preds_category=True)
    return pq.item(), sq.item(), rq.item()


def analyze_panoptic_quality_per_frame(path_pred_sem, path_target_sem, path_target_inst, image_size, save_path):
    """Per-frame PQ diagnostics: saves which classes are TP/FP/FN per frame to a JSON file."""
    is_thing = get_thing_semantics()
    val_set = json.loads(Path(path_target_sem.parent / "splits.json").read_text())['test']
    faulty_gt = [0]
    things = set([i for i in range(len(is_thing)) if is_thing[i]])
    stuff = set([i for i in range(len(is_thing)) if not is_thing[i]])
    val_paths = [y for y in sorted(list(path_pred_sem.iterdir()), key=lambda x: int(x.stem)) if y.stem in val_set]

    all_records = []
    frame_summary = []
    for p in tqdm(val_paths):
        frame_id = p.stem
        img_target_sem = read_and_resize_labels((path_target_sem / p.name), image_size)
        valid_mask = ~np.isin(img_target_sem, faulty_gt)
        img_pred_sem = torch.from_numpy(read_and_resize_labels(p, image_size)[valid_mask]).long().unsqueeze(-1)
        img_target_sem = torch.from_numpy(img_target_sem[valid_mask]).long().unsqueeze(-1)
        img_target_inst = torch.from_numpy(read_and_resize_labels((path_target_inst / p.name), image_size)[valid_mask].astype(np.int64)).unsqueeze(-1)
        pred_ = torch.cat([img_pred_sem, img_target_inst], dim=1).reshape(-1, 2).cuda()
        target_ = torch.cat([img_target_sem, img_target_inst], dim=1).reshape(-1, 2).cuda()

        pq, sq, rq, records = panoptic_quality(pred_, target_, things, stuff, allow_unknown_preds_category=True, return_diagnostics=True)

        # Attach frame_id to each record and collect
        for r in records:
            all_records.append({**r, "frame_id": frame_id})

        # Per-frame class-level TP/FP/FN counts
        class_stats = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0})
        for r in records:
            et = r["error_type"]
            if et not in ("TP", "FP", "FN"):
                continue
            if et in ("TP", "FN"):
                cls = r["target_class"]
            else:  # FP
                cls = r["pred_class"]
            class_stats[cls][et] += 1
        frame_summary.append({
            "frame_id": frame_id,
            "pq": pq.item(),
            "sq": sq.item(),
            "rq": rq.item(),
            "class_stats": {str(k): v for k, v in class_stats.items()},
        })

    output = {"frames": frame_summary, "all_records": all_records}
    with open(save_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  [diagnostics] saved to {save_path}")


def calculate_iou_folders_MOS(path_pred, path_target, image_size, pred_offset=0):
    '''
    path_pred is something like Path(args.exp_path, "pred_semantics")
    path_target is something like Path(args.root_path) / "semantic"
    '''
    num_semantic_classes = 2 # 0: background, 1: foreground
    # val_set = json.loads(Path(path_target.parent / "splits.json").read_text())['test']
    val_set = sorted([x.stem for x in (path_target).iterdir() if x.name.endswith('.npy')], key=lambda y: int(y) if y.isnumeric() else y)
    val_set = val_set[int(len(val_set) * 0.8):]

    val_paths = [y for y in sorted(list(path_pred.iterdir()), key=lambda x: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x.stem)]) if y.stem in val_set]
    # faulty_gt_classes = [0]
    train_cm = ConfusionMatrix(num_classes=num_semantic_classes, ignore_class=[])
    for p in val_paths:
        img_pred = read_and_resize_labels(p, image_size) + pred_offset
        img_target = read_and_resize_labels_npy(str(path_target / p.stem) + ".npy", image_size)
        # valid_mask = ~np.isin(img_target, faulty_gt_classes)
        # train_cm.add_batch(img_pred[valid_mask], img_target[valid_mask], return_miou=False)
        train_cm.add_batch(img_pred, img_target, return_miou=False)
    return train_cm.get_miou()

def calculate_panoptic_quality_folders_MOS(path_pred_sem, path_pred_inst, path_target_sem, path_target_inst, image_size):
    is_thing = [False, True] # background, foreground
    # val_set = json.loads(Path(path_target_sem.parent / "splits.json").read_text())['test']
    val_set = sorted([x.stem for x in (path_target_sem).iterdir() if x.name.endswith('.npy')], key=lambda y: int(y) if y.isnumeric() else y)
    val_set = val_set[int(len(val_set) * 0.8):] # last 80% images are used for testset in MOS dataset. See dataset.many_object_scenes.py

    things = set([i for i in range(len(is_thing)) if is_thing[i]]) # {1}
    stuff = set([i for i in range(len(is_thing)) if not is_thing[i]]) # {0}
    val_paths = [y for y in sorted(list(path_pred_sem.iterdir()), key=lambda x: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x.stem)]) if y.stem in val_set]
    val_set = [x + ".npy" for x in val_set]
    pred, target = [], []
    for p in val_paths:
        img_target_sem = read_and_resize_labels_npy(str(path_target_sem / p.stem) + ".npy", image_size)
        # valid_mask = ~np.isin(img_target_sem, faulty_gt)
        valid_mask = np.ones_like(img_target_sem, dtype=bool) # all valid
        img_pred_sem = torch.from_numpy(read_and_resize_labels(p, image_size)[valid_mask]).unsqueeze(-1).long()
        img_target_sem = torch.from_numpy(img_target_sem[valid_mask]).unsqueeze(-1)
        img_pred_inst = torch.from_numpy(read_and_resize_labels((path_pred_inst / p.name), image_size)[valid_mask]).unsqueeze(-1).long()
        img_target_inst = torch.from_numpy(read_and_resize_labels_npy(str(path_target_inst / p.stem) + ".npy", image_size)[valid_mask]).unsqueeze(-1)
        pred_ = torch.cat([img_pred_sem, img_pred_inst], dim=1).reshape(-1, 2)
        target_ = torch.cat([img_target_sem, img_target_inst], dim=1).reshape(-1, 2)
        pred.append(pred_)
        target.append(target_)
    pq, sq, rq = panoptic_quality(torch.cat(pred, dim=0).cuda(), torch.cat(target, dim=0).cuda(), things, stuff, allow_unknown_preds_category=True)
    return pq.item(), sq.item(), rq.item()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='metrics')
    parser.add_argument('--root_path', required=False)
    parser.add_argument('--exp_path', required=False)
    # add flag
    parser.add_argument('--MOS', action='store_true') # evaluating MOS dataset
    parser.add_argument('--semantic_only', action='store_true') # skip panoptic, only compute mIoU
    parser.add_argument('--diagnostics', action='store_true') # per-frame TP/FP/FN diagnostics
    args = parser.parse_args()

    print('calculating metrics for ours')
    image_dim = (512, 512)
    if not args.MOS:
        iou = calculate_iou_folders(Path(args.exp_path, "pred_semantics"), Path(args.root_path) / "rs_semantics", image_dim)
        if args.diagnostics and args.semantic_only:
            diag_path = Path(args.exp_path, "diagnostics.json")
            analyze_panoptic_quality_per_frame(
                Path(args.exp_path, "pred_semantics"),
                Path(args.root_path) / "rs_semantics",
                Path(args.root_path) / "rs_instance", image_dim, diag_path)
        if args.semantic_only:
            pq, sq, rq = calculate_panoptic_quality_semantic_only(
                Path(args.exp_path, "pred_semantics"),
                Path(args.root_path) / "rs_semantics",
                Path(args.root_path) / "rs_instance", image_dim)
        else:
            pq, rq, sq = calculate_panoptic_quality_folders(
                Path(args.exp_path, "pred_semantics"), Path(args.exp_path, "pred_surrogateid"),
                Path(args.root_path) / "rs_semantics", Path(args.root_path) / "rs_instance", image_dim)
    else:
        iou = calculate_iou_folders_MOS(Path(args.exp_path, "pred_semantics"), Path(args.root_path) / "semantic", image_dim)
        if not args.semantic_only:
            pq, rq, sq = calculate_panoptic_quality_folders_MOS(
                Path(args.exp_path, "pred_semantics"), Path(args.exp_path, "pred_surrogateid"),
                Path(args.root_path) / "semantic", Path(args.root_path) / "instance", image_dim)

    if args.semantic_only and args.MOS:
        print(f'[dataset] iou: {iou:.3f}')
        with open(Path(args.exp_path, "metrics.txt"), "w") as f:
            f.write(f'iou: {iou:.3f}')
    elif args.semantic_only:
        print(f'[dataset] iou, pq(upper), sq(upper), rq(upper): {iou:.3f}, {pq:.3f}, {sq:.3f}, {rq:.3f}')
        with open(Path(args.exp_path, "metrics.txt"), "w") as f:
            f.write(f'iou, pq_upper, sq_upper, rq_upper: {iou:.3f}, {pq:.3f}, {sq:.3f}, {rq:.3f}')
    else:
        print(f'[dataset] iou, pq, sq, rq: {iou:.3f}, {pq:.3f}, {sq:.3f}, {rq:.3f}')
        with open(Path(args.exp_path, "metrics.txt"), "w") as f:
            f.write(f'iou, pq, sq, rq: {iou:.3f}, {pq:.3f}, {sq:.3f}, {rq:.3f}')