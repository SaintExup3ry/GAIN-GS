"""
Run MaskDINO panoptic segmentation and save predictions as .ptz files
compatible with the existing map_panoptic_coco() preprocessing step.

Usage, run from the repo root:

    python dataset/preprocessing/run_maskdino.py \
        --config-file configs/coco/panoptic-segmentation/swin/maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml \
        --input data/scannet/scene0050_02/color \
        --output data/scannet/scene0050_02/panoptic \
        --opts MODEL.WEIGHTS /path/to/maskdino_panoptic_weights.pth

After this script finishes, run map_panoptic_coco() as usual.
"""

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------------------------
# MaskDINO repo path
# ---------------------------------------------------------------------------

# Assumption:
# project_root/
#   dataset/preprocessing/run_maskdino.py
#   MaskDINO/
_MASKDINO_ROOT = Path(__file__).resolve().parents[2] / "MaskDINO"
if str(_MASKDINO_ROOT) not in sys.path:
    sys.path.insert(0, str(_MASKDINO_ROOT))


# ---------------------------------------------------------------------------
# Mapping helpers
# Must be called from repo root so resources/*.csv resolve correctly.
# ---------------------------------------------------------------------------

def build_coco_name_to_scannet_id(sc_classes: str = "reduced") -> dict:
    """
    Returns {coco_category_name: scannet_class_id}.

    Reads:
        resources/scannet_{sc_classes}_to_coco.csv

    CSV row format is expected to be:
        scannet_class_name, supercategory/coco_name, supercategory/coco_name, ...
    """
    mapping = {}
    csv_path = Path(f"resources/scannet_{sc_classes}_to_coco.csv")

    for class_idx, line in enumerate(csv_path.read_text().strip().splitlines()):
        parts = line.strip().split(",")
        for entry in parts[1:]:
            coco_name = entry.split("/")[-1]
            mapping[coco_name] = class_idx + 1  # 1-indexed, 0 = background

    return mapping


def get_num_scannet_classes(sc_classes: str = "reduced") -> int:
    """
    Number of ScanNet classes including background index 0.
    """
    lines = Path(f"resources/scannet_{sc_classes}_things.csv").read_text().strip().splitlines()
    return len(lines) + 1


def build_detectron2_panoptic_id_to_scannet_id(predictor, coco_name_to_scannet: dict):
    """
    Builds mappings from Detectron2 COCO panoptic category id to ScanNet class id.

    For panoptic output, segments_info contains:
        segment["category_id"]

    In Detectron2 panoptic metadata, category_id may correspond to dataset category ids.
    We therefore build mappings from both thing and stuff metadata.
    """
    from detectron2.data import MetadataCatalog

    dataset_name = predictor.cfg.DATASETS.TEST[0]
    metadata = MetadataCatalog.get(dataset_name)

    id_to_name = {}

    # COCO thing classes, usually contiguous ids 0..79.
    thing_classes = getattr(metadata, "thing_classes", [])
    for idx, name in enumerate(thing_classes):
        id_to_name[idx] = name

    # If Detectron2 metadata provides dataset-id mapping, include that too.
    thing_dataset_id_to_contiguous_id = getattr(
        metadata,
        "thing_dataset_id_to_contiguous_id",
        {}
    )
    for dataset_id, contiguous_id in thing_dataset_id_to_contiguous_id.items():
        if contiguous_id < len(thing_classes):
            id_to_name[dataset_id] = thing_classes[contiguous_id]

    # COCO stuff classes, often used by panoptic configs.
    stuff_classes = getattr(metadata, "stuff_classes", [])
    for idx, name in enumerate(stuff_classes):
        id_to_name[idx] = name

    stuff_dataset_id_to_contiguous_id = getattr(
        metadata,
        "stuff_dataset_id_to_contiguous_id",
        {}
    )
    for dataset_id, contiguous_id in stuff_dataset_id_to_contiguous_id.items():
        if contiguous_id < len(stuff_classes):
            id_to_name[dataset_id] = stuff_classes[contiguous_id]

    id_to_scannet = {}
    for category_id, name in id_to_name.items():
        id_to_scannet[category_id] = coco_name_to_scannet.get(name, 0)

    return id_to_scannet, id_to_name


# ---------------------------------------------------------------------------
# Panoptic prediction to .ptz conversion
# ---------------------------------------------------------------------------

def panoptic_to_ptz_data(
    panoptic_seg: torch.Tensor,
    segments_info: list,
    coco_id_to_scannet: dict,
    coco_id_to_name: dict,
    num_scannet_classes: int,
    h: int,
    w: int,
) -> dict:
    """
    Convert MaskDINO panoptic prediction to the .ptz dict format expected by
    map_panoptic_coco().

    Input:
        panoptic_seg:
            Tensor of shape (H, W). Each pixel value is a panoptic segment id.
        segments_info:
            List of dicts. Usually each dict has:
                id
                category_id
                isthing

    Output .ptz keys:
        mask                 (H, W) int32
        segments             list of {id, category_id, category_name}
        mask_notta           same as mask
        segments_notta       same as segments
        probabilities        (H, W, num_scannet_classes) float32
        confidences          (H, W) float32
        confidences_notta    (H, W) float32
    """
    if not torch.is_tensor(panoptic_seg):
        panoptic_seg = torch.as_tensor(panoptic_seg)

    panoptic_seg = panoptic_seg.cpu().to(torch.int64)

    mask = torch.zeros((h, w), dtype=torch.int32)
    probabilities = torch.zeros((h, w, num_scannet_classes), dtype=torch.float32)
    confidences = torch.zeros((h, w), dtype=torch.float32)
    segments = []

    # Re-index segment ids to be compact: 1, 2, 3, ...
    # Background / unmapped pixels remain 0.
    new_seg_id = 1

    for seg in segments_info:
        original_seg_id = int(seg["id"])
        coco_category_id = int(seg["category_id"])

        scannet_cls = coco_id_to_scannet.get(coco_category_id, 0)
        category_name = coco_id_to_name.get(coco_category_id, str(coco_category_id))

        pixels = panoptic_seg == original_seg_id
        if pixels.sum().item() == 0:
            continue

        # If COCO category does not map to ScanNet, keep pixels as background.
        if scannet_cls <= 0:
            continue

        mask[pixels] = new_seg_id

        # Panoptic output usually does not expose per-segment confidence in the
        # final panoptic_seg format. Use 1.0 for selected panoptic labels.
        rows, cols = pixels.nonzero(as_tuple=True)
        probabilities[rows, cols, scannet_cls] = 1.0
        confidences[pixels] = 1.0

        segments.append({
            "id": new_seg_id,
            "category_id": scannet_cls,
            "category_name": category_name,
            "isthing": bool(seg.get("isthing", False)),
            "coco_category_id": coco_category_id,
        })

        new_seg_id += 1

    return {
        "mask": mask,
        "segments": segments,
        "mask_notta": mask,
        "segments_notta": segments,
        "probabilities": probabilities,
        "confidences": confidences,
        "confidences_notta": confidences,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="MaskDINO panoptic inference → .ptz files for map_panoptic_coco()"
    )
    parser.add_argument(
        "--config-file",
        required=True,
        help="MaskDINO panoptic Detectron2 config file",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Folder containing color images, jpg/png/jpeg",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output folder for .ptz prediction files",
    )
    parser.add_argument(
        "--sc-classes",
        default="reduced",
        help="ScanNet class set: reduced or extended. Default: reduced",
    )
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="Detectron2 config overrides, e.g. MODEL.WEIGHTS /path/to/weights.pth",
    )

    args = parser.parse_args()

    # ---- Detectron2 / MaskDINO setup ----------------------------------------

    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    cfg = get_cfg()

    # MaskDINO registers its own config keys.
    # Depending on install layout, the module name can differ.
    registered = False
    for mod_name in ("maskdino", "mask_dino"):
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            mod.add_maskdino_config(cfg)
            registered = True
            break
        except (ImportError, AttributeError):
            continue

    if not registered:
        raise ImportError(
            "Could not import MaskDINO config registration. "
            "Make sure MaskDINO is installed or MaskDINO/ is under the project root."
        )

    # Some MaskDINO configs contain keys missing from older Detectron2 defaults.
    cfg.MODEL.RESNETS.STEM_TYPE = "basic"
    cfg.MODEL.RESNETS.RES5_MULTI_GRID = [1, 1, 1]

    cfg.merge_from_file(args.config_file)

    if args.opts:
        cfg.merge_from_list(args.opts)

    cfg.freeze()

    predictor = DefaultPredictor(cfg)

    # ---- Build class mappings ------------------------------------------------

    coco_name_to_scannet = build_coco_name_to_scannet_id(args.sc_classes)
    coco_id_to_scannet, coco_id_to_name = build_detectron2_panoptic_id_to_scannet_id(
        predictor,
        coco_name_to_scannet,
    )
    num_scannet_classes = get_num_scannet_classes(args.sc_classes)

    # ---- Run inference -------------------------------------------------------

    input_folder = Path(args.input)
    output_folder = Path(args.output)
    output_folder.mkdir(exist_ok=True, parents=True)

    image_paths = sorted(
        [
            p for p in input_folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ],
        key=lambda p: p.stem,
    )

    for img_path in tqdm(image_paths, desc="maskdino panoptic inference"):
        # Detectron2 expects BGR image.
        img_bgr = np.array(Image.open(img_path).convert("RGB"))[:, :, ::-1]
        h, w = img_bgr.shape[:2]

        with torch.no_grad():
            outputs = predictor(img_bgr)

        if "panoptic_seg" not in outputs:
            raise KeyError(
                "Model output does not contain 'panoptic_seg'. "
                "Check that you are using a panoptic-segmentation config, not an instance config."
            )

        panoptic_seg, segments_info = outputs["panoptic_seg"]

        data = panoptic_to_ptz_data(
            panoptic_seg=panoptic_seg,
            segments_info=segments_info,
            coco_id_to_scannet=coco_id_to_scannet,
            coco_id_to_name=coco_id_to_name,
            num_scannet_classes=num_scannet_classes,
            h=h,
            w=w,
        )

        out_path = output_folder / f"{img_path.stem}.ptz"
        with gzip.open(str(out_path), "wb") as f:
            torch.save(data, f)


if __name__ == "__main__":
    main()