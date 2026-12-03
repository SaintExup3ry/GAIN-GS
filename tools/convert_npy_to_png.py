"""
Convert detic_semantic .npy files to .png (uint16) for all MOS scenes.
Saves to detic_semantic_obj/ folder in each scene directory.

Usage:
    python tools/convert_npy_to_png.py --data_root data/mos
"""

import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm


def convert_npy_folder_to_png(src_folder, dst_folder):
    os.makedirs(dst_folder, exist_ok=True)
    npy_files = sorted([f for f in os.listdir(src_folder) if f.endswith('.npy')])

    if not npy_files:
        print(f"  No .npy files found in {src_folder}")
        return

    for fname in tqdm(npy_files, desc=f"  Converting"):
        arr = np.load(os.path.join(src_folder, fname))
        arr = arr.astype(np.uint16)
        img = Image.fromarray(arr, mode='I;16')
        out_name = fname.replace('.npy', '.png')
        img.save(os.path.join(dst_folder, out_name))

    print(f"  Converted {len(npy_files)} files -> {dst_folder}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/mos")
    parser.add_argument("--src_folder", type=str, default="detic_semantic",
                        help="Source npy folder name inside each scene")
    parser.add_argument("--dst_folder", type=str, default="detic_semantic_obj",
                        help="Destination png folder name inside each scene")
    args = parser.parse_args()

    scenes = sorted([
        d for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d))
    ])

    print(f"Found {len(scenes)} scenes in {args.data_root}")

    for scene in scenes:
        src = os.path.join(args.data_root, scene, args.src_folder)
        dst = os.path.join(args.data_root, scene, args.dst_folder)

        if not os.path.exists(src):
            print(f"[SKIP] {scene}: {args.src_folder} not found")
            continue

        if os.path.exists(dst) and len(os.listdir(dst)) > 0:
            print(f"[SKIP] {scene}: {args.dst_folder} already exists ({len(os.listdir(dst))} files)")
            continue

        print(f"[{scene}] {args.src_folder} -> {args.dst_folder}")
        convert_npy_folder_to_png(src, dst)


if __name__ == "__main__":
    main()
