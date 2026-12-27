"""
Build data/replica_preprocess/<scene> (color/, depth/, intrinsic/, pose/, instance/, splits.json) from the raw Replica
data. The steps used here are taken from the Replica preprocessing of Panoptic Lifting
(https://github.com/nihalsid/panoptic-lifting, dataset/preprocessing/preprocess_replica.py, CC-BY-NC).

Inputs (see README):
  <raw_root>/from_semantic_nerf/<scene>/Sequence_1/{rgb,depth,traj_w_c.txt}   Semantic-NeRF renders
  <raw_root>/from_dm_nerf/<scene>/semantic_instance/                         DM-NeRF instance masks
  <replica_v1>/<scene>/mesh.ply                                              Replica GT mesh

Usage:
    python tools/preprocess_replica.py --raw_root data/replica/raw --replica_v1 data/replica/replica_v1 \
        --out_root data/replica_preprocess
Then build the COLMAP model of each scene with tools/convert_meta.py (see README).
"""

import json
import math
import shutil
import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from tqdm import tqdm
from transforms3d.axangles import axangle2mat

SCENES = ["office_0", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]
scene_specific_fixes_rotation = {
    "room_2": [math.radians(9.08), -0.132, -0.991, -0.010]
}


def copy_images(src, dst):
    frames = sorted((src / "rgb").iterdir(), key=lambda x: int(x.stem.split('_')[1]))
    (dst / "color").mkdir(parents=True, exist_ok=True)
    (dst / "depth").mkdir(exist_ok=True)
    for i in tqdm(range(len(frames)), desc="images"):
        Image.open(frames[i]).save(dst / "color" / f'0_{i:04d}.jpg')
        shutil.copyfile(src / "depth" / f'depth_{i}.png', dst / "depth" / f'0_{i:04d}.png')
    return len(frames)


def copy_cameras(src, dst, mesh_path, scene):
    W, H = Image.open(dst / "color" / "0_0000.jpg").size
    focal = W / 2.0
    (dst / "intrinsic").mkdir(exist_ok=True)
    (dst / "intrinsic" / "intrinsic_color.txt").write_text(f"""{focal} 0.00 {(W - 1) * 0.5} 0.00\n0.00 {focal} {(H - 1) * 0.5} 0.00\n0.00 0.00 1.00 0.00\n0.00 0.00 0.00 1.00""")
    (dst / "pose").mkdir(exist_ok=True)
    rotation_fix = np.eye(4)
    if scene in scene_specific_fixes_rotation:
        axangle = scene_specific_fixes_rotation[scene]
        rotation_fix[:3, :3] = axangle2mat(axangle[1:4], axangle[0])
    # center the scene on the mesh bounds (x, y) and put the floor at z = 0
    tmesh = trimesh.load(mesh_path)
    tmesh = tmesh.apply_transform(rotation_fix)
    translation_fix = np.eye(4)
    translation_fix[0, 3] = -(tmesh.bounds[0][0] + tmesh.bounds[1][0]) * 0.5
    translation_fix[1, 3] = -(tmesh.bounds[0][1] + tmesh.bounds[1][1]) * 0.5
    translation_fix[2, 3] = -tmesh.bounds[0][2]
    for i, line in enumerate(tqdm((src / "traj_w_c.txt").read_text().splitlines(), desc="poses")):
        RT = np.array([float(x) for x in line.split()]).reshape(4, 4)
        RT = translation_fix @ rotation_fix @ RT
        (dst / "pose" / f'0_{i:04d}.txt').write_text(f"""{RT[0, 0]} {RT[0, 1]} {RT[0, 2]} {RT[0, 3]}\n{RT[1, 0]} {RT[1, 1]} {RT[1, 2]} {RT[1, 3]}\n{RT[2, 0]} {RT[2, 1]} {RT[2, 2]} {RT[2, 3]}\n0.00 0.00 0.00 1.00""")


def copy_instances(dm_nerf_scene, dst, n):
    (dst / "instance").mkdir(exist_ok=True)
    for i in tqdm(range(n), desc="instance"):
        shutil.copyfile(dm_nerf_scene / "semantic_instance" / f"semantic_instance_{i}.png", dst / "instance" / f'0_{i:04d}.png')


def create_validation_set(dst, fraction=0.25):
    # every 4th frame is a test frame
    all_frames = sorted([x.stem for x in (dst / "color").iterdir()], key=lambda x: int(x.split('_')[1]))
    selected_val = [all_frames[i] for i in range(0, len(all_frames), int(1 / fraction))]
    selected_train = [x for x in all_frames if x not in selected_val]
    (dst / "splits.json").write_text(json.dumps({'train': selected_train, 'test': selected_val}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=str, default="data/replica/raw")
    parser.add_argument("--replica_v1", type=str, default="data/replica/replica_v1")
    parser.add_argument("--out_root", type=str, default="data/replica_preprocess")
    parser.add_argument("--scenes", nargs="+", default=SCENES)
    args = parser.parse_args()

    raw = Path(args.raw_root)
    for scene in args.scenes:
        print(f"[{scene}]")
        src = raw / "from_semantic_nerf" / scene / "Sequence_1"
        dst = Path(args.out_root) / scene
        n = copy_images(src, dst)
        copy_cameras(src, dst, Path(args.replica_v1) / scene / "mesh.ply", scene)
        copy_instances(raw / "from_dm_nerf" / scene, dst, n)
        create_validation_set(dst)


if __name__ == "__main__":
    main()
