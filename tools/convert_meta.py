#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import logging
from argparse import ArgumentParser
import shutil

import json
import math
import numpy as np

import re
import sqlite3
from pathlib import Path
from collections import defaultdict

# This Python script is based on the shell converter script provided in the MipNerF 360 repository.
parser = ArgumentParser("Colmap converter")
parser.add_argument("--no_gpu", action='store_true')
parser.add_argument("--skip_matching", action='store_true')
parser.add_argument("--source_path", "-s", required=True, type=str)
parser.add_argument("--camera", default="OPENCV", type=str)
parser.add_argument("--colmap_executable", default="", type=str)
parser.add_argument("--resize", action="store_true")
parser.add_argument("--magick_executable", default="", type=str)
parser.add_argument("--metadata_path", type=str, default="", help="Path to GT camera metadata json")
parser.add_argument("--use_gt_poses", action="store_true", help="Use GT poses from metadata (skip mapper)")
parser.add_argument("--triangulate", action="store_true", help="Triangulate sparse points with known GT poses + matches")
parser.add_argument("--dataset", type=str, default="mos", choices=["mos", "replica", "scannet", "replica_preprocess"], help="Dataset type: mos (Kubric/Blender metadata.json), replica (traj_w_c.txt), scannet (pose/), or replica_preprocess (scannet-like structure from preprocess_replica.py)")

args = parser.parse_args()
colmap_command = '"{}"'.format(args.colmap_executable) if len(args.colmap_executable) > 0 else "colmap"
magick_command = '"{}"'.format(args.magick_executable) if len(args.magick_executable) > 0 else "magick"
use_gpu = 1 if not args.no_gpu else 0
def quat_wxyz_to_rotmat(q):
    # q: [w, x, y, z]
    w, x, y, z = q
    n = math.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)

def rotmat2qvec(R):
    # COLMAP convention: qvec = [qw, qx, qy, qz]
    Rxx, Rxy, Rxz = R[0, 0], R[0, 1], R[0, 2]
    Ryx, Ryy, Ryz = R[1, 0], R[1, 1], R[1, 2]
    Rzx, Rzy, Rzz = R[2, 0], R[2, 1], R[2, 2]
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]
    ], dtype=np.float64) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[:, np.argmax(eigvals)]
    # eigvecs may return [qx, qy, qz, qw] order, so reorder to [qw, qx, qy, qz]
    qvec = np.array([qvec[3], qvec[0], qvec[1], qvec[2]])
    if qvec[0] < 0:
        qvec *= -1
    return qvec

def intrinsics_from_meta(meta):
    W, H = meta["metadata"]["resolution"]
    if "K" in meta["camera"]:
        K = np.array(meta["camera"]["K"], dtype=np.float64)

        # (1) Kubric-style normalized K (typically |K00|~1~10, K22=-1) -> convert to pixel units
        if abs(K[0,0]) < 50 and abs(K[2,2]) == 1:
            fx = abs(K[0,0]) * W
            fy = abs(K[1,1]) * H

            cxn = -K[0,2] if K[0,2] < 0 else K[0,2]
            cyn = -K[1,2] if K[1,2] < 0 else K[1,2]
            cx = cxn * W
            cy = cyn * H
            return W, H, fx, fy, cx, cy

        # (2) K may already be in pixel units
        fx = float(K[0,0]); fy = float(K[1,1])
        cx = float(K[0,2]); cy = float(K[1,2])
        return W, H, fx, fy, cx, cy

    # If K is not available, compute from field_of_view (safest fallback)
    if "field_of_view" in meta["camera"]:
        fov = float(meta["camera"]["field_of_view"])
        fx = 0.5 * W / math.tan(fov / 2.0)
        fy = fx
        cx = W / 2.0
        cy = H / 2.0
        return W, H, fx, fy, cx, cy

    # Last fallback: focal_length / sensor_width
    focal_length = float(meta["camera"]["focal_length"])
    sensor_width = float(meta["camera"]["sensor_width"])
    fx = focal_length * W / sensor_width
    fy = fx
    cx = W / 2.0
    cy = H / 2.0
    return W, H, fx, fy, cx, cy

def intrinsics_from_replica():
    # Replica dataset fixed intrinsics (Habitat HFOV=90 deg rendering)
    W, H = 640, 480
    fx = fy = 320.0  # HFOV=90° → fx = W / (2*tan(45°)) = 320
    cx, cy = 320.0, 240.0
    return W, H, fx, fy, cx, cy

def intrinsics_from_scannet(source_path):
    """Read 4x4 intrinsic matrix from intrinsic/intrinsic_color.txt."""
    intrinsic_path = os.path.join(source_path, "intrinsic", "intrinsic_color.txt")
    K = np.loadtxt(intrinsic_path).reshape(4, 4)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    # Read actual resolution from the first image in color/
    from PIL import Image as _Image
    img_dir = os.path.join(source_path, "color")
    first_img = sorted(os.listdir(img_dir))[0]
    W, H = _Image.open(os.path.join(img_dir, first_img)).size
    return W, H, fx, fy, cx, cy

def load_replica_poses(traj_path):
    """Read 4x4 camera-to-world matrices from traj_w_c.txt (index-based)."""
    poses = []
    with open(traj_path, "r") as f:
        for line in f:
            vals = list(map(float, line.strip().split()))
            if len(vals) != 16:
                continue
            T = np.array(vals, dtype=np.float64).reshape(4, 4)
            poses.append(T)
    return poses

def load_scannet_poses(pose_dir):
    """Read individual 4x4 pose files from pose/ directory as dict {frame_idx: T_c2w}."""
    poses = {}
    for fn in os.listdir(pose_dir):
        if not fn.endswith(".txt"):
            continue
        idx = int(os.path.splitext(fn)[0])
        T = np.loadtxt(os.path.join(pose_dir, fn)).reshape(4, 4)
        poses[idx] = T
    return poses

def write_model_from_traj(poses, image_dir, out_model_dir, colmap_cmd, db_path, intrinsics, camera_model_name="PINHOLE"):
    """Generate GT model from trajectory (shared by Replica and ScanNet).
    poses: list (index-based, Replica) or dict (filename-based, ScanNet)
    """

    # ---------- (A) Load ID mapping from DB ----------
    name2img, name2cam, name2frame, name2rig, has_frames_table = load_db_mapping(db_path)
    image_names = sorted(name2img.keys())

    # ---------- (B) intrinsics ----------
    W, H, fx, fy, cx, cy = intrinsics

    # ---------- Clean out_model_dir ----------
    os.makedirs(out_model_dir, exist_ok=True)
    for fn in os.listdir(out_model_dir):
        os.remove(os.path.join(out_model_dir, fn))

    # ---------- (C) cameras.txt ----------
    cameras_txt = os.path.join(out_model_dir, "cameras.txt")
    unique_cam_ids = sorted(set(name2cam.values()))
    if len(unique_cam_ids) != 1:
        raise RuntimeError(f"[GT] Found {len(unique_cam_ids)} camera_ids in DB: {unique_cam_ids}")
    cam_id = unique_cam_ids[0]

    with open(cameras_txt, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: 1\n")
        if camera_model_name.upper() == "OPENCV":
            f.write(f"{cam_id} OPENCV {W} {H} {fx} {fy} {cx} {cy} 0 0 0 0\n")
        elif camera_model_name.upper() == "PINHOLE":
            f.write(f"{cam_id} PINHOLE {W} {H} {fx} {fy} {cx} {cy}\n")
        else:
            raise RuntimeError(f"Unsupported camera model: {camera_model_name}")

    # ---------- (D) rigs.txt (COLMAP 3.12+) ----------
    if has_frames_table:
        rigs_txt = os.path.join(out_model_dir, "rigs.txt")
        rig_ids = sorted(set(name2rig.values()))
        rig_to_cams = defaultdict(set)
        for name in image_names:
            rig_to_cams[name2rig[name]].add(name2cam[name])
        with open(rigs_txt, "w") as f:
            f.write("# Rig calib list with one line of data per calib:\n")
            f.write("#   RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, SENSORS[]\n")
            f.write(f"# Number of rigs: {len(rig_ids)}\n")
            for rid in rig_ids:
                cams = sorted(rig_to_cams[rid])
                ref_cam = cams[0]
                if len(cams) == 1:
                    f.write(f"{rid} 1 CAMERA {ref_cam}\n")
                else:
                    line = f"{rid} {len(cams)} CAMERA {ref_cam}"
                    for cid in cams:
                        if cid == ref_cam:
                            continue
                        line += f" CAMERA {cid} 0"
                    f.write(line + "\n")

    # ---------- (E) images.txt ----------
    images_txt = os.path.join(out_model_dir, "images.txt")

    frames_file = None
    if has_frames_table:
        frames_txt = os.path.join(out_model_dir, "frames.txt")
        frames_file = open(frames_txt, "w")
        frames_file.write("# Frame list with one line of data per frame:\n")
        frames_file.write("#   FRAME_ID, RIG_ID, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ], NUM_DATA_IDS, DATA_IDS[]\n")
        frames_file.write(f"# Number of frames: {len(image_names)}\n")

    with open(images_txt, "w") as f_images:
        f_images.write("# Image list with two lines of data per image:\n")
        f_images.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f_images.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")

        for name in image_names:
            image_id = name2img[name]
            camera_id = name2cam[name]
            frame_id = name2frame[name]
            rig_id = name2rig[name]

            # "rgb_123.png" -> 123, "1000.jpg" -> 1000
            idx = filename_to_frame_idx(name)
            if isinstance(poses, dict):
                if idx not in poses:
                    raise RuntimeError(f"[GT] pose not found for: {name} -> idx={idx}")
                T_c2w = poses[idx]
            else:
                if idx >= len(poses):
                    raise RuntimeError(f"[GT] pose index out of range: {name} -> {idx}, len={len(poses)}")
                T_c2w = poses[idx]
            R_c2w = T_c2w[:3, :3]
            C = T_c2w[:3, 3]

            R_w2c = R_c2w.T
            t = -R_w2c @ C
            # rotmat2qvec(R) returns the quaternion corresponding to R.T,
            # so pass R_w2c.T to get the correct qvec for R_w2c
            qvec = rotmat2qvec(R_w2c.T)

            if frames_file:
                frames_file.write(
                    f"{frame_id} {rig_id} "
                    f"{qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} {t[0]} {t[1]} {t[2]} "
                    f"1 CAMERA {camera_id} {image_id}\n"
                )

            f_images.write(
                f"{image_id} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} "
                f"{t[0]} {t[1]} {t[2]} {camera_id} {name}\n"
            )
            f_images.write("\n")

    if frames_file:
        frames_file.close()

    # ---------- (F) points3D.txt ----------
    points_txt = os.path.join(out_model_dir, "points3D.txt")
    with open(points_txt, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write("# Number of points: 0\n")

    # txt -> bin
    model_converter_cmd = (
        f"{colmap_cmd} model_converter "
        f"--input_path {out_model_dir} "
        f"--output_path {out_model_dir} "
        f"--output_type BIN"
    )
    exit_code = os.system(model_converter_cmd)
    if exit_code != 0:
        raise RuntimeError(f"model_converter failed with code {exit_code}")

def filename_to_frame_idx(name: str) -> int:
    # "00111.png" -> 111
    stem = os.path.splitext(name)[0]
    # Handle cases where non-numeric characters are mixed in
    m = re.search(r"(\d+)$", stem)
    if m is None:
        raise ValueError(f"Cannot parse frame idx from filename: {name}")
    return int(m.group(1))

def load_db_mapping(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # images: name -> image_id, camera_id
    rows = cur.execute("SELECT image_id, name, camera_id FROM images;").fetchall()
    name2img = {name: int(image_id) for image_id, name, camera_id in rows}
    name2cam = {name: int(camera_id) for image_id, name, camera_id in rows}

    # Check which tables exist
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}

    name2frame = {}
    name2rig = {}
    has_frames_table = False

    # COLMAP 3.12+: frames / frames_data tables exist
    if "frames" in tables and "frames_data" in tables:
        has_frames_table = True
        # Assuming images.image_id == frames_data.data_id (default COLMAP behavior)
        rows = cur.execute("""
            SELECT images.name, frames_data.frame_id, frames.rig_id
            FROM images
            JOIN frames_data ON frames_data.data_id = images.image_id
            JOIN frames ON frames.frame_id = frames_data.frame_id;
        """).fetchall()

        # (Usually 1 image -> 1 frame, but with rigs a frame may contain multiple images)
        for name, frame_id, rig_id in rows:
            name2frame[name] = int(frame_id)
            name2rig[name] = int(rig_id)
    else:
        # Legacy/compat: no frames/rigs tables, use trivial mapping
        for name, img_id in name2img.items():
            name2frame[name] = img_id
            name2rig[name] = 1

    conn.close()
    return name2img, name2cam, name2frame, name2rig, has_frames_table

def write_model_from_metadata(metadata_path, image_dir, out_model_dir, colmap_cmd, db_path, camera_model_name="OPENCV"):
    with open(metadata_path, "r") as f:
        meta = json.load(f)

    # ---------- (A) Load ID mapping from DB first ----------
    name2img, name2cam, name2frame, name2rig, has_frames_table = load_db_mapping(db_path)

    # Only use image names actually registered in DB (safest approach)
    image_names = sorted(name2img.keys())

    # ---------- (B) Get poses from metadata: access by filename index ----------
    positions = meta["camera"]["positions"]
    quats = meta["camera"]["quaternions"]

    def idx_from_name(name):
        # "00123.png" -> 123
        return int(Path(name).stem)

    # ---------- (C) Resolution / intrinsics ----------
    # W, H = meta["metadata"]["resolution"][0], meta["metadata"]["resolution"][1]
    # focal_length = float(meta["camera"]["focal_length"])
    # sensor_width = float(meta["camera"]["sensor_width"])
    # fx = focal_length * W / sensor_width
    # fy = fx
    # cx = W / 2.0
    # cy = H / 2.0

    W, H, fx, fy, cx, cy = intrinsics_from_meta(meta)

    # ---------- Clean out_model_dir ----------
    os.makedirs(out_model_dir, exist_ok=True)
    for fn in os.listdir(out_model_dir):
        os.remove(os.path.join(out_model_dir, fn))

    # ---------- (D) cameras.txt ----------
    # camera_model in DB and model must match (e.g., if OPENCV was used in feature_extractor, use OPENCV here too)
    # OPENCV model params: fx fy cx cy k1 k2 p1 p2 (set distortion to 0 if unknown)
    cameras_txt = os.path.join(out_model_dir, "cameras.txt")

    # Assumes single camera in DB. If multiple, cameras.txt needs multiple entries.
    unique_cam_ids = sorted(set(name2cam.values()))
    if len(unique_cam_ids) != 1:
        raise RuntimeError(f"[GT] Found {len(unique_cam_ids)} camera_ids in DB (single_camera=1 not set). Need to write cameras.txt per camera_id: {unique_cam_ids}")

    cam_id = unique_cam_ids[0]

    with open(cameras_txt, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: 1\n")
        if camera_model_name.upper() == "OPENCV":
            f.write(f"{cam_id} OPENCV {W} {H} {fx} {fy} {cx} {cy} 0 0 0 0\n")
        elif camera_model_name.upper() == "PINHOLE":
            f.write(f"{cam_id} PINHOLE {W} {H} {fx} {fy} {cx} {cy}\n")
        else:
            raise RuntimeError(f"Unsupported camera model: {camera_model_name}")

    # ---------- (E) rigs.txt / frames.txt (only generated for COLMAP 3.12+) ----------
    if has_frames_table:
        rigs_txt = os.path.join(out_model_dir, "rigs.txt")
        rig_ids = sorted(set(name2rig.values()))

        rig_to_cams = defaultdict(set)
        for name in image_names:
            rig_to_cams[name2rig[name]].add(name2cam[name])

        with open(rigs_txt, "w") as f:
            f.write("# Rig calib list with one line of data per calib:\n")
            f.write("#   RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, SENSORS[] as (SENSOR_TYPE, SENSOR_ID, HAS_POSE, [QW, QX, QY, QZ, TX, TY, TZ])\n")
            f.write(f"# Number of rigs: {len(rig_ids)}\n")
            for rid in rig_ids:
                cams = sorted(rig_to_cams[rid])
                ref_cam = cams[0]
                if len(cams) == 1:
                    f.write(f"{rid} 1 CAMERA {ref_cam}\n")
                else:
                    line = f"{rid} {len(cams)} CAMERA {ref_cam}"
                    for cid in cams:
                        if cid == ref_cam:
                            continue
                        line += f" CAMERA {cid} 0"
                    f.write(line + "\n")

    # ---------- (F) images.txt (+ frames.txt if COLMAP 3.12+) ----------
    images_txt = os.path.join(out_model_dir, "images.txt")

    R_bcam2cv = np.diag([1.0, -1.0, -1.0])  # Blender -> OpenCV axis conversion

    frames_file = None
    if has_frames_table:
        frames_txt = os.path.join(out_model_dir, "frames.txt")
        frames_file = open(frames_txt, "w")
        frames_file.write("# Frame list with one line of data per frame:\n")
        frames_file.write("#   FRAME_ID, RIG_ID, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ], NUM_DATA_IDS, DATA_IDS[] as (SENSOR_TYPE, SENSOR_ID, DATA_ID)\n")
        frames_file.write(f"# Number of frames: {len(image_names)}\n")

    with open(images_txt, "w") as f_images:
        f_images.write("# Image list with two lines of data per image:\n")
        f_images.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f_images.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")

        for name in image_names:
            # DB ids
            image_id = name2img[name]
            camera_id = name2cam[name]
            frame_id = name2frame[name]
            rig_id = name2rig[name]

            # pose from metadata by filename index
            idx = idx_from_name(name)
            if idx >= len(positions):
                raise RuntimeError(f"[GT] metadata pose index out of range: {name} -> {idx}, len={len(positions)}")

            C = np.array(positions[idx], dtype=np.float64)
            q = quats[idx]

            R_c2w = quat_wxyz_to_rotmat(q)
            R_w2c_b = R_c2w.T
            R_w2c = R_bcam2cv @ R_w2c_b
            t = -R_w2c @ C
            qvec = rotmat2qvec(R_w2c.T)

            # frames.txt (COLMAP 3.12+ only)
            if frames_file:
                frames_file.write(
                    f"{frame_id} {rig_id} "
                    f"{qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} {t[0]} {t[1]} {t[2]} "
                    f"1 CAMERA {camera_id} {image_id}\n"
                )

            # images.txt
            f_images.write(
                f"{image_id} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} "
                f"{t[0]} {t[1]} {t[2]} {camera_id} {name}\n"
            )
            f_images.write("\n")  # Empty points2D line

    if frames_file:
        frames_file.close()

    # ---------- (G) Empty points3D.txt ----------
    points_txt = os.path.join(out_model_dir, "points3D.txt")
    with open(points_txt, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write("# Number of points: 0\n")

    # txt -> bin
    model_converter_cmd = (
        f"{colmap_cmd} model_converter "
        f"--input_path {out_model_dir} "
        f"--output_path {out_model_dir} "
        f"--output_type BIN"
    )
    exit_code = os.system(model_converter_cmd)
    if exit_code != 0:
        raise RuntimeError(f"model_converter failed with code {exit_code}")




# ------------------------------------------------------------
# 0) Prepare paths
# ------------------------------------------------------------
# For replica_preprocess: create images/ symlink to color/ if needed
if args.dataset == "replica_preprocess":
    images_dir = os.path.join(args.source_path, "images")
    color_dir = os.path.join(args.source_path, "color")
    if not os.path.exists(images_dir) and os.path.isdir(color_dir):
        os.symlink(os.path.abspath(color_dir), images_dir)
        print(f"Created symlink: images -> color")

db_path = os.path.join(args.source_path, "distorted", "database.db")
sparse0_path = os.path.join(args.source_path, "distorted", "sparse", "0")
os.makedirs(sparse0_path, exist_ok=True)

# (When using GT poses) Compute intrinsics and force-inject into DB
if args.use_gt_poses:
    if args.dataset == "mos":
        with open(args.metadata_path, "r") as f:
            meta = json.load(f)
        W, H, fx, fy, cx, cy = intrinsics_from_meta(meta)
    elif args.dataset == "replica":
        W, H, fx, fy, cx, cy = intrinsics_from_replica()
    elif args.dataset == "scannet":
        W, H, fx, fy, cx, cy = intrinsics_from_scannet(args.source_path)
    elif args.dataset == "replica_preprocess":
        W, H, fx, fy, cx, cy = intrinsics_from_scannet(args.source_path)

    if args.camera == "OPENCV":
        db_camera_model = "OPENCV"
        db_camera_params = f"{fx},{fy},{cx},{cy},0,0,0,0"
    elif args.camera == "PINHOLE":
        db_camera_model = "PINHOLE"
        db_camera_params = f"{fx},{fy},{cx},{cy}"
    else:
        raise RuntimeError(f"Unsupported camera model: {args.camera}")
else:
    db_camera_model = args.camera
    db_camera_params = None

# ------------------------------------------------------------
# 1) Feature extraction / matching (if skip_matching, assume already done)
# ------------------------------------------------------------
if not args.skip_matching:
    os.makedirs(os.path.join(args.source_path, "distorted", "sparse"), exist_ok=True)

    camera_params_opt = f"--ImageReader.camera_params {db_camera_params} " if db_camera_params else ""
    feat_extracton_cmd = (
        colmap_command + " feature_extractor "
        f"--database_path {db_path} "
        f"--image_path {os.path.join(args.source_path, 'images')} "
        "--ImageReader.single_camera 1 "
        f"--ImageReader.camera_model {db_camera_model} "
        f"{camera_params_opt}"
        "--SiftExtraction.domain_size_pooling 1 "
        f"--FeatureExtraction.use_gpu {use_gpu}"
    )
    exit_code = os.system(feat_extracton_cmd)
    if exit_code != 0:
        logging.error(f"Feature extraction failed with code {exit_code}. Exiting.")
        exit(exit_code)

    feat_matching_cmd = (
        colmap_command + " exhaustive_matcher "
        f"--database_path {db_path} "
        f"--FeatureMatching.use_gpu {use_gpu}"
    )
    exit_code = os.system(feat_matching_cmd)
    if exit_code != 0:
        logging.error(f"Feature matching failed with code {exit_code}. Exiting.")
        exit(exit_code)


# ------------------------------------------------------------
# 2) (Using GT poses) Generate cameras/images model from GT -> must be done before triangulation!
# ------------------------------------------------------------
if args.use_gt_poses:
    if args.metadata_path == "":
        raise RuntimeError("--metadata_path is required when using --use_gt_poses.")

    if args.dataset == "mos":
        write_model_from_metadata(
            args.metadata_path,
            os.path.join(args.source_path, "images"),
            sparse0_path,
            colmap_command,
            db_path,
            camera_model_name=args.camera
        )
    elif args.dataset == "replica":
        write_model_from_traj(
            load_replica_poses(args.metadata_path),
            os.path.join(args.source_path, "images"),
            sparse0_path,
            colmap_command,
            db_path,
            intrinsics=intrinsics_from_replica(),
            camera_model_name=args.camera
        )
    elif args.dataset == "scannet":
        write_model_from_traj(
            load_scannet_poses(os.path.join(args.source_path, "pose")),
            os.path.join(args.source_path, "images"),
            sparse0_path,
            colmap_command,
            db_path,
            intrinsics=intrinsics_from_scannet(args.source_path),
            camera_model_name=args.camera
        )
    elif args.dataset == "replica_preprocess":
        write_model_from_traj(
            load_scannet_poses(os.path.join(args.source_path, "pose")),
            os.path.join(args.source_path, "images"),
            sparse0_path,
            colmap_command,
            db_path,
            intrinsics=intrinsics_from_scannet(args.source_path),
            camera_model_name=args.camera
        )

    # (Debug) Verify that required files were generated
    # cameras.bin / images.bin / points3D.bin must exist
    required = ["cameras.bin", "images.bin", "points3D.bin"]
    for fn in required:
        if not os.path.exists(os.path.join(sparse0_path, fn)):
            raise RuntimeError(f"[GT] {fn} not found in {sparse0_path}. model_converter may have failed.")

    # --------------------------------------------------------
    # 3) Triangulation (generate points3D from GT poses + matches)
    # --------------------------------------------------------
    if args.triangulate:
        triangulator_cmd = (
            colmap_command + " point_triangulator "
            f"--database_path {db_path} "
            f"--image_path {os.path.join(args.source_path, 'images')} "
            f"--input_path {sparse0_path} "
            f"--output_path {sparse0_path} "
        )
        exit_code = os.system(triangulator_cmd)
        if exit_code != 0:
            logging.error(f"Point triangulator failed with code {exit_code}. Exiting.")
            exit(exit_code)
    else:
        print("[GT] triangulate=False, so points3D is empty.")
else:
    # --------------------------------------------------------
    # (Without GT poses) Standard COLMAP mapper
    # --------------------------------------------------------
    mapper_cmd = (
        colmap_command + " mapper "
        f"--database_path {db_path} "
        f"--image_path {os.path.join(args.source_path, 'images')} "
        f"--output_path {os.path.join(args.source_path, 'distorted', 'sparse')} "
        "--Mapper.ba_global_function_tolerance=0.000001 "
        "--Mapper.multiple_models 1 "
        "--Mapper.min_model_size 10 "
        "--Mapper.init_num_trials 5000"
    )
    exit_code = os.system(mapper_cmd)
    if exit_code != 0:
        logging.error(f"Mapper failed with code {exit_code}. Exiting.")
        exit(exit_code)


## Image undistortion
# We need to undistort our images into ideal pinhole intrinsics.
# img_undist_cmd = (
#     colmap_command + " image_undistorter "
#     "--image_path " + args.source_path + "/images "
#     "--input_path " + args.source_path + "/distorted/sparse/0 "
#     "--output_path " + args.source_path + "/undistorted "
#     "--output_type COLMAP")
# exit_code = os.system(img_undist_cmd)
# if exit_code != 0:
#     logging.error(f"undistortion failed with code {exit_code}. Exiting.")
#     exit(exit_code)
    

# # --- before image_undistorter ---
images_dir = os.path.join(args.source_path, "images")
images_raw = os.path.join(args.source_path, "images_raw")

# For re-runs: if images_raw already exists, current images/ is undistorted output, so remove it
if os.path.exists(images_raw):
    if os.path.exists(images_dir):
        shutil.rmtree(images_dir)
elif os.path.exists(images_dir):
    os.rename(images_dir, images_raw)
else:
    raise RuntimeError(f"Cannot find images folder: {images_dir}")

img_undist_cmd = (
    f"{colmap_command} image_undistorter "
    f"--image_path {images_raw} "
    f"--input_path {os.path.join(args.source_path, 'distorted', 'sparse', '0')} "
    f"--output_path {args.source_path} "
    f"--output_type COLMAP"
)

exit_code = os.system(img_undist_cmd)
if exit_code != 0:
    logging.error(f"Undistortion failed with code {exit_code}. Exiting.")
    exit(exit_code)

files = os.listdir(args.source_path + "/sparse")
os.makedirs(args.source_path + "/sparse/0", exist_ok=True)
# Copy each file from the source directory to the destination directory
for file in files:
    if file == '0':
        continue
    source_file = os.path.join(args.source_path, "sparse", file)
    destination_file = os.path.join(args.source_path, "sparse", "0", file)
    shutil.move(source_file, destination_file)

if(args.resize):
    print("Copying and resizing...")

    # Resize images.
    os.makedirs(args.source_path + "/images_2", exist_ok=True)
    os.makedirs(args.source_path + "/images_4", exist_ok=True)
    os.makedirs(args.source_path + "/images_8", exist_ok=True)
    # Get the list of files in the source directory
    files = os.listdir(args.source_path + "/images")
    # Copy each file from the source directory to the destination directory
    for file in files:
        source_file = os.path.join(args.source_path, "images", file)

        destination_file = os.path.join(args.source_path, "images_2", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 50% " + destination_file)
        if exit_code != 0:
            logging.error(f"50% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

        destination_file = os.path.join(args.source_path, "images_4", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 25% " + destination_file)
        if exit_code != 0:
            logging.error(f"25% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

        destination_file = os.path.join(args.source_path, "images_8", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 12.5% " + destination_file)
        if exit_code != 0:
            logging.error(f"12.5% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

print("Done.")