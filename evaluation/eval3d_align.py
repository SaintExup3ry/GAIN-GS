"""Step 3 — COLMAP(training) -> Replica habitat-mesh frame alignment via Umeyama.

The predicted Gaussians live in the COLMAP frame (training reads sparse/0/images.bin).
The Replica GT mesh lives in the habitat/mesh frame. The true mesh-frame camera
trajectory is data/replica/raw/from_dm_nerf/<scene>/traj_w_c.txt (camera-to-world,
one 4x4 per line). We solve the similarity COLMAP->mesh from matched camera centers
and cache it to <model_dir>/eval3d/align.json. plyfile+numpy+scipy only. seed 42.
"""
import os, glob, json, argparse
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scene.colmap_loader import read_extrinsics_binary, qvec2rotmat

np.random.seed(42)


def umeyama(X, Y):
    """Least-squares similarity s,R,t with Y ~= s R X + t (Umeyama 1991)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    cov = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (Xc ** 2).sum() / len(X)
    s = float(np.trace(np.diag(D) @ S) / var)
    t = my - s * R @ mx
    return s, R, t


def colmap_centers(images_bin):
    ext = read_extrinsics_binary(images_bin)
    out = {}
    for k in ext:
        e = ext[k]
        R = qvec2rotmat(e.qvec)
        C = -R.T @ e.tvec                       # camera center in COLMAP world
        idx = int(os.path.splitext(e.name)[0].split('_')[-1])
        out[idx] = C
    return out


def latest_ply(model_dir):
    plys = sorted(glob.glob(os.path.join(model_dir, "point_cloud", "*.ply")),
                  key=lambda p: int(''.join(c for c in os.path.basename(p) if c.isdigit()) or 0))
    if not plys:
        raise FileNotFoundError(f"no point_cloud/*.ply under {model_dir}")
    return plys[-1]


def load_gaussian_xyz(ply_path):
    v = PlyData.read(ply_path)['vertex']
    return np.stack([np.asarray(v['x']), np.asarray(v['y']), np.asarray(v['z'])], 1).astype(np.float64)


def gt_face_centroids(mesh_ply):
    g = PlyData.read(mesh_ply)
    gv = g['vertex']
    gx = np.stack([np.asarray(gv['x']), np.asarray(gv['y']), np.asarray(gv['z'])], 1).astype(np.float64)
    faces = np.stack(g['face']['vertex_indices'])
    return gx[faces].mean(1)


def compute_alignment(model_dir, scene, traj_txt, images_bin, mesh_ply, save=True):
    traj = np.loadtxt(traj_txt).reshape(-1, 4, 4)
    trajC = traj[:, :3, 3]
    col = colmap_centers(images_bin)
    common = sorted(i for i in col if 0 <= i < len(traj))
    X = np.array([col[i] for i in common])          # COLMAP centers
    Y = np.array([trajC[i] for i in common])        # mesh-frame centers
    s, R, t = umeyama(X, Y)
    cam_resid = np.linalg.norm((s * (R @ X.T).T + t) - Y, axis=1)

    P = load_gaussian_xyz(latest_ply(model_dir))
    Pa = (s * (R @ P.T).T + t)
    fc = gt_face_centroids(mesh_ply)
    d, _ = cKDTree(fc).query(Pa, k=1)
    stats = dict(scene=scene, n_frames=len(common), scale=s, detR=float(np.linalg.det(R)),
                 cam_resid_median=float(np.median(cam_resid)),
                 nn_median=float(np.median(d)), nn_90pct=float(np.percentile(d, 90)),
                 R=R.tolist(), t=t.tolist())
    if save:
        out = os.path.join(model_dir, "eval3d")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "align.json"), "w") as f:
            json.dump({"scene": scene, "scale": s, "R": R.tolist(), "t": t.tolist(),
                       "n_frames": len(common), "cam_resid_median": stats["cam_resid_median"],
                       "nn_median_after": stats["nn_median"], "nn_90pct_after": stats["nn_90pct"],
                       "traj": traj_txt, "images_bin": images_bin}, f, indent=2)
    return stats


REPLICA_SCENES = ["office_0", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]


def paths_for(scene, ablation_root="output/replica_ablation/full", suffix="_abl"):
    return dict(
        model_dir=f"{ablation_root}/{scene}{suffix}",
        traj=f"data/replica/raw/from_dm_nerf/{scene}/traj_w_c.txt",
        images_bin=f"data/replica_preprocess/{scene}/sparse/0/images.bin",
        mesh=f"data/replica/replica_v1/{scene}/habitat/mesh_semantic.ply",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=None, help="single scene; default = all 7")
    ap.add_argument("--ablation_root", default="output/replica_ablation/full")
    ap.add_argument("--suffix", default="_abl", help="model dir suffix, e.g. _abl or _test")
    args = ap.parse_args()
    scenes = [args.scene] if args.scene else REPLICA_SCENES
    print(f"{'scene':10s}{'n':>5}{'scale':>9}{'detR':>7}{'cam_resid':>11}{'NN_median':>11}{'NN_90pct':>10}  status")
    rows = []
    for sc in scenes:
        p = paths_for(sc, args.ablation_root, args.suffix)
        if not (os.path.isdir(p["model_dir"]) and os.path.exists(p["traj"]) and os.path.exists(p["mesh"])):
            print(f"{sc:10s}  MISSING ({p['model_dir']} / traj / mesh)")
            continue
        st = compute_alignment(p["model_dir"], sc, p["traj"], p["images_bin"], p["mesh"])
        ok = "OK" if st["nn_median"] < 0.05 else "*** BAD (>5cm) ***"
        print(f"{sc:10s}{st['n_frames']:5d}{st['scale']:9.4f}{st['detR']:7.2f}"
              f"{st['cam_resid_median']:11.4f}{st['nn_median']:11.4f}{st['nn_90pct']:10.4f}  {ok}")
        rows.append(st)
    if rows:
        import numpy as _np
        print(f"\nMEAN NN_median={_np.mean([r['nn_median'] for r in rows]):.4f}  "
              f"max NN_median={max(r['nn_median'] for r in rows):.4f}  (threshold 0.05 m)")
