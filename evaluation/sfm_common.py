"""
sfm_common.py - shared helpers for the evaluation scripts.

Reads the outputs of run_colmap.py and run_opensfm.py into one representation:
    cameras[name] = Cam(R, t, center, intr)
where R, t map world points into the camera frame (x_cam = R @ X + t), center is
the camera centre in world coordinates, and intr turns a pixel into a viewing ray.

Pixel convention used everywhere in the evaluation: raw sensor orientation (EXIF
tag ignored, as both pipelines do) and integer coordinates at pixel centres (the
convention of OpenCV and matplotlib's imshow).
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_runs(root):
    """Every finished run (folder with run_info.json) under root, sorted by path."""
    root = Path(root)
    runs = []
    for info in sorted(root.rglob("run_info.json")):
        ws = info.parent
        if "_interrupted" in ws.name:
            continue
        ri = load_json(info)
        if ri.get("status", "ok") == "running":
            continue
        metrics = load_json(ws / "metrics.json") if (ws / "metrics.json").exists() else {}
        runs.append({"path": ws, "info": ri, "metrics": metrics})
    return runs


def run_id(run_or_path, root=None):
    """Short id of a run: its path relative to the runs root, with forward slashes."""
    path = Path(run_or_path["path"] if isinstance(run_or_path, dict) else run_or_path)
    if root is not None:
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return path.as_posix()


# --------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------
@dataclass
class Intrinsics:
    model: str
    width: int
    height: int
    params: dict

    def pixel_to_ray(self, x, y):
        """Unit viewing ray in the camera frame for pixel (x, y) (pixel-centre convention)."""
        xn, yn = self._pixel_to_normalized(float(x), float(y))
        v = np.array([xn, yn, 1.0])
        return v / np.linalg.norm(v)

    def _pixel_to_normalized(self, x, y):
        p = self.params
        if self.model.startswith("opensfm_"):
            size = max(self.width, self.height)
            un = (x + 0.5 - self.width / 2.0) / size
            vn = (y + 0.5 - self.height / 2.0) / size
            if self.model == "opensfm_perspective":
                xd, yd = un / p["focal"], vn / p["focal"]
                return undistort_radial(xd, yd, p.get("k1", 0.0), p.get("k2", 0.0))
            if self.model == "opensfm_brown":
                xd = (un - p.get("c_x", 0.0)) / p["focal_x"]
                yd = (vn - p.get("c_y", 0.0)) / p["focal_y"]
                return undistort_brown(xd, yd, p.get("k1", 0.0), p.get("k2", 0.0), p.get("k3", 0.0),
                                       p.get("p1", 0.0), p.get("p2", 0.0))
            raise ValueError(f"Unsupported OpenSfM projection {self.model}")
        # COLMAP: pixel centre of the first pixel is (0.5, 0.5)
        u, v = x + 0.5, y + 0.5
        m = self.model
        if m == "SIMPLE_PINHOLE":
            return (u - p["cx"]) / p["f"], (v - p["cy"]) / p["f"]
        if m == "PINHOLE":
            return (u - p["cx"]) / p["fx"], (v - p["cy"]) / p["fy"]
        if m == "SIMPLE_RADIAL":
            return undistort_radial((u - p["cx"]) / p["f"], (v - p["cy"]) / p["f"], p["k"], 0.0)
        if m == "RADIAL":
            return undistort_radial((u - p["cx"]) / p["f"], (v - p["cy"]) / p["f"], p["k1"], p["k2"])
        if m == "OPENCV":
            return undistort_brown((u - p["cx"]) / p["fx"], (v - p["cy"]) / p["fy"],
                                   p["k1"], p["k2"], 0.0, p["p1"], p["p2"])
        raise ValueError(f"Unsupported COLMAP camera model {m}")


COLMAP_PARAM_NAMES = {
    "SIMPLE_PINHOLE": ["f", "cx", "cy"],
    "PINHOLE": ["fx", "fy", "cx", "cy"],
    "SIMPLE_RADIAL": ["f", "cx", "cy", "k"],
    "RADIAL": ["f", "cx", "cy", "k1", "k2"],
    "OPENCV": ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"],
}


def undistort_radial(xd, yd, k1, k2, iterations=20):
    x, y = xd, yd
    for _ in range(iterations):
        r2 = x * x + y * y
        d = 1.0 + k1 * r2 + k2 * r2 * r2
        x, y = xd / d, yd / d
    return x, y


def undistort_brown(xd, yd, k1, k2, k3, p1, p2, iterations=20):
    x, y = xd, yd
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / radial, (yd - dy) / radial
    return x, y


@dataclass
class Cam:
    R: np.ndarray       # 3x3, world -> camera
    t: np.ndarray       # 3
    intr: Intrinsics

    @property
    def center(self):
        return -self.R.T @ self.t

    def ray_world(self, x, y):
        return self.R.T @ self.intr.pixel_to_ray(x, y)


def quat_to_R(qw, qx, qy, qz):
    q = np.array([qw, qx, qy, qz], dtype=float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_to_R(v):
    v = np.asarray(v, dtype=float)
    theta = np.linalg.norm(v)
    if theta < 1e-12:
        return np.eye(3)
    k = v / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def read_colmap_text(model_dir):
    """Cameras from a COLMAP text model (cameras.txt + images.txt)."""
    model_dir = Path(model_dir)
    intr = {}
    for line in (model_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tok = line.split()
        cam_id, model, w, h = int(tok[0]), tok[1], int(tok[2]), int(tok[3])
        values = [float(v) for v in tok[4:]]
        names = COLMAP_PARAM_NAMES.get(model)
        if names is None:
            raise ValueError(f"Camera model {model} is not supported; use SIMPLE_RADIAL, RADIAL or OPENCV")
        intr[cam_id] = Intrinsics(model, w, h, dict(zip(names, values)))

    cams = {}
    lines = [l for l in (model_dir / "images.txt").read_text(encoding="utf-8").split("\n")
             if not l.startswith("#")]
    i = 0
    while i < len(lines):
        tok = lines[i].split()
        if len(tok) >= 10 and tok[0].isdigit():
            qw, qx, qy, qz, tx, ty, tz = (float(v) for v in tok[1:8])
            cam_id, name = int(tok[8]), " ".join(tok[9:])
            cams[name] = Cam(quat_to_R(qw, qx, qy, qz), np.array([tx, ty, tz]), intr[cam_id])
            i += 2  # skip the POINTS2D line (may be empty)
        else:
            i += 1
    return cams


def read_opensfm(reconstruction_json, model_index=None):
    """Cameras from OpenSfM's reconstruction.json (largest model unless model_index is given)."""
    recs = load_json(reconstruction_json)
    if not recs:
        return {}
    rec = recs[model_index] if model_index is not None else max(recs, key=lambda r: len(r["shots"]))
    intr = {}
    for cid, c in rec["cameras"].items():
        ptype = c.get("projection_type", "perspective")
        if ptype in ("perspective",):
            intr[cid] = Intrinsics("opensfm_perspective", int(c["width"]), int(c["height"]),
                                   {"focal": c["focal"], "k1": c.get("k1", 0.0), "k2": c.get("k2", 0.0)})
        elif ptype == "brown":
            intr[cid] = Intrinsics("opensfm_brown", int(c["width"]), int(c["height"]),
                                   {k: c.get(k, 0.0) for k in ("focal_x", "focal_y", "c_x", "c_y",
                                                               "k1", "k2", "k3", "p1", "p2")})
        else:
            raise ValueError(f"OpenSfM projection type {ptype} is not supported")
    cams = {}
    for name, s in rec["shots"].items():
        cams[name] = Cam(axis_angle_to_R(s["rotation"]), np.array(s["translation"], dtype=float),
                         intr[s["camera"]])
    return cams


def read_run_cameras(ws):
    """Cameras of a run folder made by run_colmap.py or run_opensfm.py."""
    ws = Path(ws)
    info = load_json(ws / "run_info.json")
    if info["tool"] == "colmap":
        txt = ws / info.get("sparse_txt", "sparse_txt")
        return read_colmap_text(txt) if (txt / "images.txt").exists() else {}
    rec = ws / "reconstruction.json"
    return read_opensfm(rec) if rec.exists() else {}


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def umeyama(src, dst, with_scale=True):
    """Similarity (s, R, t) minimising |dst - (s R src + t)|^2. src, dst: N x 3."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = (D * np.diag(S)).sum() / var_s if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def robust_umeyama(src, dst, iterations=500, threshold_ratio=0.05, seed=0):
    """Umeyama inside RANSAC. threshold_ratio is relative to the spread of dst."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n < 3:
        raise ValueError("Need at least 3 common cameras to align two runs")
    spread = np.sqrt(((dst - dst.mean(0)) ** 2).sum(1).mean())
    thr = threshold_ratio * spread
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations if n > 3 else 1):
        idx = rng.choice(n, 3, replace=False) if n > 3 else np.arange(n)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        inl = err < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        best = np.ones(n, dtype=bool)
    s, R, t = umeyama(src[best], dst[best])
    return s, R, t, best


def triangulate_rays(centers, directions):
    """Least-squares point closest to all rays. Returns (point, rms distance to the rays)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(centers, directions):
        d = d / np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    X = np.linalg.solve(A, b)
    dists = [np.linalg.norm((np.eye(3) - np.outer(d, d) / (d @ d)) @ (X - c)) for c, d in zip(centers, directions)]
    return X, float(np.sqrt(np.mean(np.square(dists))))


def rotation_angle_deg(Ra, Rb):
    cosang = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


# --------------------------------------------------------------------------
# Point clouds
# --------------------------------------------------------------------------
def load_cloud(path):
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise IOError(f"Empty or unreadable point cloud: {path}")
    return pcd


def transform_cloud(pcd, s, R, t):
    """Copy of pcd with X -> s R X + t applied (normals rotated and renormalised)."""
    import open3d as o3d
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    out = o3d.geometry.PointCloud(pcd)
    out.transform(T)
    if out.has_normals():
        out.normalize_normals()
    return out


# --------------------------------------------------------------------------
# Reference runs and scales
# --------------------------------------------------------------------------
def parse_config(text):
    """'colmap:sift' or 'colmap:aliked+masks' -> (tool, frontend, masks)."""
    tool, _, rest = text.partition(":")
    frontend, _, extra = rest.partition("+")
    return tool, frontend, extra == "masks"


def matches_config(info, config):
    tool, frontend, masks = config
    return info["tool"] == tool and info["frontend"] == frontend and bool(info.get("masks")) == masks


def pick_reference(runs, structure, config_text, set_label):
    """The reference run of a structure: given configuration and set, lowest repeat, status ok."""
    config = parse_config(config_text)
    cands = [r for r in runs if r["info"]["structure"] == structure and r["info"]["set_label"] == set_label
             and matches_config(r["info"], config) and r["info"].get("status", "ok") == "ok"]
    if not cands:
        return None
    return min(cands, key=lambda r: r["info"].get("repeat", 0))


def load_scales(accuracy_runs_csv, runs_root=None):
    """run id -> metres per model unit, from evaluate_accuracy.py."""
    import csv
    scales = {}
    if accuracy_runs_csv and Path(accuracy_runs_csv).exists():
        with open(accuracy_runs_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("scale_m_per_unit"):
                    scales[row["run"]] = float(row["scale_m_per_unit"])
    return scales


def mean_rotation(Rs):
    """Chordal L2 mean of rotation matrices."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def align_to_reference(cams_run, cams_ref, seed=0):
    """Similarity (s, R, t) mapping run coordinates into reference coordinates.

    Camera centres alone cannot fix the rotation when the cameras lie close to a line
    (a straight pass along a facade), so the rotation is taken from the camera
    orientations: for each common image R = R_ref^T R_run, averaged robustly. Scale
    and translation then come from the camera centres, with outlier rejection.
    """
    common = sorted(set(cams_run) & set(cams_ref))
    if len(common) < 3:
        return None
    Ri = np.array([cams_ref[n].R.T @ cams_run[n].R for n in common])
    R = mean_rotation(Ri)
    keep = np.ones(len(common), dtype=bool)
    for _ in range(3):
        ang = np.array([rotation_angle_deg(R, r) for r in Ri])
        keep = ang <= max(3 * np.median(ang), 1.0)
        R = mean_rotation(Ri[keep])
    src = np.array([cams_run[n].center for n in common])
    dst = np.array([cams_ref[n].center for n in common])
    inl = keep.copy()
    for _ in range(3):
        a = (R @ src[inl].T).T
        mu_a, mu_d = a.mean(0), dst[inl].mean(0)
        s = float(((dst[inl] - mu_d) * (a - mu_a)).sum() / ((a - mu_a) ** 2).sum())
        t = mu_d - s * mu_a
        res = np.linalg.norm(s * (R @ src.T).T + t - dst, axis=1)
        spread = np.sqrt(((dst - dst.mean(0)) ** 2).sum(1).mean())
        new_inl = keep & (res <= max(3 * np.median(res[keep]), 1e-3 * spread))
        if new_inl.sum() < 3 or (new_inl == inl).all():
            break
        inl = new_inl
    return {"s": s, "R": R, "t": t, "common": common, "inliers": inl}
