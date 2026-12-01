"""Camera mount yaw from sign detections at known poses (rclpy-free).

Model. A sign on wall face f sits at the face center shifted along the wall by an unknown
`lateral_f` (signs are taped by hand). From the camera at (x, y, yaw) the detector sees it at

    bearing = atan2(P_f - C) - yaw - delta

where C is the camera position (robot pose + camera offset), P_f the sign center and
`delta` the camera's mount yaw (+ = camera turned left of base_link's x axis, so a
sign straight ahead of the robot appears to the right, at bearing -delta).

delta and the laterals are fitted jointly (Gauss-Newton, a weak prior keeps a lateral
near 0 when its face is seen from one place only): views of one sign from different
places separate "camera turned" (same angle at every distance) from "sign off-center"
(angle shrinks with distance). Fix: use delta as the camera yaw in camera_pose().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import CellPose
from .grid import MazeGrid
from .sign_locator import camera_pose, raycast


@dataclass(frozen=True)
class Sample:
    """One detection: robot pose (map frame) when the image was taken + measured bearing."""
    x: float
    y: float
    yaw: float
    bearing: float
    label: str = ''


@dataclass
class Fit:
    delta: float                          # rad, camera mount yaw (+ = left)
    delta_std: float                      # rad, 1-sigma from the fit residuals
    rms: float                            # rad, residual after the fit
    n: int                                # samples used
    laterals: dict[CellPose, float] = field(default_factory=dict)   # m along the wall
    counts: dict[CellPose, int] = field(default_factory=dict)
    median_naive: float = 0.0             # rad, median of (expected - measured), signs centered


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def face_geometry(grid: MazeGrid, face: CellPose) -> tuple[np.ndarray, np.ndarray]:
    """Map-frame center of the wall face and the unit vector along the wall (heading + 90 deg)."""
    cx, cy = grid.cell_center(face.cell)
    yaw = grid.heading_yaw(face.heading)
    h = grid.cell_size / 2
    center = np.array([cx + h * math.cos(yaw), cy + h * math.sin(yaw)])
    along = np.array([-math.sin(yaw), math.cos(yaw)])
    return center, along


def assign_faces(grid: MazeGrid, samples: list[Sample], offset: tuple[float, float],
                 signs: dict[CellPose, str] | None = None, min_range: float = 0.8,
                 max_range: float = 3.0, max_off_center: float = 0.25
                 ) -> list[tuple[Sample, CellPose]]:
    """Pair each sample with the face its ray hits; drop doubtful ones.

    Kept: hit between min_range and max_range (close up, a few cm of pose error is
    degrees), within max_off_center of the face center (a ray landing near a corner may
    belong to the neighbor face), and, if `signs` is given, a face whose known sign has
    the detection's label (a mismatch = misread or wrong face).
    """
    out = []
    for s in samples:
        cx, cy, cyaw = camera_pose(s.x, s.y, s.yaw, *offset)
        hit = raycast(grid, cx, cy, cyaw + s.bearing, max_range)
        if hit is None or hit.distance < min_range or abs(hit.lateral) > max_off_center:
            continue
        if signs is not None and signs.get(hit.face) != s.label:
            continue
        out.append((s, hit.face))
    return out


def fit_delta(grid: MazeGrid, pairs: list[tuple[Sample, CellPose]], offset: tuple[float, float],
              lateral_prior: float = 0.05, iters: int = 20) -> Fit:
    """Least squares for delta + one lateral per face (see module doc)."""
    if not pairs:
        raise ValueError('no usable samples')
    faces = sorted({f for _, f in pairs}, key=lambda f: (f.cell.row, f.cell.col, int(f.heading)))
    idx = {f: i for i, f in enumerate(faces)}
    geo = {f: face_geometry(grid, f) for f in faces}
    cams = np.array([camera_pose(s.x, s.y, s.yaw, *offset) for s, _ in pairs])
    meas = np.array([s.bearing for s, _ in pairs])
    fi = np.array([idx[f] for _, f in pairs])
    centers = np.array([geo[f][0] for f in faces])[fi]
    alongs = np.array([geo[f][1] for f in faces])[fi]
    n, m = len(pairs), len(faces)

    def predict(theta):
        p = centers + theta[1:][fi, None] * alongs
        d = p - cams[:, :2]
        return _wrap(np.arctan2(d[:, 1], d[:, 0]) - cams[:, 2] - theta[0]), d

    theta = np.zeros(1 + m)
    # Prior rows: a lateral of `lateral_prior` costs as much as a 1 deg bearing residual.
    w = 1.0 / lateral_prior
    sig_b = math.radians(1.0)
    for _ in range(iters):
        pred, d = predict(theta)
        r = _wrap(meas - pred)
        r2 = (d ** 2).sum(1)
        # d atan2(d_y, d_x) / d lateral = (d_x a_y - d_y a_x) / |d|^2, a = along-wall unit vector
        dbear_dlat = (d[:, 0] * alongs[:, 1] - d[:, 1] * alongs[:, 0]) / r2
        J = np.zeros((n + m, 1 + m))
        J[:n, 0] = -1.0
        J[np.arange(n), 1 + fi] = dbear_dlat
        J[n + np.arange(m), 1 + np.arange(m)] = w * sig_b
        res = np.concatenate([r, -w * sig_b * theta[1:]])
        step, *_ = np.linalg.lstsq(J, res, rcond=None)
        theta += step
        if np.abs(step).max() < 1e-9:
            break

    pred, d = predict(theta)
    r = _wrap(meas - pred)
    rms = float(np.sqrt(np.mean(r ** 2)))
    dof = max(1, n - 1 - m)
    sigma2 = float((r ** 2).sum()) / dof
    try:
        cov = np.linalg.inv(J.T @ J) * sigma2
        std = float(math.sqrt(max(cov[0, 0], 0.0)))
    except np.linalg.LinAlgError:
        std = math.nan
    naive = np.arctan2((centers - cams[:, :2])[:, 1], (centers - cams[:, :2])[:, 0]) - cams[:, 2]
    counts = {f: int((fi == idx[f]).sum()) for f in faces}
    return Fit(delta=float(theta[0]), delta_std=std, rms=rms, n=n,
               laterals={f: float(theta[1 + idx[f]]) for f in faces}, counts=counts,
               median_naive=float(np.median(_wrap(naive - meas))))
