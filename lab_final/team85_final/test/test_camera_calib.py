import math
from pathlib import Path

import numpy as np

from team85_final.maze import MazeGrid
from team85_final.maze.camera_calib import Sample, assign_faces, face_geometry, fit_delta
from team85_final.maze.sign_locator import camera_pose, raycast

MAZE = Path(__file__).resolve().parents[1] / 'config' / 'maze.yaml'
OFFSET = (0.025, 0.0)


def synth(grid, delta, laterals, noise_deg=0.0, seed=0):
    """Spins (30 deg steps) at every cell center; bearings of every face in view."""
    rng = np.random.default_rng(seed)
    out = []
    faces = list(grid.wall_faces())
    for cell in grid.cells():
        x0, y0 = grid.cell_center(cell)
        for k in range(12):
            # Pose noise as AMCL would leave it: a few cm, a fraction of a degree.
            x, y = x0 + rng.normal(0, 0.03), y0 + rng.normal(0, 0.03)
            yaw = k * math.pi / 6 + rng.normal(0, math.radians(0.3))
            cx, cy, cyaw = camera_pose(x, y, yaw, *OFFSET)
            for f in faces:
                c, a = face_geometry(grid, f)
                p = c + laterals.get(f, 0.0) * a
                b = math.atan2(p[1] - cy, p[0] - cx) - cyaw - delta
                b = (b + math.pi) % (2 * math.pi) - math.pi
                if abs(b) > math.radians(30):           # outside the 65 deg HFOV
                    continue
                # Visible = the ray to the sign hits this face first (not hidden by a wall).
                hit = raycast(grid, cx, cy, cyaw + delta + b)
                if hit is None or hit.face != f:
                    continue
                out.append(Sample(x, y, yaw, b + rng.normal(0, math.radians(noise_deg)), 'x'))
    return out


def test_fit_recovers_mount_yaw_with_offcenter_signs():
    grid = MazeGrid.from_yaml(MAZE)
    rng = np.random.default_rng(1)
    laterals = {f: float(rng.normal(0, 0.04)) for f in grid.wall_faces()}
    delta = math.radians(2.5)
    samples = synth(grid, delta, laterals, noise_deg=0.5)
    pairs = assign_faces(grid, samples, OFFSET, max_off_center=0.4)
    assert len(pairs) > 100
    fit = fit_delta(grid, pairs, OFFSET)
    assert abs(math.degrees(fit.delta) - 2.5) < 0.3
    assert fit.delta_std < math.radians(0.3)
    # Per-face laterals come back too (faces seen often enough).
    errs = [abs(fit.laterals[f] - laterals[f]) for f in fit.laterals if fit.counts[f] >= 10]
    assert np.median(errs) < 0.02


def test_fit_zero_yaw_centered_signs():
    grid = MazeGrid.from_yaml(MAZE)
    pairs = assign_faces(grid, synth(grid, 0.0, {}), OFFSET)
    fit = fit_delta(grid, pairs, OFFSET)
    assert abs(math.degrees(fit.delta)) < 0.1
    assert abs(math.degrees(fit.median_naive)) < 0.1


def test_assign_faces_label_filter():
    grid = MazeGrid.from_yaml(MAZE)
    samples = synth(grid, 0.0, {})[:50]
    assert assign_faces(grid, samples, OFFSET, signs={}) == []
