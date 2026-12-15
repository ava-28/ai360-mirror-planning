# python tests/test_projection_guidance.py   (or pytest tests/)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import occupancy_map, project_columns, true_footprint
from guidance.method_2_pixel_uncertainty.log_survival import log_survival, log_survival_grad, occupied_cells

CAM = Camera([0.0, -2.2, 1.4], [65.0, 0.0, 0.0], 55.0)


def mirror_image(a, b, height=0.8, bottom=0.0):
    """Render a flat vertical mirror between floor points a and b as a binary 'probability' image."""
    a, b = np.array(a), np.array(b)
    corners = np.array([[*a, bottom], [*b, bottom], [*b, bottom + height], [*a, bottom + height]])
    uv, _ = CAM.project(corners)
    xs, ys = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5)
    area = sum(uv[k, 0] * uv[k - 3, 1] - uv[k - 3, 0] * uv[k, 1] for k in range(4))
    inside = np.ones((256, 256), bool)
    for k in range(4):
        p, q = uv[k], uv[(k + 1) % 4]
        inside &= ((q[0] - p[0]) * (ys - p[1]) - (q[1] - p[1]) * (xs - p[0])) * np.sign(area) >= 0
    return inside.astype(float)


def test_camera_round_trip():
    pts = np.array([[0.0, 0.5, 0.0], [1.2, 2.0, 0.0], [-1.5, 1.0, 0.0]])
    uv, depth = CAM.project(pts)
    back, hit = CAM.pixel_to_floor(uv)
    assert (depth > 0).all() and hit.all()
    assert np.abs(back - pts[:, :2]).max() < 1e-9


def test_projection_lands_on_floor_segment():
    a, b = [-0.6, 1.2], [0.5, 1.6]
    q = mirror_image(a, b)
    pts, m = project_columns(q, CAM)
    pts = pts[m > 0.5]
    a, b = np.array(a), np.array(b)
    t = np.clip((pts - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    d = np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1)
    assert len(pts) > 50
    assert np.median(d) < 0.02, np.median(d)


def test_oracle_map_covers_true_footprint():
    # The map should cover the true footprint. It also marks extra cells behind the
    # mirror: in the outermost columns the leaning side edge means the lowest mirror pixel
    # is above the floor, so those columns overshoot. That is how the proposal's
    # projection rule behaves, so only coverage is tested here.
    seg = [[-0.6, 1.2], [0.5, 1.6]]
    occ = occupancy_map(mirror_image(*seg), CAM) > 0.5
    true = true_footprint(seg)
    assert (occ & true).sum() / true.sum() > 0.95


def test_raised_mirror_overshoots():
    # bottom edge 0.3 m above the floor: projected points land further from the camera
    seg = [[-0.5, 1.5], [0.5, 1.5]]
    pts, m = project_columns(mirror_image(*seg, bottom=0.3), CAM)
    assert np.median(pts[m > 0.5, 1]) > 1.5 + 0.5


def test_log_survival_gradient():
    rng = np.random.default_rng(0)
    p = np.zeros((400, 400))
    p[250:260, 190:215] = 0.7          # a small block of cells near (0, 1)
    centers, log1mp = occupied_cells(p)
    tau = np.stack([np.linspace(-0.1, 0.1, 12), np.linspace(0.5, 1.5, 12)], -1)[None]
    tau = tau + 0.02 * rng.standard_normal((3, 12, 2))
    g = log_survival_grad(tau, centers, log1mp)
    h = 1e-6
    fd = np.zeros_like(tau)
    for i in range(12):
        for j in range(2):
            e = np.zeros_like(tau)
            e[:, i, j] = h
            fd[:, i, j] = (log_survival(tau + e, centers, log1mp) - log_survival(tau - e, centers, log1mp)) / (2 * h)
    assert np.abs(g - fd).max() < 1e-4 * max(1, np.abs(fd).max())


def test_empty_map_gives_no_guidance():
    centers, log1mp = occupied_cells(np.zeros((400, 400)))
    tau = np.zeros((2, 5, 2))
    assert np.all(log_survival(tau, centers, log1mp) == 0)
    assert np.all(log_survival_grad(tau, centers, log1mp) == 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
