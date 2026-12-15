# Tests for the corrected (temperature-independent support) projection.
#   python tests/test_projection_support.py   (or pytest tests/)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import (P_MAX, decoupled_columns, decoupled_map,
                                                  occupancy_map, sigmoid, support_level, supported_columns,
                                                  supported_map)
from guidance.method_2_pixel_uncertainty.log_survival import support_cells
from test_projection_guidance import mirror_image

CAM = Camera([0.0, -2.2, 1.4], [65.0, 0.0, 0.0], 55.0)
T_FIT = 0.81
TEMPS = [0.25 * T_FIT, 0.5 * T_FIT, T_FIT, 2 * T_FIT, 4 * T_FIT]
rng = np.random.default_rng(0)


def detector_logits(mask, inside=6.0, outside=-8.0, noise=1.0):
    return np.where(mask > 0, inside, outside) + noise * rng.standard_normal(mask.shape)


def test_geometry_does_not_depend_on_temperature():
    logits = detector_logits(mirror_image([-0.6, 1.2], [0.5, 1.6]))
    level = support_level(T_FIT, 0.05)
    maps = [supported_map(logits, CAM, T, level) for T in TEMPS]
    for p, support in maps[1:]:
        assert np.array_equal(support, maps[0][1])
    # the values do change with T, so the test is not trivially passing
    assert not np.allclose(maps[0][0], maps[-1][0])


def test_background_only_image_has_no_obstacles():
    # background whose logits all stay below the support level (how often real background
    # crosses the level is measured on validation data, not here)
    logits = -8.0 + 1.0 * rng.standard_normal((256, 256))
    level = support_level(T_FIT, 0.05)
    assert logits.max() < level
    for T in TEMPS:
        p, support = supported_map(logits, CAM, T, level)
        assert not support.any() and not p.any()
    # the original rule does create a phantom band from the same image at high T
    q = sigmoid(logits / (4 * T_FIT))
    assert (occupancy_map(q, CAM) > 1e-3).sum() > 100


def test_level_zero_hard_equals_original_b3():
    logits = detector_logits(mirror_image([-0.4, 0.9], [0.7, 1.3]), noise=2.0)
    old = np.where(occupancy_map((logits > 0).astype(float), CAM) > 0.5, P_MAX, 0.0)
    new, _ = supported_map(logits, CAM, T_FIT, level=0.0, hard=True)
    assert np.array_equal(old, new)


def test_hard_and_probabilistic_share_support():
    logits = detector_logits(mirror_image([-0.6, 1.2], [0.5, 1.6]))
    level = support_level(T_FIT, 0.05)
    p_prob, s_prob = supported_map(logits, CAM, T_FIT, level)
    p_hard, s_hard = supported_map(logits, CAM, T_FIT, level, hard=True)
    assert np.array_equal(s_prob, s_hard)
    assert np.all(p_hard[s_hard] == P_MAX)
    assert np.all((p_prob[s_prob] > 0) & (p_prob[s_prob] <= P_MAX))
    c1, _ = support_cells(p_prob, s_prob)
    c2, _ = support_cells(p_hard, s_hard)
    assert np.array_equal(c1, c2)       # same cells guide both methods


def test_uncertain_columns_kept_by_low_level_not_by_b3():
    # a faint mirror: logits around -1 (p ~ 0.23 at T_FIT), below B3's threshold
    logits = detector_logits(mirror_image([-0.6, 1.2], [0.5, 1.6]), inside=-1.0, noise=0.2)
    ok_low, _, _ = supported_columns(logits, support_level(T_FIT, 0.05))
    ok_b3, _, _ = supported_columns(logits, 0.0)
    assert ok_low.sum() > 30 and ok_b3.sum() == 0


def test_values_move_monotonically_with_temperature():
    logits = detector_logits(mirror_image([-0.6, 1.2], [0.5, 1.6]), inside=2.0, noise=0.0)
    level = support_level(T_FIT, 0.05)
    peaks = [supported_map(logits, CAM, T, level)[0].max() for T in TEMPS]
    assert all(a >= b for a, b in zip(peaks, peaks[1:]))   # positive logits: higher T, lower p


# --- decoupled support ---

LO = support_level(T_FIT, 0.05)


def faint_edge_logits():
    # strong mirror with two bands of faint columns (only above the low level), and whose
    # bottom edge is blurred so the low-level edge sits a few rows below the 0.5 edge
    mask = mirror_image([-0.6, 1.2], [0.5, 1.6]) > 0
    cols = np.where(mask.any(0))[0]
    logits = np.where(mask, 6.0, -8.0)
    faint = np.zeros(mask.shape[1], bool)
    faint[cols[4:10]] = faint[cols[-10:-4]] = True      # inside the span of the bottom edge
    logits[:, faint] = np.where(mask[:, faint], -1.0, -8.0)
    for u in np.where(mask.any(0))[0]:            # blurred bottom edge: 4 rows just above level_lo
        v = np.where(mask[:, u])[0].max()
        logits[v + 1: v + 5, u] = -2.0
    return logits, faint


def test_shared_columns_land_where_they_do_at_half():
    logits, _ = faint_edge_logits()
    ok_hi, rows_hi, _ = supported_columns(logits, 0.0)
    ok, rows, _, info = decoupled_columns(logits, LO, 0.0, fallback_shift=0.0)
    assert np.array_equal(rows[ok_hi], rows_hi[ok_hi])
    assert np.all(ok[ok_hi]) and info["n_low_only"] == 12 and info["rule"] == "line"
    # whereas the plain low-level map moves those same columns 4 rows down
    _, rows_lo, _ = supported_columns(logits, LO)
    assert np.all(rows_lo[ok_hi] == rows_hi[ok_hi] + 4)


def test_low_only_columns_follow_the_bottom_edge():
    # faint side columns whose low-level region stops high above the bottom corner
    logits, faint = faint_edge_logits()
    mask = mirror_image([-0.6, 1.2], [0.5, 1.6]) > 0
    bottom = mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0)
    for u in np.where(faint)[0]:
        v = np.where(mask[:, u])[0]
        logits[v[len(v) // 2]:, u] = -8.0          # only the upper half of the column is above level_lo
    ok, rows, _, info = decoupled_columns(logits, LO, 0.0, fallback_shift=0.0)
    _, rows_lo, _ = supported_columns(logits, LO)
    only = ok & faint
    assert only.sum() == 12 and info["rule"] == "line"
    assert np.all(np.abs(rows[only] - bottom[only]) <= 1)        # on the true bottom edge
    assert np.all(rows_lo[only] < bottom[only] - 5)              # the low-level edge alone is far above it


def test_fallback_used_when_nothing_passes_half():
    logits = detector_logits(mirror_image([-0.6, 1.2], [0.5, 1.6]), inside=-1.0, noise=0.2)
    ok, rows, _, info = decoupled_columns(logits, LO, 0.0, fallback_shift=3.0)
    _, rows_lo, _ = supported_columns(logits, LO)
    assert info["n_both"] == 0 and info["rule"] == "fallback"
    assert np.array_equal(rows[ok], rows_lo[ok] - 3)


def test_decoupled_map_keeps_half_map_on_its_support():
    logits, _ = faint_edge_logits()
    for hard in (False, True):
        p_half, s_half = supported_map(logits, CAM, T_FIT, 0.0, hard=hard)
        p_dec, s_dec, _ = decoupled_map(logits, CAM, T_FIT, LO, 0.0, 0.0, hard=hard)
        assert np.all(s_dec[s_half]) and s_dec.sum() > s_half.sum()
        assert np.array_equal(p_dec[s_half], p_half[s_half])   # faint columns never raise a shared cell


def test_decoupled_equals_half_map_without_faint_columns():
    logits = detector_logits(mirror_image([-0.4, 0.9], [0.7, 1.3]), noise=0.0)
    for hard in (False, True):
        p_half, s_half = supported_map(logits, CAM, T_FIT, 0.0, hard=hard)
        p_dec, s_dec, info = decoupled_map(logits, CAM, T_FIT, LO, 0.0, 0.0, hard=hard)
        assert info["n_low_only"] == 0
        assert np.array_equal(p_half, p_dec) and np.array_equal(s_half, s_dec)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
