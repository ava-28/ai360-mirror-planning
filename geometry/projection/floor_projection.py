import numpy as np

# Floor grid: 2 cm cells covering x, y in [-4, 4] m (rooms are at most 8 m x 8 m).
CELL = 0.02
GRID_MIN = -4.0
N_CELLS = 400
ROBOT_RADIUS = 0.15
P_MAX = 1 - 1e-3        # proposal: p_c <= 1 - 1e-3, so log(1 - p_c) stays finite


def cell_centers():
    c = GRID_MIN + (np.arange(N_CELLS) + 0.5) * CELL
    return np.meshgrid(c, c)      # (X, Y), indexed [iy, ix]


def column_contacts(q):
    """For each image column u: m_u = max_v q[v, u], and the contact row = the lowest
    row with q >= m_u / 2 (proposal, 'Projection')."""
    m = q.max(axis=0)
    strong = q >= 0.5 * m[None, :]
    lowest = q.shape[0] - 1 - np.argmax(strong[::-1], axis=0)
    return m, lowest


def project_columns(q, cam):
    """Floor point and probability for every column whose contact ray hits the floor."""
    m, rows = column_contacts(q)
    cols = np.arange(q.shape[1])
    # bottom edge of the contact pixel is where the mirror meets the floor
    pts, hits = cam.pixel_to_floor(np.stack([cols + 0.5, rows + 1.0], axis=1))
    return pts[hits], m[hits]


def dilate(grid, radius):
    # max filter with a disk of the given radius (metres)
    r = int(np.ceil(radius / CELL))
    padded = np.pad(grid, r)
    out = grid.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx * dx + dy * dy) * CELL**2 <= radius**2:
                out = np.maximum(out, padded[r + dy: r + dy + N_CELLS, r + dx: r + dx + N_CELLS])
    return out


def occupancy_map(q, cam, robot_radius=ROBOT_RADIUS):
    """Image mirror probabilities q (H, W) -> floor occupancy p_c (N_CELLS, N_CELLS)."""
    pts, m = project_columns(q, cam)
    grid = np.zeros((N_CELLS, N_CELLS))
    ix = np.floor((pts[:, 0] - GRID_MIN) / CELL).astype(int)
    iy = np.floor((pts[:, 1] - GRID_MIN) / CELL).astype(int)
    ok = (ix >= 0) & (ix < N_CELLS) & (iy >= 0) & (iy < N_CELLS)
    np.maximum.at(grid, (iy[ok], ix[ok]), m[ok])      # several columns can land in one cell
    return np.minimum(dilate(grid, robot_radius), P_MAX)


# ---------------------------------------------------------------------------------------
# Corrected projection (Candidate A, Dec 7). The functions above are the original proposal
# rule and are kept unchanged for reproducibility of E2-E5.
#
# The original contact rule q >= m_u / 2 depends on T, because with q = sigmoid(l / T) it is
#   l >= T * logit(sigmoid(l_max / T) / 2),
# and every column, even pure background, produces a floor point. Here the geometry is
# computed from the logits l alone:
#   column u is supported         iff  max_v l_uv > level
#   contact row                   v*_u = max{ v : l_uv > level }
# and only the value attached to a supported column depends on the temperature:
#   p_u = sigmoid(max_v l_uv / T)    (probabilistic)   or   P_MAX    (hard).
# Since T only enters p_u, which columns count and where they land are the same for every T.
# With level = 0 and hard values this is exactly the proposal's B3 (mask = q > 0.5).


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))      # overflow-free form of 1 / (1 + e^-x)


def support_level(T_fit, pi_s):
    """Logit level for a support threshold pi_s given as a probability at the fitted temperature."""
    return T_fit * np.log(pi_s / (1 - pi_s))


def supported_columns(logits, level):
    top = logits.max(axis=0)
    above = logits > level
    lowest = logits.shape[0] - 1 - np.argmax(above[::-1], axis=0)
    return top > level, lowest, top


def _rasterize(pts, values):
    grid = np.zeros((N_CELLS, N_CELLS))
    ix = np.floor((pts[:, 0] - GRID_MIN) / CELL).astype(int)
    iy = np.floor((pts[:, 1] - GRID_MIN) / CELL).astype(int)
    ok = (ix >= 0) & (ix < N_CELLS) & (iy >= 0) & (iy < N_CELLS)
    np.maximum.at(grid, (iy[ok], ix[ok]), values[ok])
    return grid


def supported_map(logits, cam, T, level, hard=False, robot_radius=ROBOT_RADIUS):
    """Floor map from detector logits (H, W).

    Returns p (N_CELLS, N_CELLS) and support (bool, same shape) = cells within robot_radius of
    a supported column's floor point. support does not depend on T; p does (unless hard).
    """
    ok, rows, top = supported_columns(logits, level)
    return _map_from_columns(ok, rows, top, cam, T, hard, robot_radius)


def column_points(ok, rows, cam):
    """Floor point of every supported column whose contact ray hits the floor."""
    cols = np.where(ok)[0]
    pts, hits = cam.pixel_to_floor(np.stack([cols + 0.5, rows[cols] + 1.0], axis=1))
    return cols[hits], pts[hits]


def _map_from_columns(ok, rows, top, cam, T, hard, robot_radius):
    cols, pts = column_points(ok, rows, cam)
    values = np.full(len(pts), P_MAX) if hard else sigmoid(top[cols] / T)
    support = dilate(_rasterize(pts, np.ones(len(pts))), robot_radius) > 0
    p = np.minimum(dilate(_rasterize(pts, values), robot_radius), P_MAX)
    return np.where(support, p, 0.0), support


# ---------------------------------------------------------------------------------------
# Decoupled support (U1, Dec 7). Lowering the support level does two things at once: it adds
# columns, and it moves the contact row of every column down (toward the camera), because the
# lowest row above a lower level is lower. To compare levels at fixed localization:
#   which columns count            comes from level_lo
#   where a column lands           comes from level_hi (0.5) wherever the column passes it,
#                                  so those columns land exactly where they do in the 0.5 map
#   a column that passes only level_lo has no 0.5 edge. The mirror's bottom edge is a straight
#   segment, so under a pinhole camera it is a straight line in the image; its row there is read
#   off that line, fitted (Theil-Sen) to the 0.5 contact rows of the image's doubly supported columns.
#   With fewer than MIN_LINE such columns the row is the level_lo edge moved up by fallback_shift
#   (a median offset between the two edges, measured on validation images not used in U1).
# The values attached to columns are not changed: sigmoid(max_v l / T), or P_MAX for hard.
# (A first version moved every low-only column up by a per-image median offset. The geometry check
# showed low-only columns are mostly beside the mirror's side edges, where the low-level region stops
# well above the bottom corner, so that rule left them 1-3 m beyond the mirror. See results/U1/geometry.)

MIN_LINE = 5


def edge_line(u, v):
    # Theil-Sen fit v = a * u + b: median of pairwise slopes, then median intercept
    du = u[None, :] - u[:, None]
    dv = v[None, :] - v[:, None]
    a = np.median(dv[du > 0] / du[du > 0])
    return a, np.median(v - a * u)


def decoupled_columns(logits, level_lo, level_hi, fallback_shift):
    ok_lo, rows_lo, top = supported_columns(logits, level_lo)
    ok_hi, rows_hi, _ = supported_columns(logits, level_hi)
    only_lo = ok_lo & ~ok_hi                     # ok_hi is a subset of ok_lo when level_lo < level_hi
    u = np.arange(logits.shape[1])
    if ok_hi.sum() >= MIN_LINE:
        a, b = edge_line(u[ok_hi].astype(float), rows_hi[ok_hi].astype(float))
        guess, rule = np.round(a * u + b).astype(int), "line"
    else:
        guess, rule = rows_lo - int(round(fallback_shift)), "fallback"
    rows = np.clip(np.where(ok_hi, rows_hi, guess), 0, logits.shape[0] - 1)
    info = {"n_both": int(ok_hi.sum()), "n_low_only": int(only_lo.sum()), "rule": rule if only_lo.any() else ""}
    return ok_lo, rows, top, info


def decoupled_map(logits, cam, T, level_lo, level_hi, fallback_shift, hard=False, robot_radius=ROBOT_RADIUS):
    ok, rows, top, info = decoupled_columns(logits, level_lo, level_hi, fallback_shift)
    p, support = _map_from_columns(ok, rows, top, cam, T, hard, robot_radius)
    return p, support, info


def true_footprint(floor_segment, robot_radius=ROBOT_RADIUS, half_thickness=0.01):
    """Cells the robot centre cannot enter: within radius + half thickness of the mirror segment."""
    X, Y = cell_centers()
    p = np.stack([X.ravel(), Y.ravel()], axis=1)
    a, b = np.array(floor_segment)
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    d = np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)
    return (d <= robot_radius + half_thickness).reshape(N_CELLS, N_CELLS)
