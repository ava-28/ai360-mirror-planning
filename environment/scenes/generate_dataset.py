"""Generate the synthetic mirror dataset (D1) from MuJoCo scenes.

Each scene is built from a single integer seed, so any image can be rebuilt
exactly. For every seed the script:
  1. samples a random room, textures, lights, objects and (with probability
     0.5) a mirror, using the ranges in the dataset config file;
  2. writes the scene as MuJoCo XML in memory;
  3. renders the RGB image and the ground-truth mirror mask from the fixed camera;
  4. saves both images and one line of metadata (all sampled parameters,
     including the mirror's exact geometry on the floor).

Output layout (images are Git-ignored; metadata and splits are tracked):
    data/rgb/<split>/<scene_id>.png
    data/masks/<split>/<scene_id>.png        255 = mirror, 0 = not mirror
    data/metadata/<split>.jsonl              one JSON object per scene
    data/metadata/manifest.json              config, versions, counts, timing
    data/splits/<split>.txt                  scene IDs in the split

Usage, from the AI360 folder with the virtual environment active:
    python environment/scenes/generate_dataset.py --preview 16      # quick look, writes nothing to data/
    python environment/scenes/generate_dataset.py                    # full dataset
    python environment/scenes/generate_dataset.py --splits val --limit 20
"""

import argparse
import colorsys
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "dataset_v1.json"
DATA_DIR = PROJECT_ROOT / "data"
PREVIEW_DIR = PROJECT_ROOT / "environment" / "rendering" / "output"

MIRROR_GEOM = "mirror"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def uniform(rng: np.random.Generator, bounds) -> float:
    """Sample uniformly from [low, high]."""
    return float(rng.uniform(bounds[0], bounds[1]))


def fmt(values) -> str:
    """Format a list of numbers for an XML attribute."""
    return " ".join(f"{v:.4f}" for v in values)


def colour_from_band(rng, band: int, num_bands: int, sat_range, val_range):
    """Random RGB colour whose hue lies inside one hue band of the colour wheel."""
    hue = (band + rng.uniform(0, 1)) / num_bands
    sat = uniform(rng, sat_range)
    val = uniform(rng, val_range)
    return list(colorsys.hsv_to_rgb(hue, sat, val))


def round_floats(value, digits: int = 5):
    """Round every float in nested lists and dicts (keeps metadata files small)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [round_floats(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    return value


def point_segment_distance(p, a, b) -> float:
    """Distance in the floor plane from point p to the segment from a to b."""
    p, a, b = (np.asarray(v, dtype=float) for v in (p, a, b))
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


# ---------------------------------------------------------------------------
# Scene sampling
# ---------------------------------------------------------------------------

def sample_texture(rng, cfg_tex, palette_set: str, name: str, size_px: int = 512):
    """Sample one procedural texture. Returns (xml_line, metadata)."""
    bands = range(cfg_tex["num_hue_bands"])
    heldout_bands = set(cfg_tex["heldout_hue_bands"])
    if palette_set == "heldout":
        band_choices = sorted(heldout_bands)
        patterns = cfg_tex["seen_patterns"] + cfg_tex["heldout_patterns"]
    else:
        band_choices = [b for b in bands if b not in heldout_bands]
        patterns = cfg_tex["seen_patterns"]

    band = int(rng.choice(band_choices))
    pattern = str(rng.choice(patterns))
    rgb1 = colour_from_band(rng, band, cfg_tex["num_hue_bands"], cfg_tex["saturation"], cfg_tex["value"])
    rgb2 = [c * uniform(rng, [0.35, 0.75]) for c in rgb1]
    mark = [c * 0.5 for c in rgb2]

    builtin, extra = {
        "checker": ("checker", ""),
        "gradient": ("gradient", ""),
        "flat_random": ("flat", f' mark="random" random="0.03" markrgb="{fmt(mark)}"'),
        "flat_edge": ("flat", f' mark="edge" markrgb="{fmt(mark)}"'),
        "flat_cross": ("flat", f' mark="cross" markrgb="{fmt(mark)}"'),
    }[pattern]

    xml = (f'<texture name="{name}" type="2d" builtin="{builtin}" rgb1="{fmt(rgb1)}" '
           f'rgb2="{fmt(rgb2)}" width="{size_px}" height="{size_px}"{extra}/>')
    return xml, {"pattern": pattern, "hue_band": band, "rgb1": rgb1, "rgb2": rgb2}


def sample_mirror(rng, cfg_m, cam_pos, room):
    """Sample mirror geometry, or None if the scene has no mirror."""
    if rng.uniform() >= cfg_m["present_prob"]:
        return None

    for _ in range(100):
        cx = uniform(rng, cfg_m["center_x"])
        cy = uniform(rng, [cfg_m["center_y"][0], min(cfg_m["center_y"][1], room["half_y"] - 0.4)])
        half_w = uniform(rng, cfg_m["half_width"])
        half_h = uniform(rng, cfg_m["half_height"])

        # Yaw so the mirror roughly faces the camera, plus a random offset.
        # Facing direction (unit normal of the reflective face) is n = (sin t, -cos t, 0).
        dx, dy = cam_pos[0] - cx, cam_pos[1] - cy
        yaw = math.degrees(math.atan2(dx, -dy)) + uniform(rng, cfg_m["yaw_offset"])
        t = math.radians(yaw)
        normal = [math.sin(t), -math.cos(t), 0.0]
        x_axis = [math.cos(t), math.sin(t), 0.0]     # along the mirror's width
        y_axis = [0.0, 0.0, 1.0]                      # up

        left = [cx - half_w * x_axis[0], cy - half_w * x_axis[1]]
        right = [cx + half_w * x_axis[0], cy + half_w * x_axis[1]]
        margin = cfg_m["wall_margin"]
        inside = all(abs(p[0]) < room["half_x"] - margin and abs(p[1]) < room["half_y"] - margin
                     for p in (left, right))
        if not inside:
            continue

        bottom = 0.0 if rng.uniform() < cfg_m["on_floor_prob"] else uniform(rng, cfg_m["raised_bottom"])
        has_frame = bool(rng.uniform() < cfg_m["frame_prob"])
        return {
            "center": [cx, cy, bottom + half_h],
            "yaw_deg": yaw,
            "half_width": half_w,
            "half_height": half_h,
            "bottom_z": bottom,
            "normal": normal,
            "x_axis": x_axis,
            "y_axis": y_axis,
            "floor_segment": [left, right],
            "reflectance": uniform(rng, cfg_m["reflectance"]),
            "tint": uniform(rng, cfg_m["tint_value"]),
            "frame": has_frame,
            "frame_margin": uniform(rng, cfg_m["frame_margin"]) if has_frame else 0.0,
            "frame_rgb": [uniform(rng, [0.05, 0.6]) for _ in range(3)] if has_frame else None,
        }
    return None   # could not place a mirror inside the room; treated as no mirror


def sample_objects(rng, cfg_o, cam_pos, room, mirror):
    """Sample distractor objects resting on the floor, without overlaps."""
    count = int(rng.integers(cfg_o["count"][0], cfg_o["count"][1] + 1))
    objects = []
    tries = 0
    while len(objects) < count and tries < cfg_o["max_placement_tries"]:
        tries += 1
        kind = str(rng.choice(cfg_o["types"]))
        s = cfg_o["size"]
        if kind == "box":
            size = [uniform(rng, s) for _ in range(3)]
            radius, half_z = math.hypot(size[0], size[1]), size[2]
        elif kind == "sphere":
            size = [uniform(rng, s)]
            radius, half_z = size[0], size[0]
        elif kind == "cylinder":
            size = [uniform(rng, s), uniform(rng, [s[0], 1.5 * s[1]])]
            radius, half_z = size[0], size[1]
        else:  # ellipsoid
            size = [uniform(rng, s) for _ in range(3)]
            radius, half_z = max(size[0], size[1]), size[2]

        x = uniform(rng, [-room["half_x"] + radius + 0.1, room["half_x"] - radius - 0.1])
        y = uniform(rng, [cam_pos[1] + cfg_o["min_y_ahead_of_camera"], room["half_y"] - radius - 0.1])

        clear = cfg_o["clearance"]
        if mirror is not None:
            a, b = mirror["floor_segment"]
            if point_segment_distance([x, y], a, b) < radius + clear + 0.05:
                continue
        if any(math.hypot(x - o["pos"][0], y - o["pos"][1]) < radius + o["radius"] + clear for o in objects):
            continue

        hue = rng.uniform()
        rgba = list(colorsys.hsv_to_rgb(hue, uniform(rng, [0.4, 0.95]), uniform(rng, [0.35, 0.95]))) + [1.0]
        yaw = uniform(rng, [0, 180])
        objects.append({"type": kind, "size": size, "pos": [x, y, half_z],
                        "yaw_deg": yaw, "rgba": rgba, "radius": radius})
    return objects


def sample_scene(seed: int, palette_set: str, cfg: dict):
    """Build the MuJoCo XML for one seed. Returns (xml_string, metadata)."""
    rng = np.random.default_rng(seed)
    cam = cfg["camera"]
    room = {
        "half_x": uniform(rng, cfg["room"]["half_x"]),
        "half_y": uniform(rng, cfg["room"]["half_y"]),
        "wall_half_height": uniform(rng, cfg["room"]["wall_half_height"]),
    }

    floor_tex, floor_meta = sample_texture(rng, cfg["textures"], palette_set, "floor_tex")
    wall_tex, wall_meta = sample_texture(rng, cfg["textures"], palette_set, "wall_tex", size_px=256)
    texrepeat = int(rng.integers(cfg["textures"]["floor_texrepeat"][0], cfg["textures"]["floor_texrepeat"][1] + 1))

    # Lights
    lc = cfg["lighting"]
    lights = []
    for _ in range(int(rng.integers(lc["num_lights"][0], lc["num_lights"][1] + 1))):
        pos = [uniform(rng, [-2, 2]), uniform(rng, [-2, 2]), uniform(rng, lc["height"])]
        direction = [-pos[0] * 0.3, -pos[1] * 0.3, -1.0]
        lights.append({"pos": pos, "dir": direction, "diffuse": uniform(rng, lc["diffuse"]),
                       "shadow": bool(rng.uniform() < lc["cast_shadow_prob"])})
    head_amb = uniform(rng, lc["headlight_ambient"])
    head_dif = uniform(rng, lc["headlight_diffuse"])

    mirror = sample_mirror(rng, cfg["mirror"], cam["pos"], room)
    objects = sample_objects(rng, cfg["objects"], cam["pos"], room, mirror)

    hx, hy, hz = room["half_x"], room["half_y"], room["wall_half_height"]
    lines = [
        f'<mujoco model="scene_{seed}">',
        '  <compiler angle="degree"/>',
        f'  <visual><headlight ambient="{fmt([head_amb] * 3)}" diffuse="{fmt([head_dif] * 3)}"/>'
        '<quality shadowsize="4096"/></visual>',
        '  <asset>',
        f'    {floor_tex}',
        f'    <material name="floor_mat" texture="floor_tex" texrepeat="{texrepeat} {texrepeat}"/>',
        f'    {wall_tex}',
        '    <material name="wall_mat" texture="wall_tex"/>',
    ]
    if mirror is not None:
        tint = mirror["tint"]
        lines.append(f'    <material name="mirror_mat" rgba="{fmt([tint, tint, tint * 1.1, 1])}" '
                     f'reflectance="{mirror["reflectance"]:.4f}"/>')
    lines += ['  </asset>', '  <worldbody>']

    for i, light in enumerate(lights):
        lines.append(f'    <light name="light{i}" pos="{fmt(light["pos"])}" dir="{fmt(light["dir"])}" '
                     f'diffuse="{fmt([light["diffuse"]] * 3)}" castshadow="{str(light["shadow"]).lower()}"/>')

    # Room. The floor plane is slightly larger than the walls so no gap shows.
    lines += [
        f'    <geom name="floor" type="plane" size="{hx + 0.1:.4f} {hy + 0.1:.4f} 0.1" material="floor_mat"/>',
        f'    <geom name="wall_back" type="box" size="{hx:.4f} 0.05 {hz:.4f}" pos="0 {hy:.4f} {hz:.4f}" material="wall_mat"/>',
        f'    <geom name="wall_front" type="box" size="{hx:.4f} 0.05 {hz:.4f}" pos="0 {-hy:.4f} {hz:.4f}" material="wall_mat"/>',
        f'    <geom name="wall_left" type="box" size="0.05 {hy:.4f} {hz:.4f}" pos="{-hx:.4f} 0 {hz:.4f}" material="wall_mat"/>',
        f'    <geom name="wall_right" type="box" size="0.05 {hy:.4f} {hz:.4f}" pos="{hx:.4f} 0 {hz:.4f}" material="wall_mat"/>',
    ]

    for i, obj in enumerate(objects):
        lines.append(f'    <geom name="obj{i}" type="{obj["type"]}" size="{fmt(obj["size"])}" pos="{fmt(obj["pos"])}" '
                     f'euler="0 0 {obj["yaw_deg"]:.2f}" rgba="{fmt(obj["rgba"])}"/>')

    if mirror is not None:
        # Orientation via xyaxes: local x along the width, local y up, so local +Z
        # (the only reflective face of a box) equals the facing normal.
        axes = fmt(mirror["x_axis"] + mirror["y_axis"])
        lines.append(f'    <geom name="{MIRROR_GEOM}" type="box" '
                     f'size="{mirror["half_width"]:.4f} {mirror["half_height"]:.4f} {cfg["mirror"]["half_thickness"]}" '
                     f'pos="{fmt(mirror["center"])}" xyaxes="{axes}" material="mirror_mat"/>')
        if mirror["frame"]:
            m = mirror["frame_margin"]
            n = mirror["normal"]
            back = [mirror["center"][k] - 0.02 * n[k] for k in range(3)]
            lines.append(f'    <geom name="mirror_frame" type="box" '
                         f'size="{mirror["half_width"] + m:.4f} {mirror["half_height"] + m:.4f} 0.008" '
                         f'pos="{fmt(back)}" xyaxes="{axes}" rgba="{fmt(mirror["frame_rgb"] + [1])}"/>')

    lines.append(f'    <camera name="main" pos="{fmt(cam["pos"])}" euler="{fmt(cam["euler"])}" fovy="{cam["fovy"]}"/>')
    lines += ['  </worldbody>', '</mujoco>']

    metadata = {
        "seed": seed,
        "palette_set": palette_set,
        "has_mirror": mirror is not None,
        "mirror": mirror,
        "room": room,
        "floor_texture": floor_meta,
        "wall_texture": wall_meta,
        "floor_texrepeat": texrepeat,
        "lights": lights,
        "headlight": {"ambient": head_amb, "diffuse": head_dif},
        "objects": [{k: v for k, v in o.items() if k != "radius"} for o in objects],
        "camera": cam,
    }
    return "\n".join(lines), metadata


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_scene(xml: str, size: int):
    """Render the RGB image and mirror mask for one scene XML string."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=size, width=size)
    try:
        renderer.update_scene(data, camera="main")
        rgb = renderer.render().copy()

        mirror_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, MIRROR_GEOM)
        if mirror_id < 0:
            mask = np.zeros((size, size), dtype=bool)
        else:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="main")
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            mask = (seg[..., 0] == mirror_id) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
    finally:
        renderer.close()
    return rgb, mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_preview(cfg: dict, count: int) -> None:
    """Render the first `count` training scenes into one grid image (RGB above, overlay below)."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    size = cfg["image_size"]
    first = cfg["splits"]["train"]["first_seed"]
    cols = min(count, 8)
    rows = math.ceil(count / cols)
    grid = Image.new("RGB", (cols * size, rows * 2 * size), "white")
    for i in range(count):
        xml, meta = sample_scene(first + i, "seen", cfg)
        rgb, mask = render_scene(xml, size)
        overlay = rgb.copy()
        overlay[mask] = (0.5 * overlay[mask] + [127, 0, 0]).astype(np.uint8)
        r, c = divmod(i, cols)
        grid.paste(Image.fromarray(rgb), (c * size, r * 2 * size))
        grid.paste(Image.fromarray(overlay), (c * size, (r * 2 + 1) * size))
        print(f"seed {first + i:5d}  mirror={meta['has_mirror']!s:5}  mirror pixels={int(mask.sum())}")
    out = PREVIEW_DIR / "dataset_preview.png"
    grid.save(out)
    print(f"preview saved to {out}")


def generate(cfg: dict, splits, limit, config_path: Path) -> None:
    size = cfg["image_size"]
    (DATA_DIR / "metadata").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "splits").mkdir(parents=True, exist_ok=True)
    counts = {}
    start_all = time.perf_counter()

    for split in splits:
        spec = cfg["splits"][split]
        n = spec["count"] if limit is None else min(limit, spec["count"])
        rgb_dir, mask_dir = DATA_DIR / "rgb" / split, DATA_DIR / "masks" / split
        rgb_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        ids, start = [], time.perf_counter()
        with open(DATA_DIR / "metadata" / f"{split}.jsonl", "w") as meta_file:
            for i in range(n):
                seed = spec["first_seed"] + i
                scene_id = f"{split}_{seed:06d}"
                xml, meta = sample_scene(seed, spec["palettes"], cfg)
                rgb, mask = render_scene(xml, size)
                Image.fromarray(rgb).save(rgb_dir / f"{scene_id}.png", compress_level=1)
                Image.fromarray((mask * 255).astype(np.uint8)).save(mask_dir / f"{scene_id}.png", compress_level=1)

                meta.update({"scene_id": scene_id, "split": split,
                             "mirror_pixels": int(mask.sum()),
                             "mirror_visible": bool(mask.any())})
                meta_file.write(json.dumps(round_floats(meta)) + "\n")
                ids.append(scene_id)
                if (i + 1) % 250 == 0 or i + 1 == n:
                    rate = (time.perf_counter() - start) / (i + 1)
                    print(f"{split}: {i + 1}/{n}  ({1000 * rate:.0f} ms per scene)")

        (DATA_DIR / "splits" / f"{split}.txt").write_text("\n".join(ids) + "\n")
        counts[split] = n

    # The manifest keeps one entry per split, so regenerating one split
    # does not erase the record of the others.
    manifest_path = DATA_DIR / "metadata" / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"splits": {}}
    manifest.update({
        "dataset": cfg["name"],
        "config_file": str(config_path.relative_to(PROJECT_ROOT)) if config_path.is_relative_to(PROJECT_ROOT) else str(config_path),
        "config": cfg,
    })
    run_info = {
        "git_commit": git_commit(),
        "mujoco_version": mujoco.__version__,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for split, n in counts.items():
        manifest.setdefault("splits", {})[split] = {"count": n, **run_info}
    manifest["last_run_seconds"] = round(time.perf_counter() - start_all, 1)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"done: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--splits", nargs="+", default=None, help="subset of splits to generate")
    parser.add_argument("--limit", type=int, default=None, help="max scenes per split (for quick tests)")
    parser.add_argument("--preview", type=int, default=0, help="only render a preview grid of N training scenes")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    if args.preview:
        make_preview(cfg, args.preview)
        return
    splits = args.splits or list(cfg["splits"])
    unknown = [s for s in splits if s not in cfg["splits"]]
    if unknown:
        raise ValueError(f"Unknown split(s) {unknown}; choose from {list(cfg['splits'])}")
    generate(cfg, splits, args.limit, args.config.resolve())


if __name__ == "__main__":
    main()
