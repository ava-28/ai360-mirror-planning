"""Render one RGB image and the ground-truth mirror mask from a MuJoCo scene.

Outputs (written to environment/rendering/output/, which is Git-ignored):
    <name>_rgb.png      camera image
    <name>_mask.png     white where the mirror geom is visible, black elsewhere
    <name>_overlay.png  RGB image with the mask tinted red, for a quick visual check

Usage, from the AI360 folder with the virtual environment active:
    python environment/rendering/render_test.py
    python environment/rendering/render_test.py --size 512 --camera main
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

# Paths are resolved relative to this file, so the script works from any folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = PROJECT_ROOT / "environment" / "scenes" / "mirror_test.xml"
DEFAULT_OUTPUT = PROJECT_ROOT / "environment" / "rendering" / "output"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--camera", default="main", help="camera name in the scene file")
    parser.add_argument("--mirror-geom", default="mirror", help="name of the mirror geom")
    parser.add_argument("--size", type=int, default=256, help="image height and width in pixels")
    parser.add_argument("--timing-runs", type=int, default=50, help="renders used to measure speed")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.scene.stem

    # 1. Load the scene and compute positions of everything in it.
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Offscreen renderer (no window). Its size is limited by the model's
    # offscreen buffer, which is 640 x 480 unless the scene file raises it.
    renderer = mujoco.Renderer(model, height=args.size, width=args.size)

    # 2. RGB image from the named camera: array of shape (H, W, 3), dtype uint8.
    renderer.update_scene(data, camera=args.camera)
    rgb = renderer.render()

    # 3. Segmentation image: shape (H, W, 2). Channel 0 is the object ID,
    #    channel 1 is the object type. Background pixels have ID -1.
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=args.camera)
    seg = renderer.render()
    renderer.disable_segmentation_rendering()

    mirror_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, args.mirror_geom)
    if mirror_id < 0:
        raise ValueError(f"No geom named '{args.mirror_geom}' in {args.scene}")
    mask = (seg[..., 0] == mirror_id) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)

    # 4. Speed: average time of repeated RGB renders (scene update + draw).
    start = time.perf_counter()
    for _ in range(args.timing_runs):
        renderer.update_scene(data, camera=args.camera)
        renderer.render()
    ms_per_frame = 1000 * (time.perf_counter() - start) / args.timing_runs
    renderer.close()

    # 5. Save the images.
    overlay = rgb.copy()
    overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    Image.fromarray(rgb).save(args.out / f"{name}_rgb.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(args.out / f"{name}_mask.png")
    Image.fromarray(overlay).save(args.out / f"{name}_overlay.png")

    print(f"scene:            {args.scene}")
    print(f"image size:       {args.size} x {args.size}")
    print(f"mirror pixels:    {mask.sum()} ({100 * mask.mean():.1f}% of the image)")
    print(f"render time:      {ms_per_frame:.1f} ms per RGB frame")
    print(f"saved to:         {args.out}")


if __name__ == "__main__":
    main()
