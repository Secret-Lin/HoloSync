"""Trace measured Quest depth from the DPT2 grid to the recorded RGB projection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from holosync.color_sort_rgb import color_masks
from holosync.quest_depth_recording import QuestDepthReader
from holosync.quest_rgbd import _native_depth, _read_camera
from tools.preview_quest_camera import QCAM, parse_frame


# Last stage reached by each source pixel; RGB colours also appear in the PNG legend.
_STAGES = (
    ("zero/nonmetric", (26, 26, 26)), ("native Z outside range", (238, 154, 57)),
    ("unprojection failed", (219, 74, 68)), ("RGB Z outside range", (198, 79, 173)),
    ("outside RGB image", (85, 128, 233)), ("occluded", (103, 103, 116)),
    ("visible", (82, 200, 145)),
)


def inspect_frame(frame, source):
    """Return numeric evidence, native metric Z, and native pixel stage labels."""
    rgb, saved = frame.projection.rgb, frame.projection.depth_z_rgb
    h, w = saved.shape
    covered = np.isfinite(saved) & (saved > 0)
    report = dict(sequence=frame.sequence, rgb_width_height=[w, h], rgb_depth_skew_ms=frame.skew_ms,
                  projected_pixels=int(covered.sum()), rgb_upper_half=int(covered[:h//2].sum()),
                  rgb_lower_half=int(covered[h//2:].sum()), fitted_rgb=frame.counts,
                  depth_pixels_on_rgb_colour={c: int((mask & covered).sum())
                                              for c, mask in color_masks(rgb).items()}, native=None)
    if source is None:
        report["note"] = "Projection-only recording. DPT2 coverage and intermediate rejects cannot be recovered."
        return report, None, None

    packet = parse_frame(source)
    if packet.number != frame.sequence or not packet.depth_size or max(packet.depth_size) > 2048:
        raise ValueError("Recording and measured QCAM frame identity or depth dimensions disagree")
    pixels, (fx, fy, cx, cy), position, rotation = _read_camera(
        source, packet, camera_world_pose=frame.rgb_camera_world_pose)
    if not np.array_equal(pixels, rgb):
        raise ValueError("Source QCAM JPEG does not match recorded RGB")
    offset = QCAM.size + len(packet.jpeg)
    header = memoryview(source)[offset:offset + 200]
    if struct.unpack_from(">i", header, 24)[0] != 3:
        raise ValueError("Expected native DPT2 format 3")
    dw, dh = packet.depth_size
    raw = np.frombuffer(source, "<u2", offset=offset + 200).reshape(dh, dw)
    world, unprojected = _native_depth(raw, header)
    a, b = struct.unpack_from(">ff", header, 184)
    with np.errstate(divide="ignore", invalid="ignore"):
        metric = a / (raw.astype(float) * (2. / 65535.) - 1. + b)
    measured = (raw != 0) & np.isfinite(metric) & (metric > 0)
    native_range = measured & (metric >= .15) & (metric <= 3.)
    metric[~measured] = np.nan

    camera = (world - position) @ rotation
    z = camera[..., 2]
    rgb_range = unprojected & np.isfinite(camera).all(axis=-1) & (z >= .15) & (z <= 3.)
    y, x = np.nonzero(rgb_range)
    pw, ph = packet.size
    u = (fx * camera[y, x, 0] / z[y, x] + cx + .5) * (w / pw)
    v = (cy - fy * camera[y, x, 1] / z[y, x] + .5) * (h / ph)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    y, x = y[inside], x[inside]
    ix, iy = u[inside].astype(int), v[inside].astype(int)
    nearest = np.full((h, w), np.inf, dtype=np.float32)
    np.minimum.at(nearest, (iy, ix), z[y, x])
    visible = z[y, x] <= nearest[iy, ix] + .005

    stages = np.zeros((dh, dw), np.uint8)
    stages[measured], stages[native_range] = 1, 2
    stages[unprojected], stages[rgb_range] = 3, 4
    stages[y, x] = 5
    stages[y[visible], x[visible]] = 6
    report["native"] = {
        "width_height": [dw, dh], "depth_eye_index": struct.unpack_from(">i", header, 32)[0],
        "rgb_camera_index": struct.unpack_from("<i", source, 120)[0],
        "rgb_pose_source": "recorded_world_pose" if frame.rgb_camera_world_pose is not None else "source_qcam",
        "source_texels": raw.size, "nonzero_code": int((raw != 0).sum()),
        "positive_finite_metric": int(measured.sum()), "native_z_0.15_to_3m": int(native_range.sum()),
        "world_unprojected": int(unprojected.sum()), "rgb_z_0.15_to_3m": int(rgb_range.sum()),
        "in_rgb_fov_texels": int(inside.sum()), "visible_texels": int(visible.sum()),
        "distinct_rgb_pixels": int(np.isfinite(nearest).sum()),
        "reproduces_recorded_projection": bool(np.array_equal(nearest, saved)),
    }
    return report, metric, stages


def _colour_depth(z, background):
    good = np.isfinite(z) & (z > 0)
    intensity = np.zeros(z.shape, np.uint8)
    intensity[good] = np.clip((z[good] - .25) * 255, 0, 255).astype(np.uint8)
    mapped = cv2.cvtColor(cv2.applyColorMap(intensity, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    return np.where(good[..., None], mapped, background).astype(np.uint8)


def render_figure(frame, native_z, stages, *, size=None):
    """Build an RGB Pillow image suitable for a Tk window or a standalone PNG."""
    rgb = frame.projection.rgb
    panels = [("RGB camera", rgb),
              ("Projected RGB-axis Z over RGB", _colour_depth(frame.projection.depth_z_rgb, rgb // 3))]
    if native_z is not None:
        palette = np.array([colour for _, colour in _STAGES], np.uint8)
        panels.extend([("DPT2 native-axis Z before PC range gates", _colour_depth(native_z[::-1], 24)),
                       ("Last stage reached on the DPT2 grid", palette[stages[::-1]])])
    has_native = native_z is not None
    width, height = size or (1156, 1104 if has_native else 552)
    nrows = len(panels) // 2
    tw = (width - 36) // 2
    th = (height - 12 - (116 if has_native else 55)) // nrows - 42
    if tw < 405 or th < 80:
        raise ValueError("Depth comparison display is too small")
    cell_h = th + 42
    legend_y = 12 + nrows * cell_h
    canvas = Image.new("RGB", (width, height), (26, 28, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=15)
    for i, (label, data) in enumerate(panels):
        x, y = 12 + (tw + 12) * (i % 2), 12 + cell_h * (i // 2)
        draw.text((x, y), label, fill="white", font=font)
        image = Image.fromarray(data)
        scale = min(tw / image.width, th / image.height)
        image = image.resize((max(1, round(scale * image.width)), max(1, round(scale * image.height))),
                             Image.Resampling.NEAREST)
        canvas.paste(image, (x + (tw - image.width) // 2, y + 27 + (th - image.height) // 2))
    draw.text((12, legend_y), "Optical Z (m), purple 0.25 through yellow 1.25; end colours include values beyond the scale.",
              fill="white", font=small)
    if has_native:
        draw.text((12, legend_y + 22), "DPT2 texture row 0 is drawn at bottom. RGB row 0 is at top. The two cameras have separate pixel grids.",
                  fill="white", font=small)
        for i, (label, colour) in enumerate(_STAGES):
            x, y = 12 + (i % 4) * ((width - 24) // 4), legend_y + 53 + (i // 4) * 25
            draw.rectangle((x, y, x + 15, y + 15), fill=colour, outline="white")
            draw.text((x + 22, y - 1), label, fill="white", font=small)
    else:
        draw.text((12, legend_y + 22), "This clip contains the final RGB projection only.", fill="white", font=small)
    return canvas


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Quest recording directory")
    parser.add_argument("--frame", type=int, required=True, help="1-based slider frame")
    parser.add_argument("--output", type=Path, help="Optional new PNG path")
    args = parser.parse_args(argv)
    try:
        reader = QuestDepthReader(args.input)
        if not 1 <= args.frame <= len(reader):
            raise ValueError(f"Choose a frame between 1 and {len(reader)}")
        if args.output and (args.output.suffix.lower() != ".png" or args.output.exists()):
            raise ValueError("Choose a new .png output path")
        index = args.frame - 1
        frame = reader.read(index)
        report, native_z, stages = inspect_frame(frame, reader.read_source(index))
        print(json.dumps({"frame": args.frame, **report}, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            render_figure(frame, native_z, stages).save(args.output, format="PNG")
            print(f"Saved {args.output}", file=sys.stderr)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Quest depth inspection: {error}\n")


if __name__ == "__main__":
    main()
