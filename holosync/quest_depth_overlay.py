"""Side-by-side, read-only inspection of measured Quest depth in the RGB view."""
from __future__ import annotations

import cv2
import numpy as np

from .color_sort_rgb import color_masks


_PANEL_W, _PANEL_H = 540, 448
_PAD, _TOP = 12, 47
_RIGHT = _PANEL_W + 2 * _PAD
_BOTTOM = _TOP + _PANEL_H
_BACKGROUND = (29, 26, 23)
_TEXT = (238, 236, 233)
_MUTED = (199, 196, 189)
_OUTLINES = {"red": (95, 100, 255), "green": (116, 251, 138), "blue": (255, 176, 86)}
_LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_VIRIDIS).reshape(256, 3)


def _label(canvas, text, x, y, *, color=_TEXT, size=.49):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _patch_at(masks, x, y):
    """Select the current connected HSV patch at the clicked RGB pixel."""
    for color, mask in masks.items():
        if not mask[y, x]:
            continue
        filled = mask.astype(np.uint8)
        _, _, _, (_, _, width, height) = cv2.floodFill(filled, None, (x, y), 2, flags=8)
        patch = (filled == 2).astype(np.uint8)
        radius = int(np.clip(round(.08 * min(width, height)), 2, 8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        core = cv2.erode(patch, kernel)
        ring = cv2.dilate(patch, kernel) - patch
        return color, patch, core, ring, radius
    return None


def _samples(depth, mask):
    values = depth[mask != 0]
    return values[np.isfinite(values) & (values > 0)]


def _stat(label, values):
    if len(values) < 3:
        return f"{label} n={len(values)}"
    low, high = np.percentile(values, (10, 90))
    return f"{label} n={len(values)}  Z50={np.median(values):.3f}m  span={(high-low)*1000:.0f}mm"


def _draw_outline(tile, mask, color):
    height, width = mask.shape
    dh, dw = tile.shape[:2]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outlines = [np.rint((c + .5) * (dw/width, dh/height) - .5).astype(np.int32)
                for c in contours if cv2.contourArea(c) >= 10]
    cv2.drawContours(tile, outlines, -1, color, 1)


class QuestDepthOverlay:
    """Render BGR frames for imshow; register on_mouse on the same window."""

    def __init__(self):
        self._focus = None
        self._mapping = None

    def on_mouse(self, event, x, y, flags=0, param=None):
        if event == cv2.EVENT_RBUTTONDOWN:
            self._focus = None
        if event != cv2.EVENT_LBUTTONDOWN or self._mapping is None:
            return
        x0, y0, width, height, dx, dy, dw, dh, frame_w, frame_h = self._mapping
        for panel in (_PAD, _RIGHT):
            px, py = x - (panel + dx), y - (_TOP + dy)
            if 0 <= px < dw and 0 <= py < dh:
                self._focus = ((x0 + (px + .5) * width / dw) / frame_w,
                               (y0 + (py + .5) * height / dh) / frame_h)
                break

    def render(self, rgb, depth_z_rgb, *, sequence=None, cube_size_m=.03):
        """Show raw RGB and sparse projected RGB-camera Z in metres, without filling holes."""
        h, w = rgb.shape[:2]
        if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8 or depth_z_rgb.shape != (h, w):
            raise ValueError("expected uint8 RGB and matching H x W projected depth")
        if min(w, h) == 0 or not np.isfinite(cube_size_m) or cube_size_m <= 0:
            raise ValueError("expected a nonempty image and positive cube size")

        x0, y0, width, height = 0, 0, w, h
        if self._focus is not None:
            fx = min(w-1, int(self._focus[0] * w))
            fy = min(h-1, int(self._focus[1] * h))
            width, height = max(1, w // 4), max(1, h // 4)
            x0 = min(max(0, fx - width // 2), w - width)
            y0 = min(max(0, fy - height // 2), h - height)
        scale = min(_PANEL_W / width, _PANEL_H / height)
        dw, dh = max(1, round(width * scale)), max(1, round(height * scale))
        dx, dy = (_PANEL_W - dw) // 2, (_PANEL_H - dh) // 2
        self._mapping = x0, y0, width, height, dx, dy, dw, dh, w, h

        rgb_roi = rgb[y0:y0+height, x0:x0+width]
        depth = depth_z_rgb[y0:y0+height, x0:x0+width]
        masks = color_masks(rgb_roi)
        patch = _patch_at(masks, fx-x0, fy-y0) if self._focus is not None else None
        stats_line = "Click a coloured cube in either view to inspect its depth and its immediate surroundings."
        note = f"Cube side {cube_size_m*1000:.0f} mm  |  cube diagonal {np.sqrt(3)*cube_size_m*1000:.1f} mm"
        lo, hi = .25, 1.25
        if patch is not None:
            color, inside, core, ring, radius = patch
            vals, inner, outer = (_samples(depth, mask) for mask in (inside, core, ring))
            if len(vals):
                centre = round(float(np.median(vals)) * 100) / 100
                half_range = max(.06, 3 * cube_size_m)
                lo, hi = max(0., centre-half_range), centre+half_range
            stats_line = "   |   ".join((_stat(color.upper() + " patch", vals),
                                          _stat("core", inner), _stat("outer ring", outer)))
            note += f"  |  grey: core and outer ring ({radius} RGB px)  |  span = Z90 - Z10  |  fixed image pixel"
        elif self._focus is not None:
            stats_line = "No HSV patch at the selected pixel. Click inside a coloured patch or right-click to zoom out."

        raw = cv2.resize(cv2.cvtColor(rgb_roi, cv2.COLOR_RGB2BGR), (dw, dh),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
        overlay = cv2.convertScaleAbs(raw, alpha=.49)
        if patch is not None:
            _draw_outline(overlay, core, (190, 190, 190))
            _draw_outline(overlay, inside | ring, (190, 190, 190))
        for color, mask in masks.items():
            _draw_outline(overlay, mask, _OUTLINES[color])
        # Keep the nearest Z when downscaling maps multiple measured pixels to one display pixel.
        ys, xs = np.nonzero(np.isfinite(depth) & (depth > 0))
        px = ((xs + .5) * dw / width).astype(np.intp)
        py = ((ys + .5) * dh / height).astype(np.intp)
        visible = np.full((dh, dw), np.inf, dtype=np.float32)
        np.minimum.at(visible, (py, px), depth[ys, xs])
        if self._focus is not None and scale >= 1.5:
            # Enlarge each dot to a 3-pixel cross in zoom; the readouts use source samples.
            visible = cv2.erode(visible, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                                borderType=cv2.BORDER_REPLICATE)
        valid = np.isfinite(visible)
        indices = np.clip((visible[valid] - lo) * (255 / (hi-lo)), 0, 255).astype(np.uint8)
        overlay[valid] = _LUT[indices]
        if self._focus is not None:
            center = (int((fx-x0+.5) * dw / width), int((fy-y0+.5) * dh / height))
            cv2.drawMarker(overlay, center, (248, 248, 248), cv2.MARKER_TILTED_CROSS, 9, 1)

        canvas = np.full((_BOTTOM + 110, _RIGHT + _PANEL_W + _PAD, 3), _BACKGROUND, np.uint8)
        for panel, tile in ((_PAD, raw), (_RIGHT, overlay)):
            canvas[_TOP+dy:_TOP+dy+dh, panel+dx:panel+dx+dw] = tile
        _label(canvas, "Quest RGB", _PAD, 21, size=.64)
        _label(canvas, f"Colour contours + measured depth   ({len(xs)} samples in view)", _RIGHT, 21, size=.54)
        seq = "" if sequence is None else f"Frame {sequence}   |   "
        _label(canvas, seq + ("Full view" if self._focus is None else "4x zoom"), _PAD, 40, color=_MUTED)
        _label(canvas, "Left click: inspect here    Right click: full view", _RIGHT, 40, color=_MUTED)
        _label(canvas, "RGB optical-axis depth (m)", _PAD, _BOTTOM+22)
        start, end = 265, 478
        bar = _LUT[np.linspace(0, 255, end-start, dtype=np.uint8)]
        canvas[_BOTTOM+10:_BOTTOM+21, start:end] = bar
        _label(canvas, f"{lo:.2f}", start-48, _BOTTOM+21)
        _label(canvas, f"{hi:.2f}", end+6, _BOTTOM+21)
        _label(canvas, "End colours include out-of-range Z. Unmarked pixels have no plotted dot.",
               _RIGHT, _BOTTOM+21, color=_MUTED, size=.42)
        _label(canvas, stats_line, _PAD, _BOTTOM+55, size=.52)
        _label(canvas, note, _PAD, _BOTTOM+83, color=_MUTED)
        return canvas
