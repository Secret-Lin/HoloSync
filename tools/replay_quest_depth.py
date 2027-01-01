"""Inspect a recorded Quest RGB and measured-depth session on the PC."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from holosync.quest_depth_overlay import QuestDepthOverlay
from holosync.quest_depth_recording import QuestDepthReader
from tools.preview_color_cubes import PreviewWindow


class QuestDepthPlayer:
    def __init__(self, recording, window):
        self.recording = recording
        self.window = window
        self.root = window.root
        self.overlay = QuestDepthOverlay()
        self.index = -1
        self.frame = None
        self.display_shape = None
        self.first_time = recording.time_at(0)
        self.playing = False
        self.alignment_mode = False
        self.timer = None

        controls = ttk.Frame(self.root, padding=(8, 3))
        controls.pack(fill="x", before=window.image_label)
        previous = ttk.Button(controls, text="上一帧", command=lambda: self.step(-1))
        self.play_button = ttk.Button(controls, text="播放", command=self.toggle_play)
        following = ttk.Button(controls, text="下一帧", command=lambda: self.step(1))
        self.alignment_button = ttk.Button(controls, text="原生深度对照", command=self.toggle_alignment)
        for button in (previous, self.play_button, following, self.alignment_button):
            button.pack(side="left", padx=2)
        self.slider = tk.Scale(controls, from_=1, to=len(recording), orient="horizontal",
                               resolution=1, showvalue=False, command=self.scrub)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.slider.bind("<ButtonPress-1>", lambda event: self.pause())
        for button, code in ((1, cv2.EVENT_LBUTTONDOWN), (3, cv2.EVENT_RBUTTONDOWN)):
            window.image_label.bind(f"<Button-{button}>", lambda event, code=code: self.click(event, code))

        def key(event):
            if event.keysym == "space":
                self.toggle_play()
            else:
                self.step(-1 if event.keysym == "Left" else 1)
            return "break"

        for widget in (self.root, previous, self.play_button, following, self.alignment_button, self.slider):
            for key_name in ("<Left>", "<Right>", "<space>"):
                widget.bind(key_name, key)
        self.seek(0)

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.playing = False
        self.play_button.configure(text="播放")

    def step(self, delta):
        self.seek(self.index + delta)

    def scrub(self, value):
        index = int(float(value)) - 1
        if index != self.index:
            self.seek(index)

    def seek(self, index):
        self.pause()
        self._load(max(0, min(len(self.recording) - 1, index)))

    def _load(self, index):
        self.index = index
        self.slider.set(index + 1)
        try:
            self.frame = self.recording.read(index)
            self._draw()
        except (OSError, ValueError) as error:
            self.pause()
            self.frame = self.display_shape = None
            self.window.waiting(f"第 {index + 1} 帧读取失败   |   {error}")

    def _draw(self):
        frame = self.frame
        r, g, b = frame.counts
        status = (f"录制帧 {self.index + 1}/{len(self.recording)}    +{frame.observed_at - self.first_time:.2f} 秒"
                  f"    |    已拟合 R {r}   G {g}   B {b}    |    RGB 与深度采集相差 {frame.skew_ms:.0f} ms")
        if self.alignment_mode:
            from tools.inspect_quest_depth_alignment import inspect_frame, render_figure
            source = self.recording.read_source(self.index)
            if source is not None:
                _, native, stages = inspect_frame(frame, source)
                figure = render_figure(frame, native, stages, size=(1080, 620))
                self.display_shape = None
                self.window.show(np.asarray(figure), status)
                return
            status += "    |    此帧未录原生深度；下次录制加 --record-source"
            self.alignment_mode = False
            self.alignment_button.configure(text="原生深度对照")
        view = self.overlay.render(frame.projection.rgb, frame.projection.depth_z_rgb,
                                   sequence=frame.sequence, cube_size_m=self.recording.cube_size_m)
        self.display_shape = view.shape[:2]
        self.window.show(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), status)

    def toggle_alignment(self):
        self.pause()
        if self.frame is None:
            return
        self.alignment_mode = not self.alignment_mode
        self.alignment_button.configure(text="返回点选" if self.alignment_mode else "原生深度对照")
        self._load(self.index)

    def click(self, event, code):
        self.pause()
        if self.frame is not None and self.display_shape is not None:
            h, w = self.display_shape
            self.overlay.on_mouse(code, int(event.x * w / event.widget.winfo_width()),
                                  int(event.y * h / event.widget.winfo_height()))
            self._draw()

    def toggle_play(self):
        if self.playing:
            self.pause()
            return
        if len(self.recording) < 2:
            return
        if self.index == len(self.recording) - 1:
            self.seek(0)
        if self.frame is None:
            return
        self.playing = True
        self.play_button.configure(text="暂停")
        self.play_origin = time.monotonic() - self.frame.observed_at
        self._schedule_next()

    def _schedule_next(self):
        if self.index + 1 >= len(self.recording):
            self.pause()
            return
        try:
            due = self.play_origin + self.recording.time_at(self.index + 1)
        except (ValueError, OSError) as error:
            self.pause()
            self.window.status.configure(text=f"下一帧的采集时间读取失败   |   {error}")
            return
        self.timer = self.root.after(max(1, round((due - time.monotonic()) * 1000)), self._advance)

    def _advance(self):
        self.timer = None
        self._load(self.index + 1)
        if self.playing:
            self._schedule_next()


def replay(folder):
    recording = QuestDepthReader(folder)
    if len(recording) == 0:
        raise ValueError(f"录制目录内有 0 帧可回放的实测 RGB-D 数据。  {folder}")
    window = PreviewWindow(f"HoloSync | Quest 深度回放 | {Path(folder).name}")
    try:
        QuestDepthPlayer(recording, window)
        window.root.mainloop()
    finally:
        window.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Quest depth recording directory")
    args = parser.parse_args(argv)
    try:
        replay(args.input)
    except (OSError, ValueError, tk.TclError) as error:
        parser.exit(2, f"Quest depth replay: {error}\n")


if __name__ == "__main__":
    main()
