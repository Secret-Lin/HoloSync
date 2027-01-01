"""Exercise the real shared task board with synthetic changes. No network or robot."""
from pathlib import Path

from holosync.rgb_stack9 import COLORS, load_layout
from holosync.stack9_shared import Stack9Board


def exercise(emit=print):
    config = Path(__file__).resolve().parents[1] / "configs/rgb_stack12.example.json"
    layout = load_layout(config)
    board = Stack9Board(layout)
    side = layout["cube_side_m"] * 1000
    sites = {s["id"]: s["surface_center_xyz"] for s in layout["sites"]}
    roles = {f"{c}-{s}": (c, s) for c in COLORS for s in sites}
    tracks = {key: dict(object_id=key, color=color, xyz_mm=[-360 + 60*i, side/2, 400])
              for i, (key, (color, site)) in enumerate(roles.items())}
    tick = 0
    history = []

    def observe(stage, move=None):
        nonlocal tick
        tick += 1
        data = dict(observed_at_s=float(tick), tracks=list(tracks.values()))
        board.update_task(stage, inventory=data, move=move)
        scene = board.snapshot()
        if scene["stack9"]["motion_authorized"]:
            raise RuntimeError("An observation must never authorize motion")
        progress = tuple(scene["progress"][color] for color in COLORS)
        history.append(progress)
        emit(f"{stage:12} {progress}   "
             f"{move['color'] + ' to ' + move['site'] if move else ''}")

    def place(key, human=False):
        color, site = roles[key]
        layer = COLORS.index(color) + 1
        move = dict(object_id=key, color=color, site=site, layer=layer)
        if not human:
            board.update_task("PROCESSING", move=move)
        xyz = [1000*x for x in sites[site]]
        xyz[1] += side * (layer - 0.5)
        tracks[key]["xyz_mm"] = xyz
        if human:
            emit(f"Operator placed {color} at {site} during a pause")
            observe("VERIFYING")
        else:
            observe("PLACED", move)

    emit("Synthetic shared-state example. Columns count red, green and blue layers.")
    observe("READY")
    for key in roles:
        place(key, human=(key == "green-S4"))
    if history[-1] != (4, 4, 4) or board.snapshot()["complete"]:
        raise RuntimeError("Verification is still required at full counts")
    emit("A previously placed blue cube is back on the table")
    tracks["blue-S1"]["xyz_mm"] = [-320, side/2, 400]
    observe("VERIFYING")
    if history[-1] != (4, 4, 3):
        raise RuntimeError("Removal did not reopen the missing layer")
    place("blue-S1")
    if history[-1] != (4, 4, 4):
        raise RuntimeError("Expected four complete columns")
    board.finish_verified()
    final = board.snapshot()
    if not final["complete"] or final["stack9"]["motion_authorized"]:
        raise RuntimeError("Invalid terminal state")
    emit("COMPLETE     (4, 4, 4)   No motion commands")
    return history, final


if __name__ == "__main__":
    exercise()
