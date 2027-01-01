"""Pair one authorized USB Quest with the T2-T3 immediate observation study, or remove that pairing."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from holosync.immersion_immediate import check_slot, require, validate_pair
from tools.quest_gaze_config import ADB, FILES, configure as _configure, usb_client

DEFAULT = ROOT / "artifacts/immersion_immediate/pilot"
STAGE = FILES + "immersion-v6.stage"


def settings(root, slot):
    check_slot(slot)
    manifest = json.loads((root / "manifest.json").read_bytes())
    require(isinstance(manifest, dict) and manifest.get("version") == 6 and
            manifest.get("data_source") in ("pilot", "selftest"),
            "Use an immediate pilot or headset self-test folder.")
    path = root / "private" / f"pair_{slot}.json"
    obj = json.loads(path.read_bytes())
    require(isinstance(obj, dict) and set(obj) == {"slot", "version", "code", "uri", "bank"}
            and obj["slot"] == slot and obj["bank"] == manifest.get("bank")
            and all(isinstance(obj[k], str) for k in ("uri", "code", "bank")),
            "Pairing file does not match the study slot and bank.")
    require(not validate_pair(obj).is_loopback, "Start the immediate service on the PC's LAN IPv4.")
    return path, obj


def configure(adb, root, slot, remove=False):
    return _configure(adb, root, slot, remove, settings_loader=settings, stage=STAGE)


def pair_selftest(root, slot):
    require(json.loads((root / "manifest.json").read_bytes()).get("data_source") == "selftest",
            "Use a separate immediate self-test folder.")
    return configure(usb_client(ADB), root, slot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--slot", default="I01")
    parser.add_argument("--remove", action="store_true", help="Remove only this slot's matching study configuration.")
    parser.add_argument("--adb", type=Path, default=ADB)
    args = parser.parse_args()
    print(configure(usb_client(args.adb), args.root, args.slot, args.remove))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(str(exc))
