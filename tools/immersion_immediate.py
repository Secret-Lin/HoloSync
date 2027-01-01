"""Observer protocol v6. USB pairing is opt-in. No Stack9 execution or automatic launch."""
import argparse
import asyncio
from contextlib import closing
import json
from pathlib import Path

from holosync.immersion_immediate import Store, require
from holosync.immersion_immediate_bank import DEFAULT_ROOT, Bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "analyze"):
        sub = subs.add_parser(name)
        sub.add_argument("--bank", type=Path, default=DEFAULT_ROOT)
        if name == "serve":
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--bind", required=True, help="Wi-Fi IPv4 of the PC")
            sub.add_argument("--port", type=int, default=8798)
            sub.add_argument("--admin-port", type=int, default=8799)
            sub.add_argument("--slot", required=True)
            sub.add_argument("--self-test", action="store_true", help="Separate rehearsal with automatic block release")
            sub.add_argument("--pair-usb", action="store_true",
                             help="Write the self-test pairing to one USB headset after binding the service")
        if name == "analyze":
            sub.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "serve" and args.pair_usb and not args.self_test:
        parser.error("--pair-usb is only for --self-test")
    bank = Bank(args.bank)
    if args.cmd == "analyze":
        root = args.root
        source = json.loads((root/"manifest.json").read_bytes())["data_source"]
    else:
        root = args.out
        source = "selftest" if args.self_test else "pilot"
    print(source, root, flush=True)
    with closing(Store(root,bank,source)) as store:
        if args.cmd == "serve":
            from holosync.immersion_spatial_service import live
            pairing = None
            if args.pair_usb:
                from tools.quest_immediate_config import pair_selftest
                pairing = pair_selftest
            require(0 < args.port <= 65535 and 0 < args.admin_port <= 65535, "Specify two valid ports")
            try:
                asyncio.run(live(store.session(args.slot), args.bind, args.port, args.admin_port, pairing=pairing))
            except KeyboardInterrupt:
                print("Recording stopped. Use the same bank, root, address and slot to resume.")
        from holosync.immersion_immediate_analysis import export
        export(store)
        print("Report", root/"analysis"/"report.md")
