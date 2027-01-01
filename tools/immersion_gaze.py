"""Independent C/D/E study inside the Intuitive Immersion PC CLI."""
import argparse
import asyncio
from contextlib import closing
import json
from pathlib import Path

from holosync.immersion_gaze import Store, require
from holosync.immersion_gaze_bank import Bank, DEFAULT_ROOT
from holosync.immersion_gaze_service import live


def main():
    parser=argparse.ArgumentParser(prog="immersion_study.py gaze",description=__doc__)
    commands=parser.add_subparsers(dest="cmd",required=True)
    for command in ["serve","analyze"]:
        cli=commands.add_parser(command)
        cli.add_argument("--bank",type=Path,default=DEFAULT_ROOT)
        if command == "serve":
            cli.add_argument("--out",type=Path,required=True)
            cli.add_argument("--slot",required=True)
            cli.add_argument("--self-test",action="store_true",
                             help="Solo headset rehearsal. Open all blocks and save separately from pilot data.")
            cli.add_argument("--pair-usb",action="store_true",
                             help="For --self-test, pair one authorized USB headset after the server binds.")
            cli.add_argument("--bind",default="127.0.0.1")
            cli.add_argument("--port",type=int,default=8786)
            cli.add_argument("--admin-port",type=int,default=8787)
        if command=="analyze":
            cli.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    if args.cmd=="serve" and args.pair_usb and not args.self_test:
        parser.error("--pair-usb is only available with --self-test")
    bank=Bank(args.bank)
    if args.cmd=="analyze":
        origin=json.loads((args.root/"manifest.json").read_bytes())["data_source"]
        require((args.root/"private/sessions.sqlite").is_file(),"Missing sessions.sqlite")
        with closing(Store(args.root,bank,origin)) as store:
            data,groups=store.export()
        print(origin,len(data),"submitted,",sum(x["primary"] for x in data),"valid test trials.")
        for g in groups:
            print("banner" if g["banner"] else "plain",g["method"],"valid",g["valid"],"need",g["need"])
        print("Exported",args.root)
        return
    if args.cmd=="serve":
        pairing = None
        if args.pair_usb:
            from tools.quest_gaze_config import pair_selftest
            pairing = pair_selftest
        with closing(Store(args.out,bank,"selftest" if args.self_test else "pilot")) as store:
            try:
                asyncio.run(live(store,args.slot,args.bind,args.port,args.admin_port,pairing))
            except KeyboardInterrupt:
                print("Observation service stopped.")
            finally:
                store.export()
        return
