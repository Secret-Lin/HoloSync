"""Rehearse or analyze the isolated HoloSync observer study. No robot commands."""
import argparse
import asyncio
import json
from contextlib import closing
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from holosync.immersion_session import Bank, Record

BASE=PROJECT/'artifacts/immersion_v3'
BANK=BASE/'bank'


def report(root,output):
    from holosync.immersion_analysis import analyze
    from holosync.immersion_models import fit_models
    data=analyze(root,output)
    print(f"{data['data_source']} | slots {data['n_complete']}/{data['n_slots']} | "
          f"valid {data['n_valid']} | technical invalid {data['n_invalid']}")
    print('Report:',output/'report.md')
    if data['n_slots']>=2:
        fit=fit_models(output)
        print('Model checks:',', '.join(k+' '+str(v['status']) for k,v in fit['models'].items()))
        print('Diagnostics:',output/'scipy_models.md')


def main():
    if sys.argv[1:2] == ["immediate"]:
        from tools.immersion_immediate import main as immediate
        del sys.argv[1]
        return immediate()
    if sys.argv[1:2] == ["spatial"]:
        from tools.immersion_spatial import main as spatial
        del sys.argv[1]
        return spatial()
    if sys.argv[1:2] == ["gaze"]:
        from tools.immersion_gaze import main as gaze
        del sys.argv[1]
        return gaze()
    cli=argparse.ArgumentParser(description=__doc__,epilog="Separate pilots: gaze --help (C/D/E) spatial --help (T0-T3) or immediate --help (T2-T3)")
    sub=cli.add_subparsers(required=True,dest='cmd')
    live=sub.add_parser('serve',help='Run one observation slot with the local researcher dashboard')
    stats=sub.add_parser('analyze',help='Score exported responses offline in a separate directory')
    export=sub.add_parser('export',help='Recreate CSVs and JSONL from the committed SQLite data')
    live.add_argument('--bank',type=Path,default=BANK)
    live.add_argument('--slot',required=True,help='P01 .. P48')
    live.add_argument('--bind',default='127.0.0.1')
    live.add_argument('--port',type=int,default=8786)
    live.add_argument('--admin-port',type=int,default=8787)
    live.add_argument('--study-id',default='',help='Formal cohort (requires separately reviewed material and calibrated client)')
    live.add_argument('--approval',type=Path,help='Reviewed bank, display and protocol manifest for formal mode')
    live.add_argument('--out',required=True,type=Path)
    for p in (stats,export):
        p.add_argument('--root',required=True,type=Path)
    stats.add_argument('--out',type=Path)
    args=cli.parse_args()
    if args.cmd=='analyze':
        return report(args.root,args.out or args.root/'analysis')
    if args.cmd=='export':
        info=json.loads((args.root/'manifest.json').read_text(encoding='utf8'))
        with closing(Record(args.root,Bank(args.root/'private'),info['mode'],info['study_id'],info.get('approval'))) as store:
            store.export()
        print('Exported',args.root)
        return
    if not (args.bank/'key.csv').exists():
        cli.error('Provide a complete local bank via --bank.')
    bank=Bank(args.bank)
    if args.cmd=='serve':
        from holosync.immersion_service import run_session
        mode='study' if args.study_id else 'rehearsal'
        approval=json.loads(args.approval.read_text(encoding='utf-8-sig')) if args.approval else None
        with closing(Record(args.out,bank,mode,args.study_id,approval)) as store:
            try:
                asyncio.run(run_session(store,args.slot,args.bind,args.port,args.admin_port))
            except KeyboardInterrupt:
                print("Recording stopped. Session is resumable.")
            finally:
                store.export()


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as exc:
        raise SystemExit(f"Study: {exc}") from exc
