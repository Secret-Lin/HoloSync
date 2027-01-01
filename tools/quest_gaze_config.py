"""USB pairing for a v3 rehearsal or a v4 observer session. Never installs or launches apps."""
import argparse
import os
from pathlib import Path
import ipaddress
import json
import re
import subprocess
from urllib.parse import urlsplit

ADB=Path(os.environ.get("HOLOSYNC_ADB", "adb"))
DEFAULT=Path(__file__).resolve().parents[1]/"artifacts/immersion_gaze/pilot"
PACKAGE=os.environ.get("HOLOSYNC_QUEST_PACKAGE", "com.holosync.quest")
if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*(?:[.][A-Za-z][A-Za-z0-9_]*)+",PACKAGE):
    raise ValueError("Invalid Android package name")
FILES="/sdcard/Android/data/"+PACKAGE+"/files/"
CONFIG=FILES+"immersion.json"
STAGE=FILES+"immersion-v4.stage"
PENDING={name+suffix for name in ("immersion-pending.json","gaze-v4-pending.json","spatial-v5-pending.json","immediate-v6-pending.json")
         for suffix in ("",".tmp")}


def check(b,why):
    if not b:
        raise ValueError(why)


def settings(root,slot):
    check(re.fullmatch(r"P(?:0[1-9]|[1-9][0-9]|[1-9][0-9]{2})",slot),"Use the PC trial slot.")
    manifest=json.loads((root/"manifest.json").read_bytes())
    check(manifest.get("version")==4 and manifest.get("data_source") in ("pilot","selftest"),
          "Use the matching PC pilot or self-test directory.")
    path=root/"private"/("pair_"+slot+".json")
    obj=json.loads(path.read_bytes())
    check(obj.get("slot")==slot and obj.get("version")==4 and re.fullmatch("[a-f0-9]{32}",obj["code"]),
          "Pairing file mismatch.")
    uri=urlsplit(obj["uri"])
    ip=ipaddress.IPv4Address(uri.hostname)
    check(uri.scheme=="ws" and uri.port and uri.port!=8765 and ip.is_private and
          not (ip.is_loopback or ip.is_unspecified or ip.is_multicast),
          "Start the PC service with --bind set to the computer's LAN IPv4.")
    return path,obj


def v3_settings(root, slot):
    """Pair a rehearsal client with a PC-generated v3 template."""
    check(re.fullmatch(r"P(?:0[1-9]|[1-3][0-9]|4[0-8])",slot),"Choose P01 through P48.")
    manifest=json.loads((root/"manifest.json").read_bytes())
    check(manifest.get("protocol",{}).get("version")==3 and manifest.get("mode")=="rehearsal",
          "Use a v3 rehearsal directory. Formal studies require a separately reviewed display setup.")
    path=root/"private"/("pair_"+slot+".json")
    obj=json.loads(path.read_bytes())
    check(set(obj)=={"slot","code","uri"} and obj["slot"]==slot and
          re.fullmatch("[a-f0-9]{24}",obj["code"]), "Pairing file mismatch.")
    uri=urlsplit(obj["uri"])
    ip=ipaddress.IPv4Address(uri.hostname)
    check(uri.geturl()==f"ws://{ip}:{uri.port}" and 1024<=uri.port<=65535 and uri.port!=8765 and
          ip.is_private and not (ip.is_loopback or ip.is_unspecified or ip.is_multicast),
          "Use the PC's private LAN IPv4 address.")
    return path,obj


def configure(adb,root,slot,remove,*,settings_loader=settings,stage=STAGE):
    path,wanted=settings_loader(root,slot)
    check(adb("get-state").strip()=="device","Connect exactly one USB-authorized headset.")
    check(adb("shell","pm","path",PACKAGE).strip().startswith("package:"),"Install the study-capable app first.")
    running=adb("shell","ps","-A")
    check(running.strip() and not any(row.split()[-1].split(":")[0]==PACKAGE for row in running.splitlines() if row.split()),
          "Exit the Quest app before changing the observation file.")
    try:
        listing=adb("shell","ls","-1a",FILES)
    except ValueError as exc:
        # A freshly installed APK may not yet have created its app data directory.
        # Never launch the regular app merely to create it.
        if remove or "No such file or directory" not in str(exc):
            raise
        adb("shell","mkdir","-p",FILES)
        listing=adb("shell","ls","-1a",FILES)
    names=set(listing.splitlines())
    check(not names.intersection(PENDING),"Pending response exists. Reconnect the original slot and wait for acknowledgement.")
    if "immersion.json" in names:
        old=json.loads(adb("shell","cat",CONFIG))
        check(old==wanted,"A different study is configured. Finish that slot or preserve its file first.")
        if remove:
            # Never remove a different participant's file or Stack9 settings.
            adb("shell","rm",CONFIG)
            check("immersion.json" not in adb("shell","ls","-1a",FILES).splitlines(),"Removal failed.")
            return "Observer override removed. The next launch uses the regular app."
        return "Already paired. Launch the Quest app manually."
    check(not remove,"There is no observer override to remove.")
    check(not names.intersection(("immersion-v3.stage","immersion-v4.stage","immersion-v5.stage","immersion-v6.stage")),
          "A partial study transfer exists. Inspect the stage file before retrying.")
    adb("push",str(path),stage)
    check(json.loads(adb("shell","cat",stage))==wanted,"Transfer failed.")
    adb("shell","mv","-n",stage,CONFIG)
    check(json.loads(adb("shell","cat",CONFIG))==wanted,"Pairing readback mismatch.")
    return "Paired "+slot+". Launch the Quest app manually."


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--v3",action="store_true",help="Use a v3 rehearsal template instead of v4. Supply --root.")
    cli.add_argument("--root",type=Path,default=DEFAULT)
    cli.add_argument("--slot",required=True)
    cli.add_argument("--remove",action="store_true")
    cli.add_argument("--adb",type=Path,default=ADB)
    a=cli.parse_args()

    options = dict(settings_loader=v3_settings,stage=FILES+"immersion-v3.stage") if a.v3 else {}
    print(configure(usb_client(a.adb),a.root,a.slot,a.remove,**options))


def usb_client(adb):
    def run(*args):
        p=subprocess.run([str(adb),"-d",*args],capture_output=True,timeout=20)
        if p.returncode:
            # Some Android shell versions place ls diagnostics on stdout.
            # Do not expose stdout for cat, which may contain pairing credentials.
            msg = p.stderr
            if args[:2] == ("shell","ls"):
                msg += b"\n" + p.stdout
            raise ValueError(msg.decode("utf8","replace").strip() or "USB command failed.")
        return p.stdout.decode("utf8","replace")

    return run


def pair_selftest(root,slot):
    check(json.loads((root/"manifest.json").read_bytes()).get("data_source")=="selftest",
          "Use an independent self-test folder.")
    return configure(usb_client(ADB),root,slot,False)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,subprocess.TimeoutExpired) as exc:
        raise SystemExit(str(exc))
