"""PC observer-only protocol v4. All times in the evidence are headset monotonic ns."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import secrets
import sqlite3
import time

from .immersion_session import packed, writing

NS = 1_000_000
COUNT = 21
HEADSET_ORIGINS = ("pilot", "selftest")
BLOCK_ENDS = (9, 15, 21)
ANSWERS = ("H1", "H2", "wait", "unsure", "timeout")
STAGES = (("a", "intention"), ("b", "first"), ("c", "follow"))


def require(test, text):
    if not test:
        raise ValueError(text)


def schedule(slot):
    """Six order permutations in each cue group. Slots are assigned before answering."""
    require(isinstance(slot, str) and re.fullmatch(r"P(?:0[1-9]|[1-9][0-9]|[1-9][0-9]{2})", slot),
            "Choose a unique anonymous slot, e.g. P01")
    i = int(slot[1:]) - 1
    return bool(i % 2), (i // 2) % 6 + 1


def timing(packet, index, entry, alternate):
    """Malformed replies are rejected. Technically bad trials remain in the audit trail."""
    def number(name, maximum=2**63-1):
        v = packet.get(name, 0)
        require(type(v) is int and 0 <= v <= maximum, "Invalid " + name)
        return v

    state = packet.get("state")
    require(state in ("ok", "interrupted"), "Invalid response state")
    errors = []
    if state == "interrupted":
        # A partial exposure has no valid timing or questionnaire. The full packet
        # stays in the private audit log, never in calculated response measures.
        return "interrupted"
    if bool(packet.get("first") == "request") != alternate:
        raise ValueError("Alternate branch mismatch")
    if number("dropped", 999):
        errors.append("dropped")
    for n in ("ease", "effort"):
        number(n, 5 if index in BLOCK_ENDS else 0)

    last = 0
    for stage, answer in STAGES:
        ans = packet.get(answer, "")
        frames = packet.get(stage) or []
        prompt, press = number(answer+"_prompt_ns"), number(answer+"_ns")
        if stage == "c" and not alternate:
            require(not (ans or frames or prompt or press), "Unrequested branch")
            continue
        require(ans in ANSWERS or (stage == "b" and ans == "request"), "Invalid answer")
        if ans in ("H1", "H2"):
            require(entry["offered"] & int(ans[1]), "Unassigned location")
        expected = len(entry["ticks"]) if stage == "b" else 61
        require(isinstance(frames, list) and len(frames) <= 61
                and all(type(t) is int and 0 <= t < 2**63 for t in frames), "Invalid frame timestamps")
        if (len(frames) != expected or not all(frames)
                or any(b <= a for a,b in zip(frames, frames[1:]))):
            errors.append(stage+"_frames")
        if frames and frames[0]:
            start = frames[0]
            if start < last:
                errors.append(stage+"_order")
            if stage == "b" and not 1180*NS <= start-last <= 1300*NS:
                errors.append("interruption_duration")
            # Detect skipped images, catch-up bursts and incorrect playback speeds.
            if any(abs(t - start - i*100*NS) > 75*NS for i,t in enumerate(frames)):
                errors.append(stage+"_cadence")
            if not -20*NS <= prompt-start-expected*100*NS <= 100*NS:
                errors.append(stage+"_duration")
        if not prompt or not 0 <= press-prompt <= 8100*NS:
            errors.append(answer+"_window")
        if ans == "timeout" and press-prompt < 7980*NS:
            errors.append(answer+"_early_timeout")
        last = press
    notice = number("notice_ns")
    if notice and not (packet.get("b") and packet["b"][0] <= notice <= packet["first_ns"]):
        errors.append("notice_window")
    return ",".join(errors)


def tabulate(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with writing(path, "utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score(row, entry):
    """Private postprocessing. No scoring information is sent back to the display."""
    from tools.stack_gaze_pilot import mark
    packet = row["result"]
    info = entry["info"]
    disputed = info["prior"] != info["current"]
    out = dict(slot=row["slot"], index=row["idx"], block=entry["block"],
               banner=int(row["banner"]), display_order=row["arm_order"],
               method=entry["method"], practice=int(entry["practice"]),
               primary=int(not entry["practice"] and not row["issue"]), issue=row["issue"],
               bank_key=entry["key"], layout=info["layout"], cohort=info["cohort"],
               exposure_ms=100*len(entry["ticks"]), changed=int(disputed),
               state=packet["state"], dropped=packet.get("dropped"),
               ease=packet.get("ease") or "", effort=packet.get("effort") or "")
    if packet["state"] == "interrupted":
        out.update(dropped=None, ease="", effort="")
        return out
    for stage, name in STAGES:
        out[name] = packet.get(name, "")
        prompt = packet.get(name+"_prompt_ns")
        press = packet.get(name+"_ns")
        if prompt and press and packet.get(stage):
            out[name+"_ms"] = round((press-prompt)/NS, 3)
            out[name+"_from_start_ms"] = round((press-packet[stage][0])/NS, 3)
    if not row["issue"]:
        noticed = packet.get("notice_ns", 0)
        out.update(notice=int(bool(noticed)), seen_during_look=int(0 < noticed < packet["first_prompt_ns"]),
                   notice_ms=round((noticed-packet["b"][0])/NS,3) if noticed else "",
                   delay_ms=round((packet["b"][0]-packet["intention_ns"])/NS,3))
        out.update(mark(info, out["intention"], out["first"], out["follow"] or None))
    return out


def summarize(records):
    groups = []
    for banner in (0,1):
        for method in "CDE":
            raw = [r for r in records if r["method"] == method and r["banner"] == banner and not r["practice"]]
            if not raw:
                continue
            valid = [r for r in raw if r["primary"]]
            need = [r for r in valid if r["needs_adjust"]]
            keep = [r for r in valid if r["can_keep"] and r["both_initially_open"]]
            changed = [r for r in valid if r["changed"]]
            same = [r for r in valid if not r["changed"]]
            def mean(rows, field, factor=1):
                v = [r[field] for r in rows if r.get(field) not in ("",None)]
                return round(sum(v)*factor/len(v),3) if v else ""
            groups.append(dict(banner=banner,method=method,slots=len({r["slot"] for r in raw}),
                valid=len(valid),invalid=len(raw)-len(valid),first_correct_pct=mean(valid,"first_correct",100),
                need=len(need),adjusted_pct=mean(need,"adjusted",100),
                wrong_continue_pct=mean(need,"wrong_continue",100),
                correct_adjust_n=sum(r["adjusted"] for r in need),
                correct_adjust_from_start_ms=mean([r for r in need if r["adjusted"]],"first_from_start_ms"),
                retained_options=len(keep),avoidable_switch_pct=mean(keep,"changed_site_when_viable",100),
                changed=len(changed),seen_during_look_pct=mean(changed,"seen_during_look",100),
                unchanged=len(same),false_notice_during_look_pct=mean(same,"seen_during_look",100),
                ease_mean=mean(valid,"ease"),effort_mean=mean(valid,"effort")))
    return groups


class Store:
    """One directory per study. Bind immutable bank, origin, anonymous identity and ordering."""
    def __init__(self, root, bank, origin):
        self.root, self.bank, self.origin = Path(root), bank, origin
        self.private = self.root/"private"
        self.private.mkdir(parents=True, exist_ok=True)
        require(origin in (*HEADSET_ORIGINS, "synthetic", "editor"), "Bad data source")
        manifest = dict(version=4, bank=bank.id, data_source=origin, units="ns", protocol="stack_gaze")
        path = self.root/"manifest.json"
        if path.exists():
            require(json.loads(path.read_bytes()) == manifest,
                    "Origin or bank differs. Keep self-test, pilot and simulation in separate folders.")
        else:
            require(not (self.private/"sessions.sqlite").exists(), "Missing manifest")
            with writing(path) as f:
                f.write(packed(manifest))
        db = self.db = sqlite3.connect(self.private/"sessions.sqlite")
        db.row_factory = sqlite3.Row
        db.executescript("""
        CREATE TABLE IF NOT EXISTS slots(slot TEXT PRIMARY KEY, banner INT, arm_order INT,
            client TEXT DEFAULT '', code TEXT NOT NULL, token TEXT UNIQUE, phase TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS replies(slot TEXT, idx INT, token TEXT UNIQUE, issue TEXT,
            result TEXT, PRIMARY KEY(slot,idx));
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, at_ns INT, slot TEXT,
            event TEXT, payload TEXT);
        """)
        self.sequences = {}

    def close(self):
        self.db.close()

    def sequence(self, slot):
        if slot not in self.sequences:
            self.sequences[slot] = self.bank.sequence(*schedule(slot))
        return self.sequences[slot]

    def event(self, slot, name, **data):
        self.db.execute("INSERT INTO events(at_ns,slot,event,payload) VALUES (?,?,?,?)",
                        (time.time_ns(),slot,name,packed(data)))

    def rows(self):
        for r in self.db.execute("SELECT slot, idx, token, issue, result, banner, arm_order FROM replies "
                                 "JOIN (SELECT slot,banner,arm_order FROM slots) USING(slot) ORDER BY slot,idx"):
            yield {**r, "result":json.loads(r["result"])}

    def export(self):
        records = []
        with writing(self.private/"responses.jsonl") as fp:
            for row in self.rows():
                fp.write(packed(row)+"\n")
                entry = self.sequence(row["slot"])[row["idx"]-1]
                records.append(dict(data_source=self.origin, **score(row, entry)))
        with writing(self.private/"events.jsonl") as fp:
            for r in self.db.execute("SELECT * FROM events ORDER BY id"):
                fp.write(packed({**r,"payload":json.loads(r["payload"])})+"\n")
        summary = [dict(data_source=self.origin,**g) for g in summarize(records)]
        tabulate(self.root/"observer_trials.csv", records)
        tabulate(self.root/"summary.csv",summary)
        return records,summary

class Session:
    """One authenticated observer. The operator can release the next block, never an arm."""
    def __init__(self, store, slot):
        self.store, self.db, self.slot = store, store.db, slot
        self.banner,self.order = schedule(slot)
        self.seq = store.sequence(slot)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO slots VALUES (?,?,?,'',?,?,'ready')",
                (slot,int(self.banner),self.order,secrets.token_hex(16),secrets.token_hex(16)))
        self.released_to = 0
        self.network = False
        self.delivery = {}
        self.revision = 0
        self.reload()

    def reload(self):
        row = self.db.execute("SELECT * FROM slots WHERE slot=?",(self.slot,)).fetchone()
        self.phase,self.token,self.code,self.build = (row[k] for k in ("phase","token","code","client"))
        self.count = self.db.execute("SELECT COUNT(*) FROM replies WHERE slot=?",(self.slot,)).fetchone()[0]
        self.entry = self.seq[self.count] if self.count < COUNT else None
        self.revision += 1

    def status(self):
        bad = self.db.execute("SELECT idx,issue FROM replies WHERE slot=? AND issue<>'' ORDER BY idx",
                              (self.slot,)).fetchall()
        return dict(slot=self.slot,banner=self.banner,order=self.order,build=self.build,
                    connected=self.network,completed=self.count,released=self.released_to,
                    phase=self.phase,revision=self.revision,source=self.store.origin,
                    invalid=[dict(x) for x in bad])

    def operator(self,action):
        require(self.store.origin != "selftest", "Self-test playback starts on the headset.")
        if action == "release":
            require(self.network and self.count<COUNT, "Connect the observer first")
            self.released_to = next(x for x in (3, *BLOCK_ENDS) if x > self.count)
        elif action == "hold":
            self.released_to = self.count
        else:
            raise ValueError("Unknown operator action")
        self.revision += 1
        with self.db:
            self.store.event(self.slot,action,through=self.released_to)

    def progress(self):
        if self.count == COUNT:
            return dict(type="complete")
        require(self.phase == "ready","Already started")
        if self.released_to<=self.count and not self.delivery:
            return dict(type="wait")
        self.delivery.setdefault("a",0)
        return dict(type="trial",token=self.token,index=self.count+1,total=COUNT,block=self.entry["block"],
                    practice=self.entry["practice"],banner=self.banner,offered=self.entry["offered"],
                    look_frames=len(self.entry["ticks"]))

    def connect(self,hello):
        build = hello.get("build")
        require(hello.get("type")=="hello" and hello.get("version")==4 and hello.get("slot")==self.slot
                and hello.get("synthetic",False) is (self.store.origin not in HEADSET_ORIGINS)
                and isinstance(build,str) and 0<len(build)<=90 and (not self.build or build==self.build),
                "Wrong observer identity")
        pending = hello.get("pending_token") or ""
        self.delivery.clear()
        if pending:
            require(isinstance(pending,str) and ((pending==self.token and self.phase in ("active","alternate"))
                   or self.previous(pending) is not None), "Unknown pending token")
        with self.db:
            self.store.event(self.slot, "connected", build=build, pending=bool(pending))
            self.db.execute("UPDATE slots SET client=? WHERE slot=?",(build,self.slot))
            if self.store.origin == "selftest" and self.count < COUNT:
                # Permit download across block boundaries. begin is still a separate
                # request from the headset after the user presses the right trigger.
                self.released_to = COUNT
                self.store.event(self.slot, "selftest_release", through=COUNT)
        self.network = True
        self.reload()
        if pending:
            return dict(type="resend", token=pending)
        if self.phase in ("active","alternate"):
            # The client lost local state mid-exposure. Never re-expose the same item.
            self.commit(dict(type="result",token=self.token,state="interrupted"),"disconnected")
        return self.progress()

    def previous(self,token):
        return self.db.execute("SELECT result FROM replies WHERE slot=? AND idx=? AND token=?",
                               (self.slot,self.count,token)).fetchone()

    def commit(self,packet,issue):
        token = self.token
        with self.db:
            self.db.execute("INSERT INTO replies VALUES (?,?,?,?,?)",
                            (self.slot,self.count+1,token,issue,packed(packet)))
            self.store.event(self.slot,"saved",idx=self.count+1,token=token,issue=issue)
            phase = "complete" if self.count+1==COUNT else "ready"
            updated = self.db.execute("UPDATE slots SET phase=?,token=? WHERE slot=? AND token=?",
                                      (phase,secrets.token_hex(16),self.slot,token))
            require(updated.rowcount==1,"Concurrent session")
        self.delivery.clear()
        self.reload()
        return dict(type="ack",token=token)

    def process(self, packet):
        kind = packet.get("type")
        if kind=="poll":
            return self.progress()
        token=packet.get("token")
        require(isinstance(token,str),"Missing trial ID")
        if kind=="result" and token!=self.token:
            row = self.previous(token)
            require(row and json.loads(row[0]) == packet, "Already committed or stale response")
            return dict(type="ack",token=token)
        require(self.entry and token==self.token,"Wrong token")
        if kind=="frames":
            stage,offset = packet.get("stage"),packet.get("offset")
            require(stage in ("a","b","c") and type(offset) is int and offset>=0
                    and self.delivery.get(stage)==offset, "Out-of-order frames")
            require(self.phase==("alternate" if stage=="c" else "ready"),"Wrong playback phase")
            n = len(self.entry["ticks"]) if stage=="b" else 61
            require(offset<n, "Clip complete")
            self.delivery[stage] = min(offset+4,n)
            if stage=="a" and self.delivery[stage]==n:
                self.delivery["b"]=0
            return dict(type="frames",token=token,stage=stage,offset=offset)
        if kind in ("begin","alternate"):
            if kind=="begin":
                require(self.phase=="ready" and self.delivery.get("b")==len(self.entry["ticks"]),
                        "Required frames are missing")
                phase,reply = "active","go"
            else:
                require(self.phase=="active","No active response")
                phase,reply = "alternate","load"
                self.delivery["c"]=0
            with self.db:
                self.store.event(self.slot,kind,idx=self.count+1,token=self.token)
                changed=self.db.execute("UPDATE slots SET phase=? WHERE slot=? AND token=? AND phase=?",
                                        (phase,self.slot,self.token,self.phase))
                require(changed.rowcount==1,"Concurrent session")
            self.phase = phase
            self.revision += 1
            return dict(type=reply,token=token)
        require(kind=="result" and self.phase in ("active","alternate"), "No active study trial")
        if self.phase=="alternate" and packet.get("state")=="ok" and self.delivery:
            require(self.delivery.get("c")==61, "Missing alternate clip")
        issue=timing(packet,self.count+1,self.entry,self.phase=="alternate")
        return self.commit(packet,issue)
