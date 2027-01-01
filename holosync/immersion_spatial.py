"""Spatial observer v5 and common observer session transport. No live scene, robot, camera, or shared-state imports."""
from __future__ import annotations

import ipaddress
import json
import math
from pathlib import Path
import re
import secrets
import sqlite3
import time

from .immersion_session import packed, writing


N = 52
FRAME_MS = 1200
DEADLINE_MS = 8000
RATINGS = (16, 28, 40, 52)
KEYS = ("X", "A", "Y", "B", "timeout")
LABELS = {"Q1": ("A", "B", "Neither"), "Q2": ("H1", "H2", "Wait")}
PREFIX = {"synthetic": "synthetic-", "editor": "unity-editor-", "selftest": "quest-", "pilot": "quest-"}
DISPLAY = ("mode", "question", "eye", "look_at", "points", "cues", "cubes", "color")
MS = 1_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_slot(slot):
    require(isinstance(slot, str) and re.fullmatch(r"S(?:0[1-9]|[1-9]\d{1,2})", slot, re.ASCII),
            "Choose S01 through S999.")


def validate_pair(pair, *, version=5, slot_check=check_slot):
    slot_check(pair["slot"])
    require(pair["version"] == version and re.fullmatch("[0-9a-f]{32}", pair["code"]) and
            re.fullmatch("[0-9a-f]{64}", pair["bank"]), f"Invalid v{version} pairing")
    from urllib.parse import urlsplit
    u = urlsplit(pair["uri"])
    ip = ipaddress.IPv4Address(u.hostname)
    require(str(u.geturl()) == f"ws://{ip}:{u.port}" and 1024 <= u.port <= 65535 and u.port != 8765
            and ip.is_private and not (ip.is_unspecified or ip.is_multicast), "Use a private IPv4 study address")
    return ip


def packet(bank, entry, index, token):
    # Deliberate allowlist, even if the bank gains new private metadata.
    stimulus = bank.stimulus(entry)
    return dict(type="trial", token=token, index=index, total=N, block=entry["block"],
                practice=bool(entry["practice"]), frame_ms=FRAME_MS, deadline_ms=DEADLINE_MS,
                **{k: stimulus[k] for k in DISPLAY})


def vector(v, length):
    require(type(v) is list and len(v) == length and
            all(type(x) in (float, int) and math.isfinite(x) and abs(x) <= 100 for x in v), "Malformed pose")
    return v


def evidence(row, index, *, ratings=RATINGS, immediate=False):
    """Validate packets separately from flagging technical exclusions. All clocks are local."""
    if row.get("state") == "interrupted":
        return "interrupted"
    require(row.get("state") == "ok" and row.get("answer") in KEYS, "Invalid response")
    errors = []

    def integer(x, hi=2**63-1):
        require(type(x) is int and 0 <= x <= hi, "Invalid counter")
        return x

    for k in ("ease", "effort"):
        integer(row[k], 5 if index in ratings else 0)
    for k in ("early", "conflicts"):
        integer(row[k], 100000)
    if row["tracked"] is not True:
        errors.append("tracking")
    require(type(row["max_gap_ms"]) in (float, int) and 0 <= row["max_gap_ms"] < 1e9, "Invalid frame gap")
    if row["max_gap_ms"] > 100:
        errors.append("display_gap")
    ons = [integer(t) for t in row["onsets_ns"]] + [integer(row["prompt_ns"])]
    counts = [integer(n) for n in row["frame_counts"]]
    require(len(ons) == 4 and len(counts) == 3, "Expected three stages")
    if min(counts) < 30 or any(abs((b-a)/MS-FRAME_MS) > 100 for a, b in zip(ons, ons[1:])):
        errors.append("stage_timing")
    rt = (integer(row["response_ns"])-ons[0 if immediate else 3])/MS
    limit = 3*FRAME_MS if immediate else DEADLINE_MS
    timely = 0 <= rt < limit if immediate else 0 <= rt <= limit
    if not (limit <= rt <= limit+100 if row["answer"] == "timeout" else timely):
        errors.append("answer_timing")
    matrix = vector(row["world_from_base"], 16)
    if any(abs(a-b) > 0.001 for a, b in zip(matrix[12:], [0, 0, 0, 1])):
        errors.append("anchor")
    require(type(row["heads"]) is list and len(row["heads"]) <= 400, "Invalid head trace")
    samples = [[], [], []]
    last = -1
    for h in row["heads"]:
        f, ts = integer(h["frame"], 2), integer(h["ns"])
        l, r, c = (vector(h[k], 3) for k in ("left", "right", "center"))
        quat = vector(h["rotation"], 4)
        if ts <= last or not ons[f] <= ts < ons[f+1]:
            errors.append("pose_time")
        if abs(math.hypot(*quat)-1) > .02 or not .04 <= math.dist(l, r) <= .09 or (
                math.dist(c, [(a+b)/2 for a, b in zip(l, r)]) > .015):
            errors.append("eye_pose")
        samples[f].append(ts)
        last = ts
    if any(not s or max(b-a for a,b in zip([ons[f]]+s, s+[ons[f+1]])) > 300*MS for f,s in enumerate(samples)):
        errors.append("pose_coverage")
    return "|".join(dict.fromkeys(errors))


class Store:
    version, total, ratings, deadline_ms = 5, N, RATINGS, DEADLINE_MS
    check_slot = staticmethod(check_slot)
    validate_pair = staticmethod(validate_pair)
    packet = staticmethod(packet)
    evidence = staticmethod(evidence)

    def __init__(self, root, bank, source):
        self.root, self.bank, self.source = Path(root), bank, source
        require(source in PREFIX, "Unknown recording source")
        self.private = self.root/"private"
        manifest = self.root/"manifest.json"
        meta = dict(version=self.version, bank=bank.id, data_source=source, frame_ms=FRAME_MS,
                    deadline_ms=self.deadline_ms, planned=self.total)
        if manifest.exists():
            require(json.loads(manifest.read_bytes()) == meta, "Do not mix versions, banks or data sources.")
            require((self.private/"sessions.sqlite").exists(), "Missing database. Restore the original directory.")
        else:
            require(not self.root.exists() or not any(self.root.iterdir()), "Use an empty or matching directory")
            self.private.mkdir(parents=True, exist_ok=True)
            with writing(manifest) as f:
                f.write(packed(meta))
        self.db = sqlite3.connect(self.private/"sessions.sqlite", timeout=3)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS slots (
           slot TEXT PRIMARY KEY, code TEXT, build TEXT DEFAULT '', approved INTEGER,
           paused INTEGER DEFAULT 0, withdrawn INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS trials (
           slot TEXT, idx INTEGER, token TEXT UNIQUE, item TEXT, started INTEGER,
           submitted INTEGER, result TEXT, invalid TEXT, PRIMARY KEY (slot,idx));
        CREATE TABLE IF NOT EXISTS events (slot TEXT, ts INTEGER, event TEXT, idx INTEGER);
        """)

    def close(self):
        self.db.close()

    def session(self, slot):
        return Session(self, slot)


class Session:
    def __init__(self, store, slot):
        store.check_slot(slot)
        self.store, self.db, self.slot = store, store.db, slot
        entries = [packed(e) for e in store.bank.sequence(slot)]
        require(len(entries) == store.total, "Unexpected trial count")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO slots(slot,code,approved) VALUES(?,?,?)",
                            (slot, secrets.token_hex(16), 4 if store.source in ("selftest", "editor") else -1))
            if not self.all_trials():
                self.db.executemany("INSERT INTO trials(slot,idx,token,item) VALUES(?,?,?,?)",
                                    ((slot, i, secrets.token_hex(16), e) for i, e in enumerate(entries, 1)))
            require([row["item"] for row in self.all_trials()] == entries, "Trial order changed")
        self.connected = False
        self.issue = ""

    def all_trials(self):
        return self.db.execute("SELECT * FROM trials WHERE slot=? ORDER BY idx", (self.slot,)).fetchall()

    def details(self):
        return self.db.execute("SELECT * FROM slots WHERE slot=?", (self.slot,)).fetchone()

    def current(self):
        return self.db.execute("SELECT * FROM trials WHERE slot=? AND result IS NULL ORDER BY idx LIMIT 1",
                               (self.slot,)).fetchone()

    def event(self, name, idx=0):
        self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (self.slot, time.time_ns(), name, idx))

    def pair(self, uri):
        obj = dict(version=self.store.version, slot=self.slot, code=self.details()["code"], bank=self.store.bank.id, uri=uri)
        self.store.validate_pair(obj)
        return obj

    def status(self):
        info, r = self.details(), self.current()
        i = r["idx"] if r else self.store.total+1
        invalid = self.db.execute("SELECT COUNT(*) FROM trials WHERE slot=? AND invalid!=''", (self.slot,)).fetchone()[0]
        return dict(slot=self.slot, source=self.store.source, connected=self.connected, count=i-1, total=self.store.total,
                    block=json.loads(r["item"])["block"] if r else None, approved=info["approved"],
                    paused=bool(info["paused"]), withdrawn=bool(info["withdrawn"]), invalid=invalid,
                    started=bool(r and r["started"]), warning=self.issue)

    def control(self, action, count):
        s = self.status()
        require(action in ("release", "pause", "withdraw") and s["count"] == count and
                not s["withdrawn"] and count < self.store.total, "Check current session")
        with self.db:
            if action == "release":
                require(self.connected and (s["paused"] or s["block"] > s["approved"]), "Check headset connection or block")
                self.db.execute("UPDATE slots SET paused=0,approved=max(approved,?) WHERE slot=?", (s["block"], self.slot))
            elif action == "pause":
                self.db.execute("UPDATE slots SET paused=1 WHERE slot=?", (self.slot,))
            else:
                self.db.execute("UPDATE slots SET withdrawn=1 WHERE slot=?", (self.slot,))
            self.event(action, count+1)

    def connect(self, hello):
        info, r = self.details(), self.current()
        build = hello.get("build", "")
        require(hello.get("type") == "hello" and hello.get("slot") == self.slot and hello.get("version") == self.store.version
                and hello.get("bank") == self.store.bank.id and isinstance(hello.get("code"), str)
                and secrets.compare_digest(info["code"].encode(), hello["code"].encode()), "Pairing failed")
        require(isinstance(build, str) and re.fullmatch(r"[a-zA-Z0-9_.+-]{1,90}", build)
                and build.startswith(PREFIX[self.store.source]) and info["build"] in ("", build), "Client source mismatch")
        pending = hello.get("pending_token", "")
        token = None
        if pending:
            token = self.db.execute("SELECT * FROM trials WHERE slot=? AND token=?", (self.slot, pending)).fetchone()
            require(token and token["started"], "Unknown pending exposure")
        with self.db:
            self.db.execute("UPDATE slots SET build=? WHERE slot=?", (build, self.slot))
            self.event("connect", r["idx"] if r else self.store.total+1)
            if not pending and r and r["started"] and not info["withdrawn"]:
                self.event("lost_journal", r["idx"])
                self.commit(r, dict(type="result", token=r["token"], state="interrupted"), "lost_journal")
        self.connected, self.issue = True, ""
        return dict(type="resend", token=pending) if pending else self.poll()

    def poll(self):
        r, s = self.current(), self.details()
        if not r or s["withdrawn"]:
            return dict(type="complete", message="Session closed." if s["withdrawn"] else "Complete.")
        entry = json.loads(r["item"])
        if r["started"] or s["paused"] or entry["block"] > s["approved"]:
            return dict(type="wait", message="Please wait for the researcher.")
        return self.store.packet(self.store.bank, entry, r["idx"], r["token"])

    def commit(self, r, msg, invalid):
        cursor = self.db.execute("UPDATE trials SET submitted=?,result=?,invalid=? WHERE token=? AND result IS NULL",
                                 (time.time_ns(), packed(msg), invalid, r["token"]))
        require(cursor.rowcount == 1, "Already answered")
        self.event("invalid" if invalid else "answer", r["idx"])

    def process(self, msg):
        action = msg.get("type")
        require(self.connected and action in ("begin", "poll", "result"), "Observer requests only")
        if action == "poll":
            return self.poll()
        r = self.db.execute("SELECT * FROM trials WHERE slot=? AND token=?", (self.slot, msg.get("token"))).fetchone()
        require(r is not None, "Unknown trial")
        if action == "begin":
            p = self.poll()
            if p["type"] != "trial":
                return p
            require(p["token"] == r["token"], "Wrong order")
            with self.db:
                c = self.db.execute("UPDATE trials SET started=? WHERE token=? AND started IS NULL",
                                    (time.time_ns(), r["token"]))
                require(c.rowcount == 1, "Already started")
                self.event("exposed", r["idx"])
            return dict(type="go", token=r["token"])
        require(r["started"], "Not exposed")
        e = json.loads(r["item"])
        if r["result"]:
            require(json.loads(r["result"]) == msg, "Conflicting response")
            with self.db:
                self.event("duplicate", r["idx"])
            issue = r["invalid"]
        else:
            issue = "withdrawn" if self.details()["withdrawn"] else self.store.evidence(msg, r["idx"])
            with self.db:
                self.commit(r, msg, issue)
        feedback = ""
        if e["practice"] and not issue:
            a = e["answer"]
            feedback = ("Correct. " if msg["answer"] == KEYS[a] else "") + "Reference: " + LABELS[e["question"]][a]
        return dict(type="ack", token=r["token"], feedback=feedback,
                    complete=self.current() is None or bool(self.details()["withdrawn"]))
