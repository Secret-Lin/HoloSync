"""Participant-level descriptive contrasts. Keep all trial records and exposure checks."""
from collections import defaultdict
import csv
import json
import math
from statistics import mean, median

from .immersion_spatial import KEYS, LABELS, MS, N, RATINGS, writing, packed, require

CONTRASTS = (("T1", "T0", "arm_visibility"), ("T2", "T1", "pose_correction"),
             ("T2", "T3", "stereo_and_parallax"))
METRICS = ("correct", "correct_rt_ms", "unsure", "timeout", "wrong_continue", "unnecessary_wait",
           "adjust_correct", "false_alarm", "wrong_site", "head_excursion_mm")


def write_csv(root, name, rows):
    with writing(root/(name+".csv"), encoding="utf-8-sig") as stream:
        if rows:
            w = csv.DictWriter(stream, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def score(slot, source, build, r, eligible, *, immediate=False):
    x = json.loads(r["item"])
    msg = json.loads(r["result"])
    q, a = x["question"], x.pop("answer")
    key, ref = msg.get("answer", ""), KEYS[a]
    good = not r["invalid"]
    correct = int(key == ref) if good else None
    rt = ((msg["response_ns"]-(msg["onsets_ns"][0] if immediate else msg["prompt_ns"]))/MS if good and key!="timeout" else None)
    heads = msg.get("heads") if msg["state"]=="ok" else []
    if not good and r["invalid"]=="withdrawn":
        heads = []
    first = heads[0]["center"] if heads else []
    return dict(source=source, build=build, slot=slot, index=r["idx"], **x, reference=LABELS[q][a],
                key=key, choice=dict(zip(KEYS, (*LABELS[q],"Unsure","Timeout"))).get(key,""),
                state=msg["state"], issue=r["invalid"], primary=int(eligible and good and not x["practice"]),
                correct=correct, rt_ms=rt, correct_rt_ms=rt if correct else None,
                unsure=int(key=="B") if good else None, timeout=int(key=="timeout") if good else None,
                wrong_continue=int(key=="X") if good and q=="Q2" and a!=0 else None,
                unnecessary_wait=int(key=="Y") if good and q=="Q2" and a!=2 else None,
                adjust_correct=correct if q=="Q2" and a!=0 else None,
                wrong_site=int(key=="A") if good and q=="Q2" and x["backup_mm"]<10 else None,
                false_alarm=int(key in ("X","A")) if good and q=="Q1" and a==2 else None,
                early=msg.get("early"), conflicts=msg.get("conflicts"), max_gap_ms=msg.get("max_gap_ms"),
                frames=packed(msg.get("frame_counts")), onsets_ns=packed(msg.get("onsets_ns")),
                prompt_ns=msg.get("prompt_ns"),response_ns=msg.get("response_ns"),
                samples=len(heads),world_from_base=packed(msg.get("world_from_base")),
                median_ipd_mm=median(1000*math.dist(h["left"],h["right"]) for h in heads) if heads else None,
                head_excursion_mm=max((1000*math.dist(h["center"],first) for h in heads), default=None))


def average(rows, k):
    v = [r[k] for r in rows if r[k] is not None]
    return (median(v) if k=="correct_rt_ms" else mean(v)) if v else None


def summaries(rows, ratings):
    import numpy as np

    agg, pairs = [], []
    rng = np.random.default_rng(51301)
    for question, pool, outcomes in (("Q1", rows, METRICS), ("Q2", rows, METRICS),
                                      ("rating",ratings,("ease","effort"))):
        cells = defaultdict(list)
        for row in pool:
            if row["primary"] and row["question"] == question:
                cells[row["slot"],row["mode"]].append(row)
        for (slot, mode), cell in sorted(cells.items()):
            line = dict(slot=slot, mode=mode, question=question, valid=len(cell))
            for k in (*METRICS,"ease","effort"):
                line[k] = average(cell,k) if k in outcomes else None
                line[k+"_n"] = sum(r[k] is not None for r in cell) if k in outcomes else 0
            agg.append(line)
        for k in outcomes:
            for a,b,label in CONTRASTS:
                values = {(s,m):average(cell,k) for (s,m),cell in cells.items()}
                d = [v-values[s,b] for (s,m),v in values.items() if m==a and v is not None and
                     values.get((s,b)) is not None]
                if d:
                    # Inference is at the participant level, never resample trials as people.
                    ci = (np.quantile(rng.choice(d, (2000,len(d))).mean(axis=1), [.025,.975])
                          if len(d)>=2 else (None,None))
                    pairs.append(dict(question=question,mechanism=label,contrast=a+"-"+b,metric=k,n=len(d),
                                      mean_difference=mean(d),low95=ci[0],high95=ci[1]))
    return agg, pairs


def collect(store, scorer, block_size):
    out = store.root/"analysis"
    out.mkdir(exist_ok=True)
    db = store.db
    rows, slots, ratings = [], [], []
    with writing(out/"poses.csv") as f:
        w = csv.writer(f)
        w.writerow(["slot","index","stage0","ns"]+[p+"_"+axis for p in ("center","left","right","rotation")
                   for axis in ("xyzw" if p=="rotation" else "xyz")])
        for s in db.execute("SELECT * FROM slots ORDER BY slot"):
            slot = s["slot"]
            planned = store.bank.sequence(slot)
            trials = db.execute("SELECT * FROM trials WHERE slot=? AND result IS NOT NULL ORDER BY idx",
                                (slot,)).fetchall()
            complete = len(trials)==store.total and not s["withdrawn"]
            slots.append(dict(slot=slot, source=store.source, complete=int(complete), withdrawn=s["withdrawn"],
                              submitted=len(trials), invalid=sum(bool(t["invalid"]) for t in trials),
                              order=" ".join(e["mode"] for e in planned[4::block_size])))
            if s["withdrawn"]:
                continue
            for r in trials:
                require(json.loads(r["item"])==planned[r["idx"]-1], "Scoring bank mismatch")
                t = scorer(slot, store.source, s["build"], r, complete)
                rows.append(t)
                msg = json.loads(r["result"])
                if msg["state"]=="ok":
                    for h in msg["heads"]:
                        w.writerow([slot,r["idx"],h["frame"],h["ns"],*h["center"],*h["left"],*h["right"],*h["rotation"]])
                if r["idx"] in store.ratings:
                    ratings.append(dict(slot=slot,mode=t["mode"],question="rating",block=t["block"],primary=t["primary"],
                                        ease=msg.get("ease") or None,effort=msg.get("effort") or None))
    return out, rows, slots, ratings


def export(store):
    require(store.version == 5, "Use v6 timing for immediate trials")
    out, rows, slots, ratings = collect(store, score, 12)
    aggregates, contrasts = summaries(rows,ratings)
    for name,data in (("participants",slots),("trials",rows),("ratings",ratings),
                      ("by_participant",aggregates),("contrasts",contrasts)):
        write_csv(out,name,data)
    info = dict(source=store.source,bank=store.bank.id,slots=len(slots),complete=sum(s["complete"] for s in slots),
                records=len(rows), formal_valid=sum(t["primary"] for t in rows),
                technical_flags=sum(bool(t["issue"]) for t in rows), head_samples=sum(t["samples"] for t in rows),
                timed_out=sum(t["timeout"] or 0 for t in rows), block_ratings=len(ratings),
                inference="Scripted QA only" if store.source!="pilot" else "Descriptive participant contrasts")
    with writing(out/"summary.json") as f:
        json.dump(info,f,indent=2)
    return info
