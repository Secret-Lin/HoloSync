"""Immediate elbow judgments. Use the local presentation clock, never network RTT."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean, median
import json

from .immersion_immediate import DEADLINE_MS, MS, require
from .immersion_session import writing
from .immersion_spatial_analysis import collect, score as spatial_score, write_csv

MODES = ("T2", "T3")
METRICS = ("correct", "supported", "premature", "early_correct", "correct_rt_ms",
           "latency_ms", "cost_ms", "within_600", "by_1200", "by_2400", "false_alarm",
           "wrong_region", "miss", "unsure", "timeout", "head_excursion_mm")


def score(slot, source, build, row, eligible):
    t = spatial_score(slot, source, build, row, eligible, immediate=True)
    for unused in ("wrong_continue", "unnecessary_wait", "adjust_correct", "wrong_site"):
        del t[unused]
    phase = t["first_phase"]
    require(phase in (-1, 0, 1, 2) and (phase == -1) == (t["reference"]=="Neither"),
            "Reference entry does not match sphere")
    t["stratum"] = "neither" if phase == -1 else ("first","second","third")[phase]
    t.update({k:None for k in ("phase_of_key", "evidence_ms", "latency_ms", "supported", "premature",
                               "early_correct", "cost_ms", "within_600", "by_1200", "by_2400",
                               "wrong_region", "miss")})
    if t["issue"]:
        return t
    # All three samples must be observed to rule out both regions. A pre-entry
    # choice is counted as given, then audited separately to expose guessing.
    onsets = json.loads(t["onsets_ns"])
    rt, correct = t["rt_ms"], t["correct"]
    t["evidence_ms"] = ref = (onsets[2 if phase == -1 else phase]-onsets[0])/MS
    t["premature"] = int(rt is not None and rt < ref)
    t["early_correct"] = int(correct and t["premature"])
    t["supported"] = int(correct and not t["premature"])
    if rt is not None:
        t["phase_of_key"] = sum(ns <= t["response_ns"] for ns in onsets)
    if t["supported"]:
        t["latency_ms"] = rt-ref
    t["cost_ms"] = rt if correct else DEADLINE_MS
    t["within_600"] = int(t["supported"] and rt-ref < 600)
    for ms in (1200,2400):
        t["by_"+str(ms)] = int(t["supported"] and rt < ms)
    if t["reference"] != "Neither":
        t["wrong_region"] = int(not correct and t["key"] in ("X","A"))
        t["miss"] = int(t["key"] == "Y")
    return t


def pool(rows, by, metrics=METRICS):
    cells = defaultdict(list)
    for t in rows:
        if t["primary"]:
            cells[tuple(t[k] for k in (*by, "mode"))].append(t)
    out = []
    for ks, cell in sorted(cells.items()):
        data = dict(zip((*by, "mode"), ks), valid=len(cell))
        for k in metrics:
            v = [r[k] for r in cell if r[k] is not None]
            data[k] = (median(v) if k in ("correct_rt_ms","latency_ms") else mean(v)) if v else None
            data[k+"_n"] = len(v)
        out.append(data)
    return out


def paired(cells, metrics=METRICS):
    # Resample whole synthetic / real participants once per contrast.
    import numpy as np
    result = []
    for k in metrics:
        by = {(c["slot"],c["mode"]):c[k] for c in cells}
        pairs = [[by.get((s,m)) for m in MODES] for s in sorted(set(s for s,m in by))]
        pairs = [p for p in pairs if None not in p]
        if not pairs:
            continue
        x,y = np.array(pairs).T
        d = x-y
        bounds = [None,None]
        if len(d) >= 2:
            rng = np.random.default_rng(70118)
            bounds = np.quantile(rng.choice(d, (3000,len(d))).mean(axis=1), [.025,.975]).tolist()
        result.append(dict(metric=k,n=len(d),T2=float(x.mean()),T3=float(y.mean()),
                           T2_minus_T3=float(d.mean()),low95=bounds[0],high95=bounds[1],
                           positive=int((d>0).sum()),equal=int((d==0).sum()),negative=int((d<0).sum())))
    return result


def export(store):
    require(store.version == 6, "Requires immediate v6")
    out, rows, slots, ratings = collect(store, score, 18)
    per = pool(rows, ("slot",))
    pairs = paired(per) + paired(pool(ratings, ("slot",), ("ease","effort")), ("ease","effort"))
    modes = pool(rows, ())
    splits = {k:pool(rows,(k,)) for k in ("stratum","boundary","uid","view","block","id")}
    for name, data in (("participants",slots),("trials",rows),("ratings",ratings),
                       ("by_participant",per),("contrasts",pairs),("by_condition",modes)):
        write_csv(out,name,data)
    for k, data in splits.items():
        write_csv(out,"by_"+k,data)
    stats = dict(source=store.source, bank=store.bank.id, version=6, slots=len(slots),
                 complete=sum(s["complete"] for s in slots), withdrawn=sum(s["withdrawn"] for s in slots),
                 records=len(rows), formal_valid=sum(t["primary"] for t in rows),
                 technical_flags=sum(bool(t["issue"]) for t in rows), head_samples=sum(t["samples"] for t in rows),
                 answered_ratings=sum(t["ease"] is not None or t["effort"] is not None for t in ratings),
                 metrics=pairs, protocol="First valid single press, [0,3600) ms from first pose. Three discrete poses.",
                 inference="Model sensitivity only. No participant evidence." if store.source=="synthetic" else
                           "Descriptive paired contrasts" if store.source=="pilot" else "Interface QA only")
    if store.source == "synthetic" and (store.root/"rehearsal.json").exists():
        stats["rehearsal"] = json.loads((store.root/"rehearsal.json").read_bytes())
    with writing(out/"summary.json") as f:
        json.dump(stats, f, ensure_ascii=False, allow_nan=False, indent=2)
    with writing(out/"report.md") as f:
        f.write(f"# Immediate judgments · {store.source} · v6\n\n{stats['inference']}\n\n")
        f.write(f"Complete sessions {stats['complete']}/{len(slots)}. Valid formal trials {stats['formal_valid']}. "
                f"Technical flags {stats['technical_flags']}. Block ratings supplied {stats['answered_ratings']}.\n\n")
        f.write("| Metric | Paired sessions | T2 | T3 | T2 minus T3 | 95% resampling interval |\n"
                "|---|---:|---:|---:|---:|---:|\n")
        for p in pairs:
            ci = f"{p['low95']:.4f} to {p['high95']:.4f}" if p["low95"] is not None else "—"
            f.write(f"| {p['metric']} | {p['n']} | {p['T2']:.4f} | {p['T3']:.4f} | "
                    f"{p['T2_minus_T3']:+.4f} | {ci} |\n")
        f.write("\nThe table averages participant summaries. Rates are fractions. Intervals resample complete pairs "
                "3,000 times and condition on this bank. Synthetic intervals describe only this observer model.\n\n"
                "Correct RT is the median from the first pose on correct trials. Latency is the median from the "
                "first reference entry or the onset of the last pose for neither. Responses before that pose "
                "stay in raw accuracy but cannot count as supported. Within 600 ms uses all valid trials. "
                "Cost assigns 3,600 ms to every error, abstention and timeout. False alarms use only neither trials. "
                "Wrong region and miss use only actual entries. Head excursion covers the entire preview.\n")
    return stats
