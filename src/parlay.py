"""Daily parlay: the 3 best-EV Take plays of the day (different games) as one small-stake ticket, logged once and then frozen.

A parlay multiplies the legs' odds, so it pays far more than a straight bet but loses whenever any leg loses.  Each leg is
priced from the same no-edge market, so the expected value is about the sum of the legs' edges minus extra vig; it is a way to
get big-win days, not a way to get more profit.  Stake is STAKE units per ticket and results are tracked separately from the straight bets.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lines import MIN_EV, dec, grade_bets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "parlay_log.csv"
OUT = ROOT / "docs" / "data" / "parlay.json"
LEGS = 3
STAKE = 0.5
COLS = ["day", "made_at", "legs", "dec", "stake", "result", "units"]
ET = "America/New_York"


def _load():
    return pd.read_csv(LOG, dtype={"result": object}) if LOG.exists() else pd.DataFrame(columns=COLS)


def _grade(log, finals):
    for i, r in log[log["result"].isna()].iterrows():
        legs = json.loads(r["legs"])
        df = pd.DataFrame([{**l, "result": np.nan, "units": np.nan} for l in legs])
        df = grade_bets(df, finals)
        for l, (_, d) in zip(legs, df.iterrows()):
            l["result"] = d["result"] if isinstance(d["result"], str) else None
        log.at[i, "legs"] = json.dumps(legs)
        res = [l["result"] for l in legs]
        if "L" in res:
            log.at[i, "result"], log.at[i, "units"] = "L", -r["stake"]
        elif all(x in ("W", "P") for x in res):
            d = np.prod([dec(l["price"]) if l["result"] == "W" else 1.0 for l in legs])
            log.at[i, "result"] = "W" if d > 1 else "P"
            log.at[i, "units"] = round(r["stake"] * (d - 1), 3)
    return log


def build(games: list, now_s: str, finals: dict = None, refresh: bool = True):
    log = _load()
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert(ET).strftime("%Y-%m-%d")
    if refresh and not (log["day"] == today).any():
        cands = []
        for g in games:
            m = g.get("market")
            if g.get("done") or pd.Timestamp(g["start"]) <= now or not m or m.get("stale_at"):
                continue
            if pd.Timestamp(g["start"]).tz_convert(ET).strftime("%Y-%m-%d") != today:
                continue
            for b in m["bets"]:
                if b.get("take") is True and b["ev"] >= MIN_EV:
                    cands.append((b["ev"], g, b))
        cands.sort(key=lambda t: -t[0])
        legs, seen = [], set()
        for _, g, b in cands:
            if str(g["game_id"]) in seen:
                continue
            seen.add(str(g["game_id"]))
            legs.append({"game_id": str(g["game_id"]), "market": b["market"], "label": b["label"], "side": b["side"], "line": b["line"],
                         "price": b["price"], "book": b["book"], "game": f'{g["away"]} @ {g["home"]}', "start": g["start"]})
            if len(legs) == LEGS:
                break
        if len(legs) == LEGS:
            d = float(np.prod([dec(l["price"]) for l in legs]))
            row = {"day": today, "made_at": now_s, "legs": json.dumps(legs), "dec": round(d, 3), "stake": STAKE, "result": np.nan, "units": np.nan}
            log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    if finals:
        log = _grade(log, finals)
    log.to_csv(LOG, index=False)
    g_ = log[log["result"].isin(["W", "L", "P"])]
    summ = {"n": int(len(g_)), "w": int((g_["result"] == "W").sum()), "units": round(float(pd.to_numeric(g_["units"]).sum()), 2) if len(g_) else 0.0,
            "pending": int(log["result"].isna().sum()), "stake": STAKE, "legs": LEGS}
    hist = []
    for _, r in log.sort_values("day", ascending=False).iterrows():
        a = r["dec"]
        hist.append({"day": r["day"], "legs": json.loads(r["legs"]), "dec": float(a), "american": int(round((a - 1) * 100)) if a >= 2 else int(round(-100 / (a - 1))),
                     "stake": float(r["stake"]), "result": r["result"] if isinstance(r["result"], str) else None,
                     "units": None if pd.isna(r["units"]) else float(r["units"]), "to_win": round(float(r["stake"]) * (a - 1), 2)})
    OUT.write_text(json.dumps({"summary": summ, "tickets": hist[:30]}))
    return hist
