"""Line-shop tab: bets taken from market consensus alone (no model), a log of them, and closing-line value (CLV).

CLV is the honest early test of an edge.  When the lines move toward the number we took, the bet was good value whether or
not it won; a bettor who keeps beating the close wins over a long run, and win/loss alone needs thousands of bets to show it.
`close` is the latest consensus seen before the game started (the cloud lines job runs three times a day, the last about 5pm ET).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lines import daily_tracker, grade_bets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "data"
LOG = ROOT / "data" / "shop_log.csv"
CAP = 10        # at most this many shop bets per Eastern-time day, best edge first
COLS = ["game_id", "made_at", "market", "label", "side", "line", "price", "book", "p", "ev", "result", "units", "cons", "close", "n_books"]


def _load():
    if LOG.exists():
        return pd.read_csv(LOG, dtype={"game_id": str, "result": object})
    return pd.DataFrame(columns=COLS)


def clv_points(r) -> float:
    """Points of value vs the latest consensus: positive = we got a better number than where the market ended up."""
    if pd.isna(r["close"]):
        return np.nan
    if r["market"] == "spread":
        return r["line"] + r["close"] if r["side"] == "home" else r["line"] - r["close"]
    return (r["close"] - r["line"]) if r["side"] == "over" else (r["line"] - r["close"])


def build(games: list, now_s: str, finals: dict = None, refresh: bool = True):
    now = pd.Timestamp.now(tz="UTC")
    log = _load()
    by_id = {str(g["game_id"]): g for g in games}
    started = lambda g: g.get("done") or pd.Timestamp(g["start"]) <= now

    if refresh:
        # 1) move `close` along while the game has not started
        for i, r in log[log["result"].isna()].iterrows():
            g = by_id.get(str(r.game_id))
            m = g.get("market") if g else None
            if not g or started(g) or not m or m.get("stale_at"):
                continue
            c = m.get("market_margin") if r.market == "spread" else m.get("market_total")
            if c is not None:
                log.at[i, "close"] = c
        # 2) log the day's best new shop bets, up to CAP per day counting games already under way
        day = lambda g: pd.Timestamp(g["start"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
        used = {}
        for _, r in log.iterrows():
            g = by_id.get(str(r.game_id))
            if g:
                used[day(g)] = used.get(day(g), 0) + 1
        have = set(zip(log["game_id"], log["market"]))
        cands = []
        for g in games:
            if started(g) or not g.get("shop") or not g.get("market") or g["market"].get("stale_at"):
                continue
            for b in g["shop"]:
                if (str(g["game_id"]), b["market"]) not in have:
                    cands.append((day(g), -b["ev"], g, b))
        cands.sort(key=lambda t: (t[0], t[1]))
        rows = []
        for d, _, g, b in cands:
            if used.get(d, 0) >= CAP:
                continue
            used[d] = used.get(d, 0) + 1
            rows.append({"game_id": str(g["game_id"]), "made_at": now_s, "market": b["market"], "label": b["label"], "side": b["side"],
                         "line": b["line"], "price": b["price"], "book": b["book"], "p": b["p"], "ev": b["ev"], "result": np.nan,
                         "units": np.nan, "cons": b["consensus"], "close": b["consensus"], "n_books": b["n_books"]})
        if rows:
            log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True)
    if finals:
        log = grade_bets(log, finals)
    log.to_csv(LOG, index=False)

    # summary
    g_ = log[log["result"].isin(["W", "L", "P"])]
    summ = {"n": int(len(g_)), "w": int((g_["result"] == "W").sum()), "l": int((g_["result"] == "L").sum()),
            "units": round(float(g_["units"].sum()), 2) if len(g_) else 0.0, "pending": int(log["result"].isna().sum())}
    summ["roi"] = round(summ["units"] / summ["n"], 4) if summ["n"] else None
    cv = log.apply(clv_points, axis=1) if len(log) else pd.Series(dtype=float)
    cv = cv.dropna()
    summ["clv_n"] = int(len(cv))
    summ["clv_avg"] = round(float(cv.mean()), 2) if len(cv) else None
    summ["clv_beat"] = round(float((cv > 0).mean()), 3) if len(cv) else None
    summ["clv_lost"] = round(float((cv < 0).mean()), 3) if len(cv) else None

    # the live list for the tab
    if refresh:
        have = set(zip(log["game_id"], log["market"]))
        bets = []
        for g in games:
            if started(g) or not g.get("shop") or not g.get("market") or g["market"].get("stale_at"):
                continue
            for b in g["shop"]:
                bets.append({**b, "game_id": str(g["game_id"]), "start": g["start"], "home": g["home"], "away": g["away"],
                             "logged": (str(g["game_id"]), b["market"]) in have})
        bets.sort(key=lambda b: -b["ev"])
    else:
        try:
            bets = json.loads((SITE / "shop.json").read_text()).get("bets", [])
        except Exception:
            bets = []
    out = {"updated": now_s, "summary": summ, "daily": daily_tracker(log.assign(label=log["label"], ev=log["ev"])) if len(log) else [], "bets": bets[:60]}
    (SITE / "shop.json").write_text(json.dumps(out))
    return out
