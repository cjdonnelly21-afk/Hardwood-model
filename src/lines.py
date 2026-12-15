"""Betting lines from The Odds API (free plan) -> expected value (EV) for every spread / moneyline / total.

Needs env ODDS_API_KEY.  Without it the site simply shows model picks with no EV.
One call returns every NCAAB game with all US books for 3 markets = 3 credits; twice a day is ~180 of the 500 free monthly credits.

How EV is computed (all per $1 staked):
  1. Market consensus = median line across books.
  2. The model's margin / total is shrunk toward the market:  adj = W*model + (1-W)*market.
     W (MODEL_WEIGHT) is a guess, not something fitted: the free plan has no historical lines to backtest against,
     and the closing line is usually sharper than any public model, so trusting the raw model would overstate every edge.
  3. P(win bet) comes from the normal model used everywhere else (sigma from the backtest).
  4. EV = p * (decimal_odds - 1) - (1 - p), using the best price across books (line shopping).
Bets are logged (data/bets_log.csv) and graded after the games finish, so a real ROI builds up over the season.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from names import norm as nname  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "data" / "ref"
BETS_LOG = ROOT / "data" / "bets_log.csv"
URL = "https://api.the-odds-api.com/v4/sports/basketball_ncaab/odds"
MODEL_WEIGHT = 0.3      # share of the model vs the market when estimating the "true" margin / total
MAX_POINT_GAP = 2.0     # a spread/total more than this far from the median across books is treated as stale or erroneous
MAX_PROB_GAP = 0.04     # a moneyline price whose implied chance is this far "too good" vs the median is treated as an outlier
MAX_ML_DECIMAL = 4.0    # no moneyline longshots beyond +300: normal-curve tails are least trustworthy there
MIN_EV = 0.03           # only bets above this are called plays (first week: edges under 3% lost money, 54-40 for -5.3u)
MAX_EV = 0.10           # edges bigger than this are treated as model error, not value (first week: 9-16 for -7.6u)
MAX_FAV_ML = -250       # no moneylines on heavy chalk: one loss wipes out several wins (first week: -15% ROI)
MAX_JUICE = -110        # no spread/total prices worse than this (graded bets at -112 or worse: 104 bets, -13.9u, -13% ROI)
MAX_SPREAD = 10.0       # no spread bets on lines bigger than this (Nov 3-12: spreads of 15+ went 14-33 for -18u; 10 or less was 55%)
MAX_DAILY = 8           # at most this many "Take" plays per day, best EV first; the rest show as passes
ALLOW_ML = False        # moneylines lost money both weeks (-8% to -15% ROI)
SPREAD_BONUS_NOTE = "Win probability uses the same normal model as the rest of the site."


def dec(american: float) -> float:
    return 1 + american / 100 if american > 0 else 1 + 100 / -american


def ev_of(p: float, american: float) -> float:
    return p * (dec(american) - 1) - (1 - p)


def build_name_index(idmap: dict) -> dict:
    """normalised ESPN displayName / school -> Torvik name."""
    d = json.loads((REF / "espn_teams.json").read_text())
    idx, locs = {}, {}
    for t in (x["team"] for x in d["sports"][0]["leagues"][0]["teams"]):
        tv = idmap.get(str(t["id"]))
        if tv:
            idx[nname(t["displayName"])] = tv
            locs[nname(t["location"])] = tv
    return {"full": idx, "loc": locs}


def to_torvik(name: str, ix: dict):
    n = nname(name)
    if n in ix["full"]:
        return ix["full"][n]
    best = None
    for loc, tv in ix["loc"].items():          # longest school name that prefixes the odds name
        if n.startswith(loc + " ") or n == loc:
            if best is None or len(loc) > len(best[0]):
                best = (loc, tv)
    return best[1] if best else None


def fetch_odds(status: dict):
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        status["lines"] = "off: no ODDS_API_KEY set"
        return None
    r = None
    for wait in (0, 3, 8, 20):                      # the free plan rate-limits bursts (HTTP 429): back off and retry
        if wait:
            time.sleep(wait)
        try:
            r = requests.get(URL, params={"regions": "us", "markets": "h2h,spreads,totals", "oddsFormat": "american",
                                          "dateFormat": "iso", "apiKey": key}, timeout=40)
        except Exception as ex:  # never put the URL (it holds the key) in a message
            status["warnings"].append(f"Odds API request failed: {type(ex).__name__}")
            return None
        if r.status_code != 429:
            break
    if r.status_code != 200:
        status["warnings"].append(f"Odds API returned HTTP {r.status_code}")
        return None
    status["lines"] = f"on: {len(r.json())} events, credits left {r.headers.get('x-requests-remaining', '?')}"
    return r.json()


def _med(xs):
    return float(statistics.median(xs)) if xs else None


def parse_event(ev: dict, ix: dict):
    h, a = to_torvik(ev["home_team"], ix), to_torvik(ev["away_team"], ix)
    if not h or not a:
        return None
    sp_h, tot, ml_h, ml_a = [], [], [], []      # (book, point/price..) tuples
    for b in ev.get("bookmakers", []):
        for m in b.get("markets", []):
            o = {x["name"]: x for x in m["outcomes"]}
            if m["key"] == "spreads" and ev["home_team"] in o and ev["away_team"] in o:
                sp_h.append((b["title"], o[ev["home_team"]]["point"], o[ev["home_team"]]["price"], o[ev["away_team"]]["price"]))
            elif m["key"] == "totals" and "Over" in o and "Under" in o:
                tot.append((b["title"], o["Over"]["point"], o["Over"]["price"], o["Under"]["price"]))
            elif m["key"] == "h2h" and ev["home_team"] in o and ev["away_team"] in o:
                ml_h.append((b["title"], o[ev["home_team"]]["price"]))
                ml_a.append((b["title"], o[ev["away_team"]]["price"]))
    return {"home": h, "away": a, "start": ev["commence_time"], "spread": sp_h, "total": tot, "ml_h": ml_h, "ml_a": ml_a}


def evaluate(g: dict, ln: dict, sigma: float, tsigma: float, w: float = MODEL_WEIGHT, total_bias: float = 0.0, ml_sigma: float = None, return_all: bool = False):
    """g: a prediction row (home, away, pred_margin, pred_total); ln: parsed odds for the same game."""
    mk_margin = _med([-pt for _, pt, _, _ in ln["spread"]])       # home margin implied by the market
    mk_total = _med([pt for _, pt, _, _ in ln["total"]])
    m_adj = w * g["pred_margin"] + (1 - w) * mk_margin if mk_margin is not None else g["pred_margin"]
    pt_cal = g["pred_total"] - total_bias                           # model total after removing its average gap to the market
    t_adj = w * pt_cal + (1 - w) * mk_total if mk_total is not None else pt_cal
    h, a = g["home"], g["away"]
    cands = []
    # drop outlier quotes (stale / mistaken lines) so "best price" means shopping, not chasing errors
    sp_ok = [x for x in ln["spread"] if mk_margin is None or abs(-x[1] - mk_margin) <= MAX_POINT_GAP]
    tot_ok = [x for x in ln["total"] if mk_total is None or abs(x[1] - mk_total) <= MAX_POINT_GAP]

    def ml_ok(rows):
        ips = [1 / dec(pr) for _, pr in rows]
        med = _med(ips)
        return [r for r, ip in zip(rows, ips) if ip >= med - MAX_PROB_GAP and dec(r[1]) <= MAX_ML_DECIMAL] if med else []
    mlh_ok, mla_ok = ml_ok(ln["ml_h"]), ml_ok(ln["ml_a"])

    def add(market, side, label, book, price, p, line):
        cands.append({"market": market, "side": side, "label": label, "book": book, "price": int(price), "line": line,
                      "p": round(float(p), 4), "ev": round(ev_of(float(p), price), 4)})

    for book, pt, ph, pa in sp_ok:
        pc = norm.cdf((m_adj + pt) / sigma)                       # home covers if margin + point > 0
        add("spread", "home", f"{h} {pt:+g}", book, ph, pc, pt)
        add("spread", "away", f"{a} {-pt:+g}", book, pa, 1 - pc, -pt)
    for book, pt, po, pu in tot_ok:
        po_p = norm.cdf((t_adj - pt) / tsigma)
        add("total", "over", f"Over {pt:g}", book, po, po_p, pt)
        add("total", "under", f"Under {pt:g}", book, pu, 1 - po_p, pt)
    ph_win = norm.cdf(m_adj / (ml_sigma or sigma))        # win chance can need a different spread than cover chance (NFL: ties / key numbers)
    for book, pr in mlh_ok:
        add("moneyline", "home", f"{h} to win", book, pr, ph_win, None)
    for book, pr in mla_ok:
        add("moneyline", "away", f"{a} to win", book, pr, 1 - ph_win, None)

    # best price per distinct bet (market, side, line): that is the "shop the line" step
    best = {}
    for c in cands:
        k = (c["market"], c["side"], c["line"])
        if k not in best or c["ev"] > best[k]["ev"]:
            best[k] = c
    def playable(c):
        if c["ev"] > MAX_EV:
            return False
        if c["market"] == "moneyline" and (not ALLOW_ML or c["price"] < MAX_FAV_ML):
            return False
        if c["market"] == "spread" and abs(c["line"]) > MAX_SPREAD:
            return False
        if c["market"] != "moneyline" and c["price"] < MAX_JUICE:
            return False
        return True
    ranked = sorted((c for c in best.values() if playable(c)), key=lambda c: -c["ev"])
    # keep the single best bet per market so the card is not four versions of the same pick
    per_market, seen = [], set()
    for c in ranked:
        if c["market"] not in seen:
            per_market.append(c); seen.add(c["market"])
    view = {}                                    # best price in each market, shown on the page even when it is not a play
    for mk in ("spread", "total", "moneyline"):
        pool = [c for c in best.values() if c["market"] == mk]
        if pool:
            t = max(pool, key=lambda c: c["ev"])
            view[mk] = {k: t[k] for k in ("side", "label", "book", "price", "line", "ev")}
            view[mk]["play"] = playable(t)
    if return_all:
        return {"view": view, "market_margin": None if mk_margin is None else round(mk_margin, 1),
                "market_total": None if mk_total is None else round(mk_total, 1)}, list(best.values())
    return {"view": view, "market_margin": None if mk_margin is None else round(mk_margin, 1),
            "market_total": None if mk_total is None else round(mk_total, 1),
            "adj_margin": round(m_adj, 2), "adj_total": round(t_adj, 1), "books": len({c["book"] for c in cands}),
            "bets": per_market, "best": per_market[0] if per_market else None}


SHOP_MIN_BOOKS = 3      # line shop: need at least this many books quoting the game before a "consensus" means anything
SHOP_MIN_EV = 0.015     # line shop: smallest edge worth showing
SHOP_MAX_EV = 0.08      # line shop: bigger than this is almost always a stale or mistaken quote


def shop_view(g: dict, ln: dict, model: dict):
    """Line shopping with NO model opinion: the true line is the market consensus (w = 0), so the only edges left are
    books quoting a better number or price than the rest.  Returns the best such bet per market (spread, total)."""
    books = {b for b, *_ in ln["spread"]} | {b for b, *_ in ln["total"]}
    if len(books) < SHOP_MIN_BOOKS:
        return None
    r, cands = evaluate(g, ln, model["sigma"], model["total_sigma"], w=0.0, total_bias=0.0, return_all=True)
    out = []
    for mk in ("spread", "total"):
        pool = [c for c in cands if c["market"] == mk and c["price"] >= MAX_JUICE and not (mk == "spread" and abs(c["line"]) > MAX_SPREAD) and SHOP_MIN_EV <= c["ev"] <= SHOP_MAX_EV]
        if not pool:
            continue
        c = max(pool, key=lambda x: x["ev"])
        if mk == "spread":
            rows = [(b, pt, ph) for b, pt, ph, pa in ln["spread"]] if c["side"] == "home" else [(b, -pt, pa) for b, pt, ph, pa in ln["spread"]]
            cons = r["market_margin"]
            rows.sort(key=lambda t: (-t[1], -dec(t[2])))                        # a bigger number is better for the side we are on
        else:
            rows = [(b, pt, po if c["side"] == "over" else pu) for b, pt, po, pu in ln["total"]]
            cons = r["market_total"]
            rows.sort(key=lambda t: ((t[1] if c["side"] == "over" else -t[1]), -dec(t[2])))
        out.append({**{k: c[k] for k in ("market", "side", "label", "line", "price", "book", "p", "ev")},
                    "consensus": cons, "cons_line": (-cons if c["side"] == "home" else cons) if mk == "spread" else cons, "n_books": len(books), "ladder": [{"book": b, "line": pt, "price": int(pr)} for b, pt, pr in rows[:8]]})
    return out or None


def attach_lines(games_out: list, events: list, idmap: dict, model: dict, status: dict) -> list:
    ix = build_name_index(idmap)
    parsed = [p for p in (parse_event(e, ix) for e in events) if p]
    status["lines_matched"] = 0
    by = {}
    for p in parsed:
        by.setdefault((p["home"], p["away"]), []).append(p)
    matched = []
    for g in games_out:
        if g.get("done"):
            continue
        cand = by.get((g["home"], g["away"]), [])
        # neutral-site games are sometimes listed with the teams flipped
        flip = by.get((g["away"], g["home"]), [])
        ln = None
        for p in cand:
            if abs((pd.Timestamp(p["start"]) - pd.Timestamp(g["start"])).total_seconds()) < 36 * 3600:
                ln = p; break
        if ln is None and flip and g.get("neutral"):
            p = flip[0]
            ln = {"home": g["home"], "away": g["away"], "start": p["start"],
                  "spread": [(b, -pt, pa, ph) for b, pt, ph, pa in p["spread"]], "total": p["total"],
                  "ml_h": p["ml_a"], "ml_a": p["ml_h"]}
        if ln is None:
            continue
        matched.append((g, ln))
    # the model's totals can sit systematically above/below the market (early season especially). Measure that gap across
    # every matched game and remove it, so only game-to-game differences count as edges instead of a blanket Over/Under.
    gaps = [g["pred_total"] - _med([pt for _, pt, _, _ in ln["total"]]) for g, ln in matched if ln["total"]]
    bias = float(np.median(gaps)) if len(gaps) >= 8 else 0.0
    status["totals_bias"] = round(bias, 2)
    for g, ln in matched:
        g["market"] = evaluate(g, ln, model["sigma"], model["total_sigma"], total_bias=bias)
        g["market"]["total_bias"] = round(bias, 1)
        g["shop"] = shop_view(g, ln, model)
        status["lines_matched"] += 1
    return games_out


def mark_takes(games_out: list, cap: int = MAX_DAILY):
    """Concentrate: per Eastern-time day keep only the `cap` best-EV bets as plays (b["take"] = True), the rest False.
    Bets already logged count first, and bets on games that have already started or finished use up slots too, so a
    later pull cannot add more plays to a day that is already full. Pass the full slate, not just the upcoming games."""
    logged = set()
    if BETS_LOG.exists():
        lg = pd.read_csv(BETS_LOG, dtype={"game_id": str})
        logged = set(zip(lg["game_id"], lg["market"]))
    days, used = {}, {}
    for g in games_out:
        day = pd.Timestamp(g["start"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
        # every bet already logged on this day uses a slot, whether the game is under way or not and whether the bet still
        # qualifies; earlier a bet logged in the morning that later fell below the EV bar stopped counting, so a day could reach 16-21 bets
        used[day] = used.get(day, 0) + sum(1 for k in logged if k[0] == str(g["game_id"]))
    now = pd.Timestamp.now(tz="UTC")
    for g in games_out:
        m = g.get("market")
        if g.get("done") or pd.Timestamp(g["start"]) <= now or not m or m.get("stale_at"):
            continue
        day = pd.Timestamp(g["start"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
        for b in m["bets"]:
            if b["ev"] < MIN_EV:
                b["take"] = False
            elif (str(g["game_id"]), b["market"]) in logged:
                b["take"] = True                       # already a play; its slot is counted in `used`
            else:
                days.setdefault(day, []).append((-b["ev"], b))
    for day, items in days.items():
        items.sort(key=lambda t: t[0])
        room = max(0, cap - used.get(day, 0))
        for i, (_, b) in enumerate(items):
            b["take"] = i < room


# ------------------------------------------------------------------ track record
def log_bets(games_out: list, now: str):
    cols = ["game_id", "made_at", "market", "label", "side", "line", "price", "book", "p", "ev", "result", "units"]
    old = pd.read_csv(BETS_LOG, dtype={"game_id": str, "result": object}) if BETS_LOG.exists() else pd.DataFrame(columns=cols)
    done_keys = set(zip(old["game_id"], old["market"]))
    rows = []
    for g in games_out:
        m = g.get("market")
        if not m or g.get("done") or m.get("stale_at"):
            continue
        for b in m["bets"]:
            if b["ev"] >= MIN_EV and b.get("take", True) and (str(g["game_id"]), b["market"]) not in done_keys:
                rows.append({"game_id": str(g["game_id"]), "made_at": now, "market": b["market"], "label": b["label"],
                             "side": b["side"], "line": b["line"], "price": b["price"], "book": b["book"], "p": b["p"],
                             "ev": b["ev"], "result": np.nan, "units": np.nan})
    if rows:
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    old.to_csv(BETS_LOG, index=False)
    return old


def grade_bets(log: pd.DataFrame, finals: dict) -> pd.DataFrame:
    """finals: game_id -> (home, away, hpts, apts). Fills result (W/L/P) and units for ungraded bets."""
    log = log.copy()
    log["result"] = log["result"].astype(object)      # an all-empty column is read back as float; it must hold W/L/P
    log["units"] = pd.to_numeric(log["units"], errors="coerce")
    for i, r in log[log["result"].isna()].iterrows():
        f = finals.get(str(r.game_id))
        if not f:
            continue
        _, _, hp, ap = f
        margin, total = hp - ap, hp + ap
        if r.market == "moneyline":
            won = margin > 0 if r.side == "home" else margin < 0
            push = False
        elif r.market == "spread":
            x = (margin + r.line) if r.side == "home" else (-margin + r.line)
            won, push = x > 0, x == 0
        else:
            x = total - r.line if r.side == "over" else r.line - total
            won, push = x > 0, x == 0
        log.at[i, "result"] = "P" if push else ("W" if won else "L")
        log.at[i, "units"] = 0.0 if push else ((dec(r.price) - 1) if won else -1.0)
    return log


def daily_tracker(log: pd.DataFrame) -> list:
    """One entry per day the picks were made: every pick, its result and units, plus the running profit."""
    days, cum = [], 0.0
    if log.empty:
        return days
    log = log.copy()
    log["day"] = log["made_at"].astype(str).str[:10]
    for day, x in log.groupby("day", sort=True):
        picks = []
        for _, r in x.iterrows():
            res = r["result"] if isinstance(r["result"], str) else None
            u = None if pd.isna(r["units"]) else round(float(r["units"]), 2)
            picks.append({"label": r["label"], "market": r["market"], "price": int(r["price"]), "book": r["book"],
                          "ev": float(r["ev"]), "result": res, "units": u})
        done = [q for q in picks if q["result"] in ("W", "L", "P")]
        units = round(sum(q["units"] or 0 for q in done), 2)
        cum += units
        days.append({"day": day, "w": sum(q["result"] == "W" for q in done), "l": sum(q["result"] == "L" for q in done),
                     "p": sum(q["result"] == "P" for q in done), "pending": len(picks) - len(done),
                     "units": units, "cum": round(cum, 2), "picks": picks})
    return days


def roi_summary(log: pd.DataFrame) -> dict:
    g = log[log["result"].notna()]
    if g.empty:
        return {"n": 0, "daily": daily_tracker(log)}
    out = {"n": int(len(g)), "units": round(float(g["units"].sum()), 2), "roi": round(float(g["units"].mean()), 4),
           "win_rate": round(float((g["result"] == "W").sum() / max(1, (g["result"] != "P").sum())), 4),
           "avg_ev_claimed": round(float(g["ev"].mean()), 4)}
    out["by_market"] = {m: {"n": int(len(x)), "roi": round(float(x["units"].mean()), 4)} for m, x in g.groupby("market")}
    out["daily"] = daily_tracker(log)
    return out
