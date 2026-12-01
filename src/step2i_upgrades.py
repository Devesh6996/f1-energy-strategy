"""
F1 Energy Strategy - Step 2i: Do upgrades make cars faster? (FIA Car Presentation Submissions)
==============================================================================================
At every event each team must declare to the FIA which parts it changed and why, in the
"Car Presentation Submissions" document (one section per team: "Updated component",
"Primary reason for update", e.g. "Performance - Local Load" or "Circuit specific - Drag Range").

Two kinds of update, and they should behave differently:
  - PERFORMANCE updates (new floor, new sidepods ...) are meant to make the car faster for good.
  - CIRCUIT-SPECIFIC updates (a low-drag wing for Monza, more cooling for Singapore) only suit that
    track. They should NOT leave a lasting gain - a built-in placebo test.

Test (all 11 teams, every round): pace = team effect + round effect + b x (performance updates
introduced so far). b = lasting pace change per performance update. Same for circuit-specific
updates (should be ~0). Optional team trends separate upgrades from steady development.

Parsing the documents is approximate (free-text forms, different templates per team). The script
prints what it found per team and event so it can be checked; corrections go in
reference/upgrade_overrides.csv (round,team,performance,circuit).

Needs: pip install pdfplumber requests. Uses Step 2d's pace panel.
Run:
    python src/step2i_upgrades.py                 # download + parse + test
    python src/step2i_upgrades.py --show 7        # print what was read for round 7
"""

import argparse
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEASON_DIR = ROOT / "outputs" / "season"
PDF_DIR = ROOT / "data" / "fia_upgrades"
OVERRIDES = ROOT / "reference" / "upgrade_overrides.csv"
TITLE = "car_presentation_submissions"

# how each team appears in the documents -> team name as in our lap data (FastF1)
TEAM_KEYS = [
    (r"red\s*bull\s*racing|oracle\s*red\s*bull", "Red Bull Racing"),
    (r"racing\s*bulls|visa\s*cash\s*app|\bvcarb\b|\brb\s*f1\b", "Racing Bulls"),
    (r"mclaren", "McLaren"),
    (r"mercedes-amg|mercedes\s*amg|mercedes", "Mercedes"),
    (r"ferrari", "Ferrari"),
    (r"williams", "Williams"),
    (r"aston\s*martin", "Aston Martin"),
    (r"haas", "Haas F1 Team"),
    (r"audi|sauber", "Audi"),
    (r"alpine", "Alpine"),
    (r"cadillac", "Cadillac"),
]


def season_events():
    ev = {}
    for f in sorted(SEASON_DIR.glob("[0-9][0-9]_Q_laps.csv")):
        d = pd.read_csv(f, usecols=["round", "event"], nrows=1)
        ev[int(d["round"].iloc[0])] = d["event"].iloc[0]
    return ev


def download(year, events):
    import requests
    from step2g_pu_elements import candidate_urls
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for rnd, name in sorted(events.items()):
        path = PDF_DIR / f"{rnd:02d}_upgrades.pdf"
        if path.exists() and path.stat().st_size > 1000:
            continue
        ok = False
        for url in candidate_urls(year, name):
            url = url.replace("pu_elements_used_per_driver_up_to_now", TITLE)
            for _ in range(2):
                try:
                    r = requests.get(url, timeout=90, headers={"User-Agent": "Mozilla/5.0 (research project)"})
                    if r.status_code == 200 and r.content[:4] == b"%PDF":
                        path.write_bytes(r.content)
                        ok = True
                    break
                except Exception:
                    time.sleep(3)
            time.sleep(1.0)
            if ok:
                break
        print(f"Round {rnd:2d} {name}: {'downloaded' if ok else 'NOT FOUND'}")


def team_of(text):
    head = text[:400]
    for pat, team in TEAM_KEYS:
        if re.search(pat, head, re.I):
            return team
    return None


# reason wording seen in the 2026 documents: "Performance - Local Load", "Performance - Flow Conditioning",
# "Performance - Cooling Range", "Circuit specific - Balance Range", and (Red Bull) "Local load and flow
# conditioning" / "Balance range" without a prefix. Descriptions also say "performance" in passing, so
# only the form-style wording (with a dash, or at the start of a line) counts.
PERF = re.compile(r"performance\s*[-–]|^\s*local\s*load|^\s*flow\s*conditioning", re.I | re.M)
CIRC = re.compile(r"circuit[\s-]*specific|^\s*balance\s*range|^\s*drag\s*range|^\s*cooling\s*range", re.I | re.M)


def parse_pdf(path):
    """Split the document into team sections ('Car Presentation – <event>' + team name). Per team:
    number of updated components (the numbered rows of the form) split into performance and
    circuit-specific in proportion to the reasons given (several components can share one reason)."""
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    rows = {}
    for part in re.split(r"(?=Car\s+Presentation\s*[–-])", text)[1:]:
        team = team_of(part)
        if team is None:
            continue
        items = len(set(re.findall(r"^\s*(\d{1,2})\s+[A-Za-z]", part, re.M)))
        n_perf, n_circ = len(PERF.findall(part)), len(CIRC.findall(part))
        if items and n_perf + n_circ:
            perf = int(round(items * n_perf / (n_perf + n_circ)))
        else:
            perf = items                      # reason not readable: assume performance (the usual case)
        r = rows.setdefault(team, {"components": 0, "performance": 0, "circuit": 0, "reason_unread": 0})
        r["components"] += items
        r["performance"] += perf
        r["circuit"] += items - perf
        r["reason_unread"] += items if (items and not n_perf + n_circ) else 0
    out = pd.DataFrame([{"team": t, **v} for t, v in rows.items()])
    return out, text


def build_panel(events):
    parts, missing = [], []
    for rnd in sorted(events):
        path = PDF_DIR / f"{rnd:02d}_upgrades.pdf"
        if not path.exists():
            missing.append(rnd)
            continue
        d, _ = parse_pdf(path)
        parts.append(d.assign(round=rnd))
    u = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if OVERRIDES.exists():
        ov = pd.read_csv(OVERRIDES)
        u = u.set_index(["round", "team"])
        for _, r in ov.iterrows():
            u.loc[(int(r["round"]), r["team"]), ["performance", "circuit"]] = [r["performance"], r["circuit"]]
        u = u.reset_index()
    if missing:
        print(f"No document for rounds {missing} - those rounds count as 'unknown', not 'no update'.")
    u.to_csv(SEASON_DIR / "upgrades_by_team.csv", index=False)
    return u, missing


def twfe(panel, y, xs, trends=False):
    """pace = team + round (+ team trend) + b x; SE clustered by team."""
    d = panel.dropna(subset=[y] + xs).copy()
    teams, rounds = sorted(d["team"].unique()), sorted(d["round"].unique())
    X = [d[x].to_numpy(float) for x in xs]
    X += [(d["team"] == t).to_numpy(float) for t in teams]
    X += [(d["round"] == r).to_numpy(float) for r in rounds[1:]]
    if trends:
        X += [((d["team"] == t) * d["round"]).to_numpy(float) for t in teams[1:]]
    X = np.column_stack(X)
    yy = d[y].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    u = yy - X @ beta
    xtx = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1],) * 2)
    for t in teams:
        idx = (d["team"] == t).to_numpy()
        sc = X[idx].T @ u[idx]
        meat += np.outer(sc, sc)
    G = len(teams)
    V = xtx @ meat @ xtx * G / (G - 1)
    return [(beta[i], np.sqrt(max(V[i, i], 0))) for i in range(len(xs))], len(d)


def analyse(u, missing):
    import step2d_development as s2d
    pd.set_option("display.width", 200)
    print("\n" + "=" * 96 + "\nA. UPDATES DECLARED TO THE FIA (performance / circuit-specific, per team, whole season)\n" + "=" * 96)
    tot = u.groupby("team")[["performance", "circuit"]].sum().astype(int).sort_values("performance", ascending=False)
    tot["events_with_perf_update"] = u[u["performance"] > 0].groupby("team")["round"].nunique()
    print(tot.fillna(0).astype(int).to_string())
    found = u.groupby("round")["team"].nunique()
    short = found[found < 11]
    if len(short):
        print(f"Rounds where fewer than 11 teams were read: {dict(short)} - check with --show <round>")

    print("\n(loading the pace panel from Step 2d...)")
    panel = s2d.load_panel()
    p = panel[["round", "team", "pace_gap_%", "race_pace_%"]].merge(
        u[["round", "team", "performance", "circuit"]], on=["round", "team"], how="left")
    p = p[~p["round"].isin(missing)]
    p[["performance", "circuit"]] = p[["performance", "circuit"]].fillna(0)
    p = p.sort_values(["team", "round"])
    # updates introduced so far (including this event) - a lasting effect shows up from that event on
    p["perf_so_far"] = p.groupby("team")["performance"].cumsum()
    p["circ_so_far"] = p.groupby("team")["circuit"].cumsum()

    print("\n" + "=" * 96 + "\nB. LASTING PACE CHANGE PER UPDATE (all teams; negative = faster)\n" + "=" * 96)
    rows = []
    for y, what in [("pace_gap_%", "qualifying pace %"), ("race_pace_%", "race pace %")]:
        for trends in (False, True):
            res, n = twfe(p, y, ["perf_so_far", "circ_so_far"], trends)
            for (b, se), name in zip(res, ["performance update", "circuit-specific update"]):
                rows.append({"outcome": what, "per": name, "team_trends": trends, "effect_%": b, "se": se,
                             "t": b / se if se > 0 else np.nan, "team_rounds": n})
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    print("A real upgrade effect: performance updates negative (faster), |t| > 2, and still there with team trends;")
    print("circuit-specific updates near zero (they only suit one track). Only 11 teams -> SEs are rough.")

    # the one-event effect of circuit-specific parts: faster AT that track?
    res2, _ = twfe(p, "pace_gap_%", ["circuit"])
    print(f"\nCircuit-specific update at THIS event, qualifying pace: {res2[0][0]:+.3f}% per update "
          f"(t {res2[0][0] / res2[0][1]:.1f}) - a track-specific part should help at that track.")
    p.to_csv(SEASON_DIR / "upgrades_pace_panel.csv", index=False)


def show(rnd):
    path = PDF_DIR / f"{rnd:02d}_upgrades.pdf"
    d, text = parse_pdf(path)
    print(d.to_string(index=False))
    print("\n--- first 3000 characters of the document text ---\n" + text[:3000])


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="FIA car presentation submissions vs pace.")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--show", type=int, default=None, help="print what was parsed for one round")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()
    if args.show:
        show(args.show)
        return
    events = season_events()
    if not args.no_download:
        download(args.year, events)
    if args.download_only:
        return
    u, missing = build_panel(events)
    analyse(u, missing)


if __name__ == "__main__":
    main()
