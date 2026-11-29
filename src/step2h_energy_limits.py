"""
F1 Energy Strategy - Step 2h: The FIA's per-track energy limits
================================================================
The 2026 rules set a maximum energy recharge per lap (8.5 MJ by regulation), but the FIA moves it per
track - in qualifying from 5 MJ (Monza) to 9 MJ (Monaco, Hungary, Singapore) - and at Monaco and
Singapore it also used a different MGU-K map ("Rev 1": full power only to 200 km/h).
The values are in reference/fia_energy_limits_2026.csv (sources in the file).

Questions:
  A. Do our telemetry-based energy numbers follow the FIA limit? Energy deployed on a qualifying lap =
     energy recharged during the lap + what the battery gives up (at most 4 MJ usable). So more allowed
     recharge should mean more energy deployed - roughly 1 MJ more per 1 MJ of limit if teams use it all.
     This is an independent check of Step 2's energy estimates.
  B. Did lower limits cut super-clipping (the FIA's stated goal) and change lift-and-coast?
  C. (--check-pdfs) Download each event's FIA "Power Unit Information" document and check which MGU-K
     map it names (Base or Rev 1) against the reference table.

Run (after Step 2c; Step 2e for wet sessions):
    python src/step2h_energy_limits.py
    python src/step2h_energy_limits.py --check-pdfs
"""

import argparse
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import step2_power_model as s2

ROOT = Path(__file__).resolve().parents[1]
SEASON_DIR = ROOT / "outputs" / "season"
PDF_DIR = ROOT / "data" / "fia_pu_info"
USABLE_BATTERY_MJ = 4.0
METRICS = {"electric_mj_mid": "electrical energy deployed per lap (MJ)",
           "super_clip_robust": "super-clipping zones per lap",
           "clipping_%": "clipping (% of lap)",
           "lift_coast_%": "lift-and-coast (% of lap)"}


def track_table():
    q = pd.concat([pd.read_csv(f) for f in sorted(SEASON_DIR.glob("[0-9][0-9]_Q_laps.csv"))], ignore_index=True)
    cbr = SEASON_DIR / "conditions_by_round.csv"
    wet = set(pd.read_csv(cbr).query("wet_quali")["round"]) if cbr.exists() else set()
    q = q[~q["round"].isin(wet)]
    # each driver's best lap = the lap run with the energy plan the team wanted
    best = q.loc[q.groupby(["round", "driver"])["lap_time_s"].idxmin()]
    cols = [m for m in METRICS if m in best]
    t = best.groupby(["round", "event"])[cols].mean().reset_index()
    lim = t["event"].apply(s2.event_limits)
    t["quali_limit_mj"] = [l["quali_mj"] for l in lim]
    t["map"] = [l["map"] for l in lim]
    t["after_miami_rules"] = t["round"] >= 4
    return t, sorted(wet)


def fit(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 5 or x.std() == 0 or y.std() == 0:
        return None
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    se = np.sqrt((resid ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
    return {"slope": b, "intercept": a, "se": se, "t": b / se, "r": np.corrcoef(x, y)[0, 1], "tracks": len(x)}


def analyse():
    t, wet = track_table()
    pd.set_option("display.width", 200)
    print("=" * 96 + "\nPER-TRACK QUALIFYING LIMIT AND WHAT THE CARS DID (team average of each driver's best lap)\n" + "=" * 96)
    show = ["round", "event", "quali_limit_mj", "map"] + [m for m in METRICS if m in t]
    print(t[show].round(2).to_string(index=False))
    if wet:
        print(f"(wet qualifying left out: rounds {wet})")
    d = t.dropna(subset=["quali_limit_mj"])

    print("\n" + "=" * 96 + "\nA. DOES DEPLOYED ENERGY FOLLOW THE ALLOWED RECHARGE?\n" + "=" * 96)
    if "electric_mj_mid" in d:
        r = fit(d["quali_limit_mj"].to_numpy(float), d["electric_mj_mid"].to_numpy(float))
        if r:
            print(f"energy deployed = {r['intercept']:.2f} + {r['slope']:.2f} x limit   (t {r['t']:.1f}, r {r['r']:+.2f}, "
                  f"{r['tracks']} tracks)")
            print("  Physics: deployed = recharged + battery given up (0-4 MJ). Slope near 1 = teams use the full")
            print("  allowance and our energy estimate scales correctly; much below 1 = the estimate misses energy or")
            print("  teams can't harvest the full limit at those tracks.")
            share = ((d["electric_mj_mid"] >= d["quali_limit_mj"] - 1)).mean()
            print(f"  Tracks where the estimate reaches at least (limit - 1 MJ): {share:.0%}. The speed trace only shows")
            print("  deployment where it adds speed above engine-only power; where the car is grip-limited (slow")
            print("  corner exits) the electric share is invisible - and high-limit tracks are exactly the slow ones.")
        over = d[d["electric_mj_mid"] > d["quali_limit_mj"] + USABLE_BATTERY_MJ]
        print(f"  Tracks where our estimate exceeds limit + 4 MJ battery (physically impossible): "
              f"{', '.join(over['event']) if len(over) else 'none'}")

    print("\n" + "=" * 96 + "\nB. DID LOWER LIMITS CHANGE HOW CARS DRIVE? (across tracks)\n" + "=" * 96)
    rows = []
    for m, what in METRICS.items():
        if m in d and m != "electric_mj_mid":
            r = fit(d["quali_limit_mj"].to_numpy(float), d[m].to_numpy(float))
            if r:
                rows.append({"metric": what, "change_per_1MJ_of_limit": r["slope"], "t": r["t"], "r": r["r"],
                             "tracks": r["tracks"]})
    if rows:
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        print("Across tracks the limit is mixed up with layout (the FIA sets LOW limits where harvesting would be")
        print("extreme, e.g. Monza 5 MJ), so read these as patterns, not causes.")
    t.to_csv(SEASON_DIR / "energy_limits_by_track.csv", index=False)


# ----------------------------------------------------------------------------- FIA documents (optional)
def recharge_row(pdf):
    """The five MJ values in the 'Maximum Recharge per lap' table, left to right (empty if not found)."""
    for page in pdf.pages:
        words = page.extract_words()
        head = [w for w in words if w["text"] == "Recharge"]
        if not head:
            continue
        y = head[0]["top"]
        nums = [w for w in words if y < w["top"] < y + 120 and re.fullmatch(r"\d{1,2}\.\d", w["text"])]
        rows = {}
        for w in nums:
            rows.setdefault(round(w["top"] / 3), []).append(w)
        for key in sorted(rows):
            if len(rows[key]) >= 4:
                return [float(w["text"]) for w in sorted(rows[key], key=lambda w: w["x0"])]
    return []


def check_pdfs(year):
    import requests
    import pdfplumber
    from step2g_pu_elements import candidate_urls
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    events = {}
    for f in sorted(SEASON_DIR.glob("[0-9][0-9]_Q_laps.csv")):
        d = pd.read_csv(f, usecols=["round", "event"], nrows=1)
        events[int(d["round"].iloc[0])] = d["event"].iloc[0]
    rows = []
    for rnd, name in sorted(events.items()):
        path = PDF_DIR / f"{rnd:02d}_pu_info.pdf"
        if not path.exists():
            for url in candidate_urls(year, name):
                url = url.replace("pu_elements_used_per_driver_up_to_now", "power_unit_information")
                try:
                    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0 (research project)"})
                    if r.status_code == 200 and r.content[:4] == b"%PDF":
                        path.write_bytes(r.content)
                        break
                except Exception:
                    pass
                time.sleep(1.0)
        if not path.exists():
            rows.append({"round": rnd, "event": name, "pdf": "not found"})
            continue
        with pdfplumber.open(path) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
            vals = recharge_row(pdf)
        maps = sorted(set(re.findall(r"(Base|Rev\s*\d)\s*-\s*Standard", text)))
        lim = s2.event_limits(name)
        pdf_map = "rev1" if any(m.replace(" ", "").lower() == "rev1" for m in maps) else ("standard" if maps else "?")
        # column order in the table: Race (overtake not active) | Race (overtake active) | Qualifying |
        # Free practice | Out laps (checked by word positions on the Australia, Monaco and Austin documents)
        q_pdf = vals[2] if len(vals) >= 5 else np.nan
        r_pdf = vals[0] if len(vals) >= 5 else np.nan
        rows.append({"round": rnd, "event": name, "pdf_map": ", ".join(maps) or "?", "reference_map": lim["map"],
                     "quali_MJ_pdf": q_pdf, "quali_MJ_reference": lim["quali_mj"],
                     "race_MJ_pdf": r_pdf, "race_MJ_reference": lim["race_mj"],
                     "agree": (pdf_map in ("?", lim["map"])) and (np.isnan(q_pdf) or q_pdf == lim["quali_mj"])})
    out = pd.DataFrame(rows)
    print("\n" + "=" * 96 + "\nC. FIA 'POWER UNIT INFORMATION' DOCUMENTS vs THE REFERENCE TABLE\n" + "=" * 96)
    print(out.to_string(index=False))
    bad = out[out["agree"] == False] if "agree" in out else out.iloc[0:0]
    if len(bad):
        print(f"\nDisagreements: {', '.join(bad['event'])} - update reference/fia_energy_limits_2026.csv (map change:")
        print("also re-run Step 2c for those rounds with --refresh).")


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="FIA per-track energy limits vs observed energy use.")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--check-pdfs", action="store_true", help="download the FIA PU information documents and check maps")
    args = ap.parse_args()
    analyse()
    if args.check_pdfs:
        check_pdfs(args.year)


if __name__ == "__main__":
    main()
