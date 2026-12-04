"""
F1 Energy Strategy - Step 2j: Energy estimate calibrated to the FIA's per-track limits
======================================================================================
The speed-trace energy estimate (Steps 2-2c) does not follow the FIA's per-track recharge limits
(Step 2h). Public telemetry has no battery channel, so the estimate depends on assumed car numbers
(engine power, drag, mass) and small errors there add up to MJ over a lap.

This step turns the FIA limit into INPUT instead of a test:

  Qualifying lap, battery starts full:  energy deployed  =  allowed recharge (FIA)  +  battery used (<= 4 MJ)

For every event ONE correction is chosen so that the field's median best-lap deployment hits that
number. Three candidate corrections ("knobs") are tried, each with a physical meaning:
  mass   effective mass factor: rotating parts (wheels, engine, MGU-K) make the car harder to accelerate
         than its weight says - really about 1.03-1.15. The 4 Hz speed smoothing adds ~0.1 on top (synthetic
         test: true 1.12 -> fitted 1.21), so plausible here: 1.00-1.30.
  ice    engine (ICE) power: everything above it at full throttle is counted as electric. Plausible:
         330-420 kW at the crank.
  scale  no physics - multiply the deployed energy so the total fits. Always "works"; tells you nothing.

Because the totals are fitted, they can't validate the model any more. The checks move elsewhere:
  A. Is the needed correction PLAUSIBLE and STABLE across tracks? A real effect (rotating mass, engine
     power) should be about the same everywhere - and engine power should drop at Mexico's altitude.
  B. OUT OF SAMPLE - the race: the correction is fitted on qualifying only. In the race the battery must
     last, so energy deployed per lap ~ the RACE recharge limit, which the FIA sets differently from
     the quali limit (Monza 5 -> 7 MJ, Austria 6 -> 8, Monaco 9 -> 8.5). If the calibrated model is right,
     race energy follows the race limit without being told it.
  C. Braking check: what's not harvested at full throttle or while coasting must come from braking,
     and the MGU-K can harvest at most 350 kW - so braking time x 350 kW is a hard ceiling.

With the totals fixed, the useful outputs are WHERE energy is spent (speed bands) and WHAT IT COSTS
to collect (harvest at full throttle = super clipping, and while lifting = lift-and-coast, both cost
lap time; braking harvest is free).

Run (needs the FastF1 cache from Step 2c; ~1-2 minutes per event, resumable):
    python src/step2j_energy_calibrated.py --cache-dir C:\\f1cache
    python src/step2j_energy_calibrated.py --analyse-only                  # re-run the analysis
    python src/step2j_energy_calibrated.py --analyse-only --knob ice       # budgets with another knob
    python src/step2j_energy_calibrated.py --battery-mj 3                  # assume 3 MJ battery use in quali
    python src/step2j_energy_calibrated.py --self-test                     # synthetic check, no data needed

Outputs (outputs/energy/):
    NN_energy_Q.csv   each driver's best quali lap: energy flows for every knob
    NN_energy_R.csv   sampled green-flag race laps: the same
    NN_calibration.csv, calibration_by_round.csv, team_harvest_cost.csv
"""

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import step2_power_model as s2
from step1_energy_fingerprint import CACHE_DIR, OUT_DIR, label_energy_modes

ENERGY_DIR = OUT_DIR / "energy"
PU_FILE = Path(__file__).resolve().parents[1] / "reference" / "pu_manufacturers_2026.csv"
SEASON_DIR = OUT_DIR / "season"

# same assumptions as Step 2c
BASE_MASS_KG = 768
QUALI_FUEL_KG = 10
FUEL_START_KG = 70
FUEL_END_KG = 2
FIT_SPEED_FLOOR = 250
FIT_SPEED_QUANTILE = 0.85
QUICK = 1.07

BATTERY_MJ = 4.0              # usable battery (state-of-charge window) - qualifying starts full
MGUK_HARVEST_KW = 350         # MGU-K maximum harvest power
SPEED_BANDS = [0, 200, 280, 400]
BAND_NAMES = ["<200", "200-280", ">280"]
RACE_LAPS_PER_DRIVER = 8
BAD_BRAKE_RATIO = 1.75        # race braking time per lap this many times quali's = broken race telemetry

KNOBS = {   # name: (grid, plausible range, what it is)
    "mass": (np.round(np.arange(0.80, 3.001, 0.01), 3), (1.00, 1.30), "effective mass factor"),
    "ice": (np.arange(100.0, 450.1, 2.5), (330.0, 420.0), "ICE power, kW at the crank"),
    "scale": (None, (None, None), "energy multiplier (no physics)"),
}
DEFAULT = {"mass": 1.0, "ice": float(s2.ICE_NOMINAL_KW), "scale": 1.0}


# ----------------------------------------------------------------------------- physics
def top_samples(dfs):
    """Stable full-throttle samples on the fastest part of the lap(s) - where drag is fitted (as Step 2c)."""
    parts = []
    for df in dfs:
        full = df["mode"].eq("full_deploy").astype(int)
        stable = full.rolling(2 * s2.EDGE_TRIM + 1, center=True, min_periods=1).min().eq(1)
        parts.append(df.loc[stable, ["Speed", "accel"]])
    s = pd.concat(parts) if parts else pd.DataFrame(columns=["Speed", "accel"])
    if len(s) < 10:
        return None
    fit_min = max(FIT_SPEED_FLOOR, float(s["Speed"].quantile(FIT_SPEED_QUANTILE)))
    top = s[s["Speed"] >= fit_min]
    if len(top) < 8:
        return None
    return {"speed": top["Speed"].to_numpy(float), "v": top["Speed"].to_numpy(float) / 3.6,
            "a": top["accel"].to_numpy(float), "cap_kw": s2.deployment_cap_kw(top["Speed"]), "fit_min": fit_min}


def fit_k(top, mass, mu=1.0, ice_kw=None):
    """Drag factor k assuming the car delivers engine + the rules' MGU-K cap on the fastest straights
    (Step 2c's upper bound), for a given effective mass factor and engine power."""
    ice_kw = s2.ICE_NOMINAL_KW if ice_kw is None else ice_kw
    v = top["v"]
    y = mu * mass * top["a"] * v + s2.CRR * mass * s2.G * v
    allowed = (ice_kw + top["cap_kw"]) * 1000 * s2.DRIVETRAIN_EFF
    k = float(np.median((allowed - y) / v ** 3))
    return k if k > 0 else np.nan


def prepare(df):
    """Arrays the energy calculation needs, computed once per lap."""
    dt = df["t"].diff().fillna(0).clip(lower=0, upper=1.0).to_numpy(float)
    return {"v": df["Speed"].to_numpy(float) / 3.6, "a": df["accel"].to_numpy(float), "dt": dt,
            "speed": df["Speed"].to_numpy(float), "full": (df["Throttle"] >= 98).to_numpy(),
            "coast": df["mode"].eq("lift_coast").to_numpy(), "brake": df["Brake"].to_numpy(bool),
            "cap_kw": s2.deployment_cap_kw(df["Speed"]),
            "band": np.digitize(df["Speed"].to_numpy(float), SPEED_BANDS[1:-1])}


def flows(p, k, mass, mu=1.0, ice_kw=None, scale=1.0):
    """Energy flows over one lap (MJ). Deployment and harvest are MGU-K mechanical energy."""
    ice_kw = s2.ICE_NOMINAL_KW if ice_kw is None else ice_kw
    v = p["v"]
    pw = v * (mu * mass * p["a"] + k * v ** 2 + s2.CRR * mass * s2.G) / 1000          # wheel power, kW
    pw = pd.Series(pw).rolling(5, center=True, min_periods=1).median().to_numpy()
    ice_w = ice_kw * s2.DRIVETRAIN_EFF
    dep = np.where(p["full"], np.clip(pw - ice_w, 0, None), 0) / s2.DRIVETRAIN_EFF * scale
    sc = np.where(p["full"] & (pw < ice_w - s2.SUPERCLIP_MARGIN_KW), ice_w - pw, 0) * s2.DRIVETRAIN_EFF
    lc = np.where(p["coast"], np.clip(-pw, 0, None), 0) * s2.DRIVETRAIN_EFF
    dt = p["dt"]
    out = {"deploy_mj": (dep * dt).sum() / 1000,
           "harvest_superclip_mj": (sc * dt).sum() / 1000,
           "harvest_coast_mj": (lc * dt).sum() / 1000}
    for i, name in enumerate(BAND_NAMES):
        out[f"deploy_{name}_mj"] = (dep * dt)[p["band"] == i].sum() / 1000
    return out


def lap_limits(p):
    """Rule ceilings from the speed trace alone: most the MGU-K could deploy (rules' cap at every
    full-throttle moment) and most it could harvest under braking (350 kW x braking time)."""
    dt = p["dt"]
    return {"max_deploy_rules_mj": (np.where(p["full"], p["cap_kw"], 0) * dt).sum() / 1000,
            "brake_time_s": dt[p["brake"]].sum(),
            "max_brake_harvest_mj": MGUK_HARVEST_KW * dt[p["brake"]].sum() / 1000}


def knob_args(knob, value, ice_factor=1.0):
    """Model settings for a knob value. ice_factor = this car's engine relative to the benchmark engine
    (FIA ADUO bands, see pu_table); the ice knob sets the BENCHMARK engine's power."""
    ice = value if knob == "ice" else float(s2.ICE_NOMINAL_KW)
    return {"mu": value if knob == "mass" else 1.0,
            "ice_kw": ice * ice_factor,
            "scale": value if knob == "scale" else 1.0}


def fit_args(kw):
    return {"mu": kw["mu"], "ice_kw": kw["ice_kw"]}


# ----------------------------------------------------------------------------- engine power per manufacturer
def pu_table(same_ice=False):
    """team -> (manufacturer, engine power relative to the benchmark). From the FIA's ADUO assessment
    (combustion engine only; bands, the exact index is not published) - reference/pu_manufacturers_2026.csv."""
    if same_ice or not PU_FILE.exists():
        return {}
    ref = pd.read_csv(PU_FILE)
    return {r["team"]: (r["manufacturer"], 1 - r["ice_gap_pct"] / 100) for _, r in ref.iterrows()}


def pu_of(team, table):
    return table.get(team, ("unknown", 1.0))


def calibrate(best, target):
    """best: {driver: (prepared best lap, top samples, mass, engine factor)}. For each knob, the value at
    which the field's median deployment equals target. Returns {knob: (value, reached?)} and drag per driver."""
    res, drags = {}, {}
    for knob, (grid, _, _) in KNOBS.items():
        if knob == "scale":
            base = []
            for p, top, m, f in best.values():
                kw = knob_args("mass", 1.0, f)
                base.append(flows(p, fit_k(top, m, **fit_args(kw)), m, **kw)["deploy_mj"])
            med = float(np.nanmedian(base))
            val = target / med if med > 0 else np.nan
            res[knob] = (val, np.isfinite(val))
            drags[knob] = {d: fit_k(top, m, **fit_args(knob_args(knob, val, f))) for d, (p, top, m, f) in best.items()}
            continue
        curve = []
        for g in grid:
            e = []
            for p, top, m, f in best.values():
                kw = knob_args(knob, g, f)
                e.append(flows(p, fit_k(top, m, **fit_args(kw)), m, **kw)["deploy_mj"])
            curve.append(np.nanmedian(e))
        curve = np.asarray(curve, float)
        ok = np.isfinite(curve)
        g, c = grid[ok], curve[ok]
        if len(c) < 2 or not (c.min() <= target <= c.max()):
            val = g[np.argmin(np.abs(c - target))] if len(c) else np.nan
            res[knob] = (float(val), False)
        else:
            order = np.argsort(c)
            res[knob] = (float(np.interp(target, c[order], g[order])), True)
        drags[knob] = {d: fit_k(top, m, **fit_args(knob_args(knob, res[knob][0], f)))
                       for d, (p, top, m, f) in best.items()}
    return res, drags


def lap_row(p, k_by_knob, cal, mass, ice_factor=1.0):
    row = lap_limits(p)
    for knob in KNOBS:
        kk = k_by_knob.get(knob, np.nan)
        if not np.isfinite(kk):
            continue
        fl = flows(p, kk, mass, **knob_args(knob, cal[knob][0], ice_factor))
        row.update({f"{n}_{knob}": round(v, 3) for n, v in fl.items()})
    base_k = k_by_knob.get("base", np.nan)
    if np.isfinite(base_k):
        row["deploy_mj_uncalibrated"] = round(flows(p, base_k, mass, **knob_args("mass", 1.0, ice_factor))["deploy_mj"], 3)
    return row


# ----------------------------------------------------------------------------- per event (FastF1)
def setup_cache(cache_dir):
    import fastf1
    path = Path(cache_dir or os.environ.get("F1_CACHE_DIR") or CACHE_DIR)
    path.mkdir(parents=True, exist_ok=True)
    try:
        fastf1.Cache.configure(cache_dir=str(path))
    except (AttributeError, TypeError):
        fastf1.Cache.enable_cache(str(path))


def completed_rounds():
    return sorted(int(f.name[:2]) for f in SEASON_DIR.glob("[0-9][0-9]_Q_laps.csv"))


def wet_quali_rounds():
    f = SEASON_DIR / "conditions_by_round.csv"
    return set(pd.read_csv(f).query("wet_quali")["round"]) if f.exists() else set()


def load(year, rnd, kind):
    import fastf1
    s = fastf1.get_session(year, rnd, kind)
    s.load(laps=True, telemetry=True, weather=False, messages=False)
    return s


def process_event(year, rnd, battery_mj, race_laps, refresh, pus):
    f_q, f_r, f_c = (ENERGY_DIR / f"{rnd:02d}_{t}.csv" for t in ("energy_Q", "energy_R", "calibration"))
    if not refresh and f_q.exists() and f_r.exists() and f_c.exists():
        print(f"Round {rnd:2d}: already done (use --refresh to redo)")
        return
    q = load(year, rnd, "Q")
    name = q.event["EventName"]
    lim = s2.event_limits(name)
    s2.set_deployment_map(lim["map"])
    if lim["quali_mj"] is None:
        print(f"Round {rnd:2d} {name}: no quali limit in the reference table - skipped")
        return
    mass_q = BASE_MASS_KG + QUALI_FUEL_KG
    quick = q.laps.pick_quicklaps(QUICK)
    best, team_of = {}, {}
    for driver in sorted(quick["Driver"].unique()):
        laps = quick.pick_drivers(driver)
        dfs = []
        for _, lap in laps.iterlaps():
            try:
                dfs.append((lap, label_energy_modes(lap.get_car_data().add_distance())))
            except Exception:
                continue
        if not dfs:
            continue
        top = top_samples([d for _, d in dfs])
        if top is None:
            continue
        lap, df = min(dfs, key=lambda x: x[0]["LapTime"])
        team = lap.get("Team", "")
        best[driver] = (prepare(df), top, mass_q, pu_of(team, pus)[1])
        team_of[driver] = (team, lap["LapTime"].total_seconds())
    if len(best) < 5:
        print(f"Round {rnd:2d} {name}: too few drivers with usable laps - skipped")
        return
    ceiling = float(np.median([lap_limits(b[0])["max_deploy_rules_mj"] for b in best.values()]))
    target = min(lim["quali_mj"] + battery_mj, ceiling)
    cal, drags = calibrate(best, target)

    q_rows = []
    for d, (p, top, m, f) in best.items():
        ks = {kn: drags[kn][d] for kn in KNOBS}
        ks["base"] = fit_k(top, m, **fit_args(knob_args("mass", 1.0, f)))
        q_rows.append({"round": rnd, "event": name, "driver": d, "team": team_of[d][0],
                       "pu": pu_of(team_of[d][0], pus)[0], "ice_factor": f,
                       "lap_time_s": team_of[d][1], **lap_row(p, ks, cal, m, f)})
    pd.DataFrame(q_rows).to_csv(f_q, index=False)

    r_rows = []
    try:
        r = load(year, rnd, "R")
        total = int(r.laps["LapNumber"].max())
        laps = r.laps.pick_wo_box().pick_track_status("1").pick_quicklaps(QUICK)
        laps = laps[(laps["LapNumber"] > 1) & laps["Driver"].isin(list(best))]
        for driver, g in laps.groupby("Driver"):
            g = g.sort_values("LapNumber")
            pick = g.iloc[np.unique(np.linspace(0, len(g) - 1, min(race_laps, len(g))).round().astype(int))]
            _, top, _, f = best[driver]
            for _, lap in pick.iterrows():
                fuel = FUEL_START_KG - (FUEL_START_KG - FUEL_END_KG) * (lap["LapNumber"] - 1) / max(total - 1, 1)
                m = BASE_MASS_KG + fuel
                try:
                    tel = r.laps.loc[[lap.name]].iloc[0].get_car_data().add_distance()
                    p = prepare(label_energy_modes(tel))
                except Exception:
                    continue
                # drag from qualifying (parc ferme), refitted for the race mass with the same knob value
                ks = {kn: fit_k(top, m, **fit_args(knob_args(kn, cal[kn][0], f))) for kn in KNOBS}
                ks["base"] = fit_k(top, m, **fit_args(knob_args("mass", 1.0, f)))
                r_rows.append({"round": rnd, "event": name, "driver": driver, "team": lap.get("Team", ""),
                               "pu": pu_of(lap.get("Team", ""), pus)[0], "ice_factor": f,
                               "lap_number": int(lap["LapNumber"]), "lap_time_s": lap["LapTime"].total_seconds(),
                               "fuel_kg": round(fuel, 1), **lap_row(p, ks, cal, m, f)})
    except Exception as err:
        print(f"Round {rnd:2d} {name}: race not processed ({err})")
    pd.DataFrame(r_rows).to_csv(f_r, index=False)

    crow = {"round": rnd, "event": name, "map": lim["map"], "quali_limit_mj": lim["quali_mj"],
            "race_limit_mj": lim["race_mj"], "battery_mj": battery_mj, "max_deploy_rules_mj": round(ceiling, 2),
            "target_mj": round(target, 2),
            "deploy_uncalibrated_mj": round(float(np.median([r["deploy_mj_uncalibrated"] for r in q_rows
                                                             if "deploy_mj_uncalibrated" in r])), 3)}
    for kn, (val, reached) in cal.items():
        crow[f"{kn}_value"], crow[f"{kn}_reached"] = round(val, 4), bool(reached)
    pd.DataFrame([crow]).to_csv(f_c, index=False)
    print(f"Round {rnd:2d} {name}: target {target:.1f} MJ; needed mass factor {cal['mass'][0]:.2f}, "
          f"ICE {cal['ice'][0]:.0f} kW, scale x{cal['scale'][0]:.2f}; {len(r_rows)} race laps")


# ----------------------------------------------------------------------------- analysis
def tline(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x, float)[m], np.asarray(y, float)[m]
    if len(x) < 4 or x.std() == 0:
        return None
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    se = np.sqrt((res ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
    return {"slope": b, "intercept": a, "se": se, "t_vs_1": (b - 1) / se, "n": len(x)}


def bad_race_telemetry(q, r):
    """Rounds whose race car data is implausible: median braking time per lap far above qualifying's
    (Hungary 2026: 41 s vs 18.5 s, and almost no power above engine level - a channel fault)."""
    if r.empty:
        return {}
    bq = q.groupby("round")["brake_time_s"].median()
    br = r.groupby("round")["brake_time_s"].median()
    ratio = (br / bq.reindex(br.index)).dropna()
    return {int(k): f"{br[k]:.0f} s vs {bq[k]:.0f} s" for k, v in ratio.items() if v > BAD_BRAKE_RATIO}


def analyse(knob):
    files = sorted(ENERGY_DIR.glob("[0-9][0-9]_calibration.csv"))
    if not files:
        raise SystemExit("No calibrated events yet - run without --analyse-only first.")
    cal = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    q = pd.concat([pd.read_csv(f) for f in sorted(ENERGY_DIR.glob("[0-9][0-9]_energy_Q.csv"))], ignore_index=True)
    rfiles = [f for f in sorted(ENERGY_DIR.glob("[0-9][0-9]_energy_R.csv")) if f.stat().st_size > 5]
    r = pd.concat([pd.read_csv(f) for f in rfiles], ignore_index=True) if rfiles else pd.DataFrame()
    ref = pd.read_csv(s2.LIMITS_FILE)
    forecast = {e for e in cal["event"] if any(k in e.lower() for k in
                ref.loc[ref["source"].str.contains("forecast", case=False, na=False), "event_key"])}
    bad = bad_race_telemetry(q, r)
    if bad:
        print(f"Race telemetry looks broken (braking time per lap > {BAD_BRAKE_RATIO}x qualifying) - races left out "
              f"of B: {', '.join(f'round {k} ({v})' for k, v in bad.items())}")
        r = r[~r["round"].isin(bad)]
    rho = pd.read_csv(SEASON_DIR / "conditions_by_round.csv")[["round", "rho"]] \
        if (SEASON_DIR / "conditions_by_round.csv").exists() else None
    pd.set_option("display.width", 220)

    print("=" * 100 + "\nA. WHAT CORRECTION DOES EACH TRACK NEED?  (fitted on qualifying best laps)\n" + "=" * 100)
    print("target = quali limit + battery (capped at what the MGU-K could deploy on that speed trace)")
    show = ["round", "event", "quali_limit_mj", "target_mj", "max_deploy_rules_mj", "deploy_uncalibrated_mj",
            "mass_value", "ice_value", "scale_value"]
    print(cal[show].round(2).to_string(index=False))
    if forecast:
        print(f"(forecast limits, left out of the summaries: {', '.join(sorted(forecast))})")
    c = cal[~cal["event"].isin(forecast)]
    rows = []
    for kn, (_, (lo, hi), what) in KNOBS.items():
        v = c[f"{kn}_value"]
        reached = c[f"{kn}_reached"].astype(bool)
        plaus = reached & v.between(lo, hi) if lo is not None else reached
        rows.append({"knob": kn, "what": what, "median": v.median(), "spread_(IQR)": v.quantile(.75) - v.quantile(.25),
                     "cv_%": v.std() / v.mean() * 100, "reached_target": f"{reached.sum()}/{len(c)}",
                     "plausible_range": f"{lo}-{hi}" if lo is not None else "-",
                     "tracks_plausible": f"{plaus.sum()}/{len(c)}"})
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    print("A real physical effect should need about the SAME value everywhere (small spread) and inside")
    print("its plausible range. A knob that needs very different values per track is soaking up track-")
    print("specific model error, not measuring the car.")
    if rho is not None:
        d = c.merge(rho, on="round")
        mex = d[d["event"].str.contains("Mexico")]
        if len(mex):
            others = d.loc[~d.index.isin(mex.index), "ice_value"].median()
            print(f"Altitude check (ice knob): Mexico (air density {mex['rho'].iloc[0]:.2f}) needs "
                  f"{mex['ice_value'].iloc[0]:.0f} kW vs {others:.0f} kW median elsewhere - thin air should mean LESS.")

    print("\n" + "=" * 100 + "\nB. OUT OF SAMPLE: DOES RACE ENERGY FOLLOW THE RACE LIMIT?  (race never used in fitting)\n" + "=" * 100)
    if r.empty:
        print("No race laps processed.")
    else:
        rr = r[~r["event"].isin(forecast)]
        med = rr.groupby(["round", "event"]).median(numeric_only=True).reset_index().merge(
            c[["round", "quali_limit_mj", "race_limit_mj", "target_mj"]], on="round")
        qmed = q.groupby("round").median(numeric_only=True)
        rows = []
        for kn in ["uncalibrated"] + list(KNOBS):
            col = "deploy_mj_uncalibrated" if kn == "uncalibrated" else f"deploy_mj_{kn}"
            if col not in med:
                continue
            x, y = med["race_limit_mj"], med[col]
            fit = tline(x, y)
            dq = med.set_index("round")[col] - qmed.reindex(med["round"])[col].to_numpy()
            dl = med.set_index("round")["race_limit_mj"] - med.set_index("round")["quali_limit_mj"]
            fit2 = tline(dl, dq)
            rows.append({"model": kn, "race_E_minus_limit_MJ": float((y - x).median()),
                         "slope_on_race_limit": fit["slope"] if fit else np.nan,
                         "slope_t_vs_1": fit["t_vs_1"] if fit else np.nan,
                         "slope_(raceE-qualiE)_on_(limitR-limitQ)": fit2["slope"] if fit2 else np.nan,
                         "t_vs_1_(change)": fit2["t_vs_1"] if fit2 else np.nan, "tracks": fit["n"] if fit else 0})
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        print("If the calibration is right: race energy ~ race limit (difference ~0) and the race-minus-quali")
        print("change in energy follows the change in limit one for one (slope ~1, |t_vs_1| < 2). The quali-")
        print("to-race slope is the sharper test: track layout cancels out because it's the same track.")
        print("Caveat: teams may not harvest the full limit every race lap (managing, traffic).")
        per = med[["round", "event", "quali_limit_mj", "race_limit_mj", "deploy_mj_uncalibrated"]
                  + [f"deploy_mj_{k}" for k in KNOBS if f"deploy_mj_{k}" in med]]
        print("\nPer track (median race lap):")
        print(per.round(2).to_string(index=False))

    print("\n" + "=" * 100 + f"\nC. ENERGY BUDGET OF A QUALIFYING LAP  (knob: {knob})\n" + "=" * 100)
    sc, lc = f"harvest_superclip_mj_{knob}", f"harvest_coast_mj_{knob}"
    b = q.groupby(["round", "event"]).median(numeric_only=True).reset_index().merge(
        c[["round", "quali_limit_mj"]], on="round")
    b["harvest_brake_implied_mj"] = b["quali_limit_mj"] - b[sc] - b[lc]
    b["brake_ok"] = b["harvest_brake_implied_mj"] <= b["max_brake_harvest_mj"]
    cols = ["round", "event", "quali_limit_mj", f"deploy_mj_{knob}", sc, lc, "harvest_brake_implied_mj",
            "brake_time_s", "max_brake_harvest_mj", "brake_ok"]
    print(b[cols].round(2).to_string(index=False))
    print(f"Braking harvest fits under the 350 kW ceiling at {b['brake_ok'].sum()}/{len(b)} tracks. Where it")
    print("doesn't, the car MUST have harvested more elsewhere than the model sees - at full throttle, while")
    print("coasting, or at part throttle in corners (not counted here).")

    print("\n" + "=" * 100 + f"\nD. WHERE THE ENERGY IS SPENT  (share of deployment by speed, knob: {knob})\n" + "=" * 100)
    band = [f"deploy_{n}_mj_{knob}" for n in BAND_NAMES]
    sh = b[["round", "event"] + band].copy()
    tot = sh[band].sum(axis=1)
    for col, n in zip(band, BAND_NAMES):
        sh[f"{n} km/h %"] = sh[col] / tot * 100
    print(sh[["round", "event"] + [f"{n} km/h %" for n in BAND_NAMES]].round(1).to_string(index=False))

    print("\n" + "=" * 100 + f"\nE. WHAT IT COSTS TEAMS TO COLLECT ENERGY  (qualifying best laps, knob: {knob})\n" + "=" * 100)
    qq = q[~q["event"].isin(forecast)].merge(c[["round", "quali_limit_mj"]], on="round")
    qq["paid_share"] = (qq[sc] + qq[lc]) / qq["quali_limit_mj"]
    qq["paid_dev"] = qq["paid_share"] - qq.groupby("round")["paid_share"].transform("median")
    qq["gap_%"] = (qq["lap_time_s"] / qq.groupby("round")["lap_time_s"].transform("min") - 1) * 100
    t = qq.groupby(["round", "team"])[["paid_dev", "gap_%"]].mean().reset_index()
    team = t.groupby("team")["paid_dev"].agg(["mean", "std", "count"])
    team["t"] = team["mean"] / (team["std"] / np.sqrt(team["count"]))
    team = team.sort_values("mean")
    print("Share of the allowed recharge collected the COSTLY way (full-throttle harvest + lift-and-coast),")
    print("vs the median car at the same track (negative = more came free from braking):")
    print((team.assign(mean_pct=team["mean"] * 100, std_pct=team["std"] * 100)
           [["mean_pct", "std_pct", "count", "t"]]).round(2).to_string())
    within = t.assign(pd_=t["paid_dev"] - t.groupby("team")["paid_dev"].transform("mean"),
                      gp_=t["gap_%"] - t.groupby("team")["gap_%"].transform("mean"))
    fit = tline(within["pd_"] * 100, within["gp_"])
    if fit:
        print(f"Within a team, a track where it paid 10 points more of the limit the costly way: gap "
              f"{fit['slope'] * 10:+.3f}% of a lap (t {fit['slope'] / fit['se']:.1f}, {fit['n']} team-rounds).")
    if "pu" in qq:
        pu = qq.groupby(["round", "pu"])["paid_dev"].mean().groupby("pu").agg(["mean", "std", "count"])
        pu["t"] = pu["mean"] / (pu["std"] / np.sqrt(pu["count"]))
        print("\nSame, by engine manufacturer (FIA ADUO combustion-engine gap in brackets):")
        gaps = qq.groupby("pu")["ice_factor"].first()
        pu.index = [f"{m} ({(1 - gaps[m]) * 100:.0f}%)" for m in pu.index]
        print((pu.assign(mean_pct=pu["mean"] * 100, std_pct=pu["std"] * 100)
               [["mean_pct", "std_pct", "count", "t"]]).sort_values("mean_pct").round(2).to_string())
        print("If a weaker engine were being mistaken for harvesting, this pattern would follow the engine gap")
        print("with --same-ice and shrink without it.")
    team.to_csv(ENERGY_DIR / "team_harvest_cost.csv")
    cal.to_csv(ENERGY_DIR / "calibration_by_round.csv", index=False)
    print(f"\nSaved: {ENERGY_DIR / 'calibration_by_round.csv'}, team_harvest_cost.csv")


# ----------------------------------------------------------------------------- synthetic check
def synthetic_lap(k, mass, mu_true, ice_kw, rng, clip_from=0.7, superclip_kw=150.0, hz=4.0, truth=False):
    """A made-up lap: full throttle with the MGU-K at the rules' cap, except near the end of the long
    straight where the car super-clips (harvests at full throttle) - so the true deployment depends on
    the speed trace; braking zones, slow corners and a lift-and-coast before one corner. Returns
    telemetry like FastF1's car data and the true MGU-K deployment (MJ); with truth=True also every true
    energy flow over the lap (MJ) - used by Step 2k's self-test."""
    track = [(900, 90), (400, 150), (1100, 110), (300, 200), (700, 80), (500, 160)]   # straight m, corner km/h
    dt, eff = 0.01, s2.DRIVETRAIN_EFF
    v, x, t, used = 25.0, 0.0, 0.0, 0.0
    tr = {"ice_mj": 0.0, "harvest_ice_mj": 0.0, "harvest_coast_mj": 0.0, "harvest_brake_mj": 0.0, "wheel_work_mj": 0.0}
    rec = []
    for i, (length, vc) in enumerate(track):
        nxt = track[(i + 1) % len(track)][1] / 3.6
        start = x
        while x - start < length:
            brake_dist = (v ** 2 - nxt ** 2) / (2 * 38.0)
            remaining = length - (x - start)
            if remaining <= brake_dist and v > nxt:
                a, thr, brk = -38.0, 0.0, True
                absorbed = (mu_true * mass * 38.0 * v - k * v ** 3 - s2.CRR * mass * s2.G * v) / 1000
                tr["harvest_brake_mj"] += min(float(MGUK_HARVEST_KW), max(absorbed, 0.0)) * dt / 1000
            elif i == 2 and remaining <= brake_dist + 120 and v > nxt:      # lift and coast before corner 3
                a = (-k * v ** 3 - s2.CRR * mass * s2.G * v - 200e3 / eff) / (mu_true * mass * v)
                thr, brk = 0.0, False
                tr["harvest_coast_mj"] += 200.0 * dt / 1000
            else:
                clipping = i == 2 and (x - start) > clip_from * length
                dep = 0.0 if clipping else float(s2.deployment_cap_kw(v * 3.6))
                p = (ice_kw + dep - (superclip_kw if clipping else 0.0)) * 1000 * eff
                a = (p / v - k * v ** 2 - s2.CRR * mass * s2.G) / (mu_true * mass)
                a_grip = 9.0 + 0.0012 * v ** 2                                   # traction limit:
                if a > a_grip:                                                   # deploy only what grip can use
                    a = a_grip
                    need = v * (mu_true * mass * a + k * v ** 2 + s2.CRR * mass * s2.G) / eff / 1000
                    dep = min(dep, max(need - ice_kw, 0.0))
                    ice_out = min(ice_kw, need)
                else:
                    ice_out = ice_kw
                thr, brk = 100.0, False
                used += dep * 1000 * dt
                tr["ice_mj"] += ice_out * dt / 1000
                tr["harvest_ice_mj"] += (superclip_kw if clipping else 0.0) * dt / 1000
                tr["wheel_work_mj"] += v * (mu_true * mass * a + k * v ** 2 + s2.CRR * mass * s2.G) * dt / 1e6
            v = max(v + a * dt, 5.0)
            x += v * dt
            t += dt
            rec.append((t, x, v * 3.6, thr, brk))
        for _ in range(int(60 / max(v, 1) / dt)):                                # corner at constant speed
            x += v * dt
            t += dt
            p_corner = (k * v ** 3 + s2.CRR * mass * s2.G * v) / 1000            # engine holds the speed
            tr["ice_mj"] += p_corner / eff * dt / 1000
            tr["wheel_work_mj"] += p_corner * dt / 1000
            rec.append((t, x, v * 3.6, 50.0, False))
    a = np.array(rec)
    idx = np.searchsorted(a[:, 0], np.arange(0, a[-1, 0], 1 / hz))
    s = a[idx]
    tel = pd.DataFrame({"Time": pd.to_timedelta(s[:, 0] + rng.uniform(0, 0.02, len(s)), unit="s"),
                        "Distance": s[:, 1], "Speed": np.round(s[:, 2] + rng.normal(0, 0.4, len(s))),
                        "Throttle": s[:, 3], "Brake": s[:, 4].astype(bool), "nGear": 8, "RPM": 11000})
    if truth:
        tr["deploy_mj"] = used / 1e6
        return tel, used / 1e6, tr
    return tel, used / 1e6


def self_test():
    """Known truth: rotating mass makes the car 12% harder to accelerate (mass factor 1.12), the engine
    is 400 kW. In the race the car is heavier and super-clips much earlier on the long straight (less
    deployment). Fitted on qualifying only: which knob finds plausible values, and does the fitted model
    predict the race deployment it never saw?"""
    rng = np.random.default_rng(1)
    s2.set_deployment_map("standard")
    mu_true, ice = 1.12, 400.0
    best, truth_q, k_of = {}, [], {}
    for d in range(16):
        k = 0.42 * rng.uniform(0.9, 1.1)
        k_of[f"D{d}"] = k
        laps = [synthetic_lap(k, 778, mu_true, ice, rng) for _ in range(3)]
        dfs = [label_energy_modes(t) for t, _ in laps]
        best[f"D{d}"] = (prepare(dfs[0]), top_samples(dfs), 778.0, 1.0)
        truth_q.append(laps[0][1])
    target = float(np.median(truth_q))
    cal, drags = calibrate(best, target)
    print(f"True quali deployment (median) {target:.2f} MJ")
    for kn, (val, ok) in cal.items():
        print(f"  {kn:5s}: needed value {val:.3f} (reached: {ok})")
    print(f"  -> mass knob should be ~{mu_true}; uncalibrated estimate "
          f"{np.median([flows(p, fit_k(top, m), m)['deploy_mj'] for p, top, m, _ in best.values()]):.2f} MJ")
    errs = {kn: [] for kn in KNOBS}
    truth_r, base_r = [], []
    for d, (p_q, top, _, _) in best.items():
        m = 778 + 30.0
        tel, used = synthetic_lap(k_of[d], m, mu_true, ice, rng, clip_from=0.35, superclip_kw=250.0)
        p = prepare(label_energy_modes(tel))
        truth_r.append(used)
        for kn in KNOBS:
            kw = knob_args(kn, cal[kn][0])
            kk = fit_k(top, m, **fit_args(kw))
            errs[kn].append(flows(p, kk, m, **kw)["deploy_mj"] - used)
        base_r.append(flows(p, fit_k(top, m), m)["deploy_mj"] - used)
    print(f"Race (not used in fitting): true deployment {np.median(truth_r):.2f} MJ per lap")
    print(f"  uncalibrated error {np.median(base_r):+.2f} MJ")
    for kn in KNOBS:
        print(f"  {kn:5s} error {np.median(errs[kn]):+.2f} MJ")

    # A car with a 5% weaker engine: does the 'same engine for everyone' model mistake it for harvesting?
    rows = []
    for weak in (False, True):
        ice_true = ice * (0.95 if weak else 1.0)
        for _ in range(6):
            dfs = [label_energy_modes(synthetic_lap(0.42, 778, mu_true, ice_true, rng)[0]) for _ in range(2)]
            p, top = prepare(dfs[0]), top_samples(dfs)
            for told in (1.0, 0.95):
                kw = knob_args("mass", cal["mass"][0], told)
                fl = flows(p, fit_k(top, 778, **fit_args(kw)), 778, **kw)
                rows.append({"engine": "5% weaker" if weak else "benchmark", "model_assumes": f"{told:.0%}",
                             "superclip_mj": fl["harvest_superclip_mj"], "deploy_mj": fl["deploy_mj"]})
    t = pd.DataFrame(rows).groupby(["engine", "model_assumes"]).median().round(2)
    print("Weaker-engine check (true super-clip harvest is the same for both cars):")
    print(t.to_string())
    return cal


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="Energy estimate calibrated to the FIA per-track limits.")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--rounds", type=int, nargs="*", help="only these rounds (default: all done in Step 2c)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--battery-mj", type=float, default=BATTERY_MJ,
                    help="battery energy used on a quali lap on top of the recharge (default 4 = full window)")
    ap.add_argument("--race-laps", type=int, default=RACE_LAPS_PER_DRIVER, help="race laps per driver to check")
    ap.add_argument("--knob", choices=list(KNOBS), default="mass", help="correction used for the budgets (C-E)")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--same-ice", action="store_true",
                    help="give every car the same 400 kW engine (ignore the FIA ADUO bands) - the old behaviour")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ENERGY_DIR.mkdir(parents=True, exist_ok=True)
    if not args.analyse_only:
        setup_cache(args.cache_dir)
        pus = pu_table(args.same_ice)
        print("Engine power per manufacturer: " + (", ".join(sorted({f"{m} {f * s2.ICE_NOMINAL_KW:.0f} kW"
              for m, f in pus.values()})) if pus else f"all cars {s2.ICE_NOMINAL_KW} kW"))
        wet = wet_quali_rounds()
        for rnd in (args.rounds or completed_rounds()):
            if rnd in wet:
                print(f"Round {rnd:2d}: wet qualifying - skipped (the energy plan isn't a dry lap's)")
                continue
            process_event(args.year, rnd, args.battery_mj, args.race_laps, args.refresh, pus)
    analyse(args.knob)


if __name__ == "__main__":
    main()
