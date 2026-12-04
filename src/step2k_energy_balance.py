"""
F1 Energy Strategy - Step 2k: Whole-lap energy balance with fuel (races)
========================================================================
Step 2j showed the speed trace misses much of the electrical energy because it only counts deployment
at full throttle. This step balances the WHOLE lap instead, and brings in a second, independent number:
the fuel. In the race every car gets 70 kg of fuel and a flow limit of 3000 MJ/h (~43 MJ per kg).

Over a green-flag race lap (MGU-K shaft energy, MJ):

    wheel work / drivetrain eff  =  engine (from fuel)  +  MGU-K deployed  -  MGU-K harvested by the engine
    wheel work      every moment the car is pushed forward, from the speed trace (any throttle level)
    engine          fuel per green lap x thermal efficiency (x the FIA ADUO engine gap per manufacturer -
                    at a fixed fuel ENERGY flow, a weaker engine IS a less efficient one)

The battery must last the race, so what's deployed is what was harvested (minus losses). Energy the
engine sends into the battery (super clipping) just comes back out, so it nets to (almost) zero. What's
left over - the EXCESS - is the energy recovered off the throttle, mostly under braking:

    excess = wheel work / eff - engine            ~ braking + coasting recovery  - small battery losses

That gives tests that DON'T use the FIA energy limit:
  1. excess >= 0                                  (the car can't run on less than its fuel)
  2. excess <= recovery ceiling                   (MGU-K harvests at most 350 kW, and only what the
                                                   brakes actually absorb - both from the speed trace)
  3. across tracks, excess should rise with the ceiling (heavy-braking tracks recover more)
and then, adding the FIA race limit L (assume teams harvest it in full):
  braking recovery     E_brake = excess + (1 - round-trip eff) x L
  engine-driven harvest E_ice  = L - E_brake     (super clipping + part-throttle charging; must be >= 0)
E_ice can be compared with Step 2j's speed-trace super-clip estimate - two independent methods.

The main uncertainties (fuel actually used, thermal efficiency, drag) are run as a grid; every table
shows the central value and the range.

Run (needs the FastF1 cache; ~15 s per event):
    python src/step2k_energy_balance.py --cache-dir C:\\f1cache
    python src/step2k_energy_balance.py --analyse-only
    python src/step2k_energy_balance.py --self-test
"""

import argparse
import itertools
import warnings

import numpy as np
import pandas as pd

import step2_power_model as s2
import step2j_energy_calibrated as s2j
from step1_energy_fingerprint import label_energy_modes

ENERGY_DIR = s2j.ENERGY_DIR
SEASON_DIR = s2j.SEASON_DIR

FUEL_ENERGY_MJ_PER_KG = 3000 / 70          # the 3000 MJ/h flow limit is ~70 kg/h of the 2026 fuel
FUEL_KG = 68.0                             # race fuel actually burned (70 kg is the maximum allowed)
FUEL_KG_RANGE = (65.0, 70.0)
THERMAL_EFF = 0.47                         # benchmark engine, fuel energy -> crank (reported "under 50%")
THERMAL_EFF_RANGE = (0.44, 0.50)
ROUND_TRIP_EFF = 0.90                      # harvest -> battery -> deploy
SC_FUEL_SHARE = 0.4                        # a safety-car / VSC lap burns ~40% of a racing lap's fuel
OFF_LAPS = 1.0                             # formation lap + in-lap, in racing-lap equivalents (x SC share)
RAIN_SHARE_MAX = 0.05
RACE_LAPS_PER_DRIVER = 10


# ----------------------------------------------------------------------------- physics
def fit_k_lo(top, mass, ice_kw):
    """Drag if the car had ONLY the engine on the fastest straights (Step 2c's lower bound)."""
    v = top["v"]
    y = mass * top["a"] * v + s2.CRR * mass * s2.G * v
    k = float(np.median((ice_kw * 1000 * s2.DRIVETRAIN_EFF - y) / v ** 3))
    return k if k > 0 else np.nan


def lap_work(df, k, mass):
    """Wheel work over the lap and the off-throttle recovery ceiling (MJ) from one lap's speed trace.
    Works interval by interval on the raw speeds (change in kinetic energy + drag + rolling), with no
    smoothing and no clipping, so speed noise cancels instead of piling up. Wheel work = intervals where
    the driver is on the throttle at both ends; recovery = intervals off the throttle at either end
    (braking or lifting), capped at the MGU-K's 350 kW."""
    v = df["Speed"].to_numpy(float) / 3.6
    t = df["t"].to_numpy(float)
    dt = np.clip(np.diff(t), 0, 1.0)
    vm = (v[1:] + v[:-1]) / 2
    w = 0.5 * mass * (v[1:] ** 2 - v[:-1] ** 2) + (k * vm ** 3 + s2.CRR * mass * s2.G * vm) * dt   # J
    brake = df["Brake"].to_numpy(bool)
    on = (df["Throttle"].to_numpy(float) > 5) & ~brake
    both_on, any_off = on[:-1] & on[1:], ~on[:-1] | ~on[1:]
    absorbed = np.where(any_off, np.clip(-w, 0, None), 0)                                     # J
    ceiling = np.minimum(absorbed, s2j.MGUK_HARVEST_KW * 1000 * dt)
    return {"wheel_work_mj": w[both_on].sum() / 1e6,
            "recovery_ceiling_mj": ceiling.sum() / 1e6,
            "absorbed_off_throttle_mj": absorbed.sum() / 1e6,
            "brake_time_s": dt[brake[:-1]].sum()}


def fuel_per_green_lap_mj(total_laps, sc_laps, fuel_kg=FUEL_KG):
    green = max(total_laps - sc_laps, 1)
    equiv = green + SC_FUEL_SHARE * (sc_laps + OFF_LAPS)
    return fuel_kg * FUEL_ENERGY_MJ_PER_KG / equiv


def balance(wheel_mj, fuel_lap_mj, thermal_eff, ice_factor, race_limit=None):
    engine = fuel_lap_mj * thermal_eff * ice_factor
    excess = wheel_mj / s2.DRIVETRAIN_EFF - engine
    out = {"engine_mj": engine, "excess_mj": excess}
    if race_limit is not None:      # NaN limit -> NaN split (works for numbers and columns)
        out["harvest_brake_mj"] = excess + (1 - ROUND_TRIP_EFF) * race_limit
        out["harvest_engine_mj"] = race_limit - out["harvest_brake_mj"]
    return out


# ----------------------------------------------------------------------------- per event
def race_conditions():
    f = SEASON_DIR / "conditions_by_round.csv"
    if not f.exists():
        return {}
    c = pd.read_csv(f)
    return {int(r["round"]): r for _, r in c.iterrows()}


def process_event(year, rnd, pus, cond, race_laps, refresh):
    out = ENERGY_DIR / f"{rnd:02d}_balance_R.csv"
    if out.exists() and not refresh:
        print(f"Round {rnd:2d}: already done (use --refresh to redo)")
        return
    c = cond.get(rnd)
    if c is not None and c.get("race_rain_share", 0) > RAIN_SHARE_MAX:
        print(f"Round {rnd:2d}: wet race ({c['race_rain_share']:.0%} of laps) - skipped")
        return
    if c is not None and bool(c.get("wet_quali", False)):
        print(f"Round {rnd:2d}: wet qualifying - skipped (drag is fitted on dry qualifying laps)")
        return
    q = s2j.load(year, rnd, "Q")
    name = q.event["EventName"]
    lim = s2.event_limits(name)
    s2.set_deployment_map(lim["map"])
    mass_q = s2j.BASE_MASS_KG + s2j.QUALI_FUEL_KG
    tops, team_of, qbrake = {}, {}, []
    for driver in sorted(q.laps.pick_quicklaps(s2j.QUICK)["Driver"].unique()):
        dfs = []
        for _, lap in q.laps.pick_quicklaps(s2j.QUICK).pick_drivers(driver).iterlaps():
            try:
                dfs.append(label_energy_modes(lap.get_car_data().add_distance()))
                team_of[driver] = lap.get("Team", "")
            except Exception:
                continue
        top = s2j.top_samples(dfs) if dfs else None
        if top is not None:
            tops[driver] = top
            qbrake.append(float(np.median([d["t"].diff().fillna(0)[d["Brake"]].sum() for d in dfs])))
    if len(tops) < 5:
        print(f"Round {rnd:2d} {name}: too few drivers - skipped")
        return

    r = s2j.load(year, rnd, "R")
    total = int(r.laps["LapNumber"].max())
    sc_laps = int(c["race_sc_vsc_red_laps"]) if c is not None else 0
    laps = r.laps.pick_wo_box().pick_track_status("1").pick_quicklaps(s2j.QUICK)
    laps = laps[(laps["LapNumber"] > 1) & laps["Driver"].isin(list(tops))]
    rows = []
    for driver, g in laps.groupby("Driver"):
        g = g.sort_values("LapNumber")
        pick = g.iloc[np.unique(np.linspace(0, len(g) - 1, min(race_laps, len(g))).round().astype(int))]
        manu, f = s2j.pu_of(team_of.get(driver, ""), pus)
        ice = s2.ICE_NOMINAL_KW * f
        for _, lap in pick.iterrows():
            fuel = s2j.FUEL_START_KG - (s2j.FUEL_START_KG - s2j.FUEL_END_KG) * (lap["LapNumber"] - 1) / max(total - 1, 1)
            m = s2j.BASE_MASS_KG + fuel
            try:
                df = label_energy_modes(r.laps.loc[[lap.name]].iloc[0].get_car_data().add_distance())
            except Exception:
                continue
            k_hi = s2j.fit_k(tops[driver], m, ice_kw=ice)
            k_lo = fit_k_lo(tops[driver], m, ice)
            row = {"round": rnd, "event": name, "driver": driver, "team": team_of.get(driver, ""), "pu": manu,
                   "ice_factor": f, "lap_number": int(lap["LapNumber"]), "lap_time_s": lap["LapTime"].total_seconds(),
                   "k_lo": k_lo, "k_hi": k_hi}
            for tag, kk in (("lo", k_lo), ("mid", np.nanmean([k_lo, k_hi])), ("hi", k_hi)):
                if np.isfinite(kk):
                    w = lap_work(df, kk, m)
                    row[f"wheel_work_mj_{tag}"] = round(w["wheel_work_mj"], 3)
                    if tag == "mid":
                        row.update({kk2: round(v2, 3) for kk2, v2 in w.items() if kk2 != "wheel_work_mj"})
            rows.append(row)
    d = pd.DataFrame(rows)
    d["total_laps"], d["sc_laps"] = total, sc_laps
    d["race_limit_mj"] = lim["race_mj"] if lim["race_mj"] is not None else np.nan
    d["quali_brake_time_s"] = float(np.median(qbrake))
    d.to_csv(out, index=False)
    print(f"Round {rnd:2d} {name}: {len(d)} race laps, {total} laps ({sc_laps} SC/VSC)")


# ----------------------------------------------------------------------------- analysis
def analyse():
    files = sorted(ENERGY_DIR.glob("[0-9][0-9]_balance_R.csv"))
    if not files:
        raise SystemExit("No balance files yet - run without --analyse-only first.")
    d = pd.concat([pd.read_csv(f) for f in files if f.stat().st_size > 5], ignore_index=True)
    bad = d.groupby("round").apply(lambda g: g["brake_time_s"].median() > s2j.BAD_BRAKE_RATIO * g["quali_brake_time_s"].iloc[0])
    bad = list(bad[bad].index)
    if bad:
        print(f"Broken race telemetry (braking > {s2j.BAD_BRAKE_RATIO}x qualifying) - left out: rounds {bad}")
        d = d[~d["round"].isin(bad)]
    wet = s2j.wet_quali_rounds()
    if wet & set(d["round"]):
        print(f"Wet qualifying (drag fitted on wet laps) - left out: rounds {sorted(wet & set(d['round']))}")
        d = d[~d["round"].isin(wet)]
    pd.set_option("display.width", 220)

    def per_round(fuel_kg, eff, tag):
        x = d.copy()
        x["fuel_lap_mj"] = [fuel_per_green_lap_mj(t, s, fuel_kg) for t, s in zip(x["total_laps"], x["sc_laps"])]
        b = balance(x[f"wheel_work_mj_{tag}"], x["fuel_lap_mj"], eff, x["ice_factor"], x["race_limit_mj"])
        for kk, v in b.items():
            x[kk] = v
        return x

    central = per_round(FUEL_KG, THERMAL_EFF, "mid")
    grid = [(f, e, t) for f, e, t in itertools.product(FUEL_KG_RANGE + (FUEL_KG,),
                                                       THERMAL_EFF_RANGE + (THERMAL_EFF,), ("lo", "mid", "hi"))]
    ex = pd.DataFrame({g: per_round(*g).groupby("round")["excess_mj"].median() for g in grid})

    print("=" * 100 + "\nA. WHOLE-LAP BALANCE PER TRACK  (median green-flag race lap, MJ)\n" + "=" * 100)
    print(f"central: {FUEL_KG:.0f} kg fuel, thermal eff {THERMAL_EFF:.2f} (benchmark engine), drag midway; range = "
          f"fuel {FUEL_KG_RANGE}, eff {THERMAL_EFF_RANGE}, drag lo-hi")
    t = central.groupby(["round", "event"]).median(numeric_only=True).reset_index()
    t["excess_min"] = ex.min(axis=1).reindex(t["round"]).to_numpy()
    t["excess_max"] = ex.max(axis=1).reindex(t["round"]).to_numpy()
    t["ok_low"] = t["excess_mj"] >= 0
    t["ok_high"] = t["excess_mj"] <= t["recovery_ceiling_mj"]
    cols = ["round", "event", "wheel_work_mj_mid", "fuel_lap_mj", "engine_mj", "excess_mj", "excess_min",
            "excess_max", "recovery_ceiling_mj", "race_limit_mj", "ok_low", "ok_high"]
    print(t[cols].round(2).to_string(index=False))

    print("\n" + "=" * 100 + "\nB. TESTS THAT DON'T USE THE FIA ENERGY LIMIT\n" + "=" * 100)
    n = len(t)
    inside = (t["ok_low"] & t["ok_high"]).sum()
    print(f"1+2. excess between 0 and the recovery ceiling (central): {inside}/{n} tracks "
          f"(below 0: {(~t['ok_low']).sum()}, above the ceiling: {(~t['ok_high']).sum()})")
    share_ok = ((ex.ge(0)) & ex.le(t.set_index("round")["recovery_ceiling_mj"], axis=0)).mean(axis=1)
    print(f"     share of the {len(grid)} assumption combinations that pass, median over tracks: {share_ok.median():.0%}")
    from scipy.stats import spearmanr
    rho, p = spearmanr(t["excess_mj"], t["recovery_ceiling_mj"])
    print(f"3.   across tracks, excess vs recovery ceiling: Spearman {rho:+.2f} (p {p:.3f}) - should be positive")
    sens = {}
    base = ex[(FUEL_KG, THERMAL_EFF, "mid")]
    for label, alt in [("fuel 65 vs 70 kg", ((65.0, THERMAL_EFF, "mid"), (70.0, THERMAL_EFF, "mid"))),
                       ("thermal eff 0.44 vs 0.50", ((FUEL_KG, 0.44, "mid"), (FUEL_KG, 0.50, "mid"))),
                       ("drag lo vs hi", ((FUEL_KG, THERMAL_EFF, "lo"), (FUEL_KG, THERMAL_EFF, "hi")))]:
        sens[label] = (ex[alt[1]] - ex[alt[0]]).abs().median()
    print("What moves the excess most (median swing across the range, MJ per lap):")
    for k_, v_ in sorted(sens.items(), key=lambda kv: -kv[1]):
        print(f"     {k_:26s} {v_:5.2f}")

    print("\n" + "=" * 100 + "\nC. ADDING THE FIA RACE LIMIT: WHERE THE RECHARGE COMES FROM\n" + "=" * 100)
    t2 = t.dropna(subset=["race_limit_mj"]).copy()
    t2["brake_share_%"] = t2["harvest_brake_mj"] / t2["race_limit_mj"] * 100
    t2["ok"] = (t2["harvest_engine_mj"] >= 0) & (t2["harvest_brake_mj"] <= t2["recovery_ceiling_mj"]) & (t2["harvest_brake_mj"] >= 0)
    sj = []
    for rnd in t2["round"]:
        f = ENERGY_DIR / f"{int(rnd):02d}_energy_R.csv"
        if f.exists() and f.stat().st_size > 5:
            e = pd.read_csv(f)
            col = "harvest_superclip_mj_scale" if "harvest_superclip_mj_scale" in e else None
            sj.append(e[col].median() if col else np.nan)
        else:
            sj.append(np.nan)
    t2["step2j_superclip_mj"] = sj
    print(t2[["round", "event", "race_limit_mj", "harvest_brake_mj", "harvest_engine_mj", "brake_share_%",
              "step2j_superclip_mj", "ok"]].round(2).to_string(index=False))
    print(f"Physically possible split at {t2['ok'].sum()}/{len(t2)} tracks (engine-driven harvest >= 0 and braking "
          f"harvest within the ceiling).")
    m = t2[["harvest_engine_mj", "step2j_superclip_mj"]].dropna()
    if len(m) >= 5:
        rho, p = spearmanr(m["harvest_engine_mj"], m["step2j_superclip_mj"])
        print(f"Two independent methods - engine-driven harvest from the balance vs super clipping seen in the speed "
              f"trace (Step 2j): Spearman {rho:+.2f} (p {p:.3f}) across {len(m)} tracks.")

    print("\n" + "=" * 100 + "\nD. WORKS vs CUSTOMER TEAMS  (the Step 2j hypothesis, checked a second way)\n" + "=" * 100)
    works = {"Ferrari", "Mercedes", "Red Bull Racing", "Audi", "Aston Martin"}
    x = central[central["race_limit_mj"].notna()].copy()
    x["works"] = x["team"].isin(works)
    x["dev"] = x["harvest_engine_mj"] - x.groupby("round")["harvest_engine_mj"].transform("median")
    w = x.groupby(["round", "works"])["dev"].median().unstack().dropna()
    diff = w[True] - w[False]
    if len(diff) >= 4:
        print(f"Engine-driven harvest, works minus customers: {diff.mean():+.2f} MJ per lap "
              f"(t {diff.mean() / (diff.std() / np.sqrt(len(diff))):.1f}, higher in {(diff > 0).sum()}/{len(diff)} races)")
        print("Step 2j predicted works teams HIGHER. Caveat: every car is given the same fuel per lap here, so")
        print("this difference comes from the speed trace (wheel work) - a team that really burns more fuel")
        print("per lap would look the same.")
    print("\n" + "=" * 100 + "\nE. WHAT WOULD MAKE THE BALANCE CLOSE?  (drag needed vs drag fitted on the straights)\n" + "=" * 100)
    x = central.copy()
    x["drag_mj_per_k"] = (x["wheel_work_mj_hi"] - x["wheel_work_mj_lo"]) / (x["k_hi"] - x["k_lo"])
    x["no_drag_mj"] = x["wheel_work_mj_lo"] - x["k_lo"] * x["drag_mj_per_k"]
    x["k_needed"] = ((x["engine_mj"] + 0.5 * x["recovery_ceiling_mj"]) * s2.DRIVETRAIN_EFF - x["no_drag_mj"]) / x["drag_mj_per_k"]
    x["drag_ratio"] = x["k_needed"] / x["k_hi"]
    e = x.groupby(["round", "event"])[["k_hi", "k_needed", "drag_ratio"]].median().reset_index()
    qf = sorted(SEASON_DIR.glob("[0-9][0-9]_Q_laps.csv"))
    if qf:
        ql = pd.concat([pd.read_csv(f) for f in qf], ignore_index=True)
        best = ql.loc[ql.groupby(["round", "driver"])["lap_time_s"].idxmin()]
        e = e.merge(best.groupby("round")["full_deploy_%"].median().rename("flat_out_%").reset_index(), on="round", how="left")
    print("Drag needed for the excess to sit halfway up the recovery ceiling, vs the upper drag fitted on the")
    print("fastest straights (Step 2c's k_hi, the car in straight-line mode):")
    print(e.round(2).to_string(index=False))
    print(f"median ratio {e['drag_ratio'].median():.2f} (IQR {e['drag_ratio'].quantile(.25):.2f}-{e['drag_ratio'].quantile(.75):.2f})")
    if "flat_out_%" in e and e["flat_out_%"].notna().sum() >= 5:
        rho, p = spearmanr(e["drag_ratio"], e["flat_out_%"], nan_policy="omit")
        print(f"Extra drag needed vs share of the qualifying lap flat out: Spearman {rho:+.2f} (p {p:.4f}).")
        print("Negative = the less of the lap is flat out, the more is missing - the same pattern Step 2j found from")
        print("the FIA limits (-0.71), now from fuel. Caveat: teams also burn less fuel at slow tracks, which the")
        print("fixed 68 kg assumption can't see and which pushes the same way.")
    e.to_csv(ENERGY_DIR / "balance_drag_needed.csv", index=False)
    t.to_csv(ENERGY_DIR / "balance_by_round.csv", index=False)
    print(f"\nSaved: {ENERGY_DIR / 'balance_by_round.csv'}")


# ----------------------------------------------------------------------------- synthetic check
def self_test():
    """Synthetic race laps with every true energy flow known. If the fuel and efficiency are right, does
    the balance recover the true excess (deployment minus engine-driven harvest)? And how far does a
    10% heavier-than-modelled car (rotating mass) push it?"""
    rng = np.random.default_rng(3)
    s2.set_deployment_map("standard")
    rows = []
    for mu_true in (1.0, 1.12):
        for _ in range(8):
            k = 0.42 * rng.uniform(0.9, 1.1)
            q = [label_energy_modes(s2j.synthetic_lap(k, 778, mu_true, 400.0, rng)[0]) for _ in range(2)]
            top = s2j.top_samples(q)
            tel, _, tr = s2j.synthetic_lap(k, 808, mu_true, 400.0, rng, clip_from=0.5, truth=True)
            df = label_energy_modes(tel)
            w = lap_work(df, s2j.fit_k(top, 808), 808)
            fuel_lap = tr["ice_mj"] / THERMAL_EFF                   # pretend we know the fuel exactly
            b = balance(w["wheel_work_mj"], fuel_lap, THERMAL_EFF, 1.0)
            true_excess = tr["deploy_mj"] - tr["harvest_ice_mj"]
            rows.append({"mass_factor_true": mu_true, "true_excess": true_excess, "est_excess": b["excess_mj"],
                         "true_wheel": tr["wheel_work_mj"], "est_wheel": w["wheel_work_mj"],
                         "true_off_throttle_harvest": tr["harvest_brake_mj"] + tr["harvest_coast_mj"],
                         "ceiling_est": w["recovery_ceiling_mj"]})
    r = pd.DataFrame(rows).groupby("mass_factor_true").median().round(2)
    print(r.to_string())
    print("est_excess should match true_excess when the car is modelled right (mass factor 1.0). The off-throttle")
    print("ceiling must sit above the true off-throttle harvest.")
    return r


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="Whole-lap energy balance with fuel (races).")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--rounds", type=int, nargs="*")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--race-laps", type=int, default=RACE_LAPS_PER_DRIVER)
    ap.add_argument("--same-ice", action="store_true", help="same 400 kW engine for every car")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ENERGY_DIR.mkdir(parents=True, exist_ok=True)
    if not args.analyse_only:
        s2j.setup_cache(args.cache_dir)
        pus, cond = s2j.pu_table(args.same_ice), race_conditions()
        for rnd in (args.rounds or s2j.completed_rounds()):
            process_event(args.year, rnd, pus, cond, args.race_laps, args.refresh)
    analyse()


if __name__ == "__main__":
    main()
