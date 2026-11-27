#!/usr/bin/env python3
"""
Investigation-enhanced household induction classifier

Original workflow is retained: two-stage clustering, supervised classifier,
leakage-safe nested household CV, fold-local fitting and out-of-fold evaluation.

Inputs: separate positive and negative CSV/ZIP files or folders.
Outputs: auditable feature, quality, clustering, CV, prediction and error reports.

The two-stage workflow is retained:
  Stage 1: daily_kwh_median + daily_kwh_cv, estimated from all days with valid intervals.
  Stage 2: appliance/shape features clustered within each Stage-1 regime.
Labels are used only for training-fold cluster diagnostics, cross-fitted prevalence,
and classifier fitting.

"""
from __future__ import annotations

import argparse
import json
import logging
import zipfile
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    adjusted_rand_score, silhouette_score, f1_score, precision_score,
    recall_score, roc_auc_score, average_precision_score, accuracy_score,
    confusion_matrix
)

LOG = logging.getLogger("experiment15")

# Optional manual paths: edit these, or override them with command-line arguments.
POSITIVE_INPUT = r"/Users/riyabhardwaj/Library/CloudStorage/OneDrive-FlockEnergy/Induction_model/raw_data/positive_houses 1.csv"
NEGATIVE_INPUT = r"/Users/riyabhardwaj/Library/CloudStorage/OneDrive-FlockEnergy/Induction_model/raw_data/negative_houses.csv"
OUTPUT_DIRECTORY = "experiment15_chinmay_workflow_results"

SEEDS = list(range(10))
EXPECTED_INTERVAL_MIN = 30
COVERAGE_REQUIRED = 0.80  # Diagnostic threshold only; never an eligibility filter.
STAGE1_FEATURES = ["daily_kwh_median", "daily_kwh_cv"]
STAGE2_FEATURES = [
    "small_step_rate_per_100_valid_transitions", "small_step_meal_share",
    "pf_meal_minus_nonmeal", "run_flatness",
    "ac_like_fraction", "geyser_like_fraction",
    "paired_pulse_rate_per_100_valid_transitions",
    "residual_p95_over_median", "residual_high_event_rate_per_valid_day",
    "residual_meal_current_6_10a_fraction"
]
MEAL_WINDOWS = ((6, 10), (12, 15), (18, 22))
COLUMNS = [
    "meter_id", "reading_date", "voltage_vrn", "voltage_vyn", "voltage_vbn",
    "current_ir", "current_iy", "current_ib", "current_neutral",
    "cumulative_energy_kwh_import", "cumulative_energy_kvah_import",
    "cumulative_energy_kwh_export", "cumulative_energy_kvah_export",
    "signed_active_power", "signed_reactive_power", "phase_angle",
    "energy_kvar_q1", "energy_kvar_q2", "energy_kvar_q3", "energy_kvar_q4"
]
NUMERIC = [c for c in COLUMNS if c not in ("meter_id", "reading_date")]
CORE_MODEL_FEATURES = [
    "p05_kw", "p20_kw", "p50_kw", "p75_kw", "p95_kw", "p99_kw",
    "mean_kw", "std_kw", "base_kw", "p95_over_median",
    "daily_kwh_median", "daily_kwh_cv",
    *[f"mean_energy_kwh_per_hour_{h:02d}" for h in range(24)],
    "breakfast_mean_energy_kwh_per_observed_hour",
    "lunch_mean_energy_kwh_per_observed_hour",
    "dinner_mean_energy_kwh_per_observed_hour",
    "small_step_rate_per_100_valid_transitions", "small_step_meal_share",
    "pf_mean", "pf_p05", "pf_p25", "pf_meal_minus_nonmeal",
    "meal_max_phase_current_share_1_2a", "meal_max_phase_current_share_2_4a",
    "meal_max_phase_current_share_4_6a", "meal_max_phase_current_share_6_10a",
    "meal_p95_max_phase_current_minus_nonmeal_median",
    "current_max_phase_p95_a", "active_phase_count_mean", "active_phase_count_ge2_fraction",
    "mean_voltage_v", "voltage_imbalance_p95_pct",
    "phase_apparent_power_p95_kva", "baseline_exceed_low_fraction",
    "baseline_exceed_mid_fraction", "baseline_exceed_high_fraction",
    "baseline_exceed_1kw_fraction", "run_flatness", "long_run_fraction",
    "max_high_run_intervals", "high_load_event_count_per_valid_day",
    "single_interval_high_load_event_fraction", "median_high_load_event_peak_kw",
    "median_high_load_event_duration_minutes", "ac_like_fraction", "geyser_like_fraction",
    "residual_p95_kw", "residual_p50_kw", "residual_p95_over_median",
    "residual_high_event_rate_per_valid_day", "residual_meal_current_6_10a_fraction",
    "residual_nonmeal_current_6_10a_fraction",
    "paired_pulse_rate_per_100_valid_transitions", "daily_joint_delta_pf_js_p90",
    "weekly_energy_autocorr"
]
CURRENT_BAND_FEATURES = [
    "current_gt6a_fraction", "current_gt8a_fraction", "current_6_10a_fraction",
    "meal_current_6_10a_fraction", "nonmeal_current_6_10a_fraction",
    "meal_minus_nonmeal_current_6_10a_fraction",
    "current_6_10a_events_per_valid_day", "current_gt4a_starts_per_day",
    "breakfast_current_6_10a_fraction", "lunch_current_6_10a_fraction",
    "dinner_current_6_10a_fraction", "nonmeal_current_gt6a_fraction",
    "nonmeal_current_gt8a_fraction",
    "breakfast_current_6_10a_events_per_valid_day",
    "lunch_current_6_10a_events_per_valid_day",
    "dinner_current_6_10a_events_per_valid_day"
]
MODEL_FEATURES = CORE_MODEL_FEATURES + CURRENT_BAND_FEATURES


def discover_files(path):
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    if p.is_file():
        if p.suffix.lower() not in (".csv", ".zip"):
            raise ValueError(f"Expected CSV or ZIP: {p}")
        return [p]
    found = sorted(x for x in p.rglob("*") if x.is_file()
                   and x.suffix.lower() in (".csv", ".zip")
                   and not any(part.startswith(".") for part in x.parts))
    if not found:
        raise FileNotFoundError(f"No CSV/ZIP files found under {p}")
    return found

def read_one_csv(handle, label):
    for chunk in pd.read_csv(handle, chunksize=200_000, dtype={"meter_id": "string"},
                             low_memory=False):
        required = {"meter_id", "reading_date"}
        if not required.issubset(chunk.columns):
            raise ValueError(f"Missing required columns: {sorted(required-set(chunk.columns))}")
        timestamp_candidates = [c for c in ("created_at", "timestamp", "datetime", "reading_time", "meter_timestamp", "event_time") if c in chunk.columns]
        keep = list(dict.fromkeys([c for c in COLUMNS if c in chunk.columns] + timestamp_candidates))
        chunk = chunk[keep].copy()
        for c in NUMERIC:
            if c in chunk:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float32")
        chunk["ts"] = pd.to_datetime(chunk.pop("reading_date"), errors="coerce")
        chunk["meter_id"] = chunk["meter_id"].astype("string").str.strip()
        chunk["label"] = int(label)
        chunk = chunk.dropna(subset=["meter_id", "ts"])
        chunk = chunk[chunk.meter_id.ne("")]
        yield chunk

def load_input(path, label):
    frames, inventory = [], []
    for p in discover_files(path):
        LOG.info("Reading %s", p)
        if p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8-sig", errors="replace") as f:
                frames.extend(read_one_csv(f, label))
        else:
            with zipfile.ZipFile(p) as z:
                members = [n for n in z.namelist()
                           if n.lower().endswith(".csv") and not n.startswith("__MACOSX/")]
                if not members:
                    raise ValueError(f"No CSV member in {p}")
                for member in members:
                    with z.open(member) as f:
                        frames.extend(read_one_csv(f, label))
        inventory.append({"label": label, "file": str(p), "size_bytes": p.stat().st_size})
    if not frames:
        raise ValueError(f"No readable rows in {path}")
    return pd.concat(frames, ignore_index=True), inventory

def safe_mean(x):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else np.nan

def percentile(x, q):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if len(a) else np.nan

def meal_mask(hours):
    return (((hours >= 6) & (hours < 10)) |
            ((hours >= 12) & (hours < 15)) |
            ((hours >= 18) & (hours < 22)))

def contiguous_runs(mask, valid_transition):
    """Return inclusive high-load event runs.

    A single valid high-load interval is retained as an event. A broken or
    irregular transition ends the previous event but does not discard the
    current timestamp's own reading.
    """
    mask = np.asarray(mask, dtype=bool)
    valid_transition = np.asarray(valid_transition, dtype=bool)
    runs, start = [], None
    for i, is_high in enumerate(mask):
        if start is not None and (not is_high or (i > 0 and not valid_transition[i])):
            runs.append((start, i - 1))
            start = None
        if is_high and start is None:
            start = i
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs

def interval_features(raw, energy_mode):
    d = raw.sort_values(["meter_id", "ts"], kind="stable").copy()
    ncols = [c for c in NUMERIC if c in d]
    # Chinmay feedback: averaging duplicate cumulative-counter readings can
    # manufacture a value that never existed. Keep the last source row in the
    # stable input order; raw-source provenance is not available in this schema.
    d = d.drop_duplicates(["meter_id", "label", "ts"], keep="last").copy()
    g = d.groupby("meter_id", sort=False)
    gap_min = g.ts.diff().dt.total_seconds() / 60
    d["gap_minutes"] = gap_min
    # Cadence is used only for transition/event continuity. An interval kWh
    # reading is independent of the preceding timestamp and must not be dropped
    # because the previous row is not 25-35 minutes earlier.
    d["valid_transition"] = gap_min.between(25, 35)
    d["valid_interval"] = d["valid_transition"]  # compatibility for transition logic
    d["interval_hours"] = 0.5

    energy_map = {
        "cumulative_energy_kwh_import": "energy_kwh",
        "cumulative_energy_kvah_import": "energy_kvah",
        "cumulative_energy_kwh_export": "energy_kwh_export",
        "cumulative_energy_kvah_export": "energy_kvah_export"
    }
    for src, dst in energy_map.items():
        if src not in d:
            d[dst] = np.nan
            continue
        v = pd.to_numeric(d[src], errors="coerce")
        if energy_mode == "counter":
            delta = v.groupby(d.meter_id).diff()
            # Counter reset/rollover or negative delta is invalid, not zero.
            delta = delta.where(delta >= 0)
            d[dst] = delta.where(d.valid_interval)
        else:
            # Interval import/export readings are independent per timestamp.
            # Keep valid nonnegative interval values; never difference them.
            d[dst] = v.where(v >= 0)
    d["active_power_kw"] = d.energy_kwh / 0.5
    # Do not mix signed instantaneous/average power with interval-derived kW.
    d["apparent_power_kva"] = d.energy_kvah / d.interval_hours
    d["power_factor"] = (d.energy_kwh / d.energy_kvah.replace(0, np.nan)).clip(0, 1)
    phase_pairs = [("voltage_vrn","current_ir"),("voltage_vyn","current_iy"),
                   ("voltage_vbn","current_ib")]
    current_cols = []
    kva_cols = []
    for i,(v,c) in enumerate(phase_pairs):
        if v in d and c in d:
            out=f"phase_{i}_kva"
            d[out]=(d[v]*d[c]/1000).where((d[v]>0)&(d[c]>=0))
            kva_cols.append(out); current_cols.append(c)
    d["phase_apparent_power_kva"] = d[kva_cols].sum(axis=1,min_count=1) if kva_cols else np.nan
    if current_cols:
        current_matrix = d[current_cols].to_numpy(dtype=float, copy=True)
        current_matrix[~np.isfinite(current_matrix) | (current_matrix < 0)] = np.nan
        d["maximum_phase_current_a"] = pd.DataFrame(
            current_matrix, index=d.index
        ).max(axis=1, skipna=True)
    else:
        d["maximum_phase_current_a"] = np.nan
    volts=[c for c in ("voltage_vrn","voltage_vyn","voltage_vbn") if c in d]
    d["mean_phase_voltage_v"] = d[volts].where(d[volts]>0).mean(axis=1) if volts else np.nan
    if volts:
        voltage_matrix = d[volts].to_numpy(dtype=float, copy=True)
        voltage_matrix[~np.isfinite(voltage_matrix) | (voltage_matrix <= 0)] = np.nan
        valid_voltage_count = np.sum(np.isfinite(voltage_matrix), axis=1)
        row_vmax = np.nanmax(np.where(np.isfinite(voltage_matrix), voltage_matrix, -np.inf), axis=1)
        row_vmin = np.nanmin(np.where(np.isfinite(voltage_matrix), voltage_matrix, np.inf), axis=1)
        row_vmean = np.divide(
            np.nansum(voltage_matrix, axis=1), valid_voltage_count,
            out=np.full(len(d), np.nan, dtype=float), where=valid_voltage_count > 0
        )
        imbalance = (row_vmax-row_vmin)/row_vmean*100
        d["voltage_imbalance_pct"] = np.where(valid_voltage_count >= 2, imbalance, np.nan)
    else:
        d["voltage_imbalance_pct"] = np.nan
    return d

def household_features(g):
    g=g.sort_values("ts").copy()
    g["hour"]=g.ts.dt.hour
    g["day"]=g.ts.dt.floor("D")
    hours=g.hour.to_numpy()
    meal=meal_mask(hours)
    power=pd.to_numeric(g.active_power_kw,errors="coerce").to_numpy(float)
    power=np.where(np.isfinite(power)&(power>=0),power,np.nan)
    pf=pd.to_numeric(g.power_factor,errors="coerce").to_numpy(float)
    # One consistent current definition throughout: maximum valid phase current.
    current=pd.to_numeric(g.maximum_phase_current_a,errors="coerce").to_numpy(float)
    valid=g.valid_interval.to_numpy(bool)
    energy=pd.to_numeric(g.energy_kwh,errors="coerce").to_numpy(float)
    energy=np.where(np.isfinite(energy) & (energy>=0),energy,np.nan)
    f={}
    for q in (5,20,50,75,95,99): f[f"p{q:02d}_kw"]=percentile(power,q)
    f["mean_kw"]=safe_mean(power); f["std_kw"]=float(np.nanstd(power)) if np.isfinite(power).any() else np.nan
    f["base_kw"]=f["p20_kw"]
    f["p95_over_median"]=f["p95_kw"]/max(f["p50_kw"],1e-6) if np.isfinite(f["p50_kw"]) else np.nan

    g["valid_energy"]=energy
    daily=g.groupby("day").valid_energy.agg(["sum","count"])
    daily["coverage"]=daily["count"]/48.0
    # Prefer observed daily totals only on days with >=80% coverage and
    # adequate spread across the day. This avoids scaling a narrow time window
    # into a misleading 48-slot daily estimate. Sparse fallback is explicitly
    # flagged and is used only when no sufficiently covered day exists.
    day_rows=[]
    for day, day_frame in g.groupby("day", sort=True):
        ok = day_frame["valid_energy"].notna()
        block_counts = day_frame.loc[ok].groupby(day_frame.loc[ok, "hour"] // 4).size()
        covered_blocks = int((block_counts >= 4).sum())
        valid_hours = day_frame.loc[ok, "hour"]
        meal_window_counts = [int(((valid_hours >= lo) & (valid_hours < hi)).sum())
                              for lo,hi in ((6,10),(12,15),(18,22))]
        count = int(ok.sum())
        day_rows.append({"day":day, "sum":day_frame.loc[ok,"valid_energy"].sum(),
                         "count":count, "coverage":count/48.0,
                         "covered_4h_blocks":covered_blocks,
                         "meal_windows_covered":int(sum(v >= 2 for v in meal_window_counts))})
    daily = pd.DataFrame(day_rows).set_index("day") if day_rows else pd.DataFrame(
        columns=["sum","count","coverage","covered_4h_blocks","meal_windows_covered"])
    good_days = daily[(daily["coverage"] >= COVERAGE_REQUIRED) &
                      (daily["covered_4h_blocks"] >= 5) &
                      (daily["meal_windows_covered"] >= 2)].copy()
    good_days["daily_kwh_estimate"] = good_days["sum"]
    sparse_days = daily[(daily["count"] >= 24) & ~daily.index.isin(good_days.index)].copy()
    sparse_days["daily_kwh_estimate"] = (sparse_days["sum"] /
        sparse_days["count"].replace(0,np.nan))*48.0
    used_days = good_days if len(good_days) else sparse_days
    f["daily_kwh_median"] = used_days["daily_kwh_estimate"].median() if len(used_days) else np.nan
    f["daily_kwh_cv"] = (used_days["daily_kwh_estimate"].std(ddof=0) /
        max(used_days["daily_kwh_estimate"].mean(),1e-6) if len(used_days)>1 else np.nan)
    f["dq_sparse_daily_fallback"] = int(len(good_days)==0 and len(sparse_days)>0)
    f["dq_days_accepted_daily"] = int(len(good_days))
    # Mean energy rate per observed clock hour. Aggregate the available
    # interval kWh within each day/hour first, then average only observed
    # day-hour bins; missing hours are not treated as zero and no total-energy
    # share is used.
    hourly_rows = pd.DataFrame({"day":g.day.to_numpy(), "hour":hours, "energy":energy})
    hourly_rows = hourly_rows[np.isfinite(hourly_rows.energy)]
    if len(hourly_rows):
        hourly_bins = hourly_rows.groupby(["day", "hour"]).energy.agg(["sum", "count"])
        hourly_bins["mean_kwh_per_hour"] = hourly_bins["sum"]/(hourly_bins["count"]*0.5)
        hourly_means = hourly_bins.groupby(level="hour")["mean_kwh_per_hour"].mean()
    else:
        hourly_means = pd.Series(dtype=float)
    for h in range(24):
        f[f"mean_energy_kwh_per_hour_{h:02d}"] = float(hourly_means.get(h, np.nan))
    for name,lo,hi in (("breakfast",6,10),("lunch",12,15),("dinner",18,22)):
        window_rows = hourly_rows[(hourly_rows.hour >= lo) & (hourly_rows.hour < hi)]
        if len(window_rows):
            per_day = window_rows.groupby("day").energy.agg(["sum", "count"])
            per_day_rate = per_day["sum"]/(per_day["count"]*0.5)
            f[f"{name}_mean_energy_kwh_per_observed_hour"] = safe_mean(per_day_rate)
        else:
            f[f"{name}_mean_energy_kwh_per_observed_hour"] = np.nan

    # Adjacent differences are usable only for true consecutive half-hour readings.
    dt=g.ts.diff().dt.total_seconds().to_numpy()/60
    dp=np.diff(power)
    step_valid=valid[1:] & valid[:-1] & np.isfinite(dp) & (dt[1:]>=25) & (dt[1:]<=35)
    meal_delta=meal[1:]
    abs_step=np.abs(dp)
    bands=np.zeros(len(dp),bool)
    for lo,hi in ((0,.10),(.10,.25),(.25,.50),(.50,.80)):
        bands |= step_valid & (abs_step>lo) & (abs_step<=hi)
    valid_transition_count=int(step_valid.sum())
    f["small_step_rate_per_100_valid_transitions"]=(
        100*bands.sum()/valid_transition_count if valid_transition_count else np.nan)
    f["small_step_meal_share"]=(np.sum(bands&meal_delta)/bands.sum() if bands.sum() else np.nan)
    f["small_step_band_0_10"]=np.sum(step_valid&(abs_step<=.10))
    f["small_step_band_10_25"]=np.sum(step_valid&(abs_step>.10)&(abs_step<=.25))
    f["small_step_band_25_50"]=np.sum(step_valid&(abs_step>.25)&(abs_step<=.50))
    f["small_step_band_50_80"]=np.sum(step_valid&(abs_step>.50)&(abs_step<=.80))
    f["pf_mean"]=safe_mean(pf); f["pf_p05"]=percentile(pf,5); f["pf_p25"]=percentile(pf,25)
    f["pf_meal_minus_nonmeal"]=(safe_mean(pf[meal])-safe_mean(pf[~meal])
                                  if np.isfinite(pf[meal]).any() and np.isfinite(pf[~meal]).any() else np.nan)
    mc=current[meal & np.isfinite(current) & (current >= 0)]
    for lo,hi,n in ((1,2,"1_2a"),(2,4,"2_4a"),(4,6,"4_6a"),(6,10,"6_10a")):
        f[f"meal_max_phase_current_share_{n}"] = float(np.mean((mc>=lo)&(mc<hi))) if len(mc) else np.nan
    nonmeal_current=current[(~meal) & np.isfinite(current) & (current >= 0)]
    f["meal_p95_max_phase_current_minus_nonmeal_median"]=(
        percentile(mc,95)-percentile(nonmeal_current,50)
        if len(mc) and len(nonmeal_current) else np.nan)
    f["current_max_phase_p95_a"]=percentile(g.maximum_phase_current_a,95)
    f["mean_voltage_v"]=safe_mean(g.mean_phase_voltage_v)
    f["voltage_imbalance_p95_pct"]=percentile(g.voltage_imbalance_pct,95)
    f["phase_apparent_power_p95_kva"]=percentile(g.phase_apparent_power_kva,95)
    base=f["base_kw"]
    valid_power=np.isfinite(power)
    for lo,hi,name in ((.5,1,"low"),(1,2,"mid"),(2,4,"high")):
        f[f"baseline_exceed_{name}_fraction"]=(
            np.mean((power[valid_power]>=base+lo)&(power[valid_power]<base+hi))
            if valid_power.any() and np.isfinite(base) else np.nan)
    f["baseline_exceed_1kw_fraction"]=(
        np.mean(power[valid_power]>=base+1) if valid_power.any() and np.isfinite(base) else np.nan)

    threshold=max(base+.5 if np.isfinite(base) else .5, percentile(power,75))
    high=np.isfinite(power)&(power>=threshold)
    runs=contiguous_runs(high,valid)
    # Keep one-interval events in the event inventory. Shape/flatness needs
    # at least two points, but event counts/fractions must not silently drop singles.
    run_values=[(a,b,power[a:b+1]) for a,b in runs]
    run_cv=[np.std(v)/max(np.mean(v),1e-6) for _,_,v in run_values if len(v)>=2]
    f["run_flatness"]=float(np.median(run_cv)) if run_cv else np.nan
    f["long_run_fraction"]=sum((b-a+1) for a,b,_ in run_values if (b-a+1)*30>=90)/max(valid_power.sum(),1)
    f["max_high_run_intervals"]=max((b-a+1 for a,b,_ in run_values),default=np.nan)
    valid_power_days=int(pd.Series(g.day.to_numpy()[valid_power]).nunique()) if valid_power.any() else 0
    f["high_load_event_count_per_valid_day"]=(len(run_values)/valid_power_days if valid_power_days else np.nan)
    f["single_interval_high_load_event_fraction"]=(
        float(sum(1 for a,b,_ in run_values if a==b)/len(run_values)) if run_values else np.nan)
    f["median_high_load_event_peak_kw"]=(
        float(np.median([np.nanmax(v) for _,_,v in run_values])) if run_values else np.nan)
    f["median_high_load_event_duration_minutes"]=(
        float(np.median([(b-a+1)*30 for a,b,_ in run_values])) if run_values else np.nan)

    # Coarse AC/geyser context markers. They are context proxies, not appliance labels.
    # Build a residual view by setting those marked intervals aside, as in Chinmay's PDF.
    ac_like_mask=np.zeros(len(g),dtype=bool)
    geyser_like_mask=np.zeros(len(g),dtype=bool)
    for a,b,v in run_values:
        duration=(b-a+1)*30
        flatness=(np.std(v)/max(np.mean(v),1e-6)) if len(v)>=2 else np.nan
        if duration>=90 and np.isfinite(flatness) and flatness<.15:
            ac_like_mask[a:b+1]=True
        if 15<=duration<=60 and hours[a] in range(5,10) and np.isfinite(flatness) and flatness<.15:
            geyser_like_mask[a:b+1]=True
    context_mask=ac_like_mask|geyser_like_mask
    f["ac_like_fraction"]=float(ac_like_mask.sum()/max(valid_power.sum(),1))
    f["geyser_like_fraction"]=float(geyser_like_mask.sum()/max(valid_power.sum(),1))
    residual_power=power[(~context_mask)&valid_power]
    f["residual_p95_kw"]=percentile(residual_power,95)
    f["residual_p50_kw"]=percentile(residual_power,50)
    f["residual_p95_over_median"]=(
        f["residual_p95_kw"]/max(f["residual_p50_kw"],1e-6)
        if np.isfinite(f["residual_p50_kw"]) else np.nan)
    residual_high=high&(~context_mask)
    residual_runs=contiguous_runs(residual_high,valid)
    f["residual_high_event_rate_per_valid_day"]=(
        len(residual_runs)/valid_power_days if valid_power_days else np.nan)
    residual_current_ok=(~context_mask)&np.isfinite(current)&(current>=0)
    residual_meal_ok=residual_current_ok&meal
    residual_nonmeal_ok=residual_current_ok&(~meal)
    residual_band=(current>=6.0)&(current<=10.0)
    f["residual_meal_current_6_10a_fraction"]=(
        float((residual_band&residual_meal_ok).sum()/residual_meal_ok.sum())
        if residual_meal_ok.any() else np.nan)
    f["residual_nonmeal_current_6_10a_fraction"]=(
        float((residual_band&residual_nonmeal_ok).sum()/residual_nonmeal_ok.sum())
        if residual_nonmeal_ok.any() else np.nan)
    paired=0
    for i in range(len(dp)-1):
        if step_valid[i] and step_valid[i+1] and .10<=dp[i]<=.80 and -.80<=dp[i+1]<=-.10:
            paired+=1
    f["paired_pulse_rate_per_100_valid_transitions"]=(
        100*paired/valid_transition_count if valid_transition_count else np.nan)
    # PF joint-change JS divergence; invalid/gap transitions are masked.
    dpf=np.diff(pf); joint_valid=step_valid & np.isfinite(dpf)
    js=[]
    if joint_valid.sum()>=8:
        bp=np.digitize(dp,[-.8,-.2,.2,.8]); bf=np.digitize(dpf,[-.15,-.05,.05,.15])
        code=bp*5+bf
        ref=np.bincount(code[joint_valid],minlength=25)+1
        ref=ref/ref.sum()
        for day in pd.unique(g.day.iloc[1:]):
            m=(g.day.iloc[1:].to_numpy()==day)&joint_valid
            if m.sum()>=4:
                hist=np.bincount(code[m],minlength=25)+1; hist=hist/hist.sum()
                mid=(ref+hist)/2
                kl1=np.sum(ref*np.log2(ref/mid)); kl2=np.sum(hist*np.log2(hist/mid))
                js.append(.5*(kl1+kl2))
    f["daily_joint_delta_pf_js_p90"]=percentile(js,90)
    # Chinmay feedback: lag 7 must mean seven calendar days, not seven
    # surviving observations. Reindex to a complete daily calendar first.
    if len(used_days):
        calendar = used_days["daily_kwh_estimate"].sort_index().asfreq("D")
        paired = pd.concat([calendar.rename("today"), calendar.shift(7).rename("seven_days_prior")], axis=1).dropna()
        f["weekly_energy_autocorr"]=(paired["today"].corr(paired["seven_days_prior"])
            if len(paired)>=7 and paired["today"].nunique()>1 and paired["seven_days_prior"].nunique()>1 else np.nan)
    else:
        f["weekly_energy_autocorr"] = np.nan
    # Experiment 14 current-event features. Use maximum phase current everywhere.
    # A single valid 30-minute reading is an event; no two-reading run is required.
    max_phase_current = current
    current_ok = np.isfinite(max_phase_current) & (max_phase_current >= 0)
    day_values = g.day.to_numpy()
    valid_current_days = int(pd.Series(day_values[current_ok]).nunique()) if current_ok.any() else 0
    meal_valid = meal & current_ok
    nonmeal_valid = (~meal) & current_ok
    band_6_10 = current_ok & (max_phase_current >= 6.0) & (max_phase_current <= 10.0)
    f["current_gt6a_fraction"] = float(np.mean(max_phase_current[current_ok] > 6.0)) if current_ok.any() else np.nan
    f["current_gt8a_fraction"] = float(np.mean(max_phase_current[current_ok] > 8.0)) if current_ok.any() else np.nan
    f["current_6_10a_fraction"] = float(band_6_10.sum()/current_ok.sum()) if current_ok.any() else np.nan
    f["meal_current_6_10a_fraction"] = float((band_6_10 & meal).sum()/meal_valid.sum()) if meal_valid.any() else np.nan
    f["nonmeal_current_6_10a_fraction"] = float((band_6_10 & ~meal).sum()/nonmeal_valid.sum()) if nonmeal_valid.any() else np.nan
    f["meal_minus_nonmeal_current_6_10a_fraction"] = (
        f["meal_current_6_10a_fraction"] - f["nonmeal_current_6_10a_fraction"]
        if np.isfinite(f["meal_current_6_10a_fraction"]) and np.isfinite(f["nonmeal_current_6_10a_fraction"]) else np.nan)
    f["current_6_10a_events_per_valid_day"] = float(band_6_10.sum()/valid_current_days) if valid_current_days else np.nan
    # Count threshold-crossing events, including isolated one-interval events.
    # A new event starts after a <=4 A reading or after a missing/irregular gap.
    starts = 0
    for i in np.flatnonzero(current_ok & (max_phase_current > 4.0)):
        if (i == 0 or day_values[i] != day_values[i-1] or not current_ok[i-1]
                or not valid[i] or max_phase_current[i-1] <= 4.0):
            starts += 1
    f["current_gt4a_starts_per_day"] = starts / valid_current_days if valid_current_days else np.nan
    window_defs = (("breakfast",6,10),("lunch",12,15),("dinner",18,22))
    for name,lo,hi in window_defs:
        in_window = (hours >= lo) & (hours < hi)
        denom = in_window & current_ok
        band = denom & (max_phase_current >= 6.0) & (max_phase_current <= 10.0)
        f[f"{name}_current_6_10a_fraction"] = float(band.sum()/denom.sum()) if denom.any() else np.nan
        # Each qualifying reading is counted independently as a 30-minute event.
        valid_days_window = int(pd.Series(day_values[denom]).nunique()) if denom.any() else 0
        f[f"{name}_current_6_10a_events_per_valid_day"] = (
            float(band.sum()/valid_days_window) if valid_days_window else np.nan)
    f["nonmeal_current_gt6a_fraction"] = (
        float(((max_phase_current > 6.0) & nonmeal_valid).sum()/nonmeal_valid.sum()) if nonmeal_valid.any() else np.nan)
    f["nonmeal_current_gt8a_fraction"] = (
        float(((max_phase_current > 8.0) & nonmeal_valid).sum()/nonmeal_valid.sum()) if nonmeal_valid.any() else np.nan)

    # Active phase counts: count only phases with a valid current measurement.
    phase_current_arrays = [pd.to_numeric(g[c], errors="coerce").to_numpy(float)
                            for c in ("current_ir", "current_iy", "current_ib") if c in g]
    if phase_current_arrays:
        phase_current_matrix = np.column_stack(phase_current_arrays)
        phase_valid = np.isfinite(phase_current_matrix) & (phase_current_matrix >= 0)
        active_counts = np.sum(phase_valid & (phase_current_matrix > 0), axis=1)
        rows_with_valid_current = phase_valid.any(axis=1)
        rows_with_two_valid_currents = phase_valid.sum(axis=1) >= 2
        f["active_phase_count_mean"] = safe_mean(active_counts[rows_with_valid_current])
        # A row with only one measured phase cannot establish whether two phases
        # were active, so exclude it from this fraction's denominator.
        f["active_phase_count_ge2_fraction"] = (
            float(np.mean(active_counts[rows_with_two_valid_currents] >= 2))
            if rows_with_two_valid_currents.any() else np.nan)
    else:
        f["active_phase_count_mean"] = np.nan
        f["active_phase_count_ge2_fraction"] = np.nan

    # Quality fields are report-only.
    f["dq_intervals"]=len(g); f["dq_valid_intervals"]=int(valid.sum())
    f["dq_days"]=g.day.nunique()
    f["dq_days_with_valid_energy"]=int((daily["count"]>0).sum())
    f["dq_days_80pct_coverage"]=int((daily.coverage>=COVERAGE_REQUIRED).sum())
    f["dq_mean_daily_coverage"]=daily.coverage.mean() if len(daily) else np.nan
    f["dq_missing_pf_fraction"]=np.mean(~np.isfinite(pf))
    f["dq_missing_current_fraction"]=np.mean(~np.isfinite(current))
    f["dq_missing_voltage_fraction"]=np.mean(~np.isfinite(g.mean_phase_voltage_v))
    f["dq_gap_fraction"]=np.mean(~valid)
    return pd.Series(f)

def make_household_table(data):
    rows=[]
    for (meter,label),g in data.groupby(["meter_id","label"],sort=False):
        feat=household_features(g)
        feat["household_id"]=str(meter); feat["label"]=int(label)
        rows.append(feat)
    if not rows: raise ValueError("No household features were generated")
    return pd.DataFrame(rows).set_index("household_id")

def cluster_candidate(X,k,use_pca,seed):
    scaler=StandardScaler()
    Z=scaler.fit_transform(X)
    pca=None
    if use_pca and min(Z.shape)>1:
        ncomp=min(Z.shape[1],max(1,int(np.searchsorted(np.cumsum(PCA().fit(Z).explained_variance_ratio_),.95)+1)))
        pca=PCA(n_components=ncomp,random_state=seed).fit(Z)
        Z=pca.transform(Z)
    km=KMeans(n_clusters=k,n_init=20,random_state=seed)
    labels=km.fit_predict(Z)
    return labels,scaler,pca,km,Z

def choose_cluster(X,min_fraction=.10):
    """Select a stable clustering using household subsampling.

    Chinmay feedback: repeated seeds on identical rows only measure
    initialization sensitivity. Here each candidate is refit on 80% household
    subsamples and ARI is calculated on the shared households. If no candidate
    clears the stability gate, the safe fallback is one cluster (no unreliable
    archetype signal), rather than forcing a two-cluster solution.
    """
    X=np.asarray(X,dtype=float)
    n=len(X)
    if n < 10 or np.unique(X,axis=0).shape[0] < 2:
        scaler=StandardScaler().fit(X); z=scaler.transform(X)
        km=KMeans(n_clusters=1,n_init=1,random_state=42).fit(z)
        return {"scaler":scaler,"pca":None,"km":km,"k":1,"labels":km.labels_,
                "ari":np.nan,"silhouette":np.nan,"stability":False,
                "candidate_scores":[],
                "stability_method":"one_cluster_fallback_insufficient_data"}
    min_size=max(2,int(np.ceil(n*min_fraction)))
    candidates=[]
    rng_seeds=SEEDS
    for use_pca in (False,True):
        for k in range(2,min(6,n//min_size)+1):
            runs=[]; silhouettes=[]; valid_candidate=True
            for seed in rng_seeds:
                rng=np.random.default_rng(seed+1009*k+(10000 if use_pca else 0))
                sample_size=max(k*min_size,int(np.ceil(.80*n)))
                sample_size=min(sample_size,n)
                idx=np.sort(rng.choice(n,size=sample_size,replace=False))
                try:
                    lab,_,_,_,z=cluster_candidate(X[idx],k,use_pca,seed)
                except Exception:
                    valid_candidate=False; break
                if np.bincount(lab,minlength=k).min()<max(2,int(np.ceil(len(idx)*min_fraction))):
                    valid_candidate=False; break
                runs.append((idx,lab))
                silhouettes.append(silhouette_score(z,lab) if len(np.unique(lab))>1 else np.nan)
            if not valid_candidate or len(runs)<len(rng_seeds):
                continue
            aris=[]
            for (idx_a,lab_a),(idx_b,lab_b) in combinations(runs,2):
                common,ia,ib=np.intersect1d(idx_a,idx_b,return_indices=True)
                if len(common)>=max(10,3*k):
                    aris.append(adjusted_rand_score(lab_a[ia],lab_b[ib]))
            if not aris:
                continue
            mean_ari=float(np.mean(aris)); mean_sil=float(np.nanmean(silhouettes))
            candidates.append((mean_ari,mean_sil,use_pca,k))
    candidate_scores=[{"mean_subsample_ari":float(c[0]),"mean_silhouette":float(c[1]),
                       "method":"StandardScaler+PCA95+KMeans" if c[2] else "StandardScaler+KMeans",
                       "k":int(c[3]),"passed_stability_gate":bool(c[0]>=.75)}
                      for c in candidates]
    accepted=[c for c in candidates if c[0]>=.75]
    if not accepted:
        scaler=StandardScaler().fit(X); z=scaler.transform(X)
        km=KMeans(n_clusters=1,n_init=1,random_state=42).fit(z)
        return {"scaler":scaler,"pca":None,"km":km,"k":1,"labels":km.labels_,
                "ari":max((c[0] for c in candidates),default=np.nan),
                "silhouette":np.nan,"stability":False,"candidate_scores":candidate_scores,
                "stability_method":"80pct_household_subsampling_no_candidate_passed_ARI_0.75"}
    ari,sil,use_pca,k=max(accepted,key=lambda x:(x[0],x[1],not x[2]))
    lab,sc,pca,km,z=cluster_candidate(X,k,use_pca,42)
    # Recheck the minimum-size constraint on the final full-training fit too.
    if np.bincount(lab,minlength=k).min() < min_size:
        scaler=StandardScaler().fit(X); z=scaler.transform(X)
        km=KMeans(n_clusters=1,n_init=1,random_state=42).fit(z)
        return {"scaler":scaler,"pca":None,"km":km,"k":1,"labels":km.labels_,
                "ari":ari,"silhouette":np.nan,"stability":False,"candidate_scores":candidate_scores,
                "stability_method":"full_training_cluster_below_10pct_fallback"}
    sil_full=silhouette_score(z,lab) if len(np.unique(lab))>1 else np.nan
    return {"scaler":sc,"pca":pca,"km":km,"k":k,"labels":lab,
            "ari":ari,"silhouette":sil_full,"stability":True,
            "candidate_scores":candidate_scores,
            "stability_method":"80pct_household_subsampling"}

def transform_cluster(model,X):
    z=model["scaler"].transform(X)
    if model["pca"] is not None: z=model["pca"].transform(z)
    labels=model["km"].predict(z)
    dist=np.linalg.norm(z-model["km"].cluster_centers_[labels],axis=1)
    return labels,dist

def cluster_feature_profiles(cluster_ids, labels, features):
    """Training-partition-only cluster sizes, label rates and feature medians."""
    rows=[]
    ids=np.asarray(cluster_ids); yy=np.asarray(labels)
    for cl in sorted(np.unique(ids)):
        m=ids==cl
        row={"cluster":int(cl),"n":int(m.sum()),"cluster_fraction":float(m.mean()),
             "positive":int(yy[m].sum()),"negative":int(m.sum()-yy[m].sum()),
             "positive_rate":float(yy[m].mean()) if m.sum() else np.nan}
        for col in features.columns:
            row[f"median_{col}"]=pd.to_numeric(features.iloc[np.where(m)[0]][col],errors="coerce").median()
        rows.append(row)
    return rows

def cluster_label_separation(cluster_ids, labels):
    """Training-fold label separation summary; never used outside that fold."""
    ids=np.asarray(cluster_ids); yy=np.asarray(labels)
    rates=[float(yy[ids==cl].mean()) for cl in np.unique(ids) if np.any(ids==cl)]
    return {"positive_rate_min":min(rates) if rates else np.nan,
            "positive_rate_max":max(rates) if rates else np.nan,
            "positive_rate_range":(max(rates)-min(rates)) if rates else np.nan,
            "n_clusters_with_both_classes":int(sum(
                (yy[ids==cl].sum()>0) and ((ids==cl).sum()-yy[ids==cl].sum()>0)
                for cl in np.unique(ids)))}


def select_stage2_features_training_only(train):
    """Drop all-missing, constant and near-duplicate Stage-2 features using train rows only."""
    candidates=[c for c in STAGE2_FEATURES if c in train and train[c].notna().any()]
    retained=[]; dropped=[]
    for c in candidates:
        x=pd.to_numeric(train[c],errors="coerce")
        if x.notna().mean()<0.05:
            dropped.append({"feature":c,"reason":"more than 95% missing"}); continue
        if x.nunique(dropna=True)<=1:
            dropped.append({"feature":c,"reason":"constant in training fold"}); continue
        if retained:
            tmp=pd.concat([train[retained],x.rename(c)],axis=1).apply(pd.to_numeric,errors="coerce")
            corr=tmp.corr(method="spearman")[c].drop(labels=[c],errors="ignore").abs()
            if len(corr) and corr.max()>=0.98:
                prior=corr.idxmax()
                dropped.append({"feature":c,"reason":f"near-duplicate with {prior} (|Spearman r| >= 0.98)"})
                continue
        retained.append(c)
    return retained,dropped

def fit_archetypes(train,apply,y_train,seed=42):
    """Fit all unsupervised objects on train only; prevalence uses train labels only."""
    s1=[c for c in STAGE1_FEATURES if c in train and train[c].notna().any()]
    if not s1:
        # Extremely sparse energy data: retain households and let the available
        # Stage-2 measurements drive the downstream model. A constant zero
        # placeholder is used only for the Stage-1 geometry, not as measured use.
        train = train.copy(); apply = apply.copy()
        train["_stage1_no_energy_data"] = 0.0
        apply["_stage1_no_energy_data"] = 0.0
        s1 = ["_stage1_no_energy_data"]
    imp1=SimpleImputer(strategy="median", keep_empty_features=True).fit(train[s1])
    x1=imp1.transform(train[s1]); xv1=imp1.transform(apply[s1])
    c1=choose_cluster(x1)
    l1,d1=transform_cluster(c1,x1); lv1,dv1=transform_cluster(c1,xv1)
    s2,s2_dropped=select_stage2_features_training_only(train)
    if len(s2)<1:
        # No reliable Stage-2 feature is present in this training fold. Keep
        # every household; mark Stage 2 as unavailable rather than failing.
        alpha=20.0; global_rate=float(np.mean(y_train))
        global_loo=(np.sum(y_train)-y_train)/max(len(y_train)-1,1)
        prev_train=global_loo
        prev_apply=np.full(len(apply),global_rate)
        # Only continuous distances and smoothed prevalence enter the classifier.
        train_add=np.column_stack([d1,np.zeros(len(train)),prev_train])
        apply_add=np.column_stack([dv1,np.zeros(len(apply)),prev_apply])
        info={"stage1":{"k":c1["k"],"ari":c1["ari"],"silhouette":c1["silhouette"],
                "stability_passed":c1["stability"],"stability_method":c1.get("stability_method"),
                "candidate_scores":c1.get("candidate_scores",[]),"features_used":s1},
              "stage2_features_retained":[],"stage2_features_dropped":s2_dropped,
              "stage2":{"unavailable":True,"reason":"No variable Stage-2 features in training fold"}}
        return train_add,apply_add,info
    a_train=np.full(len(train),-1,int); a_apply=np.full(len(apply),-1,int)
    dist_train=np.zeros(len(train)); dist_apply=np.zeros(len(apply))
    info={"stage1":{"k":c1["k"],"ari":c1["ari"],"silhouette":c1["silhouette"],
                    "stability_passed":c1["stability"],"stability_method":c1.get("stability_method"),
                    "candidate_scores":c1.get("candidate_scores",[]),"features_used":s1,
                    "cluster_profiles":cluster_feature_profiles(l1,y_train,train[s1]),
                    "label_separation_train_only":cluster_label_separation(l1,y_train)},
          "stage2_features_retained":s2,"stage2_features_dropped":s2_dropped,"stage2":{}}
    offset=0
    for regime in sorted(np.unique(l1)):
        it=np.where(l1==regime)[0]; ia=np.where(lv1==regime)[0]
        if len(it)<max(20,6):
            a_train[it]=offset; a_apply[ia]=offset
            info["stage2"][str(regime)]={"fallback":True,"n_train":len(it),
                "cluster_profiles":cluster_feature_profiles(np.zeros(len(it),dtype=int),y_train[it],train.iloc[it][s2])}
            offset+=1; continue
        imp=SimpleImputer(strategy="median", keep_empty_features=True).fit(train.iloc[it][s2])
        xt=imp.transform(train.iloc[it][s2])
        xa=imp.transform(apply.iloc[ia][s2]) if len(ia) else np.empty((0,len(s2)))
        c2=choose_cluster(xt)
        lt,dt=transform_cluster(c2,xt)
        la,da=transform_cluster(c2,xa) if len(ia) else (np.array([],int),np.array([]))
        a_train[it]=lt+offset; a_apply[ia]=la+offset
        dist_train[it]=dt; dist_apply[ia]=da
        info["stage2"][str(regime)]={"k":c2["k"],"ari":c2["ari"],
             "silhouette":c2["silhouette"],"stability_passed":c2["stability"],
             "stability_method":c2.get("stability_method"),
             "candidate_scores":c2.get("candidate_scores",[]),"n_train":len(it),"features":s2,
             "cluster_profiles":cluster_feature_profiles(lt,y_train[it],train.iloc[it][s2]),
             "label_separation_train_only":cluster_label_separation(lt,y_train[it])}
        offset+=c2["k"]
    # Smoothed leave-one-out prevalence for training rows; train-only prevalence for apply rows.
    counts=np.bincount(a_train,minlength=max(offset,1)).astype(float)
    positives=np.bincount(a_train,weights=y_train,minlength=max(offset,1)).astype(float)
    alpha=20.0
    # Cross-fitted leave-one-household-out target encoding. Crucially, the
    # global prior also excludes the row's own label (not just its cluster count).
    n_train=len(y_train)
    global_loo=(y_train.sum()-y_train)/max(n_train-1,1)
    cluster_pos_loo=positives[a_train]-y_train
    cluster_n_loo=counts[a_train]-1
    prev_train=(cluster_pos_loo+alpha*global_loo)/(cluster_n_loo+alpha)
    global_rate=float(np.mean(y_train))
    prev_apply=(positives[a_apply]+alpha*global_rate)/(counts[a_apply]+alpha)
    # Cluster IDs are diagnostics only. Classifier receives exactly:
    # Stage-1 centroid distance, Stage-2 centroid distance, smoothed prevalence.
    train_add=np.column_stack([d1,dist_train,prev_train])
    apply_add=np.column_stack([dv1,dist_apply,prev_apply])
    return train_add,apply_add,info

def metrics(y,p,t):
    pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"threshold":float(t),"f1":f1_score(y,pred,zero_division=0),
      "precision":precision_score(y,pred,zero_division=0),
      "recall":recall_score(y,pred,zero_division=0),
      "accuracy":accuracy_score(y,pred),
      "specificity":float(tn/(tn+fp)) if (tn+fp) else np.nan,
      "balanced_accuracy":float((recall_score(y,pred,zero_division=0) + (tn/(tn+fp) if (tn+fp) else 0.0))/2),
      "roc_auc":roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,
      "average_precision":average_precision_score(y,p) if len(np.unique(y))==2 else np.nan,
      "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp)}

def make_base_matrices(train,valid,cols):
    im=SimpleImputer(strategy="median",keep_empty_features=True)
    sc=RobustScaler()
    xt=im.fit_transform(train[cols].replace([np.inf,-np.inf],np.nan))
    xv=im.transform(valid[cols].replace([np.inf,-np.inf],np.nan))
    return sc.fit_transform(xt),sc.transform(xv)

def select_archetype_columns(ar, config):
    """Select leakage-safe continuous archetype features; no cluster one-hot IDs."""
    if config == "meter_plus_stage1":
        return ar[:, :1]
    if config == "meter_plus_stage2_distance":
        return ar[:, 1:2]
    if config == "meter_plus_stage2_prevalence":
        return ar[:, 2:3]
    if config == "meter_plus_stage2_distance_and_prevalence":
        return ar[:, 1:3]
    if config == "meter_plus_stage2":
        return ar[:, 1:3]
    if config == "meter_plus_both":
        return ar[:, :3]
    return np.empty((len(ar),0))



def candidate_models(seed):
    """Small, controlled model set; no model is assumed to be best."""
    return [
        ("logistic_unweighted_C0.1",
         LogisticRegression(C=0.1, class_weight=None, solver="liblinear", max_iter=5000)),
        ("logistic_unweighted_C1",
         LogisticRegression(C=1.0, class_weight=None, solver="liblinear", max_iter=5000)),
        ("logistic_positive_weight_0.75_C0.1",
         LogisticRegression(C=0.1, class_weight={0: 1.0, 1: 0.75},
                            solver="liblinear", max_iter=5000)),
        ("logistic_positive_weight_0.75_C1",
         LogisticRegression(C=1.0, class_weight={0: 1.0, 1: 0.75},
                            solver="liblinear", max_iter=5000)),
        ("random_forest_shallow",
         RandomForestClassifier(
             n_estimators=350, max_depth=3, min_samples_leaf=12,
             max_features="sqrt", class_weight="balanced_subsample",
             random_state=seed, n_jobs=-1
         )),
        ("hist_gradient_boosting_regularized",
         HistGradientBoostingClassifier(
             learning_rate=0.04, max_iter=120, max_leaf_nodes=7,
             min_samples_leaf=20, l2_regularization=3.0,
             early_stopping=False, random_state=seed
         )),
    ]


def choose_threshold_with_recall_floor(y_true, probabilities, recall_floor):
    """Choose the best F1 threshold subject to a minimum inner-OOF recall."""
    thresholds = np.unique(np.r_[
        np.linspace(0.03, 0.97, 189),
        np.quantile(probabilities, np.linspace(0.02, 0.98, 97))
    ])
    rows = []
    for threshold in thresholds:
        m = metrics(y_true, probabilities, float(threshold))
        rows.append(m)
    feasible = [r for r in rows if r["recall"] >= recall_floor]
    if feasible:
        # Primary: F1. Tie-break: precision, then recall, then specificity.
        best = max(feasible, key=lambda r: (
            r["f1"], r["precision"], r["recall"], r["specificity"]
        ))
        best["recall_floor_met"] = True
        return best, pd.DataFrame(rows)
    # If no threshold meets the recall floor, choose the highest-recall
    # threshold and mark the constraint failure clearly.
    best = max(rows, key=lambda r: (
        r["recall"], r["f1"], r["precision"]
    ))
    best["recall_floor_met"] = False
    return best, pd.DataFrame(rows)


def run_nested_cv(H, folds, seed, out, recall_floor=0.72):
    y = H.label.to_numpy(int)

    # Same household features and clustering representation as the previous run.
    # Compare a plain feature model, Stage-2 prevalence, and the full two-stage
    # representation. All clustering and preprocessing are refit within folds.
    configs = {
        "corrected_core_meter_only": ("meter_only", CORE_MODEL_FEATURES),
        "corrected_core_stage2_prevalence": ("meter_plus_stage2_prevalence", CORE_MODEL_FEATURES),
        "current_band_full_two_stage": ("meter_plus_both", MODEL_FEATURES),
    }

    outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pred_rows, fold_rows, cluster_rows, selection_rows = [], [], [], []
    threshold_rows, curve_rows = [], []

    for fold, (tr, va) in enumerate(outer.split(H, y), 1):
        LOG.info("Outer fold %d/%d", fold, folds)
        trH, vaH = H.iloc[tr].copy(), H.iloc[va].copy()
        ytr, yva = y[tr], y[va]
        inner_n = min(4, int(np.bincount(ytr).min()))
        inner = StratifiedKFold(n_splits=inner_n, shuffle=True, random_state=seed + fold)

        for config, (archetype_config, feature_set) in configs.items():
            cols = [c for c in feature_set if c in H.columns]
            if not cols:
                raise ValueError(f"No model features available for {config}")

            # Build fold-local matrices once for each inner split and reuse them
            # across candidate classifiers.
            inner_cache = []
            for inner_fold, (itr, iva) in enumerate(inner.split(trH, ytr), 1):
                a, b = trH.iloc[itr], trH.iloc[iva]
                xa, xb = make_base_matrices(a, b, cols)
                cinfo = {}
                if archetype_config != "meter_only":
                    ar_a, ar_b, cinfo = fit_archetypes(
                        a, b, ytr[itr], seed=seed + fold * 100 + inner_fold
                    )
                    selected_a = select_archetype_columns(ar_a, archetype_config)
                    selected_b = select_archetype_columns(ar_b, archetype_config)
                    arch_scaler = RobustScaler().fit(selected_a)
                    xa = np.column_stack([xa, arch_scaler.transform(selected_a)])
                    xb = np.column_stack([xb, arch_scaler.transform(selected_b)])
                inner_cache.append((iva, xa, xb, ytr[itr]))

            best_choice = None
            best_inner_predictions = None
            best_curve = None
            for model_name, prototype in candidate_models(seed + fold):
                inner_prob = np.full(len(tr), np.nan)
                for inner_idx, (iva, xa, xb, y_inner_train) in enumerate(inner_cache):
                    # Fresh estimator per inner split.
                    model = clone_estimator(prototype)
                    model.fit(xa, y_inner_train)
                    inner_prob[iva] = model.predict_proba(xb)[:, 1]

                if not np.isfinite(inner_prob).all():
                    raise RuntimeError(
                        f"Incomplete inner OOF probabilities for {config}/{model_name}"
                    )

                selected, curve = choose_threshold_with_recall_floor(
                    ytr, inner_prob, recall_floor
                )
                # Compare candidates on inner OOF only. The threshold is not
                # selected using the outer validation labels.
                rank = (
                    selected["f1"], selected["precision"], selected["recall"],
                    selected["specificity"]
                )
                if best_choice is None or rank > best_choice["rank"]:
                    best_choice = {
                        "rank": rank, "model_name": model_name,
                        "prototype": prototype, "threshold_result": selected,
                        "inner_prob": inner_prob
                    }
                    best_inner_predictions = inner_prob.copy()
                    best_curve = curve.copy()

            selected = best_choice["threshold_result"]
            best_t = float(selected["threshold"])
            model_name = best_choice["model_name"]
            selection_rows.append({
                "fold": fold, "configuration": config,
                "selected_model": model_name,
                "selected_threshold": best_t,
                "inner_oof_f1": selected["f1"],
                "inner_oof_precision": selected["precision"],
                "inner_oof_recall": selected["recall"],
                "inner_oof_specificity": selected["specificity"],
                "recall_floor": recall_floor,
                "recall_floor_met": selected["recall_floor_met"]
            })
            curve_out = best_curve.copy()
            curve_out["fold"] = fold
            curve_out["configuration"] = config
            curve_out["selected_model"] = model_name
            curve_rows.append(curve_out)

            # Refit final fold representation on outer training households only.
            xa, xb = make_base_matrices(trH, vaH, cols)
            cinfo = {}
            if archetype_config != "meter_only":
                ar_a, ar_b, cinfo = fit_archetypes(
                    trH, vaH, ytr, seed=seed + fold
                )
                selected_a = select_archetype_columns(ar_a, archetype_config)
                selected_b = select_archetype_columns(ar_b, archetype_config)
                arch_scaler = RobustScaler().fit(selected_a)
                xa = np.column_stack([xa, arch_scaler.transform(selected_a)])
                xb = np.column_stack([xb, arch_scaler.transform(selected_b)])

            final_model = clone_estimator(best_choice["prototype"])
            final_model.fit(xa, ytr)
            prob = final_model.predict_proba(xb)[:, 1]
            met = metrics(yva, prob, best_t)

            fold_rows.append({
                "fold": fold, "configuration": config,
                "selected_model": model_name,
                "n_train": len(tr), "n_validation": len(va),
                "inner_F1": selected["f1"],
                "inner_precision": selected["precision"],
                "inner_recall": selected["recall"],
                "inner_recall_floor_met": selected["recall_floor_met"],
                **met
            })

            for i, idx in enumerate(va):
                pred_rows.append({
                    "household_id": H.index[idx], "fold": fold,
                    "configuration": config, "selected_model": model_name,
                    "actual_label": int(yva[i]), "probability": float(prob[i]),
                    "predicted_label": int(prob[i] >= best_t),
                    "threshold": best_t
                })
            if cinfo:
                cluster_rows.append({
                    "fold": fold, "configuration": config,
                    "cluster_diagnostics": json.dumps(cinfo, default=str)
                })

    folds_df = pd.DataFrame(fold_rows)
    preds = pd.DataFrame(pred_rows)
    folds_df.to_csv(out / "fold_metrics.csv", index=False)
    preds.to_csv(out / "oof_predictions.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(out / "inner_model_and_threshold_selection.csv", index=False)
    pd.concat(curve_rows, ignore_index=True).to_csv(out / "inner_threshold_curves.csv", index=False)

    summary = []
    for cfg, g in folds_df.groupby("configuration"):
        row = {"configuration": cfg, "folds": len(g)}
        for col in ("f1", "precision", "recall", "specificity",
                    "balanced_accuracy", "accuracy", "roc_auc", "average_precision"):
            row[col + "_fold_mean"] = g[col].mean()
            row[col + "_fold_std"] = g[col].std(ddof=1)
        for col in ("TP", "FP", "TN", "FN"):
            row[col + "_total"] = g[col].sum()
        gp = preds[preds.configuration == cfg]
        yt = gp.actual_label.to_numpy(int)
        yp = gp.predicted_label.to_numpy(int)
        row["pooled_oof_f1"] = f1_score(yt, yp, zero_division=0)
        row["pooled_oof_precision"] = precision_score(yt, yp, zero_division=0)
        row["pooled_oof_recall"] = recall_score(yt, yp, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        row.update({
            "pooled_oof_TN": int(tn), "pooled_oof_FP": int(fp),
            "pooled_oof_FN": int(fn), "pooled_oof_TP": int(tp)
        })
        summary.append(row)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out / "aggregate_metrics.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(out / "fold_clustering_diagnostics.csv", index=False)

    error_frames = []
    for cfg, g in preds.groupby("configuration"):
        g = g.copy()
        g["error_type"] = np.select(
            [(g.actual_label == 1) & (g.predicted_label == 1),
             (g.actual_label == 0) & (g.predicted_label == 0),
             (g.actual_label == 0) & (g.predicted_label == 1)],
            ["TP", "TN", "FP"], default="FN"
        )
        g.to_csv(out / f"oof_predictions_{cfg}.csv", index=False)
        error_frames.append(g[g.error_type.isin(["FP", "FN"])])
    pd.concat(error_frames, ignore_index=True).to_csv(
        out / "false_positive_false_negative_all_configs.csv", index=False
    )

    # Explicit comparison with the all-positive reference.
    baseline_f1 = f1_score(y, np.ones_like(y), zero_division=0)
    baseline = pd.DataFrame([{
        "baseline": "predict_every_household_positive",
        "households": len(y), "positive_households": int(y.sum()),
        "negative_households": int((y == 0).sum()),
        "precision": precision_score(y, np.ones_like(y), zero_division=0),
        "recall": recall_score(y, np.ones_like(y), zero_division=0),
        "f1": baseline_f1
    }])
    baseline.to_csv(out / "all_positive_baseline.csv", index=False)

    summary_df["beats_all_positive_f1"] = summary_df["pooled_oof_f1"] > baseline_f1
    summary_df.to_csv(out / "aggregate_metrics.csv", index=False)

    # Select best configuration from pooled outer-OOF F1, not a hard-coded config.
    final_cfg = summary_df.sort_values("pooled_oof_f1", ascending=False).iloc[0]["configuration"]
    final = preds[preds.configuration == final_cfg].copy()
    final.to_csv(out / "final_two_stage_oof_predictions.csv", index=False)
    final["error_type"] = np.select(
        [(final.actual_label == 1) & (final.predicted_label == 1),
         (final.actual_label == 0) & (final.predicted_label == 0),
         (final.actual_label == 0) & (final.predicted_label == 1)],
        ["TP", "TN", "FP"], default="FN"
    )
    final[final.error_type.isin(["FP", "FN"])].to_csv(
        out / "false_positive_false_negative_analysis.csv", index=False
    )

    notes = [
        "Precision-focused nested-CV run.",
        f"Inner validation recall floor: {recall_floor:.3f}.",
        "The recall floor is applied only to inner out-of-fold predictions.",
        "Outer-fold results are untouched and may fall below the floor.",
        "Choose a model only from inner folds; never use outer labels to tune thresholds.",
        f"All-positive baseline F1: {baseline_f1:.6f}.",
        "Do not claim improvement unless pooled outer OOF F1 and precision improve with acceptable recall."
    ]
    (out / "run_interpretation.txt").write_text("\\n".join(notes), encoding="utf-8")
    return folds_df, preds


def clone_estimator(estimator):
    # sklearn clone preserves parameters and returns an unfitted estimator.
    from sklearn.base import clone
    return clone(estimator)

def write_feature_audits(H,out):
    quality_cols=[c for c in H if c.startswith("dq_")]
    H[quality_cols+["label"]].to_csv(out/"household_quality_report.csv")
    corr=H[[c for c in MODEL_FEATURES if c in H]].corr(method="spearman")
    corr.to_csv(out/"feature_spearman_correlation.csv")
    rows=[]
    for c in MODEL_FEATURES:
        if c not in H: continue
        rows.append({"feature":c,"missing_fraction":H[c].isna().mean(),
                     "n_unique":H[c].nunique(dropna=True),
                     "variance":H[c].var(skipna=True),
                     "positive_median":H.loc[H.label==1,c].median(),
                     "negative_median":H.loc[H.label==0,c].median()})
    pd.DataFrame(rows).to_csv(out/"feature_quality_and_class_profiles.csv",index=False)
    # Overall label profiles are descriptive only, never used for model selection.
    H.groupby("label")[[c for c in MODEL_FEATURES if c in H]].median().T.to_csv(out/"class_feature_medians_descriptive.csv")


def write_error_investigation(H, predictions, out):
    """Create descriptive, out-of-fold error audits; never feeds them back into training."""
    H = H.copy()
    if "household_id" not in H.columns:
        H = H.reset_index().rename(columns={"index": "household_id"})
    H["household_id"] = H["household_id"].astype(str)

    p = predictions[predictions["configuration"] == "current_band_full_two_stage"].copy()
    p["household_id"] = p["household_id"].astype(str)
    p["error_type"] = np.select(
        [
            (p.actual_label == 1) & (p.predicted_label == 1),
            (p.actual_label == 0) & (p.predicted_label == 0),
            (p.actual_label == 0) & (p.predicted_label == 1),
        ],
        ["TP", "TN", "FP"], default="FN"
    )
    joined = p.merge(H, on="household_id", how="left", suffixes=("", "_feature"))
    feature_cols = [
        c for c in MODEL_FEATURES
        if c in joined.columns and pd.api.types.is_numeric_dtype(joined[c])
    ]
    profile = joined.groupby("error_type")[feature_cols].agg(["count", "median", "mean"])
    profile.to_csv(out / "error_type_feature_profiles.csv")

    # Rank negative-labelled households predicted positive. This is a review queue,
    # not a claim that these labels are wrong.
    fp = joined[joined.error_type == "FP"].copy()
    fp = fp.sort_values("probability", ascending=False)
    keep = [c for c in [
        "household_id", "fold", "actual_label", "probability", "threshold",
        "daily_kwh_median", "daily_kwh_cv", "p95_kw", "pf_mean",
        "current_max_phase_p95_a", "meal_current_6_10a_fraction",
        "nonmeal_current_6_10a_fraction",
        "meal_minus_nonmeal_current_6_10a_fraction",
        "high_load_event_count_per_valid_day", "run_flatness",
        "ac_like_fraction", "geyser_like_fraction",
        "residual_p95_over_median", "residual_high_event_rate_per_valid_day",
        "dq_mean_daily_coverage", "dq_gap_fraction"
    ] if c in fp.columns]
    fp[keep].to_csv(out / "false_positive_label_review_queue.csv", index=False)

    # Threshold trade-off is computed only from outer-fold OOF probabilities.
    y = p.actual_label.to_numpy(int)
    prob = p.probability.to_numpy(float)
    rows = []
    for threshold in np.linspace(0.05, 0.95, 91):
        m = metrics(y, prob, float(threshold))
        rows.append(m)
    pd.DataFrame(rows).to_csv(out / "oof_threshold_tradeoff.csv", index=False)

    # Class and error-group coverage audit. These are descriptive only.
    qcols = [c for c in H.columns if c.startswith("dq_")]
    if qcols:
        q = joined.groupby("error_type")[qcols].median()
        q.to_csv(out / "error_type_data_quality_profiles.csv")

    # Explicitly summarize the limitation: no external ground truth exists for FPs.
    counts = p.error_type.value_counts().to_dict()
    summary = [
        "EXPERIMENT 16 — ERROR INVESTIGATION",
        "",
        f"Outer-fold OOF households: {len(p)}",
        f"TP: {counts.get('TP', 0)} | FP: {counts.get('FP', 0)} | "
        f"TN: {counts.get('TN', 0)} | FN: {counts.get('FN', 0)}",
        "",
        "Interpretation:",
        "- The FP review queue ranks negative-labelled households that the model predicts positive.",
        "- These are not confirmed label errors. The supplied data contains no independent appliance-level",
        "  ground truth with which to decide whether an FP is a mislabeled induction household or a",
        "  genuinely negative household with similar electrical behaviour.",
        "- Error-group feature profiles and threshold trade-offs are descriptive diagnostics only.",
        "- No outer-fold prediction is used to retrain the model or select a threshold.",
        "",
        "Required next validation for disputed FP households: verify induction presence from survey,",
        "installer records, site inspection, or another independent source. Do not relabel from model",
        "probability alone."
    ]
    (out / "precision_recall_balanced_household_model_summary.txt").write_text("\n".join(summary), encoding="utf-8")


def write_timestamp_audit(raw, out):
    """Audit timestamp candidates while keeping reading_date as the pipeline timestamp."""
    candidate_cols = [c for c in ("reading_date", "created_at", "timestamp", "datetime", "reading_time", "meter_timestamp", "event_time") if c in raw.columns]
    rows=[]
    for col in candidate_cols:
        parsed=pd.to_datetime(raw[col], errors="coerce")
        valid=parsed.notna()
        rows.append({"candidate_column":col,"present":True,"valid_fraction":float(valid.mean()),
                     "min_timestamp":str(parsed.min()) if valid.any() else "",
                     "max_timestamp":str(parsed.max()) if valid.any() else "",
                     "unique_timestamps":int(parsed.nunique()),
                     "valid_rows":int(valid.sum())})
    pd.DataFrame(rows).to_csv(out/"timestamp_candidates_audit.csv",index=False)
    # Compare candidate columns on records where both parse. This is a diagnostic;
    # the original reading_date remains the source of time-dependent features.
    pair_rows=[]
    for a in candidate_cols:
        for b in candidate_cols:
            if a>=b: continue
            ta=pd.to_datetime(raw[a],errors="coerce"); tb=pd.to_datetime(raw[b],errors="coerce")
            both=ta.notna() & tb.notna()
            if both.any():
                delta=(ta[both]-tb[both]).dt.total_seconds()/60
                pair_rows.append({"column_a":a,"column_b":b,"compared_rows":int(both.sum()),
                    "exact_match_fraction":float((delta==0).mean()),"median_difference_minutes":float(delta.median()),
                    "p95_abs_difference_minutes":float(delta.abs().quantile(.95))})
    pd.DataFrame(pair_rows).to_csv(out/"timestamp_pairwise_comparison.csv",index=False)
    # Per-household chronology/cadence audit on the pipeline's reading_date.
    if "reading_date" in raw.columns and "meter_id" in raw.columns:
        ts=pd.to_datetime(raw.reading_date,errors="coerce")
        z=raw[["meter_id"]].copy(); z["ts"]=ts; z=z.dropna().sort_values(["meter_id","ts"])
        z=z.drop_duplicates(["meter_id","ts"])
        z["gap_min"]=z.groupby("meter_id").ts.diff().dt.total_seconds()/60
        q=z.groupby("meter_id").gap_min.agg(n_gaps="count",median_gap_min="median",p95_gap_min=lambda x:x.quantile(.95),fraction_25_35min=lambda x:x.between(25,35).mean())
        q.to_csv(out/"timestamp_cadence_by_household.csv")

def write_clean_best_config_outputs(H, predictions, summary_df, out):
    """Regenerate best-config reports consistently from the same OOF prediction table."""
    best_cfg=str(summary_df.sort_values("pooled_oof_f1",ascending=False).iloc[0]["configuration"])
    p=predictions[predictions.configuration==best_cfg].copy()
    p["error_type"] = np.select([
        (p.actual_label == 1) & (p.predicted_label == 1),
        (p.actual_label == 0) & (p.predicted_label == 0),
        (p.actual_label == 0) & (p.predicted_label == 1),
    ], ["TP", "TN", "FP"], default="FN")
    p.to_csv(out/"best_configuration_oof_predictions.csv",index=False)
    p[p.error_type.isin(["FP","FN"])].to_csv(out/"best_configuration_errors.csv",index=False)
    Hx=H.copy()
    if "household_id" not in Hx.columns:
        Hx=Hx.reset_index().rename(columns={"index":"household_id"})
    Hx["household_id"]=Hx.household_id.astype(str); p["household_id"]=p.household_id.astype(str)
    joined=p.merge(Hx,on="household_id",how="left",suffixes=("","_feature"))
    numeric=[c for c in MODEL_FEATURES if c in joined and pd.api.types.is_numeric_dtype(joined[c])]
    joined.groupby("error_type")[numeric].agg(["count","median","mean"]).to_csv(out/"best_configuration_error_feature_profiles.csv")
    fp=joined[joined.error_type=="FP"].sort_values("probability",ascending=False)
    fn=joined[joined.error_type=="FN"].sort_values("probability",ascending=True)
    fp.to_csv(out/"best_configuration_fp_priority_review.csv",index=False)
    fn.to_csv(out/"best_configuration_fn_review.csv",index=False)
    # threshold trade-off on pooled outer OOF probabilities is descriptive only
    rows=[]
    y=p.actual_label.to_numpy(int); probs=p.probability.to_numpy(float)
    for t in np.round(np.arange(.05,.951,.01),2):
        m=metrics(y,probs,float(t)); rows.append(m)
    curves=pd.DataFrame(rows); curves.to_csv(out/"best_configuration_threshold_tradeoff.csv",index=False)
    # Pick threshold with highest precision at recall targets; if target is unattainable,
    # report best-recall point and mark feasibility. This remains an OOF diagnostic.
    targets=[.72,.80,.85,.90]
    prrows=[]
    for target in targets:
        feasible=curves[curves.recall>=target]
        if len(feasible):
            chosen=feasible.sort_values(["precision","f1","recall"],ascending=False).iloc[0]
            attainable=True
        else:
            chosen=curves.sort_values(["recall","precision","f1"],ascending=False).iloc[0]
            attainable=False
        prrows.append({"target_recall":target,"attainable_on_pooled_oof":attainable,**chosen.to_dict()})
    pd.DataFrame(prrows).to_csv(out/"precision_at_recall_targets.csv",index=False)
    # Confidence buckets among false positives
    fp["confidence_bucket"]=pd.cut(fp.probability,bins=[-np.inf,.5,.7,.8,.9,.95,np.inf],labels=["<0.50","0.50-0.70","0.70-0.80","0.80-0.90","0.90-0.95",">0.95"])
    fp.groupby("confidence_bucket",observed=False).agg(count=("household_id","count"),mean_probability=("probability","mean"),median_probability=("probability","median")).to_csv(out/"fp_confidence_profile.csv")
    # Summary text keeps metrics, counts and caveats consistent.
    from sklearn.metrics import confusion_matrix
    tn,fpn,fnn,tp=confusion_matrix(y,p.predicted_label,labels=[0,1]).ravel()
    report=[f"Best pooled outer-OOF configuration: {best_cfg}",f"OOF counts: TP={tp}, FP={fpn}, TN={tn}, FN={fnn}",
            "FP review queue is a prioritization aid; high probability is not independent evidence of label error.",
            "Timestamp audit compares candidate fields but does not change the workflow timestamp. Verify the correct field before using time-of-day features.",
            "Precision-at-recall target table is descriptive pooled OOF; threshold selection for model training remains inner-fold only."]
    (out/"best_configuration_summary.txt").write_text("\n".join(report),encoding="utf-8")
    (out/"best_configuration_selected.txt").write_text(best_cfg,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-dir",default=POSITIVE_INPUT,help="Positive CSV/ZIP or folder")
    parser.add_argument("--negative-dir",default=NEGATIVE_INPUT,help="Negative CSV/ZIP or folder")
    parser.add_argument("--output-dir",default=OUTPUT_DIRECTORY)
    parser.add_argument("--energy-mode",choices=("interval",),default="interval",
                        help="Fixed to interval: source kWh values are interval readings, not cumulative counters.")
    parser.add_argument("--cv-folds",type=int,default=5)
    parser.add_argument("--recall-floor",type=float,default=0.72,
                        help="Minimum inner-OOF recall allowed during threshold selection (default: 0.72)")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--save-interval-features",action="store_true",help="Also write the large interval_features.csv.gz audit file")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    if args.cv_folds<3: parser.error("--cv-folds must be at least 3")
    if not 0.50 <= args.recall_floor <= 0.95: parser.error("--recall-floor must be between 0.50 and 0.95")
    out=Path(args.output_dir).expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    pos,ip=load_input(args.positive_dir,1); neg,inn=load_input(args.negative_dir,0)
    pd.DataFrame(ip+inn).to_csv(out/"input_inventory.csv",index=False)
    overlap=set(pos.meter_id.astype(str))&set(neg.meter_id.astype(str))
    if overlap:
        pd.DataFrame({"meter_id":sorted(overlap)}).to_csv(out/"overlapping_meter_ids_excluded.csv",index=False)
        pos=pos[~pos.meter_id.astype(str).isin(overlap)]
        neg=neg[~neg.meter_id.astype(str).isin(overlap)]
    raw=pd.concat([pos,neg],ignore_index=True)
    write_timestamp_audit(raw,out)
    schema=pd.DataFrame([{"column":c,"present":c in raw,
        "missing_fraction":raw[c].isna().mean() if c in raw else np.nan} for c in COLUMNS])
    schema.to_csv(out/"schema_and_missingness.csv",index=False)
    d=interval_features(raw,args.energy_mode)
    if args.save_interval_features:
        d.to_csv(out/"interval_features.csv.gz",index=False,compression="gzip")
    H=make_household_table(d)
    H.to_csv(out/"household_features_all.csv")
    # Keep every household with an unambiguous class label. Data coverage is
    # reported as quality metadata, not used to exclude households.
    modelling=H.copy()
    pd.DataFrame(columns=H.reset_index().columns).to_csv(out/"excluded_households.csv",index=False)
    pd.DataFrame([{"households_total":len(H),"included_for_modelling":len(modelling),"excluded_by_quality_filter":0,
       "positive_included":int((modelling.label==1).sum()),"negative_included":int((modelling.label==0).sum()),
       "daily_coverage_threshold_diagnostic_only":COVERAGE_REQUIRED,
       "minimum_valid_readings_per_day_diagnostic_only":int(np.ceil(48*COVERAGE_REQUIRED)),
       "energy_mode":args.energy_mode,
       "interval_model_p95_score_available":False,
       "interval_model_p95_note":"No NILM/induction interval-model outputs were supplied; household p95_kw is a meter-derived feature, not an interval-model score."}]).to_csv(out/"run_summary.csv",index=False)
    if modelling.label.nunique()!=2: raise RuntimeError("Both positive and negative labelled households are required")
    min_class=int(modelling.label.value_counts().min())
    folds=min(args.cv_folds,min_class)
    if folds<3: raise RuntimeError("Need at least 3 labelled households in each class for CV")
    write_feature_audits(modelling,out)
    fold_metrics,predictions=run_nested_cv(modelling,folds,args.seed,out,args.recall_floor)
    best_summary=pd.read_csv(out/"aggregate_metrics.csv")
    write_clean_best_config_outputs(modelling.reset_index(),predictions,best_summary,out)
    # Investigations use the selected best pooled outer-OOF F1 configuration.
    write_error_investigation(modelling.reset_index(), predictions, out)
    # Overall cluster diagnostics are produced inside every training fold; labels are
    # never used to fit cluster geometry. Cluster/label tables are fold-specific in diagnostics.
    changes = [
      {"point":1,"area":"phase validity features","change":"removed phase voltage/current validity fractions, matched phase fractions and matched coverage from model and feature generation","reason":"they describe data quality/meter configuration rather than household behaviour"},
      {"point":2,"area":"duplicate apparent power","change":"removed matched_phase_apparent_power_p95_kva; retained phase_apparent_power_p95_kva only","reason":"both used the same positive-voltage/nonnegative-current condition"},
      {"point":3,"area":"active phase counts","change":"mean and >=2 active-phase fraction use rows with at least one valid phase-current reading; missing current is not counted as inactive","reason":"avoid treating missing phase current as zero activity"},
      {"point":4,"area":"current_gt4a_starts_per_day","change":"divide event starts by the number of days with valid maximum-phase-current readings","reason":"days without current data must not dilute event frequency"},
      {"point":5,"area":"current event features","change":"retained single-interval high-load events; 6-10 A readings are counted independently, including isolated readings","reason":"induction sessions may occur in one 30-minute interval"},
      {"point":6,"area":"current threshold","change":"added 6-10 A band, >6 A and >8 A features, and meal/non-meal comparisons","reason":"4 A is not specific and can capture several household appliances"},
      {"point":7,"area":"current definition","change":"all current-behaviour features use maximum phase current; total phase current is not used for current shares","reason":"keep current definitions consistent"},
      {"point":8,"area":"voltage imbalance","change":"calculate imbalance using only finite positive-voltage phases and require at least two valid phases","reason":"zero-voltage unused phases must not force single-phase meters to 100% imbalance"},
      {"point":9,"area":"hourly energy features","change":"replaced hourly and meal-window observed-energy shares with mean kWh per observed hour","reason":"shares of observed energy are biased by missingness concentrated at particular hours"},
      {"point":10,"area":"power and power-factor consistency","change":"active power and power factor use interval kWh/kVAh on a common 30-minute basis; removed signed-power and phase-angle PF fallbacks and reactive-to-active ratio","reason":"avoid mixing instantaneous/average source values with interval-derived values when units/time basis are not guaranteed"},
      {"point":11,"area":"interval validity","change":"keep each nonnegative interval kWh/kVAh reading regardless of previous timestamp; 25-35 minute check is used only for transition continuity","reason":"interval readings do not depend on the preceding reading"},
      {"area":"workflow retained","change":"kept leakage-safe two-stage clustering, nested CV, fold-local preprocessing, threshold selection and outer-fold OOF evaluation","reason":"isolate the effect of the reviewed feature/data corrections"},
      {"area":"controlled comparison","change":"compare corrected core features against corrected core plus current-band features using identical folds","reason":"measure the incremental contribution of 6-10 A behaviour"},
      {"area":"workflow input limitation","change":"did not fabricate an induction interval-model P95 score; retained meter-derived p95_kw only","reason":"no trained NILM/interval-model output was supplied for this project run"},
      {"area":"residual view","change":"marked rule-based AC/geyser-like intervals and calculated residual load/current summaries after setting those intervals aside","reason":"implements the PDF's residual-view phase without claiming appliance-level ground truth"}
    ]
    pd.DataFrame(changes).to_csv(out/"experiment15_change_log.csv",index=False)
    config={"positive_input":args.positive_dir,"negative_input":args.negative_dir,
      "energy_mode":args.energy_mode,"cv_folds":folds,"seed":args.seed,
      "expected_interval_minutes":EXPECTED_INTERVAL_MIN,"coverage_threshold_diagnostic_only":COVERAGE_REQUIRED,
      "minimum_valid_days_filter":None,"household_quality_exclusion_filter":False,
      "daily_kwh_method":"use interval kWh values directly; hourly rates average only observed day-hour bins; sparse daily fallback remains flagged",
      "power_conversion":"interval_kWh / 0.5 hours for each valid interval-energy reading, independent of prior timestamp; no counter differencing","stage1_features":STAGE1_FEATURES,
      "stage2_features":STAGE2_FEATURES,"explicit_model_features":MODEL_FEATURES,
      "archetype_feature_layout":["stage1_centroid_distance","stage2_centroid_distance","cross_fitted_smoothed_cluster_prevalence"],
      "clustering_seeds":SEEDS,"clustering_stability":"80% household subsampling; ARI >= 0.75 gate; one-cluster fallback if no candidate passes",
      "classification":"balanced LogisticRegression; C and threshold jointly selected by inner-OOF F1",
      "change_log":"experiment15_change_log.csv",
      "evaluation":"nested stratified CV; preprocessing and both clustering stages refit inside inner and outer training folds",
      "threshold":"selected using inner out-of-fold predictions only",
      "warning":"6-10 A is an exploratory band, not an induction-specific signature. No F1 improvement is claimed until the run completes.",
      "workflow_limitation":"The PDF mentions an induction-interval-model P95 score. No trained NILM/interval-model output is present in the supplied dataset or exports, so this score is not fabricated or included. Household p95_kw is retained as a meter-derived feature and is not represented as a NILM score.",
      "energy_semantics":"interval kWh and kVAh are used directly per timestamp; no consecutive-reading differencing",
      "core_features":CORE_MODEL_FEATURES,
      "current_band_features":CURRENT_BAND_FEATURES,
      "current_definition":"maximum phase current (max of valid phase currents)",
      "current_event_definition":"each qualifying 30-minute interval is counted independently; no two-reading run requirement",
      "new_features":CURRENT_BAND_FEATURES,
      "feature_scaling":"RobustScaler for model features, fitted within each training fold; StandardScaler remains inside K-Means geometry",
      "experiment":"Workflow-preserving investigation-enhanced classifier; added timestamp audit, FP/FN confidence and feature reviews, best-configuration report consistency, controlled-recall comparison outputs",
      "inner_cv_folds":4,"threshold_objective":"maximum inner out-of-fold F1; tie-break by average precision",
      "threshold_grid":[0.05,0.95,0.01],
      "outer_cv":"5-fold stratified household-level outer CV",
      "inner_cv":"4-fold stratified CV within each outer training fold",
      "cluster_candidates":"StandardScaler+KMeans and StandardScaler+PCA(95% variance)+KMeans; K=2..5 where sample size permits; 80% household subsampling ARI>=0.75 and minimum 10% cluster size",
      "cluster_prevalence":"smoothed training-fold cluster prevalence; leave-one-household-out for training rows; held-out rows use outer-training labels only"}
    (out/"run_configuration.json").write_text(json.dumps(config,indent=2))
    print("COMPLETED — CHINMAY WORKFLOW + INVESTIGATION ENHANCEMENTS")
    print("Output:",out)
    print(pd.read_csv(out/"aggregate_metrics.csv").to_string(index=False))

if __name__=="__main__":
    main()
