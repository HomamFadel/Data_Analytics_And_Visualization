from pathlib import Path

import numpy as np
import pandas as pd

STATE_NAMES = {
    "1": "Johor",
    "2": "Kedah",
    "3": "Kelantan",
    "4": "Melaka",
    "5": "Negeri Sembilan",
    "6": "Pahang",
    "7": "Pulau Pinang",
    "8": "Perak",
    "9": "Perlis",
    "10": "Selangor",
    "11": "Terengganu",
    "12": "Sabah",
    "13": "Sarawak",
    "14": "WP Kuala Lumpur",
    "15": "WP Labuan",
    "16": "WP Putrajaya",
}

STATE_FROM_DISTRICT = {"Kuching": "Sarawak", "Kinta": "Perak"}

PLACEHOLDER_COLUMNS = ["cases_new", "icu"]

LOG_COLUMNS = ["step", "rule", "column", "rows_affected", "before", "after"]


class CleaningLog:
    def __init__(self):
        self.rows = []

    def add(self, step, rule, column, rows_affected, before, after):
        self.rows.append(
            {
                "step": step,
                "rule": rule,
                "column": column,
                "rows_affected": int(rows_affected),
                "before": before,
                "after": after,
            }
        )

    def to_frame(self):
        return pd.DataFrame(self.rows, columns=LOG_COLUMNS)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(path, index=False)


def load_raw(path):
    return pd.read_csv(path, keep_default_na=False)


def clean_state(df, log):
    out = df.copy()
    raw_state = out["state"].astype(str).str.strip()
    out["state_code"] = raw_state

    is_multi = raw_state.str.contains(",")
    is_zero = raw_state.eq("0")
    is_blank = raw_state.eq("")
    is_valid = raw_state.isin(STATE_NAMES.keys())

    names = raw_state.map(STATE_NAMES)
    names = names.where(is_valid, "Unknown")
    names = names.mask(is_multi | is_zero, "Multi-state")

    district_fill = out["district"].astype(str).str.strip().map(STATE_FROM_DISTRICT)
    fill_rows = is_blank & district_fill.notna()
    names = names.mask(fill_rows, district_fill)

    out["state"] = names

    log.add("clean_state", "several states listed -> Multi-state", "state", is_multi.sum(), "1,5,10,14,16", "Multi-state")
    log.add("clean_state", "state code 0 -> Multi-state", "state", is_zero.sum(), "0", "Multi-state")
    log.add("clean_state", "blank state filled from district", "state", fill_rows.sum(), "blank", "state inferred from district")
    log.add("clean_state", "no valid state left -> Unknown", "state", out["state"].eq("Unknown").sum(), "invalid or blank", "Unknown")
    log.add("clean_state", "state codes -> state names", "state", is_valid.sum(), "1-16", "state name")
    return out


def clean_district(df, log):
    out = df.copy()
    before = out["district"].astype(str)
    after = (
        before.str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace(r"\s*,\s*", ", ", regex=True)
    )
    changed = before.ne(after)
    out["district"] = after
    log.add(
        "clean_district",
        "trim spaces and normalise spacing around commas",
        "district",
        changed.sum(),
        f"{before.nunique()} distinct values",
        f"{after.nunique()} distinct values",
    )
    return out


def flag_total_mismatch(df, log):
    out = df.copy()
    parts = out["cases_active"] + out["recovered"] + out["deaths"]
    out["total_mismatch"] = out["cases_total"].ne(parts)
    log.add(
        "flag_total_mismatch",
        "cases_total differs from active + recovered + deaths (published total kept)",
        "total_mismatch",
        out["total_mismatch"].sum(),
        "no flag",
        "total_mismatch = True",
    )
    return out


def add_summary_flag(df, log):
    out = df.copy()
    placeholders = {"", "unknown"}
    en_ok = ~out["summary_en"].astype(str).str.strip().str.lower().isin(placeholders)
    bm_ok = ~out["summary_bm"].astype(str).str.strip().str.lower().isin(placeholders)
    out["has_summary"] = en_ok & bm_ok
    log.add(
        "add_summary_flag",
        "summary columns kept, has_summary added",
        "has_summary",
        (~out["has_summary"]).sum(),
        "blank or Unknown summary",
        "has_summary = False",
    )
    return out


def flag_reporting_lag(df, log, threshold_days=30):
    out = df.copy()
    announced = pd.to_datetime(out["date_announced"])
    onset = pd.to_datetime(out["date_last_onset"])
    out["reporting_lag_days"] = (announced - onset).dt.days
    out["lag_flag"] = out["reporting_lag_days"] > threshold_days
    log.add(
        "flag_reporting_lag",
        f"announced more than {threshold_days} days after last onset",
        "lag_flag",
        out["lag_flag"].sum(),
        "no flag",
        "lag_flag = True",
    )
    return out


def flag_status_conflict(df, log):
    out = df.copy()
    out["status_conflict"] = out["status"].eq("ended") & (out["cases_active"] > 0)
    log.add(
        "flag_status_conflict",
        "status ended but cases_active above 0 (values kept)",
        "status_conflict",
        out["status_conflict"].sum(),
        "no flag",
        "status_conflict = True",
    )
    return out


def flag_high_death_rate(df, log, min_deaths=5, min_rate=0.10):
    out = df.copy()
    rate = out["deaths"] / out["cases_total"].where(out["cases_total"] > 0)
    out["high_death_rate"] = (out["deaths"] >= min_deaths) & (rate >= min_rate)
    log.add(
        "flag_high_death_rate",
        f"at least {min_deaths} deaths and a death rate of {int(min_rate * 100)}% or more (values kept)",
        "high_death_rate",
        out["high_death_rate"].sum(),
        "no flag",
        "high_death_rate = True",
    )
    return out


def flag_outliers(df, log):
    out = df.copy()
    log_cases = np.log1p(out["cases_total"])

    q1, q3 = log_cases.quantile(0.25), log_cases.quantile(0.75)
    iqr = q3 - q1
    out["iqr_log_flag"] = (log_cases > q3 + 1.5 * iqr) | (log_cases < q1 - 1.5 * iqr)

    modz = pd.Series(0.0, index=out.index)
    for _, idx in out.groupby("category").groups.items():
        values = log_cases.loc[idx]
        median = values.median()
        mad = (values - median).abs().median()
        if mad > 0:
            modz.loc[idx] = 0.6745 * (values - median) / mad
    out["modz_cat_score"] = modz.round(3)
    out["modz_cat_flag"] = modz.abs() > 3.5
    out["both_methods"] = out["iqr_log_flag"] & out["modz_cat_flag"]

    log.add("flag_outliers", "Tukey IQR on log1p(cases_total)", "iqr_log_flag", out["iqr_log_flag"].sum(), "no flag", "iqr_log_flag = True")
    log.add("flag_outliers", "modified z-score within category above 3.5", "modz_cat_flag", out["modz_cat_flag"].sum(), "no flag", "modz_cat_flag = True")
    log.add("flag_outliers", "flagged by both methods", "both_methods", out["both_methods"].sum(), "no flag", "both_methods = True")
    return out


def drop_placeholder_columns(df, log, columns=None):
    columns = columns or PLACEHOLDER_COLUMNS
    present = [c for c in columns if c in df.columns]
    out = df.drop(columns=present)
    log.add(
        "drop_placeholder_columns",
        "columns with no usable information dropped from the cleaned file",
        ", ".join(present),
        len(df),
        f"{df.shape[1]} columns",
        f"{out.shape[1]} columns",
    )
    return out


def run_pipeline(raw_path, clean_path, log_path):
    raw_path, clean_path = Path(raw_path), Path(clean_path)
    if raw_path.resolve() == clean_path.resolve():
        raise ValueError("clean_path must be different from raw_path")

    log = CleaningLog()
    df = load_raw(raw_path)
    rows_in = len(df)

    df = clean_state(df, log)
    df = clean_district(df, log)
    df = flag_total_mismatch(df, log)
    df = add_summary_flag(df, log)
    df = flag_reporting_lag(df, log)
    df = flag_status_conflict(df, log)
    df = flag_high_death_rate(df, log)
    df = flag_outliers(df, log)
    df = drop_placeholder_columns(df, log)

    if len(df) != rows_in:
        raise ValueError("row count changed during cleaning")

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, index=False)
    log.save(log_path)
    return df, log.to_frame()