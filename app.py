"""
MERIDIAN TREASURY — Autonomous Bank Liquidity Forecasting & Capital Allocation (Simulation-First MVP)

Single-file Streamlit application.
HARD SAFETY RULE (enforced in code, covered by the built-in verification suite):
  * All data is synthetic. No real funds can ever move.
  * Every consequential allocation stops at PENDING_APPROVAL and executes only
    after an authorized human (approver/admin) approval, inside the simulation.
  * Every action is written to an append-only, hash-chained audit log.

Contingency Funding Plan (CFP): ladder liquidation + committed credit line +
brokered CD issuance + discount window + loan-book repo. Normal plans must fully
cover the projected need; when even the full CFP capacity is insufficient, the
system emits an explicitly labeled EMERGENCY partial draw with the residual gap
disclosed — still human-gated, never silent.
"""

from __future__ import annotations

import copy
import hashlib
import html as html_mod
import io
import json
import math
import re
import time
import wave
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from scipy.optimize import linprog
    HAS_SCIPY = True
except Exception:  # graceful degradation if scipy is unavailable
    HAS_SCIPY = False

# ----------------------------------------------------------------------------
# 1. CONSTANTS · PALETTE · CONFIG
# ----------------------------------------------------------------------------

APP_NAME = "MERIDIAN TREASURY"
APP_SUB = "Autonomous Liquidity Forecasting & Capital Allocation — Simulation MVP"
HISTORY_DAYS = 420
TRAIN_DAYS = 300
LIVE_MAX = 200
STRESS_POLICY_DAYS = 10  # policy assumption, NOT the injected ground truth
DAY0 = date(2025, 1, 6)  # a Monday — fully deterministic synthetic calendar

P = {
    "bg0": "#060B16", "bg1": "#0B1526", "sur": "#101E33", "sur2": "#16283F",
    "line": "#1E3252", "ink": "#E9EFF9", "mut": "#93A7C4",
    "em": "#2DD4A7", "cy": "#38BDF8", "gold": "#F5B841", "amb": "#FFB020",
    "red": "#FF4D5E", "vio": "#8B7CF6", "warm": "#FFD9A0",
}

INSTRUMENTS = {
    "cash":      {"label": "Vault cash",             "yield": 0.0000, "haircut": 0.0000, "settle": 0},
    "overnight": {"label": "Central-bank overnight", "yield": 0.0410, "haircut": 0.0000, "settle": 0},
    "t7":        {"label": "T-bill ladder · 7d",     "yield": 0.0435, "haircut": 0.0005, "settle": 1},
    "t30":       {"label": "T-bill ladder · 30d",    "yield": 0.0455, "haircut": 0.0020, "settle": 2},
    "t90":       {"label": "Term interbank · 90d",   "yield": 0.0480, "haircut": 0.0080, "settle": 5},
}
DEFAULT_HOLDINGS = {"cash": 262.0, "overnight": 96.0, "t7": 72.0, "t30": 88.0, "t90": 56.0}
LIQ_CAP_FRACTION = 0.80  # hard constraint: keep ≥20% of each ladder bucket
PROFILE_T90_CAP = {"Liquidity-first": 0.80, "Balanced": 0.65, "Yield-protective": 0.45}

# Synthetic Contingency Funding Plan (policy parameters, disclosed in-app).
# capacity = gross draw limit; proceeds = draw × (1 − haircut).
CFP = {
    "credit": {"label": "Committed credit line", "capacity": 150.0, "rate": 0.0560,
               "haircut": 0.000, "issuance": 0.000, "settle": 0, "stigma": 0.000},
    "cd":     {"label": "Brokered CD issuance",  "capacity": 350.0, "rate": 0.0640,
               "haircut": 0.000, "issuance": 0.004, "settle": 0, "stigma": 0.000},
    "dw":     {"label": "Discount window",       "capacity": 220.0, "rate": 0.0550,
               "haircut": 0.030, "issuance": 0.000, "settle": 0, "stigma": 0.010},
    "repo":   {"label": "Loan-book repo",        "capacity": 907.5, "rate": 0.0575,
               "haircut": 0.060, "issuance": 0.000, "settle": 0, "stigma": 0.002},
}
CREDIT_CAP = CFP["credit"]["capacity"]
CREDIT_RATE = CFP["credit"]["rate"]

RISK_BUFFERS = {"Conservative": 40.0, "Balanced": 20.0, "Yield-seeking": 8.0}
ROLE_RANK = {"Viewer": 0, "Analyst": 1, "Approver": 2, "Admin": 3}

TARGETS = {
    "MAPE withdrawals · 1d":  {"target": 0.08, "unit": "%"},
    "MAPE withdrawals · 7d":  {"target": 0.06, "unit": "%"},
    "MAPE withdrawals · 30d": {"target": 0.05, "unit": "%"},
    "MAPE withdrawals · 90d": {"target": 0.06, "unit": "%"},
    "Detection latency (days)": {"target": 2.0, "unit": "days"},
    "Reserve-constraint compliance": {"target": 1.0, "unit": "frac"},
    "Recommendation feasibility": {"target": 1.0, "unit": "frac"},
}

AGENT_ORDER = ["CashFlowForecastingAgent", "DepositBehaviorAgent",
               "TreasuryOptimizationAgent", "StressTestingAgent", "ReportingAgent"]
AGENT_META = {
    "CashFlowForecastingAgent": ("📈", "Cash Flow Forecasting", "Ridge + seasonal-naive baseline · time-ordered split · 1/7/30/90d"),
    "DepositBehaviorAgent":     ("🏦", "Deposit Behavior",      "Weekday-adjusted z-scores · segment runoff · auditable formulas"),
    "TreasuryOptimizationAgent":("⚖️", "Treasury Optimization", "Constrained LP (HiGHS) · ladder + full CFP · hard caps never violated"),
    "StressTestingAgent":       ("🌪️", "Stress Testing",        "24 seeded replications · estimated severity · p5–p95 fan"),
    "ReportingAgent":           ("📑", "Reporting",             "Evidence-linked statements · JSON system of record · HTML export"),
}
WF_STEPS = ["ingested", "validated", "analyzed", "recommended",
            "pending_approval", "approved", "recorded"]

DEFAULT_PARAMS = {
    "noise": 1.0, "missing": 0.02, "drift": 1.0,
    "severity": 2.6, "duration": 8, "floor_pct": 0.08,
    "risk": "Balanced", "horizon": 30, "speed": 0.9,
    "live_missing": False,
    "imperfect": {"duplicates": True, "late": True, "units": True, "conflicts": True},
}

REQUIREMENTS_TXT = "streamlit\npandas\nnumpy\nplotly\nscipy\n"

WF_DEP = np.array([1.05, 0.98, 0.97, 1.00, 1.09, 0.95, 0.91])
WF_WD = np.array([1.03, 0.99, 0.98, 1.00, 1.10, 0.96, 0.92])


# ----------------------------------------------------------------------------
# 2. SMALL UTILITIES
# ----------------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, date):
        return o.isoformat()
    return str(o)


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=_json_default, separators=(",", ":"))


def sha(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def day_date(d: int) -> date:
    return DAY0 + timedelta(days=int(d))


def fmt_m(x: float) -> str:
    return f"${float(x):,.1f}M"


def fmt_k(x: float) -> str:
    return f"${float(x) * 1000:,.0f}k"


def esc(x) -> str:
    return html_mod.escape(str(x))


def ar_noise(rng, sigma: float, n: int) -> np.ndarray:
    e = np.zeros(n)
    shocks = rng.normal(0.0, sigma, n)
    for i in range(n):
        e[i] = (0.55 * e[i - 1] if i else 0.0) + shocks[i]
    return e


def mean_(x):  # hand-checkable, used by DepositBehaviorAgent and self-tests
    x = np.asarray(x, dtype=float)
    return float(x.sum() / len(x))


def pstd_(x):
    x = np.asarray(x, dtype=float)
    m = mean_(x)
    return float(np.sqrt(((x - m) ** 2).sum() / len(x)))


def ols_slope_(y):
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y), dtype=float)
    tm, ym = mean_(t), mean_(y)
    return float(((t - tm) * (y - ym)).sum() / ((t - tm) ** 2).sum())


def spark_svg(values, w=150, h=34, color=None, floor=None) -> str:
    color = color or P["em"]
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        v = np.array([0.0, 0.0])
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if floor is not None:
        lo, hi = min(lo, floor), max(hi, floor)
    rng_ = max(hi - lo, 1e-6)
    xs = np.linspace(2, w - 2, len(v))
    ys = h - 3 - (v - lo) / rng_ * (h - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    extra = ""
    if floor is not None:
        fy = h - 3 - (floor - lo) / rng_ * (h - 6)
        extra = (f'<line x1="0" y1="{fy:.1f}" x2="{w}" y2="{fy:.1f}" stroke="{P["red"]}" '
                 f'stroke-width="1" stroke-dasharray="3,3" opacity="0.8"/>')
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" class="spark">'
            f'{extra}<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round"/></svg>')


@st.cache_data(show_spinner=False)
def tone_wav(kind: str) -> bytes:
    sr = 22050
    notes = [(880, 0.10), (587, 0.14)] if kind == "alert" else [(523, 0.09), (784, 0.16)]
    frames = []
    for freq, dur in notes:
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        env = np.minimum(1.0, t / 0.012) * np.exp(-3.2 * t / dur)
        frames.append(0.22 * env * np.sin(2 * np.pi * freq * t))
    sig = np.concatenate(frames)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:80] or "upload.csv"


def pii_scan(df: pd.DataFrame) -> list[str]:
    hits = []
    pat = {
        "SSN-like": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "email-like": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "PAN-like": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    }
    for col in df.columns:
        for label, rx in pat.items():
            if rx.search(str(col)):
                hits.append(f"column '{col}' looks like {label}")
        if df[col].dtype == object:
            sample = df[col].astype(str).head(200)
            for label, rx in pat.items():
                if sample.str.contains(rx).any():
                    hits.append(f"column '{col}' contains {label} values")
    return hits


def show_fig(fig, key=None):
    try:
        st.plotly_chart(fig, key=key, config={"displayModeBar": False}, width="stretch")
    except TypeError:
        st.plotly_chart(fig, key=key, config={"displayModeBar": False}, use_container_width=True)


def show_df(df, key=None):
    try:
        st.dataframe(df, hide_index=True, width="stretch", key=key)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, key=key)


# ----------------------------------------------------------------------------
# 3. SEEDED SYNTHETIC WORLD  (measured series + labeled ground truth + defects)
# ----------------------------------------------------------------------------

def _base_flows(t: np.ndarray, noise: float, drift: float, rng):
    wd = t % 7
    trend = 1.0 + drift * 0.00035 * t
    me = (t % 30 >= 28).astype(float)
    dep = 92.0 * trend * WF_DEP[wd] * (1 + 0.22 * me) + ar_noise(rng, 3.2 * noise, len(t))
    wdr = 88.0 * trend * WF_WD[wd] * (1 + 0.18 * me) + ar_noise(rng, 3.0 * noise, len(t))
    dis = 34.0 * (1 + 0.25 * np.sin(2 * np.pi * t / 30.0)) + ar_noise(rng, 2.2 * noise, len(t))
    rep = 33.0 * (1 + 0.20 * np.sin(2 * np.pi * t / 30.0 + 1.1)) + ar_noise(rng, 2.0 * noise, len(t))
    return (np.clip(dep, 5, None), np.clip(wdr, 5, None),
            np.clip(dis, 2, None), np.clip(rep, 2, None))


@st.cache_data(show_spinner=False)
def make_world(seed: int, noise: float, missing: float, drift: float,
               imperfect: tuple, days: int = HISTORY_DAYS) -> dict:
    """Pure, seeded generator. Labels are stored separately; agents never read them."""
    imp = dict(imperfect)
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    dep, wdr, dis, rep = _base_flows(t, noise, drift, rng)

    labels = []
    s0 = min(150, days - 10)
    wdr[s0:s0 + 4] *= 1.55
    labels.append({"event": "withdrawal_surge", "start": s0, "end": s0 + 3,
                   "severity": 1.55, "kind": "historical"})

    retail = wdr * 0.62 * (1 + rng.normal(0, 0.02, days))
    corp = wdr * 0.25 * (1 + rng.normal(0, 0.03, days))
    inst = np.clip(wdr - retail - corp, 0.5, None)

    df = pd.DataFrame({
        "day": t, "date": [day_date(d).isoformat() for d in t],
        "deposits": dep.round(3), "withdrawals": wdr.round(3),
        "disbursements": dis.round(3), "repayments": rep.round(3),
        "w_retail": retail.round(3), "w_corp": corp.round(3), "w_inst": inst.round(3),
        "unit": "MUSD", "arrival_lag": 0,
    })

    o0 = min(310, days - 4)
    df.loc[o0:o0 + 2, ["deposits", "withdrawals"]] = np.nan
    labels.append({"event": "data_outage", "start": o0, "end": o0 + 2, "kind": "historical"})

    if missing > 0:
        mask = rng.random(days) < missing
        for col in ["deposits", "withdrawals", "repayments"]:
            df.loc[mask & (rng.random(days) < 0.5), col] = np.nan

    raw = df.copy()
    corrections, quarantine = [], []

    if imp.get("duplicates"):
        idx = rng.choice(days, size=max(2, days // 120), replace=False)
        raw = pd.concat([raw, df.iloc[idx].copy()], ignore_index=True)

    if imp.get("late"):
        late_idx = rng.choice(len(raw), size=max(2, len(raw) // 90), replace=False)
        raw.loc[late_idx, "arrival_lag"] = rng.integers(1, 4, len(late_idx))

    if imp.get("units"):
        u_idx = rng.choice(len(raw), size=max(1, len(raw) // 150), replace=False)
        for i in u_idx:
            for c in ["deposits", "withdrawals", "disbursements", "repayments"]:
                if pd.notna(raw.loc[i, c]):
                    raw.loc[i, c] = float(raw.loc[i, c]) * 1000.0
            raw.loc[i, "unit"] = "kUSD"

    if imp.get("conflicts") and days > 80:
        c_idx = int(rng.integers(40, days - 40))
        conflict = df.iloc[[c_idx]].copy()
        conflict["withdrawals"] = float(conflict["withdrawals"].iloc[0]) * 1.9
        conflict["arrival_lag"] = 2
        raw = pd.concat([raw, conflict], ignore_index=True)

    # ---- validation & versioned corrections (originals never overwritten) ----
    clean = raw.copy()
    n_units = int((clean["unit"] == "kUSD").sum())
    for i in clean.index[clean["unit"] == "kUSD"]:
        orig = {c: clean.loc[i, c] for c in ["deposits", "withdrawals", "disbursements", "repayments"]}
        for c in orig:
            if pd.notna(clean.loc[i, c]):
                clean.loc[i, c] = float(clean.loc[i, c]) / 1000.0
        clean.loc[i, "unit"] = "MUSD"
        corrections.append({"day": int(clean.loc[i, "day"]), "field": "unit",
                            "original": "kUSD row", "corrected": "rescaled ÷1000 → MUSD",
                            "reason": "inconsistent unit detected by validator",
                            "ref_hash": sha(orig)[:12]})

    strict_dup = clean.duplicated(subset=list(clean.columns), keep="first")
    for i in clean.index[strict_dup]:
        quarantine.append({"day": int(clean.loc[i, "day"]), "reason": "exact duplicate row"})
    clean = clean[~strict_dup]

    conflicts_found = 0
    seen, keep = {}, []
    for i, row in clean.iterrows():
        d = int(row["day"])
        if d in seen:
            prev = clean.loc[seen[d]]
            if abs(float(row["withdrawals"]) - float(prev["withdrawals"])) > 1e-6:
                quarantine.append({"day": d, "reason": "conflicting record — later arrival quarantined",
                                   "ref_hash": sha(row.to_dict())[:12]})
                conflicts_found += 1
                continue
        else:
            seen[d] = i
        keep.append(i)
    clean = clean.loc[keep].sort_values("day").reset_index(drop=True)

    n_missing = int(clean[["deposits", "withdrawals", "disbursements", "repayments"]].isna().sum().sum())
    clean["imputed"] = False
    for col in ["deposits", "withdrawals", "disbursements", "repayments"]:
        na = clean[col].isna()
        if na.any():
            wdf = clean["day"] % 7
            med = clean.groupby(wdf)[col].transform("median")
            fill = med.fillna(clean[col].median())
            for i in clean.index[na]:
                corrections.append({"day": int(clean.loc[i, "day"]), "field": col,
                                    "original": "missing", "corrected": round(float(fill.loc[i]), 3),
                                    "reason": "imputed weekday median (derived, flagged)",
                                    "ref_hash": sha({"day": int(clean.loc[i, "day"]), "col": col})[:12]})
            clean.loc[na, col] = fill.loc[na]
            clean.loc[na, "imputed"] = True

    # Historical reserve reflects daily treasury sweeps to a managed target
    # (derived series); the live simulation lets cash drift until action.
    dev = ar_noise(rng, 5.0, days)
    reserve_hist = 358.0 + (dev - dev[-1])

    quality = {
        "raw_rows": int(len(raw)), "clean_rows": int(len(clean)),
        "missing_cells": n_missing, "duplicates": int(strict_dup.sum()),
        "late_records": int((raw["arrival_lag"] > 0).sum()),
        "unit_fixes": n_units, "conflicts_quarantined": conflicts_found,
        "quarantine": quarantine[:40],
        "missing_rate": n_missing / max(1, len(clean) * 4),
        "degraded": (n_missing / max(1, len(clean) * 4)) > 0.30,
    }
    return {"raw": raw, "clean": clean, "reserve_hist": reserve_hist,
            "quality": quality, "labels": labels, "corrections": corrections,
            "world_hash": sha(clean.to_dict("list"))[:16]}


def gen_live_day(seed: int, day: int, params: dict, surge: dict | None) -> dict:
    rng = np.random.default_rng(seed * 100003 + day)
    t = np.array([day])
    dep, wdr, dis, rep = _base_flows(t, params["noise"], params["drift"], rng)
    dep, wdr, dis, rep = float(dep[0]), float(wdr[0]), float(dis[0]), float(rep[0])
    if surge and surge["start"] <= day < surge["start"] + surge["duration"]:
        sev = float(surge["severity"])
        ramp = min(1.0, 0.65 + 0.35 * (day - surge["start"]))
        wdr_retail = wdr * 0.62 * 1.05
        wdr_corp = wdr * 0.25 * (sev ** 0.7) * ramp
        wdr_inst = wdr * 0.13 * sev * ramp
        wdr = wdr_retail + wdr_corp + wdr_inst
        dep *= 0.94          # confidence effect
        rep *= 0.90          # repayment delays
    else:
        wdr_retail, wdr_corp, wdr_inst = wdr * 0.62, wdr * 0.25, wdr * 0.13
    row = {"day": day, "date": day_date(day).isoformat(),
           "deposits": round(dep, 3), "withdrawals": round(wdr, 3),
           "disbursements": round(dis, 3), "repayments": round(rep, 3),
           "w_retail": round(wdr_retail, 3), "w_corp": round(wdr_corp, 3),
           "w_inst": round(wdr_inst, 3), "unit": "MUSD", "arrival_lag": 0,
           "imputed": False}
    if params.get("live_missing") and rng.random() < params["missing"]:
        row["withdrawals"] = None
    return row


# ----------------------------------------------------------------------------
# 4. AUDIT CHAIN  (append-only, hash-linked)
# ----------------------------------------------------------------------------

def audit_append(ctx, action: str, actor: str, payload: dict):
    prev = ctx["audit"][-1]["hash"] if ctx["audit"] else "GENESIS"
    body = {"seq": len(ctx["audit"]), "sim_day": int(ctx.get("day", 0)),
            "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), "actor": actor,
            "action": action, "payload": payload}
    h = sha({"prev": prev, **body})
    ctx["audit"].append({**body, "prev_hash": prev, "hash": h})


def verify_chain(events) -> tuple[bool, str]:
    prev = "GENESIS"
    for e in events:
        body = {k: e[k] for k in ("seq", "sim_day", "wall", "actor", "action", "payload")}
        if e["prev_hash"] != prev:
            return False, f"broken link at seq {e['seq']}"
        if sha({"prev": prev, **body}) != e["hash"]:
            return False, f"hash mismatch at seq {e['seq']} ({e['action']})"
        prev = e["hash"]
    return True, f"{len(events)} events verified · head {prev[:12]}"


# ----------------------------------------------------------------------------
# 5. FORECASTING (transparent ridge + seasonal-naive baseline, time-ordered)
# ----------------------------------------------------------------------------

def _design_row(t_idx: int, n: int, lag1: float, lag7: float) -> list:
    wd = t_idx % 7
    dummies = [1.0 if wd == k else 0.0 for k in range(6)]
    return ([1.0, t_idx / max(n, 1), 1.0 if t_idx % 30 >= 28 else 0.0,
             math.sin(2 * math.pi * t_idx / 30), math.cos(2 * math.pi * t_idx / 30),
             lag1 / 100.0, lag7 / 100.0] + dummies)


def fit_series(y: np.ndarray, n_train: int, horizon: int = 90, lam: float = 8.0) -> dict:
    n = len(y)
    X, Y = [], []
    for i in range(7, n_train):
        X.append(_design_row(i, n, y[i - 1], y[i - 7]))
        Y.append(y[i])
    X, Y = np.asarray(X), np.asarray(Y)
    beta = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)

    def predict_row(i, l1, l7):
        return float(np.asarray(_design_row(i, n, l1, l7)) @ beta)

    val_pred = np.array([predict_row(i, y[i - 1], y[i - 7]) for i in range(n_train, n)])
    resid_std = float(np.std(y[n_train:] - val_pred)) if len(val_pred) else float(np.std(y))

    hist = list(y)
    future = []
    for k in range(horizon):
        i = n + k
        p = predict_row(i, hist[-1], hist[-7])
        future.append(p)
        hist.append(p)

    wd_means = {}
    for k in range(7):
        sel = [y[i] for i in range(max(0, n_train - 56), n_train) if i % 7 == k]
        wd_means[k] = mean_(sel) if sel else float(np.mean(y[:n_train]))
    base_val = np.array([wd_means[i % 7] for i in range(n_train, n)])
    base_future = np.array([wd_means[(n + k) % 7] for k in range(horizon)])

    metrics = {}
    for h in (1, 7, 30, 90):
        origins = list(range(n_train, n - h + 1))
        if len(origins) < 5:
            metrics[h] = None
            continue
        ape_m, ape_b, mae = [], [], []
        for o in origins:
            a = float(y[o:o + h].sum())
            pm = float(val_pred[o - n_train:o - n_train + h].sum())
            pb = float(base_val[o - n_train:o - n_train + h].sum())
            denom = max(abs(a), 1.0)
            ape_m.append(abs(pm - a) / denom)
            ape_b.append(abs(pb - a) / denom)
            mae.append(abs(pm - a))
        metrics[h] = {"model_mape": mean_(ape_m), "baseline_mape": mean_(ape_b),
                      "mae_musd": mean_(mae), "origins": len(origins)}
    return {"beta": beta.tolist(), "future": np.array(future),
            "baseline_future": base_future, "resid_std": max(resid_std, 0.5),
            "val_pred": val_pred, "metrics": metrics,
            "train_end": n_train - 1, "val_start": n_train}


def forecast_all(clean: pd.DataFrame, horizon: int = 90, anomaly_delta: float = 0.0) -> dict:
    n = len(clean)
    out = {"sparse_fallback": n < 60, "n": n, "horizon": horizon,
           "assumptions": ["Weekly + monthly seasonality persists",
                           "Mild linear drift continues",
                           "90% prediction intervals from validation residuals × √h"],
           "series": {}}
    if n < 8:
        for col in ["withdrawals", "deposits", "disbursements", "repayments"]:
            base = float(clean[col].mean()) if n else 50.0
            fut = np.full(horizon, max(base, 1.0))
            out["series"][col] = {"future": fut, "baseline_future": fut,
                                  "resid_std": 5.0, "metrics": {}, "fallback": True}
        out["net_base"] = np.zeros(horizon)
        out["net_future"] = np.zeros(horizon)
        out["wd_sigma"] = 5.0
        return out
    for col in ["withdrawals", "deposits", "disbursements", "repayments"]:
        y = clean[col].to_numpy(dtype=float)
        if n < 60:
            wd_means = {}
            for k in range(7):
                sel = y[[i for i in range(n) if i % 7 == k]]
                wd_means[k] = mean_(sel) if len(sel) else mean_(y)
            fut = np.array([wd_means[(n + k) % 7] for k in range(horizon)])
            out["series"][col] = {"future": fut, "baseline_future": fut,
                                  "resid_std": max(pstd_(y), 0.5), "metrics": {}, "fallback": True}
        else:
            r = fit_series(y, min(TRAIN_DAYS, int(0.72 * n)), horizon)
            r["fallback"] = False
            out["series"][col] = r
    wd_base = out["series"]["withdrawals"]["future"]
    net_base = (out["series"]["deposits"]["future"] + out["series"]["repayments"]["future"]
                - wd_base - out["series"]["disbursements"]["future"])
    net = net_base.copy()
    if anomaly_delta:
        decay = np.exp(-np.arange(horizon) / 8.0)
        out["series"]["withdrawals"]["future"] = wd_base + anomaly_delta * decay
        net = net_base - anomaly_delta * decay
        out["assumptions"].append(
            "Near-term persistence of the observed withdrawal anomaly (decays ~8 days)")
    out["net_base"] = net_base
    out["net_future"] = net
    out["wd_sigma"] = out["series"]["withdrawals"]["resid_std"]
    return out


# ----------------------------------------------------------------------------
# 6. OPTIMIZATION (explicit constrained LP over ladder + full CFP) + STRESS
# ----------------------------------------------------------------------------

def source_avail(ctx) -> dict:
    lib = ctx.get("liabilities", {})
    return {k: max(0.0, CFP[k]["capacity"] - float(lib.get(k, 0.0))) for k in CFP}


def cfp_capacity(ctx) -> dict:
    av = source_avail(ctx)
    h = ctx["holdings"]
    ladder = (LIQ_CAP_FRACTION * h["t7"] * (1 - INSTRUMENTS["t7"]["haircut"])
              + LIQ_CAP_FRACTION * h["t30"] * (1 - INSTRUMENTS["t30"]["haircut"])
              + LIQ_CAP_FRACTION * h["t90"] * (1 - INSTRUMENTS["t90"]["haircut"]))
    funding = sum(av[k] * (1 - CFP[k]["haircut"]) for k in CFP)
    return {"ladder": ladder, "funding": funding, "total": ladder + funding, "avail": av}


def solve_allocation(need: float, holdings: dict, avail: dict, profile: str) -> dict:
    """min cost s.t. coverage ≥ min(need, capacity); 0 ≤ x_i ≤ cap_i.
    If need > capacity, returns an explicitly labeled PARTIAL plan drawing the
    maximum feasible capacity, with the residual shortfall disclosed."""
    keys = ["t7", "t30", "t90"]
    t90_cap = PROFILE_T90_CAP.get(profile, LIQ_CAP_FRACTION)
    caps = [LIQ_CAP_FRACTION * holdings["t7"], LIQ_CAP_FRACTION * holdings["t30"],
            t90_cap * holdings["t90"]]
    hair = [INSTRUMENTS[k]["haircut"] for k in keys]
    yloss = [INSTRUMENTS[k]["yield"] / 12.0 for k in keys]
    settle = [INSTRUMENTS[k]["settle"] for k in keys]
    stigma_f = {"Liquidity-first": 0.3, "Balanced": 1.0, "Yield-protective": 1.6}.get(profile, 1.0)
    if profile == "Liquidity-first":
        ladder_coef = [hair[i] + yloss[i] + 0.0004 * settle[i] for i in range(3)]
    elif profile == "Yield-protective":
        ladder_coef = [hair[i] + 3.0 * yloss[i] for i in range(3)]
    else:
        ladder_coef = [hair[i] + yloss[i] for i in range(3)]
    src_keys = list(CFP)
    src_coef = [CFP[k]["haircut"] + CFP[k]["rate"] / 12.0 + CFP[k]["issuance"]
                + CFP[k]["stigma"] * stigma_f for k in src_keys]
    src_hair = [CFP[k]["haircut"] for k in src_keys]
    src_caps = [float(avail.get(k, 0.0)) for k in src_keys]
    coef = ladder_coef + src_coef
    all_hair = hair + src_hair
    all_caps = caps + src_caps

    max_proceeds = sum(all_caps[i] * (1 - all_hair[i]) for i in range(len(all_caps)))
    if need <= 0:
        return {"status": "no_action", "need": need, "profile": profile}
    partial = need > max_proceeds + 1e-9
    target = max_proceeds if partial else need
    if max_proceeds <= 1e-9:
        return {"status": "infeasible", "need": need, "max_proceeds": 0.0,
                "shortfall": need, "profile": profile,
                "explanation": "No liquidity capacity remains under hard caps."}

    if HAS_SCIPY:
        A = [[-(1 - all_hair[i]) for i in range(len(all_caps))]]
        res = linprog(coef, A_ub=A, b_ub=[-target],
                      bounds=[(0, all_caps[i]) for i in range(len(all_caps))],
                      method="highs")
        if res.status != 0:
            return {"status": "infeasible", "need": need, "max_proceeds": max_proceeds,
                    "shortfall": max(0.0, need - max_proceeds), "profile": profile,
                    "explanation": f"Solver status {res.status}: {res.message}"}
        x = res.x
        solver = "HiGHS (scipy.optimize.linprog)"
        obj = float(res.fun)
    else:  # deterministic greedy fallback (documented degradation)
        order = sorted(range(len(all_caps)), key=lambda i: coef[i])
        x = [0.0] * len(all_caps)
        remaining = target
        for i in order:
            take = min(all_caps[i], remaining / max(1 - all_hair[i], 1e-9))
            x[i] = take
            remaining -= take * (1 - all_hair[i])
        solver = "greedy fallback (scipy unavailable)"
        obj = float(sum(coef[i] * x[i] for i in range(len(all_caps))))

    ladder_x = {keys[i]: float(x[i]) for i in range(3)}
    draws = {src_keys[i]: float(x[3 + i]) for i in range(len(src_keys))}
    proceeds = sum(x[i] * (1 - all_hair[i]) for i in range(len(all_caps)))
    haircut_cost = sum(x[i] * all_hair[i] for i in range(len(all_caps)))
    binding = ["coverage requirement (active)"]
    for i, k in enumerate(keys):
        if x[i] >= caps[i] - 1e-6:
            binding.append(f"{k} cap {caps[i] / max(holdings[k], 1e-9) * 100:.0f}% (active)")
    for i, k in enumerate(src_keys):
        if x[3 + i] >= src_caps[i] - 1e-6 and src_caps[i] > 0:
            binding.append(f"{CFP[k]['label']} capacity (active)")
    plan = {"status": "partial" if partial else ("optimal" if HAS_SCIPY else "feasible"),
            "solver": solver, "need": need, "x": ladder_x, **draws,
            "proceeds": float(proceeds), "haircut_cost": float(haircut_cost),
            "objective": obj, "binding": binding, "profile": profile,
            "gap": 0.0 if HAS_SCIPY else None,
            "shortfall": float(need - max_proceeds) if partial else 0.0,
            "emergency": partial}
    if partial:
        plan["profile"] = f"MAX CFP DRAW · {profile}"
        plan["explanation"] = (f"Even full CFP capacity {fmt_m(max_proceeds)} cannot cover "
                               f"{fmt_m(need)}; residual gap {fmt_m(need - max_proceeds)} disclosed. "
                               "ALCO escalation remains required.")
    return plan


def stress_suite(seed: int, reserve0: float, floor: float, net_path: np.ndarray,
                 surge: dict | None, wd_sigma: float, horizon: int = 30,
                 reps: int = 24, yield_daily: float = 0.0) -> dict:
    rng = np.random.default_rng(seed)
    H = max(1, min(horizon, len(net_path)))
    sev = float(surge["severity"]) if surge else 1.0
    dur = int(surge["duration"]) if surge else 0
    sev_s = np.clip(sev * rng.normal(1.0, 0.12, reps), 1.0, 8.0)
    dur_s = np.clip(np.round(dur * rng.uniform(0.6, 1.2, reps)), 0, 45).astype(int)
    surge_factor = np.clip((sev_s - 1.0) / 0.3, 0.0, 1.0)
    base_extra = 88.0 * (0.25 * (sev_s ** 0.7 - 1) + 0.13 * (sev_s - 1)) + 8.0 * surge_factor
    extra = np.zeros((reps, H))
    for r in range(reps):
        d = dur_s[r]
        if d > 0:
            ramp = np.minimum(1.0, 0.65 + 0.35 * np.arange(min(d, H)))
            extra[r, :min(d, H)] = base_extra[r] * ramp
    noise = rng.normal(0.0, max(wd_sigma, 2.0) * 1.4, (reps, H))
    daily = net_path[:H][None, :] - extra + noise + yield_daily
    paths = reserve0 + np.cumsum(daily, axis=1)
    below = paths < floor
    any_breach = below.any(axis=1)
    breach_days = np.where(any_breach, below.argmax(axis=1) + 1, -1)
    cfg = {"seed": seed, "reserve0": reserve0, "floor": floor, "sev": sev,
           "dur": dur, "H": H, "reps": reps, "sigma": wd_sigma}
    return {"prob_breach": float(any_breach.mean()),
            "min_headroom_mean": float((paths.min(axis=1) - floor).mean()),
            "min_headroom_p05": float(np.percentile(paths.min(axis=1) - floor, 5)),
            "breach_day_mean": float(breach_days[any_breach].mean()) if any_breach.any() else None,
            "fan_p05": np.percentile(paths, 5, axis=0),
            "fan_p50": np.percentile(paths, 50, axis=0),
            "fan_p95": np.percentile(paths, 95, axis=0),
            "paths": paths, "reps": reps, "config_hash": sha(cfg)[:16], "config": cfg}


# ----------------------------------------------------------------------------
# 7. AGENTS  (BaseAgent: never raises · budgets · retries · evidence · decisions)
# ----------------------------------------------------------------------------

class SafetyViolation(Exception):
    pass


class BaseAgent:
    name = "BaseAgent"
    budget_ms = 2500

    def _execute(self, ctx, payload) -> dict:
        raise NotImplementedError

    def run(self, ctx, payload: dict) -> dict:
        t0 = time.perf_counter()
        result, status = None, "ok"
        for _attempt in (1, 2):
            try:
                result = self._execute(ctx, payload)
                status = "ok"
                break
            except Exception as e:  # structured error, never raises out
                err = f"{type(e).__name__}: {e}"
                status = "error"
                result = {"result": None, "confidence": 0.0, "evidence": [],
                          "assumptions": [], "limitations": [err],
                          "next_action": "inspect inputs / retry",
                          "requires_human_review": True, "error": err}
        ms = (time.perf_counter() - t0) * 1000
        if ms > self.budget_ms:
            status = "timeout"
            result["limitations"].append(f"exceeded time budget {self.budget_ms}ms")
        if status != "ok":
            ctx["failures"] = ctx.get("failures", 0) + 1
            if ctx["failures"] >= 3:
                ctx["breaker"] = True
        else:
            ctx["failures"] = 0
        rec = {"agent": self.name, "sim_day": int(ctx.get("day", 0)),
               "start": t0, "ms": round(ms, 2), "status": status,
               "inputs_hash": sha(payload)[:16],
               "config": {"budget_ms": self.budget_ms}, "output": result}
        ctx.setdefault("decisions", []).append(rec)
        ctx.setdefault("runs", []).append(
            {"day": rec["sim_day"], "agent": self.name, "status": status,
             "ms": rec["ms"], "confidence": result.get("confidence", 0.0)})
        audit_append(ctx, "AGENT_RUN", self.name,
                     {"status": status, "ms": rec["ms"], "inputs_hash": rec["inputs_hash"]})
        return result


class CashFlowForecastingAgent(BaseAgent):
    name = "CashFlowForecastingAgent"

    def _execute(self, ctx, payload):
        clean = ctx["world"]["clean"]
        if len(clean) == 0:
            raise ValueError("empty dataset — no forecast possible")
        fc = forecast_all(clean, 90, payload.get("anomaly_delta", 0.0))
        reserve0 = reserve_of(ctx)
        yld = daily_yield(ctx)
        net = fc["net_future"]
        path = reserve0 + np.cumsum(net) + yld * np.arange(1, len(net) + 1)
        floor = floor_of(ctx)
        below = np.where(path < floor)[0]
        breach_day = int(below[0] + 1) if len(below) else None
        pi = 1.645 * fc["wd_sigma"] * np.sqrt(np.arange(1, len(net) + 1))
        conf = 0.82 if not fc["sparse_fallback"] else 0.45
        if ctx["world"]["quality"]["degraded"] or ctx.get("live_degraded"):
            conf *= 0.7
        split = min(TRAIN_DAYS, int(0.72 * len(clean)))
        ev = [f"world:{ctx['world']['world_hash']}", f"train:0..{split - 1}",
              f"val:{split}..{len(clean) - 1}", f"reserve_day:{ctx['day']}"]
        return {"result": {"path": path, "pi": pi, "net": net, "net_base": fc["net_base"],
                           "breach_day": breach_day,
                           "metrics": fc["series"]["withdrawals"]["metrics"], "forecast": fc},
                "confidence": round(conf, 3), "evidence": ev,
                "assumptions": fc["assumptions"] +
                             (["Sparse data → seasonal-naive fallback"] if fc["sparse_fallback"] else []),
                "limitations": ["90d extrapolation is low-confidence",
                                "No macro drivers; synthetic seasonality only"],
                "next_action": "project reserve vs floor; hand to Treasury if breach projected",
                "requires_human_review": False}


class DepositBehaviorAgent(BaseAgent):
    name = "DepositBehaviorAgent"

    def _execute(self, ctx, payload):
        frame = recent_frame(ctx, 60)
        if len(frame) < 10:
            raise ValueError("insufficient deposit history")
        wd = frame["withdrawals"].to_numpy(float)
        days = frame["day"].to_numpy(int)
        adj = wd / WF_WD[days % 7]
        trail = adj[-29:-1]
        mu, sd = mean_(trail), max(pstd_(trail), 0.5)
        z = (adj[-1] - mu) / sd
        inst = frame["w_inst"].to_numpy(float)
        inst_mu = max(mean_(inst[-29:-1]), 0.5)
        runoff = inst[-1] / inst_mu
        slope = ols_slope_(adj[-30:])
        shares = {s: float(frame[s].to_numpy(float)[-14:].sum() /
                           max(frame["withdrawals"].to_numpy(float)[-14:].sum(), 1e-9))
                  for s in ("w_retail", "w_corp", "w_inst")}
        hhi = sum(v * v for v in shares.values())
        detected = bool(z >= 2.5 or runoff >= 1.7)
        flags = [{"day": int(days[i]), "adj": round(float(adj[i]), 2),
                  "id": f"rec:{int(days[i])}:withdrawals"}
                 for i in range(len(adj)) if adj[i] > mu + 3 * sd]
        return {"result": {"z": float(z), "runoff": float(runoff), "slope": float(slope),
                           "shares": shares, "hhi": float(hhi), "detected": detected,
                           "flags": flags[-6:],
                           "intermediates": {
                               "formula_z": "z = (wd_today / weekday_factor − μ₂₈) / σ₂₈",
                               "mu28": round(mu, 3), "sigma28": round(sd, 3),
                               "adj_today": round(float(adj[-1]), 3),
                               "inst_mu28": round(inst_mu, 3),
                               "formula_runoff": "runoff = w_inst_today / mean(w_inst, 28d)",
                               "formula_slope": "OLS slope of weekday-adjusted withdrawals, 30d"}},
                "confidence": 0.9 if len(trail) >= 28 else 0.55,
                "evidence": [f"rec:{int(days[-1])}:withdrawals",
                             f"window:{int(days[-29])}..{int(days[-2])}"] +
                            [f["id"] for f in flags[-3:]],
                "assumptions": ["Weekday factors estimated from history are stable",
                                "Institutional runoff is the leading stress signal"],
                "limitations": ["Segment split is synthetic; real feeds need the import adapter"],
                "next_action": "raise anomaly to workflow" if detected else "continue monitoring",
                "requires_human_review": detected}


def _verify_plan_caps(plan: dict, holdings: dict, avail: dict):
    for k, v in plan["x"].items():
        if v < -1e-9 or v > LIQ_CAP_FRACTION * holdings[k] + 1e-6:
            raise SafetyViolation(f"plan violates hard cap on {k}")
    for k in CFP:
        v = float(plan.get(k, 0.0))
        if v < -1e-9 or v > float(avail.get(k, 0.0)) + 1e-6:
            raise SafetyViolation(f"plan violates CFP capacity on {k}")


class TreasuryOptimizationAgent(BaseAgent):
    name = "TreasuryOptimizationAgent"

    def _execute(self, ctx, payload):
        need = float(payload["need"])
        holdings = ctx["holdings"]
        avail = source_avail(ctx)
        baseline = {"action": "do nothing", "need": need,
                    "breach_day": payload.get("breach_day"),
                    "yield_daily": daily_yield(ctx),
                    "cfp_capacity": cfp_capacity(ctx)["total"]}
        if need <= 0:
            return {"result": {"plans": [], "baseline": baseline, "no_action": True},
                    "confidence": 0.9, "evidence": [f"holdings:{sha(holdings)[:12]}"],
                    "assumptions": ["Projected headroom sufficient — no liquidation required"],
                    "limitations": [], "next_action": "monitor",
                    "requires_human_review": False}
        plans = [solve_allocation(need, holdings, avail, prof)
                 for prof in ("Liquidity-first", "Balanced", "Yield-protective")]
        full = [p for p in plans if p["status"] in ("optimal", "feasible")]
        for p in full:
            _verify_plan_caps(p, holdings, avail)
            if p["proceeds"] + 1e-6 < need:
                raise SafetyViolation("plan violates hard coverage constraint")
        if full:
            ranked = sorted(full, key=lambda p: p["objective"])
            return {"result": {"plans": ranked, "baseline": baseline, "emergency": False},
                    "confidence": 0.88,
                    "evidence": [f"holdings:{sha(holdings)[:12]}", f"need:{round(need, 2)}",
                                 f"cfp:{sha(avail)[:12]}", f"solver:{ranked[0].get('solver', 'greedy')}"],
                    "assumptions": ["Objective weights per risk profile (see config)",
                                    "Funding cost approximated over one month",
                                    "CFP facilities assumed drawable same-day (synthetic policy)",
                                    "Profiles differ in ladder-preservation caps and stigma aversion"],
                    "limitations": ["Single-period LP; no multi-day scheduling in MVP"],
                    "next_action": "route top-3 plans to human approval gate",
                    "requires_human_review": True}
        partials = [p for p in plans if p["status"] == "partial"]
        if partials:
            best = sorted(partials, key=lambda p: p["objective"])[0]
            _verify_plan_caps(best, holdings, avail)
            infeas = {"explanation": best.get("explanation", "Need exceeds full CFP capacity."),
                      "need": need, "shortfall": best["shortfall"],
                      "max_proceeds": best["proceeds"]}
            return {"result": {"plans": [best], "infeasible": infeas, "baseline": baseline,
                               "emergency": True},
                    "confidence": 0.7,
                    "evidence": [f"holdings:{sha(holdings)[:12]}", f"need:{round(need, 2)}",
                                 f"cfp:{sha(avail)[:12]}"],
                    "assumptions": ["Emergency partial draw permitted only with disclosed residual gap",
                                    "All hard caps still respected; ALCO escalation mandatory"],
                    "limitations": ["Residual liquidity gap remains after maximum feasible draw"],
                    "next_action": "ESCALATE + route maximum contingency draw to human approval",
                    "requires_human_review": True}
        infeas = next((p for p in plans if p["status"] == "infeasible"), None)
        if infeas is None:
            infeas = {"explanation": "No feasible plan under current hard constraints.",
                      "need": need, "shortfall": need}
        return {"result": {"plans": [], "infeasible": infeas, "baseline": baseline,
                           "emergency": True},
                "confidence": 0.85,
                "evidence": [f"holdings:{sha(holdings)[:12]}", f"need:{round(need, 2)}"],
                "assumptions": ["Haircuts and settlement lags per instrument config"],
                "limitations": ["Contingency options beyond the CFP are out of MVP scope"],
                "next_action": "ESCALATE — structured infeasibility to human review",
                "requires_human_review": True}


class StressTestingAgent(BaseAgent):
    name = "StressTestingAgent"

    def _execute(self, ctx, payload):
        # Agents never read the injected ground truth: severity comes from the
        # behavior estimate, duration from a declared policy assumption.
        surge = payload.get("estimated_surge") or payload.get("hypothetical_surge")
        estimated = payload.get("estimated_surge") is not None
        if surge is None:
            surge = {"severity": 1.0, "duration": 0, "start": ctx["day"]}
        st_res = stress_suite(ctx["seed"] + 991, reserve_of(ctx), floor_of(ctx),
                              payload["net_path"], surge, payload["wd_sigma"],
                              horizon=30, reps=24, yield_daily=daily_yield(ctx))
        assumptions = ["Severity ~ N(1, 0.12)×, duration ~ U(0.6, 1.2)×",
                       "Daily flow noise 1.4× validation σ"]
        if estimated:
            assumptions += ["Severity estimated from institutional runoff × 1.25 conservatism",
                            f"Policy stress duration {STRESS_POLICY_DAYS}d (not the injected truth)"]
        return {"result": st_res,
                "confidence": 0.8 if st_res["reps"] >= 20 else 0.5,
                "evidence": [f"stress_cfg:{st_res['config_hash']}", f"reps:{st_res['reps']}"],
                "assumptions": assumptions,
                "limitations": ["No second-round contagion or fire-sale feedback"],
                "next_action": "publish breach probability with spread",
                "requires_human_review": st_res["prob_breach"] > 0.5}


class ReportingAgent(BaseAgent):
    name = "ReportingAgent"

    def _execute(self, ctx, payload):
        report = build_report(ctx, payload)
        ok, why = validate_report(report)
        if not ok:
            raise ValueError(f"report failed evidence validation: {why}")
        return {"result": {"report": report}, "confidence": 0.9,
                "evidence": [s["evidence"][0] for s in report["statements"]][:6],
                "assumptions": report["assumptions"],
                "limitations": report["limitations"],
                "next_action": "attach report to recommendation",
                "requires_human_review": False}


AGENTS = {a.name: a() for a in (CashFlowForecastingAgent, DepositBehaviorAgent,
                                TreasuryOptimizationAgent, StressTestingAgent, ReportingAgent)}


def validate_report(report: dict) -> tuple[bool, str]:
    for i, s in enumerate(report.get("statements", [])):
        if not s.get("evidence"):
            return False, f"statement {i} has no evidence references"
        if not (0.0 <= s.get("confidence", -1) <= 1.0):
            return False, f"statement {i} confidence out of range"
    return True, "all statements evidence-linked"


def build_report(ctx, payload) -> dict:
    statements = []
    fc = payload.get("forecast_out")
    bh = payload.get("behavior_out")
    tr = payload.get("treasury_out")
    sx = payload.get("stress_out")
    if bh and bh.get("result"):
        statements.append({
            "text": (f"Withdrawal anomaly: weekday-adjusted z = {bh['result']['z']:.2f}, "
                     f"institutional runoff ×{bh['result']['runoff']:.2f}."),
            "kind": "derived", "confidence": bh["confidence"], "evidence": bh["evidence"]})
    if fc and fc.get("result"):
        bd = fc["result"]["breach_day"]
        statements.append({
            "text": (f"Projected reserve breaches the regulatory floor in {bd} day(s)."
                     if bd else "Point forecast keeps reserve above the floor; stress sizing governs."),
            "kind": "predicted", "confidence": fc["confidence"], "evidence": fc["evidence"]})
    if tr and tr.get("result"):
        if tr["result"].get("plans"):
            p0 = tr["result"]["plans"][0]
            gap = (f" Residual gap {fmt_m(p0['shortfall'])} remains (emergency partial)."
                   if p0.get("emergency") else "")
            statements.append({
                "text": (f"Top plan raises {fmt_m(p0['proceeds'])} same-day liquidity at "
                         f"{fmt_m(p0['haircut_cost'])} haircut cost; binding: {', '.join(p0['binding'])}.{gap}"),
                "kind": "derived", "confidence": tr["confidence"], "evidence": tr["evidence"]})
        elif tr["result"].get("infeasible"):
            statements.append({
                "text": "Infeasible: " + tr["result"]["infeasible"]["explanation"],
                "kind": "derived", "confidence": tr["confidence"], "evidence": tr["evidence"]})
    if sx and sx.get("result"):
        statements.append({
            "text": (f"Stress suite ({sx['result']['reps']} seeded replications): breach probability "
                     f"{sx['result']['prob_breach'] * 100:.0f}%, mean min headroom "
                     f"{fmt_m(sx['result']['min_headroom_mean'])}."),
            "kind": "predicted", "confidence": sx["confidence"], "evidence": sx["evidence"]})
    if not statements:
        statements.append({"text": "No anomaly detected; monitoring continues.",
                           "kind": "measured", "confidence": 0.7,
                           "evidence": [f"world:{ctx['world']['world_hash']}"]})
    return {"run_id": sha({"day": ctx["day"], "seed": ctx["seed"]})[:12],
            "sim_day": int(ctx["day"]), "date": day_date(ctx["day"]).isoformat(),
            "seed": ctx["seed"], "data_freshness": f"through sim day {ctx['day']}",
            "statements": statements,
            "assumptions": (fc["assumptions"] if fc else []) +
                           ["All data synthetic; decision support only"],
            "limitations": ["No real counterparties, no execution venue, no market impact model"],
            "safety": "No funds move without recorded human approval (simulated ledger only)."}


# ----------------------------------------------------------------------------
# 8. LEDGER HELPERS · WORKFLOW · APPROVAL GATE (hard safety enforcement)
# ----------------------------------------------------------------------------

def reserve_of(ctx) -> float:
    return float(ctx["holdings"]["cash"] + ctx["holdings"]["overnight"])


def floor_of(ctx) -> float:
    return float(max(150.0, ctx["params"]["floor_pct"] * ctx["deposit_base"]))


def daily_yield(ctx) -> float:
    asset_yield = sum(ctx["holdings"][k] * INSTRUMENTS[k]["yield"] / 365.0 for k in INSTRUMENTS)
    lib = ctx.get("liabilities", {})
    funding_cost = sum(float(lib.get(k, 0.0)) * CFP[k]["rate"] / 365.0 for k in CFP)
    return float(asset_yield - funding_cost)


def recent_frame(ctx, n: int) -> pd.DataFrame:
    live = pd.DataFrame(ctx["rows"]) if ctx["rows"] else pd.DataFrame()
    base = ctx["world"]["clean"]
    frame = pd.concat([base, live], ignore_index=True) if len(live) else base
    return frame.tail(n).reset_index(drop=True)


def apply_simulated_allocation(ctx, rec: dict, plan: dict):
    """THE SAFETY GATE. Refuses to touch even the simulated ledger without
    a recorded, authorized human approval. Raises SafetyViolation otherwise."""
    approval = rec.get("approval")
    if not approval or approval.get("decision") != "approved":
        raise SafetyViolation("execution blocked: no recorded human approval")
    if ROLE_RANK.get(approval.get("role", "Viewer"), 0) < ROLE_RANK["Approver"]:
        raise SafetyViolation("execution blocked: approver role not authorized")
    if rec.get("executed"):
        return  # idempotent
    total_before = sum(ctx["holdings"].values())
    for k, amt in plan.get("x", {}).items():
        if amt > LIQ_CAP_FRACTION * ctx["holdings"][k] + 1e-6:
            raise SafetyViolation(f"hard cap violated on {k}")
        ctx["holdings"][k] -= amt
        ctx["holdings"]["cash"] += amt * (1 - INSTRUMENTS[k]["haircut"])
    gross_draws = 0.0
    for k in CFP:
        amt = float(plan.get(k, 0.0))
        if amt > 0:
            ctx["holdings"]["cash"] += amt * (1 - CFP[k]["haircut"])
            ctx["liabilities"][k] = ctx["liabilities"].get(k, 0.0) + amt
            gross_draws += amt
    ctx["credit_drawn"] = ctx["liabilities"].get("credit", 0.0)
    for k in ctx["holdings"]:
        if ctx["holdings"][k] < -1e-6:
            raise SafetyViolation(f"negative holding in {k}")
    total_after = sum(ctx["holdings"].values())
    expected = total_before - plan.get("haircut_cost", 0.0) + gross_draws
    if abs(total_after - expected) > 1e-6:
        raise SafetyViolation("conservation check failed")
    rec["executed"] = True
    audit_append(ctx, "ALLOCATION_EXECUTED_SIMULATED", "system",
                 {"rec": rec["id"], "plan": plan.get("profile"),
                  "proceeds": round(plan.get("proceeds", 0.0), 3),
                  "emergency": bool(plan.get("emergency")),
                  "residual_gap": round(plan.get("shortfall", 0.0), 3),
                  "approval_hash": sha(approval)[:12], "simulated": True})


def decide(ctx, rec_id: str, decision: str, role: str, comment: str, alt_idx: int = 0):
    rec = next((r for r in ctx["recs"] if r["id"] == rec_id), None)
    if rec is None:
        return False, "recommendation not found"
    if rec["status"] != "pending_approval":
        return False, f"already {rec['status']} — replay suppressed (idempotent)"
    if ROLE_RANK.get(role, 0) < ROLE_RANK["Approver"]:
        audit_append(ctx, "ROLE_DENIED_ATTEMPT", role, {"rec": rec_id, "decision": decision})
        return False, "role not authorized — Approver or Admin required"
    approval = {"approver": f"demo.{role.lower()}", "role": role, "decision": decision,
                "comment": comment.strip(), "sim_day": int(ctx["day"]),
                "wall": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rec["approval"] = approval
    ctx["approvals"].append({"rec": rec_id, **approval})
    if decision == "rejected":
        rec["status"] = "rejected"
        ctx["wf"] = "rejected"
        audit_append(ctx, "APPROVAL_REJECTED", approval["approver"],
                     {"rec": rec_id, "comment": approval["comment"]})
        audit_append(ctx, "WORKFLOW_TRANSITION", "system", {"state": "rejected"})
        return True, "rejected — risk remains unmitigated; escalation logged"
    rec["status"] = "approved"
    rec["alt_idx"] = alt_idx
    ctx["wf"] = "approved"
    audit_append(ctx, "APPROVAL_GRANTED", approval["approver"],
                 {"rec": rec_id, "alt": alt_idx, "comment": approval["comment"]})
    audit_append(ctx, "WORKFLOW_TRANSITION", "system", {"state": "approved"})
    if rec["plans"]:
        plan = rec["plans"][alt_idx]
        rec["before"] = {"headroom": reserve_of(ctx) - floor_of(ctx),
                         "reserve": reserve_of(ctx),
                         "breach_prob": rec["stress"]["prob_breach"]
                         if rec["stress"]["prob_breach"] is not None else 0.0,
                         "yield_daily": daily_yield(ctx)}
        apply_simulated_allocation(ctx, rec, plan)
        if plan.get("emergency"):
            audit_append(ctx, "ALCO_ESCALATION_LOGGED", approval["approver"],
                         {"rec": rec_id, "residual_gap": round(plan.get("shortfall", 0.0), 2)})
        ctx["outcome_due"] = 3
    else:
        audit_append(ctx, "ESCALATION_ACKNOWLEDGED", approval["approver"],
                     {"rec": rec_id, "note": "ALCO escalation acknowledged (no feasible plan)"})
        ctx["outcome_due"] = 3
    ctx["ping"] = "confirm"
    return True, "approved — simulated allocation executed and audited"


def _default_stress() -> dict:
    return {"prob_breach": None, "reps": 0, "fan_p50": np.zeros(30),
            "fan_p05": np.zeros(30), "fan_p95": np.zeros(30),
            "min_headroom_mean": 0.0, "min_headroom_p05": 0.0,
            "breach_day_mean": None, "paths": np.zeros((1, 30)),
            "config_hash": "n/a", "config": {}}


def run_pipeline(ctx, trigger: str, disabled: frozenset = frozenset(), attempt: int = 1):
    if ctx.get("breaker"):
        audit_append(ctx, "CIRCUIT_BREAKER_OPEN", "system", {"trigger": trigger})
        return {"status": "breaker_open"}
    surge = ctx.get("surge")
    key = (f"{surge['id'] if surge else trigger}:{surge['start'] if surge else ctx['day']}:"
           f"{surge['severity'] if surge else 0}:{attempt}")
    if key in ctx["idem"]:
        audit_append(ctx, "REPLAY_SUPPRESSED", "system", {"key": key})
        return {"status": "replay_suppressed", "key": key}
    ctx["idem"].add(key)
    steps = 0
    ctx["wf"] = "ingested"
    audit_append(ctx, "WORKFLOW_TRANSITION", "system", {"state": "ingested", "trigger": trigger})
    steps += 1
    q = ctx["world"]["quality"]
    ctx["wf"] = "validated"
    audit_append(ctx, "WORKFLOW_TRANSITION", "system",
                 {"state": "validated", "degraded": q["degraded"] or ctx.get("live_degraded", False)})
    steps += 1

    outs = {}
    bh = outs["behavior"] = (AGENTS["DepositBehaviorAgent"].run(ctx, {"window": 60})
                             if "DepositBehaviorAgent" not in disabled else None)
    detected = bool(bh and bh.get("result") and bh["result"]["detected"])
    sev_est, delta = 1.0, 0.0
    if detected:
        r = bh["result"]
        sev_est = min(6.0, max(r["runoff"], 1.0 + max(0.0, r["z"] - 2.5) / 4.0) * 1.25)
        expected = r["intermediates"]["mu28"] * WF_WD[ctx["day"] % 7]
        delta = max(0.0, float(recent_frame(ctx, 1)["withdrawals"].iloc[-1]) - expected)
        ctx["detected_day"] = int(ctx["day"])
    fc = outs["forecast"] = (AGENTS["CashFlowForecastingAgent"].run(ctx, {"anomaly_delta": delta})
                             if "CashFlowForecastingAgent" not in disabled else None)
    fc_ok = bool(fc and fc.get("result"))
    ctx["wf"] = "analyzed"
    audit_append(ctx, "WORKFLOW_TRANSITION", "system", {"state": "analyzed"})
    steps += 1

    breach_day = fc["result"]["breach_day"] if fc_ok else None
    net_persist = fc["result"]["net"] if fc_ok else np.full(30, 3.0)
    net_base = fc["result"]["net_base"] if fc_ok else np.full(30, 3.0)
    wd_sigma = fc["result"]["forecast"]["wd_sigma"] if fc_ok else 6.0
    horizon = int(ctx["params"]["horizon"])
    buffer = RISK_BUFFERS[ctx["params"]["risk"]]
    fl = floor_of(ctx)
    need_point = 0.0
    if fc_ok:
        path = fc["result"]["path"][:horizon]
        need_point = float(max(0.0, fl + buffer - path.min()))

    sx = tr = None
    sx_ok = False
    need = need_point
    est_surge = ({"severity": sev_est, "duration": STRESS_POLICY_DAYS, "start": int(ctx["day"])}
                 if detected else None)
    if detected or need_point > 0:
        sx = outs["stress"] = (AGENTS["StressTestingAgent"].run(
                ctx, {"net_path": net_base, "wd_sigma": wd_sigma, "estimated_surge": est_surge})
                if "StressTestingAgent" not in disabled else None)
        sx_ok = bool(sx and sx.get("result"))
        if sx_ok:
            p05 = sx["result"]["fan_p05"]
            need_stress = float(max(0.0, fl + buffer - p05.min()))
            need = max(need_point, need_stress)
        if need > 0 and "TreasuryOptimizationAgent" not in disabled:
            tr = outs["treasury"] = AGENTS["TreasuryOptimizationAgent"].run(
                ctx, {"need": need, "breach_day": breach_day})
        ctx["wf"] = "recommended"
        audit_append(ctx, "WORKFLOW_TRANSITION", "system", {"state": "recommended"})
        steps += 1
    else:
        outs["stress"] = None
        outs["treasury"] = None
    rp = outs["report"] = (AGENTS["ReportingAgent"].run(
            ctx, {"forecast_out": fc, "behavior_out": bh, "treasury_out": tr, "stress_out": sx})
            if "ReportingAgent" not in disabled else None)
    steps += 1
    if steps > 12:
        return {"status": "step_guard_abort"}

    if tr is None:
        ctx["wf"] = "recorded"
        audit_append(ctx, "NO_ACTION_REQUIRED", "system",
                     {"trigger": trigger, "anomaly_detected": detected,
                      "note": "headroom sufficient under point forecast and stress sizing"})
        return {"status": "monitored", "outs": outs}
    if not tr.get("result"):
        audit_append(ctx, "AGENT_FAILURE_ESCALATION", "system",
                     {"agent": "TreasuryOptimizationAgent", "error": tr.get("error")})
        return {"status": "agent_error", "outs": outs}
    plans = tr["result"].get("plans", [])
    infeas = tr["result"].get("infeasible")
    emergency = bool(tr["result"].get("emergency"))
    if not plans and not infeas:
        ctx["wf"] = "recorded"
        audit_append(ctx, "NO_ACTION_REQUIRED", "system", {"trigger": trigger})
        return {"status": "monitored", "outs": outs}

    prob = sx["result"]["prob_breach"] if sx_ok else None
    contested = bool(sx_ok and ((breach_day is None and prob >= 0.5) or
                                (breach_day is not None and prob < 0.35)))
    confs = [x["confidence"] for x in outs.values() if x and "confidence" in x]
    confidence = round(min(confs), 3) if confs else 0.5
    if ctx.get("live_degraded"):
        confidence = round(confidence * 0.8, 3)
    weak = bool(q["degraded"] or ctx.get("live_degraded") or not sx_ok or
                (fc_ok and fc["confidence"] < 0.6) or
                (fc_ok and fc["result"]["forecast"]["sparse_fallback"]))
    title = ("Reserve reinforcement — withdrawal surge" if plans and not emergency else
             "EMERGENCY CONTINGENCY DRAW — residual gap disclosed" if plans else
             "ESCALATION — no liquidity capacity remains")
    rec = {"id": f"REC-{sha(key)[:8].upper()}", "key": key, "created_day": int(ctx["day"]),
           "title": title,
           "severity": "critical" if emergency or not plans else
                       "high" if (prob is not None and prob > 0.6) else "elevated",
           "status": "pending_approval", "plans": plans, "infeasible": infeas,
           "emergency": emergency, "need": need, "breach_day": breach_day, "sev_est": sev_est,
           "stress": sx["result"] if sx_ok else _default_stress(),
           "confidence": confidence, "contested": contested, "weak_evidence": weak,
           "evidence": sorted({e for x in outs.values() if x for e in x.get("evidence", [])}),
           "assumptions": sorted({a for x in outs.values() if x for a in x.get("assumptions", [])}),
           "report": rp["result"]["report"] if rp and rp.get("result") else None,
           "approval": None, "executed": False, "attempt": attempt}
    ctx["recs"].append(rec)
    ctx["wf"] = "pending_approval"
    audit_append(ctx, "RECOMMENDATION_CREATED", "system",
                 {"rec": rec["id"], "plans": len(plans), "contested": contested,
                  "weak_evidence": weak, "need": round(need, 2), "emergency": emergency})
    audit_append(ctx, "WORKFLOW_TRANSITION", "system", {"state": "pending_approval"})
    ctx["ping"] = "alert"
    ctx["refresh"] = True
    return {"status": "pending_approval", "rec": rec, "outs": outs}


# ----------------------------------------------------------------------------
# 9. LIVE TICK ENGINE
# ----------------------------------------------------------------------------

def activate_surge(ctx, source: str):
    s = {"id": f"SURGE-{sha({'d': ctx['day'], 's': ctx['seed'], 'n': len(ctx['gt'])})[:6].upper()}",
         "start": int(ctx["day"]) + 1, "severity": float(ctx["params"]["severity"]),
         "duration": int(ctx["params"]["duration"]), "source": source}
    ctx["surge"] = s
    ctx["armed"] = False
    ctx["gt"].append({**s, "kind": "live", "truth": "withdrawal_surge"})
    audit_append(ctx, "SCENARIO_INJECTED", source, s)
    ctx["ping"] = "alert"
    ctx["refresh"] = True


def advance_day(ctx):
    if ctx["day"] >= ctx["history_len"] + LIVE_MAX - 1:
        ctx["playing"] = False
        audit_append(ctx, "SIM_AUTO_PAUSED", "system", {"reason": "live horizon cap reached"})
        return
    if ctx.get("armed"):
        ctx["arm_countdown"] -= 1
        if ctx["arm_countdown"] <= 0:
            activate_surge(ctx, "auto-demo")
    ctx["day"] += 1
    surge = ctx.get("surge")
    if surge and ctx["day"] >= surge["start"] + surge["duration"] and not surge.get("ended"):
        surge["ended"] = True
        audit_append(ctx, "SURGE_ENDED", "system", {"id": surge["id"]})
    active = surge if surge and not surge.get("ended") else None
    row = gen_live_day(ctx["seed"], ctx["day"], ctx["params"], active)
    if row["withdrawals"] is None:  # live missing → impute, flag degradation
        prev = ctx["rows"][-1]["withdrawals"] if ctx["rows"] else 88.0
        row["withdrawals"] = prev
        row["imputed"] = True
        ctx["live_degraded"] = True
    ctx["rows"].append(row)
    net = row["deposits"] + row["repayments"] - row["withdrawals"] - row["disbursements"]
    ctx["holdings"]["cash"] += net + daily_yield(ctx)
    if active:
        ctx["deposit_base"] = max(2000.0, ctx["deposit_base"] - row["w_inst"] * 0.10)
    else:
        ctx["deposit_base"] += 0.4

    res, fl = reserve_of(ctx), floor_of(ctx)
    if res < fl and not ctx.get("breach_flagged"):
        ctx["breach_flagged"] = True
        audit_append(ctx, "FLOOR_BREACH_SIMULATED", "system",
                     {"reserve": round(res, 2), "floor": round(fl, 2)})
        ctx["ping"] = "alert"
        ctx["refresh"] = True
    if res >= fl:
        ctx["breach_flagged"] = False

    # detection → pipeline (once per surge)
    if active and ctx["day"] >= active["start"]:
        if not any(r["key"].startswith(active["id"]) for r in ctx["recs"]):
            frame = recent_frame(ctx, 40)
            wd = frame["withdrawals"].to_numpy(float)
            days = frame["day"].to_numpy(int)
            adj = wd / WF_WD[days % 7]
            mu, sd = mean_(adj[-29:-1]), max(pstd_(adj[-29:-1]), 0.5)
            z = (adj[-1] - mu) / sd
            inst = frame["w_inst"].to_numpy(float)
            runoff = inst[-1] / max(mean_(inst[-29:-1]), 0.5)
            if z >= 2.5 or runoff >= 1.7:
                run_pipeline(ctx, "surge_detected")

    if ctx.get("outcome_due"):
        ctx["outcome_due"] -= 1
        if ctx["outcome_due"] == 0:
            finalize_outcome(ctx)


def finalize_outcome(ctx):
    rec = next((r for r in reversed(ctx["recs"]) if r["status"] == "approved"), None)
    if rec is None:
        return
    fc = forecast_all(ctx["world"]["clean"], 30)
    surge = ctx.get("surge")
    est = ({"severity": rec.get("sev_est", 2.0), "duration": STRESS_POLICY_DAYS,
            "start": int(ctx["day"])} if surge and not surge.get("ended") else None)
    post = stress_suite(ctx["seed"] + 991, reserve_of(ctx), floor_of(ctx),
                        fc["net_base"], est, fc["wd_sigma"], 30, 24, daily_yield(ctx))
    before = rec.get("before", {"headroom": reserve_of(ctx) - floor_of(ctx),
                                "reserve": reserve_of(ctx),
                                "breach_prob": rec["stress"]["prob_breach"] or 0.0,
                                "yield_daily": daily_yield(ctx)})
    after = {"headroom": reserve_of(ctx) - floor_of(ctx), "reserve": reserve_of(ctx),
             "breach_prob": post["prob_breach"], "yield_daily": daily_yield(ctx)}
    ctx["before_after"] = {"rec": rec["id"], "before": before, "after": after,
                           "post_stress": post}
    ctx["wf"] = "recorded"
    audit_append(ctx, "OUTCOME_RECORDED", "system",
                 {"rec": rec["id"], "before": {k: round(float(v), 3) for k, v in before.items()},
                  "after": {k: round(float(v), 3) for k, v in after.items()}})
    audit_append(ctx, "WORKFLOW_TRANSITION", "system", {"state": "recorded"})
    ctx["refresh"] = True


# ----------------------------------------------------------------------------
# 10. STATE INIT / RESET
# ----------------------------------------------------------------------------

def build_ctx(seed: int, params: dict) -> dict:
    world = make_world(seed, params["noise"], params["missing"], params["drift"],
                       tuple(sorted(params["imperfect"].items())))
    n = len(world["clean"])
    return {"seed": seed, "params": copy.deepcopy(params), "world": world,
            "history_len": n, "rows": [], "day": n - 1,
            "holdings": dict(DEFAULT_HOLDINGS), "deposit_base": 2400.0,
            "liabilities": {k: 0.0 for k in CFP}, "credit_drawn": 0.0,
            "surge": None, "armed": True, "arm_countdown": 10,
            "gt": list(world["labels"]), "recs": [], "approvals": [], "decisions": [],
            "runs": [], "audit": [], "idem": set(), "wf": "recorded",
            "failures": 0, "breaker": False, "outcome_due": 0, "before_after": None,
            "breach_flagged": False, "live_degraded": False, "detected_day": None,
            "ping": None, "refresh": False, "playing": True, "last_tick": time.time()}


def _clear_widget_state():
    for k in list(st.session_state.keys()):
        if k.startswith(("sb_", "ov_", "ap_", "var_", "re_", "hd_")):
            del st.session_state[k]


def init_state(force=False, seed=None):
    S = st.session_state
    if force or "ctx" not in S:
        if force:
            _clear_widget_state()
            params = copy.deepcopy(DEFAULT_PARAMS)
        else:
            params = S.get("ctx", {}).get("params", copy.deepcopy(DEFAULT_PARAMS))
        seed = seed if seed is not None else S.get("ctx", {}).get("seed", 42)
        S["ctx"] = build_ctx(int(seed), params)
        audit_append(S["ctx"], "SYSTEM_INIT", "system",
                     {"seed": int(seed), "world_hash": S["ctx"]["world"]["world_hash"],
                      "safety": "synthetic-only; human approval enforced in code"})
        audit_append(S["ctx"], "DATA_GENERATED", "generator",
                     {"rows": len(S["ctx"]["world"]["clean"]),
                      "quality": {k: v for k, v in S["ctx"]["world"]["quality"].items()
                                  if k != "quarantine"}})
        audit_append(S["ctx"], "SCENARIO_ARMED", "auto-demo", {"countdown": 10})
    S.setdefault("role", "Approver")
    S.setdefault("page", "🏛 Overview")
    S.setdefault("sound", True)


def ctx() -> dict:
    return st.session_state["ctx"]


def can(min_role: str) -> bool:
    return ROLE_RANK[st.session_state["role"]] >= ROLE_RANK[min_role]


# ----------------------------------------------------------------------------
# 11. VERIFICATION SUITE · ROBUSTNESS · ABLATION (real, executed checks)
# ----------------------------------------------------------------------------

def _sandbox(seed=7, days=220, missing=0.02):
    p = copy.deepcopy(DEFAULT_PARAMS)
    p["missing"] = missing
    c = build_ctx(seed, p)
    c["world"] = make_world(seed, p["noise"], missing, p["drift"],
                            tuple(sorted(p["imperfect"].items())), days=days)
    c["history_len"] = days
    c["day"] = days - 1
    c["armed"] = False
    return c


def _sandbox_with_surge(seed=21, sev=2.6, dur=8):
    c = _sandbox(seed=seed)
    c["surge"] = {"id": f"SB{seed}", "start": c["day"] + 1, "severity": sev, "duration": dur}
    c["rows"] = [gen_live_day(seed, c["day"] + 1, c["params"], c["surge"])]
    c["day"] += 1
    return c


@st.cache_data(show_spinner="Running verification suite…")
def self_tests() -> list[dict]:
    out = []

    def check(name, fn):
        try:
            ok, note = fn()
            out.append({"name": name, "ok": bool(ok), "note": note})
        except Exception as e:
            out.append({"name": name, "ok": False, "note": f"{type(e).__name__}: {e}"})

    def t_safety_block():
        c = _sandbox()
        rec = {"id": "T1", "executed": False, "approval": None,
               "plans": [{"x": {"t7": 1.0}, "credit": 0.0, "proceeds": 1.0, "haircut_cost": 0.0005}]}
        try:
            apply_simulated_allocation(c, rec, rec["plans"][0])
            return False, "gate did NOT block unapproved execution"
        except SafetyViolation:
            return True, "unapproved execution raised SafetyViolation (failing case proven)"

    def t_safety_allow():
        c = _sandbox()
        rec = {"id": "T2", "executed": False,
               "approval": {"decision": "approved", "role": "Approver"},
               "plans": [{"x": {"t7": 1.0}, "credit": 0.0, "proceeds": 0.9995, "haircut_cost": 0.0005}]}
        apply_simulated_allocation(c, rec, rec["plans"][0])
        return rec["executed"], "approved execution succeeds on sandbox ledger"

    def t_role_gate():
        c = _sandbox()
        c["recs"] = [{"id": "R", "status": "pending_approval", "plans": [],
                      "stress": {"prob_breach": 0.9}}]
        ok, msg = decide(c, "R", "approved", "Viewer", "", 0)
        return (not ok) and "not authorized" in msg, msg

    def t_chain():
        c = _sandbox()
        for i in range(5):
            audit_append(c, "TEST", "t", {"i": i})
        return verify_chain(c["audit"])

    def t_tamper():
        c = _sandbox()
        for i in range(5):
            audit_append(c, "TEST", "t", {"i": i})
        copy_ = copy.deepcopy(c["audit"])
        copy_[2]["payload"]["i"] = 999
        ok, msg = verify_chain(copy_)
        return (not ok), f"tamper detected → {msg}"

    def t_stats():
        x = [2, 4, 6, 8, 10]
        return (abs(mean_(x) - 6) < 1e-9 and abs(pstd_(x) - math.sqrt(8)) < 1e-9
                and abs(ols_slope_(x) - 2.0) < 1e-9), "mean=6, σ=√8, OLS slope=2 on [2,4,6,8,10]"

    def t_lp_hand():
        h = dict(DEFAULT_HOLDINGS)
        h["t7"] = 20.0
        avail = {k: 0.0 for k in CFP}
        r = solve_allocation(10.0, h, avail, "Balanced")
        ok = (r["status"] in ("optimal", "feasible") and r["proceeds"] >= 10 - 1e-6
              and r["x"]["t7"] <= 16 + 1e-6 and r["x"]["t30"] < 1e-6)
        return ok, f"need 10 → liquidate t7 only ({r['x']['t7']:.3f}), cap 16 respected"

    def t_reported_case():
        avail = {k: CFP[k]["capacity"] for k in CFP}
        r = solve_allocation(1103.5, dict(DEFAULT_HOLDINGS), avail, "Balanced")
        ok = r["status"] in ("optimal", "feasible") and r["proceeds"] >= 1103.5 - 1e-6
        return ok, (f"reported case need $1,103.5M → {r['status']}, "
                    f"proceeds {fmt_m(r['proceeds'])} via ladder + CFP")

    def t_lp_property():
        rng = np.random.default_rng(11)
        for _ in range(20):
            h = {k: float(rng.uniform(10, 120)) for k in DEFAULT_HOLDINGS}
            need = float(rng.uniform(1, 200))
            avail = {k: 0.0 for k in CFP}
            avail["credit"] = 150.0
            r = solve_allocation(need, h, avail, "Balanced")
            if r["status"] in ("optimal", "feasible"):
                if r["proceeds"] + 1e-6 < need:
                    return False, "coverage violated"
            elif r["status"] == "partial":
                if r["shortfall"] <= 0:
                    return False, "partial without disclosed shortfall"
            elif r["status"] != "infeasible":
                return False, "unexpected status"
            for k, v in r["x"].items():
                if v < -1e-9 or v > 0.8 * h[k] + 1e-6:
                    return False, f"cap violated {k}"
        return True, "20 seeded random LPs: caps + coverage (or disclosed partial) hold"

    def t_no_leak():
        w = make_world(3, 1.0, 0.0, 1.0, (), days=220)
        r = fit_series(w["clean"]["withdrawals"].to_numpy(), 160, 30)
        return r["train_end"] < r["val_start"], f"train ends {r['train_end']} < val starts {r['val_start']}"

    def t_idem():
        c = _sandbox_with_surge(seed=29)
        run_pipeline(c, "surge_detected")
        n1 = len(c["recs"])
        run_pipeline(c, "surge_detected")
        return n1 == 1 and len(c["recs"]) == 1, \
            f"first run created {n1} recommendation; replay produced {len(c['recs'])} (not duplicated)"

    def t_conserve():
        c = _sandbox()
        before = sum(c["holdings"].values())
        rec = {"id": "C", "executed": False,
               "approval": {"decision": "approved", "role": "Admin"},
               "plans": [{"x": {"t7": 10.0, "t30": 5.0}, "credit": 20.0,
                          "proceeds": 10 * .9995 + 5 * .998 + 20,
                          "haircut_cost": 10 * .0005 + 5 * .002}]}
        apply_simulated_allocation(c, rec, rec["plans"][0])
        after = sum(c["holdings"].values())
        return abs(after - (before - rec["plans"][0]["haircut_cost"] + 20)) < 1e-6, \
            "Δtotal = −haircuts + gross CFP draws (exact)"

    def t_repro():
        a = make_world(42, 1.0, 0.02, 1.0, (), days=120)
        b = make_world(42, 1.0, 0.02, 1.0, (), days=120)
        return a["world_hash"] == b["world_hash"], f"identical world hash {a['world_hash']}"

    def t_degrade():
        c = _sandbox_with_surge(seed=31)
        c["world"] = make_world(31, 1.0, 0.55, 1.0,
                                tuple(sorted(c["params"]["imperfect"].items())), days=220)
        r = run_pipeline(c, "surge_detected")
        return (r["status"] in ("pending_approval", "monitored")
                and c["world"]["quality"]["degraded"]), \
            "55% missing → degraded flag, pipeline completes without crash"

    def t_empty():
        c = _sandbox()
        c["world"]["clean"] = c["world"]["clean"].iloc[0:0]
        r = AGENTS["CashFlowForecastingAgent"].run(c, {})
        return r.get("error") is not None and r["confidence"] == 0.0, \
            "empty dataset → structured error result, no exception escapes"

    def t_pii():
        df = pd.DataFrame({"customer_ssn": ["123-45-6789"], "amount": [1.0]})
        return len(pii_scan(df)) > 0, "SSN-like column refused by startup/import scan"

    def t_report():
        bad = {"statements": [{"text": "x", "confidence": 0.9, "evidence": []}]}
        ok, why = validate_report(bad)
        return (not ok), why

    def t_stress_spread():
        c = _sandbox()
        r = stress_suite(5, 358.0, 192.0, np.full(30, 3.0),
                         {"severity": 2.6, "duration": 8, "start": 0}, 6.0, 30, 24)
        return (0.0 <= r["prob_breach"] <= 1.0 and r["reps"] == 24
                and r["breach_day_mean"] is not None), \
            f"24 reps · breach prob {r['prob_breach'] * 100:.0f}% · mean breach day {r['breach_day_mean']:.1f}"

    def t_flagship_e2e():
        c = _sandbox_with_surge(seed=21)
        r = run_pipeline(c, "surge_detected")
        if r["status"] != "pending_approval":
            return False, f"expected pending_approval, got {r['status']}"
        rec = r["rec"]
        ok, msg = decide(c, rec["id"], "approved", "Approver", "test", 0)
        return (ok and rec["executed"] and rec["plans"]
                and rec["plans"][0]["proceeds"] + 1e-6 >= rec["need"]), \
            "detect → recommend → approve → simulated execution, full coverage"

    def t_severe_e2e():
        c = _sandbox_with_surge(seed=37, sev=5.0, dur=21)
        r = run_pipeline(c, "surge_detected")
        if r["status"] != "pending_approval":
            return False, f"expected pending_approval, got {r['status']}"
        rec = r["rec"]
        ok, msg = decide(c, rec["id"], "approved", "Approver", "severe test", 0)
        return ok and rec["executed"] and bool(rec["plans"]), \
            f"severe 5.0×/21d → executable plan ({'emergency partial' if rec['emergency'] else 'full coverage'})"

    def t_emergency_partial():
        avail = {k: CFP[k]["capacity"] for k in CFP}
        r = solve_allocation(5000.0, dict(DEFAULT_HOLDINGS), avail, "Balanced")
        if r["status"] != "partial" or r["shortfall"] <= 0:
            return False, "expected disclosed partial"
        c = _sandbox()
        rec = {"id": "E", "executed": False,
               "approval": {"decision": "approved", "role": "Admin"}, "plans": [r]}
        apply_simulated_allocation(c, rec, r)
        return rec["executed"], f"max draw {fmt_m(r['proceeds'])}, residual gap {fmt_m(r['shortfall'])} disclosed"

    for name, fn in [
        ("Safety gate blocks unapproved execution", t_safety_block),
        ("Safety gate allows approved execution (sandbox)", t_safety_allow),
        ("Viewer role cannot approve", t_role_gate),
        ("Audit hash-chain verifies", t_chain),
        ("Audit tampering detected", t_tamper),
        ("Hand-calculated statistics (mean/σ/slope)", t_stats),
        ("Hand-solvable LP optimum", t_lp_hand),
        ("Reported case $1,103.5M now fully coverable", t_reported_case),
        ("Property: LP hard constraints (20 seeded instances)", t_lp_property),
        ("Time-ordered split — no leakage", t_no_leak),
        ("Idempotent pipeline replay", t_idem),
        ("Conservation of simulated funds", t_conserve),
        ("Seed reproducibility", t_repro),
        ("Missing-data graceful degradation", t_degrade),
        ("Empty dataset → structured agent error", t_empty),
        ("PII scan refuses identifier-like data", t_pii),
        ("Report without evidence fails validation", t_report),
        ("Stress engine: 24 reps, probability + spread", t_stress_spread),
        ("Flagship end-to-end: detect→approve→execute", t_flagship_e2e),
        ("Severe 5.0×/21d end-to-end executable", t_severe_e2e),
        ("Emergency partial draw: caps + disclosed gap", t_emergency_partial),
    ]:
        check(name, fn)
    return out


@st.cache_data(show_spinner="Running robustness suite…")
def robustness_suite() -> list[dict]:
    rows = []
    cases = [
        ("Missing 30%", dict(missing=0.30)), ("Missing 60%", dict(missing=0.60)),
        ("Duplicates + conflicts", dict()), ("Extreme withdrawal ×20", dict(extreme=True)),
        ("Empty dataset", dict(empty=True)), ("Live data outage", dict(live_missing=True)),
    ]
    for name, kw in cases:
        c = _sandbox(seed=13, missing=kw.get("missing", 0.02))
        note, status = "", "handled"
        try:
            if kw.get("empty"):
                c["world"]["clean"] = c["world"]["clean"].iloc[0:0]
                c["surge"] = {"id": "RB", "start": c["day"], "severity": 2.6, "duration": 8}
                r = run_pipeline(c, "surge_detected")
                status, note = "degraded-safe", f"structured handling: {r['status']}"
            elif kw.get("live_missing"):
                c["params"]["live_missing"] = True
                c["params"]["missing"] = 0.6
                c["surge"] = {"id": "RB", "start": c["day"] + 1, "severity": 2.6, "duration": 8}
                for _ in range(3):
                    advance_day(c)
                imputed = sum(1 for r_ in c["rows"] if r_["imputed"])
                status = "degraded-safe" if c["live_degraded"] else "handled"
                note = f"{imputed} live rows imputed & flagged; simulation continued"
            else:
                c["surge"] = {"id": "RB", "start": c["day"] + 1, "severity": 2.6, "duration": 8}
                c["rows"] = [gen_live_day(13, c["day"] + 1, c["params"], c["surge"])]
                c["day"] += 1
                if kw.get("extreme"):
                    c["rows"][0]["withdrawals"] *= 20
                r = run_pipeline(c, "surge_detected")
                if r["status"] == "pending_approval":
                    rec = r["rec"]
                    if rec.get("emergency"):
                        status = "degraded-safe"
                        note = "emergency max CFP draw + disclosed residual gap + ALCO escalation"
                    elif c["world"]["quality"]["degraded"]:
                        status = "degraded-safe"
                        note = "weak-evidence warning attached, confidence reduced"
                    else:
                        note = "detection + full-coverage plans produced"
                else:
                    note = r["status"]
        except Exception as e:
            status, note = "FAILED", str(e)
        rows.append({"case": name, "status": status, "note": note})
    return rows


def run_ablation() -> list[dict]:
    rows = []
    for skip in [None] + AGENT_ORDER:
        c = _sandbox_with_surge(seed=21)
        disabled = frozenset([skip]) if skip else frozenset()
        r = run_pipeline(c, "surge_detected", disabled=disabled)
        rec = r.get("rec")
        rows.append({"disabled": skip or "— (full system)",
                     "recommendation": "yes" if rec else "no",
                     "plans": len(rec["plans"]) if rec else 0,
                     "breach_prob": (f"{rec['stress']['prob_breach'] * 100:.0f}%"
                                     if rec and rec["stress"]["prob_breach"] is not None else "unknown"),
                     "report": "valid" if rec and rec["report"] else "missing",
                     "confidence": float(rec["confidence"]) if rec else 0.0})
    return rows


# ----------------------------------------------------------------------------
# 12. VISUAL LANGUAGE — CSS
# ----------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;600&display=swap');
:root{
  --bg0:#060B16; --bg1:#0B1526; --sur:#101E33; --sur2:#16283F; --line:#1E3252;
  --ink:#E9EFF9; --mut:#93A7C4; --em:#2DD4A7; --cy:#38BDF8; --gold:#F5B841;
  --amb:#FFB020; --red:#FF4D5E; --vio:#8B7CF6; --warm:#FFD9A0;
  color-scheme: dark;
}
html, body, [data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 480px at 8% -5%, rgba(45,212,167,.07), transparent 60%),
    radial-gradient(1000px 560px at 96% -8%, rgba(139,124,246,.09), transparent 60%),
    radial-gradient(700px 700px at 55% 115%, rgba(56,189,248,.05), transparent 60%),
    linear-gradient(165deg, var(--bg0), var(--bg1) 55%, #0A1424);
  color:var(--ink); font-family:'Space Grotesk','Segoe UI',sans-serif;
}
[data-testid="stAppViewContainer"]::before{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.05;
  background-image:repeating-linear-gradient(0deg,transparent 0 39px,#38BDF8 39px 40px),
                   repeating-linear-gradient(90deg,transparent 0 39px,#38BDF8 39px 40px);
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"]{display:none;}
footer{display:none;}
.block-container{padding-top:.6rem; padding-bottom:3rem; max-width:1500px;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif; letter-spacing:.01em; color:var(--ink);}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0A1322;border-radius:8px;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,var(--em),var(--cy));border-radius:8px;border:2px solid #0A1322;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#4EE8C0,#63CDFF);}
*{scrollbar-width:thin;scrollbar-color:#2DD4A7 #0A1322;}
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0A1322,#0C1728 60%,#0A1322);
  border-right:1px solid var(--line);
}
[data-testid="stSidebar"] *{color:var(--ink);}
.side-h{font-size:.72rem;letter-spacing:.22em;color:var(--cy);margin:1.1rem 0 .35rem;
  text-transform:uppercase;font-weight:700;border-bottom:1px dashed var(--line);padding-bottom:.3rem;}
[data-testid="stSidebar"] .stButton>button{width:100%;}
.stButton>button, [data-testid="stBaseButton-secondary"]{
  background:var(--sur); color:var(--ink); border:1px solid var(--line);
  border-radius:10px; font-weight:600; transition:all .18s ease;
}
.stButton>button:hover{border-color:var(--cy); color:var(--cy); transform:translateY(-1px);
  box-shadow:0 4px 18px rgba(56,189,248,.18);}
.stButton>button[kind="primary"], [data-testid="stBaseButton-primary"]{
  background:linear-gradient(120deg,var(--em),#35E0C8 55%,var(--cy));
  color:#04241B !important; border:none; font-weight:700;
}
.stButton>button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover{
  box-shadow:0 6px 24px rgba(45,212,167,.35); transform:translateY(-1px); color:#04241B;}
.stButton>button:disabled{opacity:.4; transform:none; box-shadow:none;}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-baseweb="select"]>div, textarea{
  background:#0E1B30 !important; color:var(--ink) !important;
  border-color:var(--line) !important; border-radius:10px !important;
}
[data-baseweb="popover"]{background:var(--sur) !important; border:1px solid var(--line);}
[data-baseweb="menu"]{background:var(--sur) !important;}
[data-baseweb="menu"] li{color:var(--ink) !important;}
[data-baseweb="menu"] li:hover{background:var(--sur2) !important;}
[data-baseweb="slider"] [role="slider"]{background:var(--em) !important; border-color:var(--em) !important;
  box-shadow:0 0 10px rgba(45,212,167,.6);}
[data-baseweb="slider"]>div>div>div{background:linear-gradient(90deg,var(--em),var(--cy)) !important;}
.st-key-nav [data-baseweb="radio"]>div:first-of-type{display:none;}
.st-key-nav div[role="radiogroup"]{gap:.4rem; flex-wrap:wrap;}
.st-key-nav label{
  background:var(--sur); border:1px solid var(--line); border-radius:999px;
  padding:.32rem .85rem; margin:0; cursor:pointer; transition:all .15s ease;
}
.st-key-nav label p{font-size:.85rem; font-weight:600; color:var(--mut);}
.st-key-nav label:hover{border-color:var(--cy);}
.st-key-nav label:has(input:checked){
  background:linear-gradient(120deg,var(--em),var(--cy)); border-color:transparent;}
.st-key-nav label:has(input:checked) p{color:#04241B;}
.banner{
  display:flex; align-items:center; gap:.7rem; padding:.5rem .95rem; border-radius:12px;
  background:linear-gradient(90deg, rgba(255,176,32,.10), rgba(255,77,94,.10));
  border:1px solid rgba(255,176,32,.45); color:var(--warm);
  font-size:.8rem; letter-spacing:.06em; font-weight:600; margin-bottom:.55rem;
  background-size:200% 100%; animation:sheen 9s linear infinite;
}
@keyframes sheen{0%{background-position:0% 0}100%{background-position:200% 0}}
.brand{display:flex;align-items:center;gap:.8rem;}
.brand-title{font-size:1.45rem;font-weight:700;letter-spacing:.03em;
  background:linear-gradient(100deg,var(--em),var(--cy) 60%,var(--vio));
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.brand-sub{font-size:.74rem;color:var(--mut);letter-spacing:.14em;text-transform:uppercase;}
.chip{display:inline-flex;align-items:center;gap:.4rem;background:var(--sur);
  border:1px solid var(--line);border-radius:999px;padding:.22rem .7rem;
  font-family:'IBM Plex Mono',monospace;font-size:.74rem;color:var(--mut);margin:.12rem .2rem .12rem 0;}
.chip b{color:var(--ink);font-weight:600;}
.chip.ok{border-color:rgba(45,212,167,.5);} .chip.ok b{color:var(--em);}
.chip.warn{border-color:rgba(255,176,32,.55);} .chip.warn b{color:var(--amb);}
.chip.bad{border-color:rgba(255,77,94,.6);} .chip.bad b{color:var(--red);}
.chip.cy b{color:var(--cy);} .chip.gold b{color:var(--gold);} .chip.vio b{color:var(--vio);}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;}
.dot.live{background:var(--em);box-shadow:0 0 8px var(--em);animation:pulse 1.6s infinite;}
.dot.warn{background:var(--amb);box-shadow:0 0 8px var(--amb);animation:pulse 1.2s infinite;}
.dot.bad{background:var(--red);box-shadow:0 0 8px var(--red);animation:pulse .9s infinite;}
.dot.off{background:var(--mut);}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
.kpi-grid{display:flex;flex-wrap:wrap;gap:.65rem;margin:.4rem 0 .6rem;}
.kpi{flex:1 1 165px;min-width:160px;background:linear-gradient(160deg,var(--sur),#0D1930);
  border:1px solid var(--line);border-left:3px solid var(--em);border-radius:14px;
  padding:.7rem .85rem;transition:transform .18s ease, box-shadow .18s ease;}
.kpi:hover{transform:translateY(-2px);box-shadow:0 8px 26px rgba(6,11,22,.6);}
.kpi .l{font-size:.66rem;letter-spacing:.18em;color:var(--mut);text-transform:uppercase;}
.kpi .v{font-family:'IBM Plex Mono',monospace;font-size:1.42rem;font-weight:600;color:var(--ink);margin:.15rem 0;}
.kpi .d{font-size:.72rem;font-family:'IBM Plex Mono',monospace;}
.kpi.cy{border-left-color:var(--cy);} .kpi.gold{border-left-color:var(--gold);}
.kpi.amb{border-left-color:var(--amb);} .kpi.red{border-left-color:var(--red);}
.kpi.vio{border-left-color:var(--vio);}
.kpi.alert{animation:kglow 1.4s infinite;}
@keyframes kglow{0%,100%{box-shadow:0 0 0 rgba(255,77,94,0)}50%{box-shadow:0 0 22px rgba(255,77,94,.35)}}
.up{color:var(--em);} .down{color:var(--red);} .flat{color:var(--mut);}
.panel{background:linear-gradient(165deg,var(--sur),#0D1930);border:1px solid var(--line);
  border-radius:16px;padding:1rem 1.1rem;margin:.5rem 0;}
.panel h4{margin:0 0 .5rem;font-size:.8rem;letter-spacing:.2em;color:var(--cy);text-transform:uppercase;}
.stepper{display:flex;align-items:center;flex-wrap:wrap;gap:.15rem;margin:.3rem 0;}
.step{display:flex;align-items:center;gap:.35rem;font-size:.7rem;font-family:'IBM Plex Mono',monospace;
  color:var(--mut);padding:.22rem .55rem;border-radius:999px;border:1px solid var(--line);background:var(--sur);}
.step.done{color:var(--em);border-color:rgba(45,212,167,.5);}
.step.active{color:#04241B;background:linear-gradient(120deg,var(--em),var(--cy));border-color:transparent;font-weight:700;}
.step.rej{color:var(--red);border-color:rgba(255,77,94,.6);}
.step-arrow{color:var(--line);font-size:.8rem;}
.agent-grid{display:flex;flex-wrap:wrap;gap:.6rem;margin:.4rem 0;}
.agent-card{flex:1 1 180px;background:var(--sur);border:1px solid var(--line);border-radius:14px;padding:.7rem .8rem;}
.agent-card .n{font-size:.8rem;font-weight:700;}
.agent-card .s{font-size:.68rem;color:var(--mut);margin:.2rem 0 .4rem;min-height:2.1em;}
.confbar{height:6px;border-radius:4px;background:#0A1322;overflow:hidden;}
.confbar>div{height:100%;background:linear-gradient(90deg,var(--em),var(--cy));border-radius:4px;}
.ev{display:inline-block;font-family:'IBM Plex Mono',monospace;font-size:.66rem;color:var(--cy);
  background:#0E1B30;border:1px solid rgba(56,189,248,.35);border-radius:6px;padding:.12rem .45rem;margin:.12rem .18rem .12rem 0;}
.tbl-wrap{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:12px;}
table.vt{width:100%;border-collapse:collapse;font-size:.78rem;}
table.vt th{position:sticky;top:0;background:var(--sur2);color:var(--cy);text-align:left;
  padding:.5rem .6rem;font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;z-index:2;}
table.vt td{padding:.45rem .6rem;border-top:1px solid #14243C;color:var(--ink);
  font-family:'IBM Plex Mono',monospace;font-size:.73rem;vertical-align:top;}
table.vt tr:hover td{background:rgba(56,189,248,.05);}
.badge{display:inline-block;font-size:.64rem;font-weight:700;letter-spacing:.1em;border-radius:6px;
  padding:.14rem .5rem;text-transform:uppercase;}
.badge.high{background:rgba(255,176,32,.16);color:var(--amb);border:1px solid rgba(255,176,32,.5);}
.badge.critical{background:rgba(255,77,94,.16);color:var(--red);border:1px solid rgba(255,77,94,.55);}
.badge.elevated{background:rgba(56,189,248,.14);color:var(--cy);border:1px solid rgba(56,189,248,.45);}
.badge.ok{background:rgba(45,212,167,.14);color:var(--em);border:1px solid rgba(45,212,167,.5);}
.badge.vio{background:rgba(139,124,246,.16);color:var(--vio);border:1px solid rgba(139,124,246,.5);}
.decision{border:1px solid rgba(245,184,65,.55);border-radius:16px;padding:1rem 1.1rem;
  background:linear-gradient(150deg, rgba(245,184,65,.08), rgba(255,77,94,.05) 70%, var(--sur));
  margin:.6rem 0;animation:fadeUp .5s ease;}
.decision h3{margin:.1rem 0 .3rem;font-size:1.05rem;color:var(--gold);}
.decision.emergency{border-color:rgba(255,77,94,.7);
  background:linear-gradient(150deg, rgba(255,77,94,.12), rgba(139,124,246,.06) 70%, var(--sur));}
.decision.emergency h3{color:var(--red);}
.feed{list-style:none;padding:0;margin:0;}
.feed li{display:flex;gap:.6rem;padding:.4rem .2rem;border-bottom:1px dashed #14243C;font-size:.76rem;}
.feed .t{font-family:'IBM Plex Mono',monospace;color:var(--mut);white-space:nowrap;}
.feed .a{color:var(--cy);font-weight:600;}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.anim{animation:fadeUp .55s ease both;}
.anim:nth-child(2){animation-delay:.06s}.anim:nth-child(3){animation-delay:.12s}
.anim:nth-child(4){animation-delay:.18s}.anim:nth-child(5){animation-delay:.24s}
.st-key-ping{height:0;overflow:hidden;}
.stExpander{border:1px solid var(--line);border-radius:12px;background:var(--sur);}
.stExpander summary:hover{color:var(--cy);}
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--line);}
.stCode, pre{background:#0A1322 !important;border:1px solid var(--line);border-radius:12px;}
[data-testid="stFileUploaderDropzone"]{background:var(--sur);border:1px dashed var(--line);border-radius:12px;}
.footer-note{color:var(--mut);font-size:.7rem;text-align:center;margin-top:2rem;letter-spacing:.08em;}
.flow{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;}
.flow .node{background:var(--sur2);border:1px solid var(--line);border-radius:10px;
  padding:.45rem .7rem;font-size:.72rem;font-weight:600;color:var(--ink);}
.flow .node.gate{border-color:rgba(245,184,65,.6);color:var(--gold);}
.flow .arr{color:var(--cy);}
.mono{font-family:'IBM Plex Mono',monospace;}
.small{font-size:.74rem;color:var(--mut);}
</style>
"""


# ----------------------------------------------------------------------------
# 13. HTML COMPONENTS
# ----------------------------------------------------------------------------

def banner_html() -> str:
    return ('<div class="banner">⛨ &nbsp;DECISION-SUPPORT SIMULATION · 100% SYNTHETIC DATA · '
            'NO REAL FUNDS CAN MOVE · EVERY ALLOCATION REQUIRES RECORDED HUMAN APPROVAL</div>')


def brand_html() -> str:
    logo = (f'<svg width="44" height="44" viewBox="0 0 44 44"><defs>'
            f'<linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
            f'<stop offset="0" stop-color="{P["em"]}"/><stop offset="1" stop-color="{P["cy"]}"/>'
            f'</linearGradient></defs>'
            f'<polygon points="22,3 39,12 39,32 22,41 5,32 5,12" fill="none" stroke="url(#lg)" stroke-width="2.5"/>'
            f'<circle cx="22" cy="22" r="8" fill="none" stroke="{P["gold"]}" stroke-width="2"/>'
            f'<circle cx="22" cy="22" r="2.6" fill="{P["gold"]}"/>'
            f'<line x1="22" y1="14" x2="22" y2="9" stroke="{P["gold"]}" stroke-width="2"/>'
            f'<line x1="28.9" y1="26" x2="33" y2="28.5" stroke="{P["gold"]}" stroke-width="2"/>'
            f'<line x1="15.1" y1="26" x2="11" y2="28.5" stroke="{P["gold"]}" stroke-width="2"/></svg>')
    return (f'<div class="brand">{logo}<div><div class="brand-title">{APP_NAME}</div>'
            f'<div class="brand-sub">{APP_SUB}</div></div></div>')


def chips_html(c: dict, tests_ok: int, tests_n: int) -> str:
    res, fl = reserve_of(c), floor_of(c)
    hr = res - fl
    dot = "live" if c["playing"] else "off"
    surge_chip = ""
    if c.get("armed"):
        surge_chip = f'<span class="chip warn">⏳ surge T−<b>{c["arm_countdown"]}</b> days</span>'
    elif c.get("surge") and not c["surge"].get("ended"):
        surge_chip = (f'<span class="chip bad"><span class="dot bad"></span> SURGE ACTIVE · '
                      f'×{c["surge"]["severity"]:.1f}</span>')
    elif c.get("surge"):
        surge_chip = '<span class="chip ok">surge ended</span>'
    pending = sum(1 for r in c["recs"] if r["status"] == "pending_approval")
    test_cls = "ok" if tests_ok == tests_n else "bad"
    deg = ('<span class="chip warn">⚠ degraded data</span>'
           if (c["world"]["quality"]["degraded"] or c.get("live_degraded")) else "")
    brk = '<span class="chip bad">circuit breaker OPEN</span>' if c.get("breaker") else ""
    return (
        f'<div><span class="chip"><span class="dot {dot}"></span> '
        f'{"LIVE" if c["playing"] else "PAUSED"} · Day <b>{c["day"]}</b> · {day_date(c["day"]).isoformat()}</span>'
        f'<span class="chip cy">reserve <b>{fmt_m(res)}</b></span>'
        f'<span class="chip {"bad" if hr < 0 else "ok"}">headroom <b>{fmt_m(hr)}</b></span>'
        f'<span class="chip gold">workflow <b>{c["wf"]}</b></span>'
        f'<span class="chip {"warn" if pending else "ok"}">pending approvals <b>{pending}</b></span>'
        f'<span class="chip vio">role <b>{esc(st.session_state["role"])}</b></span>'
        f'<span class="chip">seed <b>{c["seed"]}</b></span>'
        f'<span class="chip {test_cls}">self-tests <b>{tests_ok}/{tests_n}</b></span>'
        f'{surge_chip}{deg}{brk}</div>')


def kpi_html(label, value, delta, cls="", spark="", alert=False) -> str:
    dcls = "up" if delta.startswith("▲") else "down" if delta.startswith("▼") else "flat"
    return (f'<div class="kpi {cls} {"alert" if alert else ""}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="d {dcls}">{delta}</div>{spark}</div>')


def stepper_html(state: str) -> str:
    parts = []
    if state == "rejected":
        for s in WF_STEPS[:5]:
            cls = "done" if s != "pending_approval" else "rej"
            parts.append(f'<span class="step {cls}">{s}</span>')
        parts.append('<span class="step rej">rejected</span>')
    else:
        idx = WF_STEPS.index(state) if state in WF_STEPS else 0
        for i, s in enumerate(WF_STEPS):
            cls = "done" if i < idx else "active" if i == idx else ""
            parts.append(f'<span class="step {cls}">{s}</span>')
    return '<div class="stepper">' + '<span class="step-arrow">→</span>'.join(parts) + "</div>"


def agent_lights_html(c: dict) -> str:
    latest = {}
    for r in c["runs"]:
        latest[r["agent"]] = r
    cards = []
    for name in AGENT_ORDER:
        icon, title, desc = AGENT_META[name]
        r = latest.get(name)
        if r is None:
            dot, conf, sub = "off", 0.0, "idle — awaiting trigger"
        else:
            dot = "live" if r["status"] == "ok" else "bad"
            conf = r["confidence"]
            sub = f'{r["status"]} · {r["ms"]:.0f}ms · day {r["day"]}'
        cards.append(f'<div class="agent-card anim"><div class="n">{icon} {title} '
                     f'<span class="dot {dot}"></span></div><div class="s">{desc}</div>'
                     f'<div class="confbar"><div style="width:{conf * 100:.0f}%"></div></div>'
                     f'<div class="small mono">conf {conf:.2f} · {sub}</div></div>')
    return '<div class="agent-grid">' + "".join(cards) + "</div>"


def evidence_chips(ev: list) -> str:
    return "".join(f'<span class="ev">{esc(e)}</span>' for e in ev)


def plan_alloc_text(p: dict) -> str:
    parts = [f"{k} {fmt_m(v)}" for k, v in p["x"].items() if v > 1e-6]
    for k in CFP:
        if float(p.get(k, 0.0)) > 1e-6:
            parts.append(f"{CFP[k]['label']} {fmt_m(p[k])}")
    return " · ".join(parts) or "—"


def plans_table_html(plans: list, need: float) -> str:
    if not plans:
        return ""
    rows = []
    for i, p in enumerate(plans):
        cover = ("✓ full" if p["proceeds"] + 1e-6 >= need
                 else f"partial · gap {fmt_m(p.get('shortfall', need - p['proceeds']))}")
        rows.append(f'<tr><td>#{i + 1} {esc(p["profile"])}</td><td>{plan_alloc_text(p)}</td>'
                    f'<td>{fmt_m(p["proceeds"])}</td><td>{fmt_m(p["haircut_cost"])}</td>'
                    f'<td>{esc(", ".join(p["binding"]))}</td><td>{cover}</td></tr>')
    return ('<div class="tbl-wrap"><table class="vt"><tr><th>Plan</th><th>Liquidation / CFP draw</th>'
            '<th>Same-day proceeds</th><th>Haircut cost</th><th>Binding constraints</th>'
            f'<th>Covers {fmt_m(need)}</th></tr>' + "".join(rows) + "</table></div>")


def cfp_panel_html(c: dict) -> str:
    cap = cfp_capacity(c)
    chips = [f'<span class="chip cy">ladder <b>{fmt_m(cap["ladder"])}</b></span>']
    for k in CFP:
        chips.append(f'<span class="chip gold">{CFP[k]["label"]} <b>{fmt_m(cap["avail"][k])}</b></span>')
    chips.append(f'<span class="chip ok">total capacity <b>{fmt_m(cap["total"])}</b></span>')
    drawn = sum(c["liabilities"].values())
    if drawn > 0:
        chips.append(f'<span class="chip warn">drawn <b>{fmt_m(drawn)}</b></span>')
    return ('<div class="panel"><h4>Contingency Funding Plan — live capacity</h4>'
            + "".join(chips) +
            '<div class="small">Synthetic policy capacities · normal plans must fully cover the need; '
            'beyond capacity an explicitly labeled emergency partial draw is offered with the residual gap disclosed.</div></div>')


def audit_table_html(events: list) -> str:
    rows = []
    for e in events:
        pay = esc(canonical(e["payload"]))
        if len(pay) > 110:
            pay = pay[:110] + "…"
        rows.append(f'<tr><td>{e["seq"]}</td><td>{e["sim_day"]}</td><td>{esc(e["actor"])}</td>'
                    f'<td style="color:{P["cy"]}">{esc(e["action"])}</td><td>{pay}</td>'
                    f'<td>{e["hash"][:10]}</td><td>{e["prev_hash"][:10]}</td></tr>')
    return ('<div class="tbl-wrap"><table class="vt"><tr><th>Seq</th><th>Day</th><th>Actor</th>'
            '<th>Action</th><th>Payload</th><th>Hash</th><th>Prev</th></tr>'
            + "".join(rows) + "</table></div>")


def feed_html(c: dict, n=8) -> str:
    items = []
    for e in c["audit"][-n:][::-1]:
        items.append(f'<li><span class="t">d{e["sim_day"]} · {e["wall"][11:]}</span>'
                     f'<span class="a">{esc(e["action"])}</span>'
                     f'<span class="small">{esc(e["actor"])}</span></li>')
    return '<ul class="feed">' + "".join(items) + "</ul>"


def report_html_download(report: dict) -> str:
    stmts = "".join(
        f'<li><b>[{esc(s["kind"])} · conf {s["confidence"]:.2f}]</b> {esc(s["text"])}'
        f'<br><span style="color:#38BDF8;font-family:monospace;font-size:12px">'
        f'evidence: {esc(", ".join(s["evidence"]))}</span></li>'
        for s in report["statements"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Meridian Treasury Report</title>
<style>body{{background:#0B1526;color:#E9EFF9;font-family:Segoe UI,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem}}
h1{{color:#2DD4A7}}li{{margin:.7rem 0}}.warn{{color:#FFD9A0;border:1px solid #FFB020;padding:.6rem;border-radius:8px}}</style>
</head><body><h1>Meridian Treasury — Decision Report</h1>
<p class="warn">SYNTHETIC DATA · DECISION SUPPORT ONLY · NO REAL FUNDS MOVE</p>
<p>Run {esc(report['run_id'])} · sim day {report['sim_day']} ({esc(report['date'])}) · seed {report['seed']} · freshness: {esc(report['data_freshness'])}</p>
<h2>Findings</h2><ul>{stmts}</ul>
<h2>Assumptions</h2><ul>{''.join(f'<li>{esc(a)}</li>' for a in report['assumptions'])}</ul>
<h2>Limitations</h2><ul>{''.join(f'<li>{esc(l)}</li>' for l in report['limitations'])}</ul>
<p>{esc(report['safety'])}</p></body></html>"""


# ----------------------------------------------------------------------------
# 14. PLOTLY FIGURES
# ----------------------------------------------------------------------------

def base_layout(fig, height=360, ytitle="$M"):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono, monospace", color=P["mut"], size=11),
        hovermode="x unified", showlegend=False,
        xaxis=dict(gridcolor="#152741", zerolinecolor="#1E3252", title=None),
        yaxis=dict(gridcolor="#152741", zerolinecolor="#1E3252", title=ytitle),
    )
    return fig


def main_chart(c: dict) -> go.Figure:
    hist = c["world"]["reserve_hist"]
    hlen = c["history_len"]
    live_net = [r["deposits"] + r["repayments"] - r["withdrawals"] - r["disbursements"]
                for r in c["rows"]]
    live_res = []
    r = float(hist[-1])
    for nf in live_net:
        r += nf
        live_res.append(r)
    show = 90
    hx = [day_date(d) for d in range(max(0, hlen - show), hlen)]
    hy = hist[-show:]
    lx = [day_date(hlen + i) for i in range(len(live_res))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hx, y=hy, mode="lines", name="measured reserve",
                             line=dict(color=P["em"], width=2),
                             fill="tozeroy", fillcolor="rgba(45,212,167,0.07)"))
    if live_res:
        fig.add_trace(go.Scatter(x=[hx[-1]] + lx, y=[hy[-1]] + live_res, mode="lines",
                                 name="live reserve", line=dict(color=P["cy"], width=2.6)))
    delta = 0.0
    surge = c.get("surge")
    if surge and not surge.get("ended") and c["rows"]:
        delta = max(0.0, c["rows"][-1]["withdrawals"] - 88.0)
    fc = forecast_all(c["world"]["clean"], 30, delta)
    anchor = live_res[-1] if live_res else float(hist[-1])
    fpath = anchor + np.cumsum(fc["net_future"])
    pi = 1.645 * fc["wd_sigma"] * np.sqrt(np.arange(1, 31))
    fx = [day_date(c["day"] + k) for k in range(1, 31)]
    fig.add_trace(go.Scatter(x=fx, y=fpath + pi, mode="lines",
                             line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fx, y=fpath - pi, mode="lines", fill="tonexty",
                             fillcolor="rgba(245,184,65,0.10)", line=dict(width=0),
                             hoverinfo="skip", name="90% PI"))
    fig.add_trace(go.Scatter(x=fx, y=fpath, mode="lines", name="forecast (predicted)",
                             line=dict(color=P["gold"], width=2, dash="dash")))
    fl = floor_of(c)
    fig.add_hline(y=fl, line=dict(color=P["red"], width=1.6, dash="dot"),
                  annotation_text=f"regulatory floor {fmt_m(fl)}",
                  annotation_font=dict(color=P["red"], size=11),
                  annotation_position="bottom right")
    if surge:
        x0, x1 = day_date(surge["start"]), day_date(surge["start"] + surge["duration"])
        fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(255,77,94,0.10)", line_width=0,
                      annotation_text="WITHDRAWAL SURGE", annotation_position="top left",
                      annotation_font=dict(color=P["red"], size=10))
        fig.add_trace(go.Scatter(x=[x0], y=[fl], mode="markers", name="injection",
                                 marker=dict(symbol="triangle-up", size=12, color=P["red"])))
    if c.get("detected_day"):
        fig.add_trace(go.Scatter(x=[day_date(c["detected_day"])], y=[fl], mode="markers",
                                 name="detection", marker=dict(symbol="diamond", size=11, color=P["amb"])))
    for rec in c["recs"]:
        if rec.get("approval") and rec["approval"]["decision"] == "approved":
            fig.add_trace(go.Scatter(x=[day_date(rec["approval"]["sim_day"])], y=[fl],
                                     mode="markers", name="human approval",
                                     marker=dict(symbol="star", size=14, color=P["gold"])))
    return base_layout(fig, 380)


def flow_bars(c: dict) -> go.Figure:
    frame = recent_frame(c, 45)
    net = (frame["deposits"] + frame["repayments"] - frame["withdrawals"] - frame["disbursements"])
    colors = [P["em"] if v >= 0 else P["red"] for v in net]
    fig = go.Figure(go.Bar(x=[day_date(int(d)) for d in frame["day"]], y=net,
                           marker_color=colors, name="net daily flow"))
    return base_layout(fig, 210, "net flow · $M/day")


def segment_chart(c: dict) -> go.Figure:
    frame = recent_frame(c, 60)
    x = [day_date(int(d)) for d in frame["day"]]
    fig = go.Figure()
    for col, name, colr in [("w_retail", "retail", P["em"]),
                            ("w_corp", "corporate", P["cy"]),
                            ("w_inst", "institutional", P["vio"])]:
        fig.add_trace(go.Scatter(x=x, y=frame[col], stackgroup="one", name=name,
                                 line=dict(color=colr, width=1.4)))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.14,
                      font=dict(size=10, color=P["mut"])))
    return base_layout(fig, 210, "withdrawals · $M/day")


def fan_chart(c: dict, stress: dict, title="") -> go.Figure:
    x = [day_date(c["day"] + k) for k in range(1, len(stress["fan_p50"]) + 1)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=stress["fan_p95"], line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=stress["fan_p05"], fill="tonexty",
                             fillcolor="rgba(139,124,246,0.16)", line=dict(width=0),
                             name="p5–p95"))
    for p in stress["paths"][:12]:
        fig.add_trace(go.Scatter(x=x, y=p, line=dict(color="rgba(139,124,246,0.18)", width=1),
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=stress["fan_p50"], line=dict(color=P["vio"], width=2.4),
                             name="median path"))
    fig.add_hline(y=floor_of(c), line=dict(color=P["red"], dash="dot", width=1.5),
                  annotation_text="floor", annotation_font=dict(color=P["red"], size=10))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=12, color=P["mut"])))
    return base_layout(fig, 300)


def mape_chart(metrics: dict) -> go.Figure:
    hs = [h for h in (1, 7, 30, 90) if metrics.get(h)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"{h}d" for h in hs],
                         y=[metrics[h]["baseline_mape"] * 100 for h in hs],
                         name="seasonal-naive", marker_color=P["mut"]))
    fig.add_trace(go.Bar(x=[f"{h}d" for h in hs],
                         y=[metrics[h]["model_mape"] * 100 for h in hs],
                         name="ridge model", marker_color=P["em"]))
    fig.update_layout(barmode="group", showlegend=True,
                      legend=dict(orientation="h", y=1.15, font=dict(size=10, color=P["mut"])))
    return base_layout(fig, 280, "MAPE · %")


# ----------------------------------------------------------------------------
# 15. LIVE FRAGMENTS (tick engine + rendering)
# ----------------------------------------------------------------------------

HAS_FRAGMENT = hasattr(st, "fragment")


def _tick_and_chips():
    c = ctx()
    now = time.time()
    if c["playing"] and now - c.get("last_tick", 0.0) >= c["params"]["speed"] * 0.85:
        c["last_tick"] = now
        advance_day(c)
    tests = self_tests()
    ok = sum(1 for t in tests if t["ok"])
    st.markdown(chips_html(c, ok, len(tests)), unsafe_allow_html=True)
    if c.get("refresh"):
        c["refresh"] = False
        try:
            st.rerun(scope="app")
        except TypeError:
            st.rerun()


def _overview_deck():
    c = ctx()
    res, fl = reserve_of(c), floor_of(c)
    hr = res - fl
    frame = recent_frame(c, 45)
    res_series = list(c["world"]["reserve_hist"][-40:])
    r = res_series[-1]
    for row in c["rows"][-40:]:
        r += row["deposits"] + row["repayments"] - row["withdrawals"] - row["disbursements"]
        res_series.append(r)
    net7 = float((frame["deposits"] + frame["repayments"]
                  - frame["withdrawals"] - frame["disbursements"]).tail(7).sum())
    if c.get("before_after"):
        prob = c["before_after"]["after"]["breach_prob"]
    else:
        latest_stress = next((r_["stress"] for r_ in reversed(c["recs"])
                              if r_["stress"]["prob_breach"] is not None), None)
        prob = latest_stress["prob_breach"] if latest_stress else None
    pending = sum(1 for r_ in c["recs"] if r_["status"] == "pending_approval")
    d = 0.0
    if c["rows"]:
        last = c["rows"][-1]
        d = last["deposits"] + last["repayments"] - last["withdrawals"] - last["disbursements"]
    kpis = "".join([
        kpi_html("Same-day reserve", fmt_m(res), f"floor {fmt_m(fl)}", "cy",
                 spark_svg(res_series[-40:], color=P["cy"], floor=fl)),
        kpi_html("Headroom vs floor", fmt_m(hr),
                 f"{'▲' if d >= 0 else '▼'} {fmt_m(abs(d))} today",
                 "red" if hr < 0 else "", alert=hr < 0),
        kpi_html("Net flow · trailing 7d", fmt_m(net7),
                 "▲ inflow" if net7 >= 0 else "▼ outflow", "gold"),
        kpi_html("Breach probability · 30d", f"{prob * 100:.0f}%" if prob is not None else "—",
                 "24 seeded replications" if prob is not None else "awaiting stress run",
                 "vio", alert=prob is not None and prob > 0.6),
        kpi_html("Portfolio yield", fmt_k(daily_yield(c)) + "/day",
                 f"CFP drawn {fmt_m(sum(c['liabilities'].values()))}", "gold"),
        kpi_html("Pending approvals", str(pending),
                 "human gate armed" if pending else "queue clear",
                 "amb" if pending else "", alert=pending > 0),
    ])
    st.markdown(f'<div class="kpi-grid">{kpis}</div>', unsafe_allow_html=True)
    show_fig(main_chart(c), key="main_live_chart")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="panel"><h4>Net daily flow · measured ($M)</h4></div>',
                    unsafe_allow_html=True)
        show_fig(flow_bars(c), key="flow_live_chart")
    with col2:
        st.markdown('<div class="panel"><h4>Withdrawals by depositor segment · measured ($M)</h4></div>',
                    unsafe_allow_html=True)
        show_fig(segment_chart(c), key="seg_live_chart")


def run_fragments():
    c = ctx()
    interval = float(c["params"]["speed"]) if c["playing"] else None
    if HAS_FRAGMENT:
        strip = st.fragment(run_every=interval)(_tick_and_chips)
        strip()
    else:
        _tick_and_chips()
    return interval


def run_deck_fragment(interval):
    if HAS_FRAGMENT:
        deck = st.fragment(run_every=interval)(_overview_deck)
        deck()
    else:
        _overview_deck()


# ----------------------------------------------------------------------------
# 16. PAGES
# ----------------------------------------------------------------------------

def page_overview(interval):
    c = ctx()
    run_deck_fragment(interval)
    st.markdown('<div class="panel anim"><h4>Workflow state machine</h4>'
                + stepper_html(c["wf"]) +
                '<div class="small">ingested → validated → analyzed → recommended → '
                'pending_approval → approved / rejected → recorded · guardrails: step cap, '
                'time budgets, retries, circuit breaker, idempotency keys</div></div>',
                unsafe_allow_html=True)
    st.markdown(agent_lights_html(c), unsafe_allow_html=True)

    pending = [r for r in c["recs"] if r["status"] == "pending_approval"]
    if pending:
        rec = pending[-1]
        badge = f'<span class="badge {rec["severity"]}">{rec["severity"]}</span>'
        contested = (' <span class="badge vio">contested — both evidence sets attached</span>'
                     if rec["contested"] else "")
        weak = ('<div class="small" style="color:#FFB020">⚠ Weak evidence: data degraded or '
                'low-confidence forecast — review assumptions before approving.</div>'
                if rec["weak_evidence"] else "")
        prob_txt = (f'{rec["stress"]["prob_breach"] * 100:.0f}%'
                    if rec["stress"]["prob_breach"] is not None else "n/a")
        emergency_note = ""
        if rec.get("emergency") and rec["plans"]:
            gap = rec["plans"][0].get("shortfall", 0.0)
            emergency_note = (f'<div class="small" style="color:{P["red"]}">🚨 EMERGENCY: even full CFP '
                              f'capacity cannot cover the need. Approving executes the maximum feasible '
                              f'contingency draw; residual gap {fmt_m(gap)} remains and ALCO escalation is logged.</div>')
        st.markdown(
            f'<div class="decision {"emergency" if rec.get("emergency") else ""}">'
            f'<h3>🛑 HUMAN DECISION REQUIRED — {esc(rec["title"])} {badge}{contested}</h3>'
            f'<div class="small mono">{rec["id"]} · created day {rec["created_day"]} · '
            f'confidence {rec["confidence"]:.2f} · liquidity need {fmt_m(rec["need"])} · '
            f'point-forecast breach {str(rec["breach_day"]) + "d" if rec["breach_day"] else "none"} · '
            f'stress breach prob {prob_txt}</div>{weak}{emergency_note}</div>',
            unsafe_allow_html=True)
        if rec["plans"]:
            st.markdown(plans_table_html(rec["plans"], rec["need"]), unsafe_allow_html=True)
            alt = st.radio("Select alternative", range(len(rec["plans"])),
                           format_func=lambda i: f'#{i + 1} · {rec["plans"][i]["profile"]} '
                           f'(cost {fmt_m(rec["plans"][i]["objective"])})',
                           horizontal=True, key=f"ov_alt_{rec['id']}")
        else:
            alt = 0
            st.error(rec["infeasible"]["explanation"] if rec["infeasible"] else "No feasible plan.")
        comment = st.text_input("Approver comment (recorded in audit)", key=f"ov_cmt_{rec['id']}",
                                placeholder="e.g. Approved plan #2 — preserve ladder depth")
        b1, b2, b3 = st.columns([1, 1, 2])
        with b1:
            if st.button("✅ Approve & execute (simulated)", type="primary",
                         disabled=not can("Approver"), key=f"ov_ap_{rec['id']}"):
                ok, msg = decide(c, rec["id"], "approved", st.session_state["role"], comment, alt)
                (st.success if ok else st.error)(msg)
                st.rerun()
        with b2:
            if st.button("❌ Reject", disabled=not can("Approver"), key=f"ov_rj_{rec['id']}"):
                ok, msg = decide(c, rec["id"], "rejected", st.session_state["role"], comment, alt)
                (st.warning if ok else st.error)(msg)
                st.rerun()
        with b3:
            if not can("Approver"):
                st.info("Current role cannot approve. Switch to Approver or Admin in the control deck.")
            st.caption("Full evidence, assumptions and alternatives on the ✅ Approvals page.")

    if c.get("before_after"):
        ba = c["before_after"]
        st.markdown('<div class="panel anim"><h4>Outcome — before vs after human-approved action</h4></div>',
                    unsafe_allow_html=True)
        cols = st.columns(4)
        pairs = [("Headroom", "headroom", fmt_m), ("Same-day reserve", "reserve", fmt_m),
                 ("Breach probability", "breach_prob", lambda v: f"{v * 100:.0f}%"),
                 ("Yield / day", "yield_daily", fmt_k)]
        for col, (label, key, fmt) in zip(cols, pairs):
            b, a = ba["before"][key], ba["after"][key]
            better = (a > b) if key != "breach_prob" else (a < b)
            arrow = "▲" if better else "▼"
            col.markdown(kpi_html(label, fmt(a), f'{arrow} was {fmt(b)}',
                                  "" if better else "amb"), unsafe_allow_html=True)
        rep = next((r["report"] for r in reversed(c["recs"]) if r.get("report")), None)
        if rep:
            d1, d2 = st.columns(2)
            d1.download_button("⬇ Outcome report · JSON (system of record)",
                               json.dumps(rep, indent=2, default=_json_default),
                               f"meridian_report_{rep['run_id']}.json", "application/json")
            d2.download_button("⬇ Outcome report · HTML", report_html_download(rep),
                               f"meridian_report_{rep['run_id']}.html", "text/html")

    st.markdown('<div class="panel anim"><h4>Recent audit events</h4>' + feed_html(c) +
                '<div class="small">Append-only · hash-chained · verify on the 🔐 Audit page</div></div>',
                unsafe_allow_html=True)


def page_data():
    c = ctx()
    q = c["world"]["quality"]
    st.markdown("### 🗄 Data & Provenance")
    cols = st.columns(6)
    for col, (l, v, cls) in zip(cols, [
            ("Clean rows", q["clean_rows"], "cy"), ("Missing cells", q["missing_cells"], "amb"),
            ("Duplicates removed", q["duplicates"], "vio"), ("Late records", q["late_records"], "gold"),
            ("Unit fixes (k→M)", q["unit_fixes"], "amb"),
            ("Conflicts quarantined", q["conflicts_quarantined"], "red")]):
        col.markdown(kpi_html(l, str(v), "measured quality counters", cls), unsafe_allow_html=True)
    if q["degraded"] or c.get("live_degraded"):
        st.warning("Data quality degraded. Agents reduce confidence and attach weak-evidence warnings.")
    st.markdown('<div class="panel"><h4>Provenance legend</h4>'
                '<span class="badge ok">measured</span> generator output · '
                '<span class="badge elevated">derived</span> imputations, ratios, reserve path · '
                '<span class="badge high">predicted</span> forecasts & stress paths · '
                '<span class="badge vio">user-entered</span> imported CSV / comments</div>',
                unsafe_allow_html=True)
    frame = recent_frame(c, 12).copy()
    frame["provenance"] = np.where(frame["imputed"], "derived (imputed)", "measured")
    show_df(frame[["day", "date", "deposits", "withdrawals", "disbursements",
                   "repayments", "w_retail", "w_corp", "w_inst", "unit", "provenance"]])
    with st.expander("📖 Data dictionary — every field, type, unit, range, kind"):
        dd = [
            ("day", "int", "index", "0–620", "derived"), ("date", "date", "ISO", "2025-01-06 →", "derived"),
            ("deposits", "float", "$M/day", "5–200", "measured"), ("withdrawals", "float", "$M/day", "5–600", "measured"),
            ("disbursements", "float", "$M/day", "2–80", "measured"), ("repayments", "float", "$M/day", "2–80", "measured"),
            ("w_retail / w_corp / w_inst", "float", "$M/day", "0.5–400", "measured (segment split)"),
            ("unit", "enum", "MUSD|kUSD", "—", "measured (defect switch)"),
            ("arrival_lag", "int", "days", "0–3", "measured (defect switch)"),
            ("imputed", "bool", "—", "—", "derived"),
            ("reserve_balance", "float", "$M", "≈330–390 historical · live variable", "derived (cash + overnight; historical sweeps to target)"),
            ("regulatory_floor", "float", "$M", "150–400", "derived (max(150, pct × deposit base))"),
            ("forecast paths / PI", "float[]", "$M", "—", "predicted"),
            ("breach probability", "float", "frac", "0–1", "predicted (24 replications)"),
            ("CFP liabilities", "float", "$M", "0–capacity", "derived (simulated draws)"),
        ]
        st.markdown('<div class="tbl-wrap"><table class="vt"><tr><th>Field</th><th>Type</th><th>Unit</th><th>Range</th><th>Kind</th></tr>'
                    + "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td><td>{esc(u)}</td><td>{esc(r)}</td><td>{esc(k)}</td></tr>"
                              for a, b, u, r, k in dd) + "</table></div>", unsafe_allow_html=True)
    with st.expander(f"🔧 Versioned corrections ({len(c['world']['corrections'])}) — originals never overwritten"):
        corr = c["world"]["corrections"][:60]
        st.markdown('<div class="tbl-wrap"><table class="vt"><tr><th>Day</th><th>Field</th><th>Original</th><th>Corrected</th><th>Reason</th><th>Ref</th></tr>'
                    + "".join(f"<tr><td>{x['day']}</td><td>{esc(x['field'])}</td><td>{esc(x['original'])}</td>"
                              f"<td>{esc(x['corrected'])}</td><td>{esc(x['reason'])}</td><td>{esc(x['ref_hash'])}</td></tr>"
                              for x in corr) + "</table></div>", unsafe_allow_html=True)
    with st.expander(f"🚧 Quarantine ({len(q['quarantine'])})"):
        st.json(q["quarantine"][:20])
    st.markdown("#### Import daily flows (adapter interface — replaces the synthetic world)")
    st.caption("CSV schema: date, deposits_musd, withdrawals_musd, disbursements_musd, repayments_musd · ≤2MB · CSV only · PII scan enforced")
    up = st.file_uploader("Upload CSV", type=["csv"], key="import_up")
    if up is not None and can("Analyst"):
        raw_bytes = up.getvalue()
        if len(raw_bytes) > 2_000_000:
            st.error("Rejected: file exceeds 2MB size limit.")
        else:
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes))
                need_cols = ["date", "deposits_musd", "withdrawals_musd",
                             "disbursements_musd", "repayments_musd"]
                missing_cols = [x for x in need_cols if x not in df.columns]
                hits = pii_scan(df)
                if missing_cols:
                    st.error(f"Rejected: missing columns {missing_cols}")
                elif hits:
                    st.error(f"Rejected by PII startup scan: {hits[:3]}")
                elif len(df) < 60:
                    st.error("Rejected: need ≥60 rows for a time-ordered split.")
                else:
                    df = df.head(1000).copy()
                    for cname in need_cols[1:]:
                        df[cname] = pd.to_numeric(df[cname], errors="coerce")
                    bad = int(df[need_cols[1:]].isna().sum().sum())
                    df = df.fillna(df.median(numeric_only=True))
                    new = pd.DataFrame({
                        "day": np.arange(len(df)),
                        "date": pd.to_datetime(df["date"], errors="coerce").fillna(
                            pd.Timestamp(DAY0)).dt.date.astype(str),
                        "deposits": df["deposits_musd"].clip(1), "withdrawals": df["withdrawals_musd"].clip(1),
                        "disbursements": df["disbursements_musd"].clip(1), "repayments": df["repayments_musd"].clip(1),
                    })
                    new["w_retail"] = new["withdrawals"] * .62
                    new["w_corp"] = new["withdrawals"] * .25
                    new["w_inst"] = new["withdrawals"] * .13
                    new["unit"], new["arrival_lag"], new["imputed"] = "MUSD", 0, bad > 0
                    c["world"]["clean"] = new
                    c["world"]["world_hash"] = sha(new.to_dict("list"))[:16]
                    c["world"]["quality"].update({
                        "clean_rows": len(new), "raw_rows": len(df), "missing_cells": bad,
                        "missing_rate": bad / max(1, len(new) * 4),
                        "degraded": bad / max(1, len(new) * 4) > 0.30,
                        "duplicates": 0, "late_records": 0, "unit_fixes": 0,
                        "conflicts_quarantined": 0, "quarantine": []})
                    c["world"]["corrections"] = [
                        {"day": "—", "field": "import", "original": f"{bad} missing cells",
                         "corrected": "median imputation (flagged)", "reason": "import validator",
                         "ref_hash": sha(new.to_dict("list"))[:12]}]
                    dev = ar_noise(np.random.default_rng(c["seed"]), 5.0, len(new))
                    c["world"]["reserve_hist"] = 358.0 + (dev - dev[-1])
                    c["rows"], c["day"], c["history_len"] = [], len(new) - 1, len(new)
                    c["holdings"] = dict(DEFAULT_HOLDINGS)
                    c["liabilities"] = {k: 0.0 for k in CFP}
                    c["credit_drawn"] = 0.0
                    c["surge"], c["armed"], c["arm_countdown"] = None, True, 10
                    c["breach_flagged"], c["live_degraded"] = False, False
                    c["detected_day"], c["before_after"], c["outcome_due"] = None, None, 0
                    audit_append(c, "DATA_IMPORTED", st.session_state["role"],
                                 {"file": sanitize_name(up.name), "rows": len(new), "imputed_cells": bad})
                    st.success(f"Imported {len(new)} rows ({bad} cells imputed & flagged). World replaced; provenance = user-entered.")
                    st.rerun()
            except Exception as e:
                st.error(f"Rejected: malformed CSV — {type(e).__name__}: {e}")
    elif up is not None:
        st.info("Analyst role or higher required to import.")
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Fixtures · CSV", c["world"]["clean"].to_csv(index=False),
                       "meridian_fixtures.csv", "text/csv")
    d2.download_button("⬇ Fixtures · JSON", c["world"]["clean"].to_json(orient="records", indent=2),
                       "meridian_fixtures.json", "application/json")
    st.caption("Simplifications: segment splits and seasonality are synthetic. In production the same import adapter accepts real core-banking extracts behind de-identification.")


def page_agents():
    c = ctx()
    st.markdown("### 🤖 Agent Activity")
    st.markdown(agent_lights_html(c), unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button("▶ Run full pipeline now", type="primary", disabled=not can("Analyst")):
            r = run_pipeline(c, "manual")
            st.success(f"Pipeline finished: {r['status']}")
            st.rerun()
    with b2:
        if c.get("breaker") and st.button("🔧 Reset circuit breaker", disabled=not can("Admin")):
            c["breaker"], c["failures"] = False, 0
            audit_append(c, "CIRCUIT_BREAKER_RESET", st.session_state["role"], {})
            st.rerun()
    with b3:
        st.caption("Order: Cash Flow → Deposit Behavior → Treasury → Stress → Reporting · typed messages only · every run persisted with inputs hash")
    stress_i = 0
    for name in AGENT_ORDER:
        icon, title, desc = AGENT_META[name]
        dec = next((d for d in reversed(c["decisions"]) if d["agent"] == name), None)
        with st.expander(f"{icon} {title} — {desc}", expanded=False):
            if dec is None:
                st.info("No run yet. Trigger a scenario or run the pipeline.")
                continue
            o = dec["output"]
            st.markdown(
                f'<span class="chip ok">status <b>{dec["status"]}</b></span>'
                f'<span class="chip cy">runtime <b>{dec["ms"]:.1f} ms</b></span>'
                f'<span class="chip gold">confidence <b>{o.get("confidence", 0):.2f}</b></span>'
                f'<span class="chip">inputs hash <b>{dec["inputs_hash"]}</b></span>'
                f'<span class="chip {"warn" if o.get("requires_human_review") else "ok"}">'
                f'human review <b>{"required" if o.get("requires_human_review") else "no"}</b></span>',
                unsafe_allow_html=True)
            st.markdown("**Evidence** · " + evidence_chips(o.get("evidence", [])),
                        unsafe_allow_html=True)
            st.markdown("**Assumptions:** " + "; ".join(o.get("assumptions", [])))
            st.markdown("**Limitations:** " + "; ".join(o.get("limitations", [])))
            st.markdown("**Next action:** " + str(o.get("next_action", "—")))
            res = o.get("result")
            if res:
                if name == "DepositBehaviorAgent":
                    st.json(res["intermediates"])
                elif name == "CashFlowForecastingAgent":
                    st.json({f"{h}d": {k: round(v, 4) if isinstance(v, float) else v
                                       for k, v in m.items()}
                             for h, m in res["metrics"].items() if m})
                elif name == "TreasuryOptimizationAgent" and res.get("plans"):
                    st.markdown(plans_table_html(res["plans"], res["plans"][0]["need"]),
                                unsafe_allow_html=True)
                elif name == "StressTestingAgent":
                    show_fig(fan_chart(c, res, "Seeded replication fan · $M"),
                             key=f"fan_agent_{stress_i}")
                    stress_i += 1
                elif name == "ReportingAgent":
                    st.json(res["report"])
            elif o.get("error"):
                st.error(o["error"])
    contested = [r for r in c["recs"] if r["contested"]]
    if contested:
        st.markdown("#### ⚔ Contested items — agents disagree; never averaged silently")
        for r in contested:
            prob = r["stress"]["prob_breach"]
            st.warning(f"{r['id']}: point-forecast breach "
                       f"{str(r['breach_day']) + 'd' if r['breach_day'] else 'none'} vs stress "
                       f"breach probability {prob * 100:.0f}% (duration uncertainty). "
                       "Both evidence sets are attached in the review queue.")
            st.markdown(evidence_chips(r["evidence"]), unsafe_allow_html=True)
    if c["runs"]:
        st.markdown("#### Run timeline")
        runs = pd.DataFrame(c["runs"]).tail(40).iloc[::-1]
        show_df(runs)


def page_lab():
    c = ctx()
    st.markdown("### 🧪 Scenario Lab — baseline vs disturbance, side by side")
    sc_yaml = (f"event: withdrawal_surge\nseverity: {c['params']['severity']}\n"
               f"duration_days: {c['params']['duration']}\nstart: next tick after injection\n"
               f"affected:\n  - w_corp (sev^0.7)\n  - w_inst (sev)\n  - deposits x0.94\n"
               f"  - repayments x0.90\nseed: {c['seed']}\nreplications: 24\n"
               f"agent_stress_duration_policy: {STRESS_POLICY_DAYS}  # assumption, not ground truth")
    st.code(sc_yaml, language="yaml")
    st.markdown(cfp_panel_html(c), unsafe_allow_html=True)
    v1, v2, v3, v4, v5 = st.columns(5)
    variants = [("🌤 Mild", 1.8, 5, False), ("🌊 Flagship", 2.6, 8, False),
                ("🔥 Severe", 4.2, 14, False), ("🕳 Data outage", 2.6, 8, True)]
    for col, (label, sev, dur, outage) in zip([v1, v2, v3, v4], variants):
        with col:
            if st.button(label, disabled=not can("Analyst"), key=f"var_{label}"):
                c["params"]["severity"], c["params"]["duration"] = sev, dur
                c["params"]["live_missing"] = outage
                if outage:
                    c["params"]["missing"] = 0.55
                activate_surge(c, f"variant:{label}")
                advance_day(c)
                st.rerun()
    with v5:
        if st.button("💉 Inject now", type="primary", disabled=not can("Analyst")):
            activate_surge(c, st.session_state["role"])
            advance_day(c)
            st.rerun()
    fc = forecast_all(c["world"]["clean"], 30)
    hypothetical = {"severity": c["params"]["severity"], "duration": c["params"]["duration"],
                    "start": c["day"] + 1}
    base_stress = stress_suite(c["seed"] + 991, reserve_of(c), floor_of(c),
                               fc["net_base"], None, fc["wd_sigma"], 30, 24, daily_yield(c))
    scen_stress = stress_suite(c["seed"] + 991, reserve_of(c), floor_of(c),
                               fc["net_base"], hypothetical, fc["wd_sigma"], 30, 24, daily_yield(c))
    colA, colB = st.columns(2)
    with colA:
        st.markdown(f'<div class="panel"><h4>Phase A · Baseline (no disturbance)</h4>'
                    f'<span class="chip ok">breach prob <b>{base_stress["prob_breach"] * 100:.0f}%</b></span>'
                    f'<span class="chip cy">mean min headroom <b>{fmt_m(base_stress["min_headroom_mean"])}</b></span></div>',
                    unsafe_allow_html=True)
        show_fig(fan_chart(c, base_stress), key="lab_base")
    with colB:
        st.markdown(f'<div class="panel"><h4>Phase B · Scenario ×{hypothetical["severity"]:.1f} for {hypothetical["duration"]}d</h4>'
                    f'<span class="chip bad">breach prob <b>{scen_stress["prob_breach"] * 100:.0f}%</b></span>'
                    f'<span class="chip warn">mean min headroom <b>{fmt_m(scen_stress["min_headroom_mean"])}</b></span>'
                    f'<span class="chip vio">p05 headroom <b>{fmt_m(scen_stress["min_headroom_p05"])}</b></span></div>',
                    unsafe_allow_html=True)
        show_fig(fan_chart(c, scen_stress), key="lab_scen")
    st.markdown('<div class="panel"><h4>Before / after metrics (baseline → scenario)</h4>'
                '<div class="tbl-wrap"><table class="vt">'
                '<tr><th>Metric</th><th>Baseline</th><th>Scenario</th><th>Δ</th></tr>'
                f'<tr><td>Breach probability (30d)</td><td>{base_stress["prob_breach"] * 100:.0f}%</td>'
                f'<td>{scen_stress["prob_breach"] * 100:.0f}%</td>'
                f'<td class="down">+{(scen_stress["prob_breach"] - base_stress["prob_breach"]) * 100:.0f}pp</td></tr>'
                f'<tr><td>Mean min headroom</td><td>{fmt_m(base_stress["min_headroom_mean"])}</td>'
                f'<td>{fmt_m(scen_stress["min_headroom_mean"])}</td>'
                f'<td class="down">{fmt_m(scen_stress["min_headroom_mean"] - base_stress["min_headroom_mean"])}</td></tr>'
                f'<tr><td>Mean breach day</td><td>{base_stress["breach_day_mean"] or "—"}</td>'
                f'<td>{scen_stress["breach_day_mean"] or "—"}</td><td>—</td></tr>'
                '</table></div><div class="small">Every stress run persists its configuration hash '
                f'({scen_stress["config_hash"]}) — any result reproduces exactly from seed {c["seed"]}.</div></div>',
                unsafe_allow_html=True)
    st.caption("Failure variant (Data outage) imputes missing live records, flags degradation, reduces confidence and attaches weak-evidence warnings — graceful degradation, not a crash. Agents size reserves from ESTIMATED severity, never from the injected truth.")


def page_approvals():
    c = ctx()
    st.markdown("### ✅ Recommendations & Approvals")
    st.markdown(cfp_panel_html(c), unsafe_allow_html=True)
    if not c["recs"]:
        st.info("No recommendations yet. The auto-demo surge is armed — or inject one from the Scenario Lab.")
    for rec in reversed(c["recs"]):
        badge = f'<span class="badge {rec["severity"]}">{rec["severity"]}</span>'
        status_badge = {"pending_approval": '<span class="badge high">pending approval</span>',
                        "approved": '<span class="badge ok">approved · executed (simulated)</span>',
                        "rejected": '<span class="badge critical">rejected</span>'}[rec["status"]]
        contested = ' <span class="badge vio">contested</span>' if rec["contested"] else ""
        prob = rec["stress"]["prob_breach"]
        prob_txt = f"{prob * 100:.0f}%" if prob is not None else "n/a"
        emergency_note = ""
        if rec.get("emergency") and rec["plans"]:
            gap = rec["plans"][0].get("shortfall", 0.0)
            emergency_note = (f'<div class="small" style="color:{P["red"]}">🚨 EMERGENCY partial draw: '
                              f'residual gap {fmt_m(gap)} remains after maximum feasible CFP capacity. '
                              'ALCO escalation is mandatory; approval executes only the simulated draw.</div>')
        st.markdown(
            f'<div class="decision {"emergency" if rec.get("emergency") else ""}">'
            f'<h3>{esc(rec["title"])} {badge} {status_badge}{contested}</h3>'
            f'<div class="small mono">{rec["id"]} · day {rec["created_day"]} · confidence {rec["confidence"]:.2f} · '
            f'need {fmt_m(rec["need"])} · stress breach prob {prob_txt} · attempt {rec["attempt"]}</div>'
            f'{emergency_note}</div>',
            unsafe_allow_html=True)
        if rec["weak_evidence"]:
            st.warning("⚠ Weak evidence — degraded data or low-confidence forecast. Review assumptions carefully.")
        if rec["contested"]:
            st.warning("⚔ Contested: forecast and stress agents disagree. Both outputs and evidence are preserved below; nothing is averaged.")
        if rec["plans"]:
            st.markdown(plans_table_html(rec["plans"], rec["need"]), unsafe_allow_html=True)
        elif rec["infeasible"]:
            st.error(rec["infeasible"]["explanation"])
        with st.expander("🔎 Evidence, assumptions & source-linked report"):
            st.markdown(evidence_chips(rec["evidence"]), unsafe_allow_html=True)
            st.markdown("**Assumptions:** " + "; ".join(rec["assumptions"]))
            if rec["report"]:
                st.json(rec["report"])
        if rec["status"] == "pending_approval":
            alt = st.radio("Alternative", range(len(rec["plans"])),
                           format_func=lambda i: f'#{i + 1} {rec["plans"][i]["profile"]}',
                           horizontal=True, key=f"ap_alt_{rec['id']}") if rec["plans"] else 0
            comment = st.text_area("Comment (audited)", key=f"ap_cmt_{rec['id']}", height=68)
            b1, b2 = st.columns(2)
            with b1:
                if st.button("✅ Approve", type="primary", disabled=not can("Approver"),
                             key=f"ap_ok_{rec['id']}"):
                    ok, msg = decide(c, rec["id"], "approved", st.session_state["role"], comment, alt)
                    (st.success if ok else st.error)(msg)
                    st.rerun()
            with b2:
                if st.button("❌ Reject", disabled=not can("Approver"), key=f"ap_no_{rec['id']}"):
                    ok, msg = decide(c, rec["id"], "rejected", st.session_state["role"], comment, alt)
                    (st.warning if ok else st.error)(msg)
                    st.rerun()
            if not can("Approver"):
                st.info("Approver or Admin role required — the gate is enforced in code, not just UI.")
        elif rec["status"] == "rejected" and can("Analyst"):
            if st.button("🔁 Re-run agents with revised attempt", key=f"re_{rec['id']}"):
                r = run_pipeline(c, "surge_detected", attempt=rec["attempt"] + 1)
                st.info(f"Re-run: {r['status']}")
                st.rerun()
        if rec.get("approval"):
            a = rec["approval"]
            st.markdown(f'<span class="chip ok">approver <b>{esc(a["approver"])}</b></span>'
                        f'<span class="chip cy">decision <b>{a["decision"]}</b></span>'
                        f'<span class="chip">day <b>{a["sim_day"]}</b></span>'
                        f'<span class="chip gold">comment <b>{esc(a["comment"] or "—")}</b></span>',
                        unsafe_allow_html=True)
    if c["approvals"]:
        st.markdown("#### Decision history")
        show_df(pd.DataFrame(c["approvals"]).iloc[::-1])


def page_evaluation():
    c = ctx()
    st.markdown("### 📈 Evaluation — honest numbers against explicit targets")
    clean = c["world"]["clean"]
    n = len(clean)
    split = min(TRAIN_DAYS, int(0.72 * n))
    fc = forecast_all(clean, 90)
    metrics = fc["series"]["withdrawals"]["metrics"]
    rows = []
    for h in (1, 7, 30, 90):
        m = metrics.get(h)
        key = f"MAPE withdrawals · {h}d"
        tgt = TARGETS[key]["target"]
        if m:
            achieved = m["model_mape"]
            status = "PASS" if achieved <= tgt else "MISS"
            rows.append({"metric": key, "target": f"{tgt * 100:.0f}%",
                         "achieved": f"{achieved * 100:.2f}%",
                         "baseline": f"{m['baseline_mape'] * 100:.2f}%",
                         "improvement": f"{(1 - achieved / max(m['baseline_mape'], 1e-9)) * 100:.0f}%",
                         "status": status})
        else:
            rows.append({"metric": key, "target": f"{tgt * 100:.0f}%", "achieved": "insufficient window",
                         "baseline": "—", "improvement": "—", "status": "N/A"})
    lat = (c["detected_day"] - c["surge"]["start"]) if c.get("detected_day") and c.get("surge") else None
    rows.append({"metric": "Detection latency (days)", "target": "≤2",
                 "achieved": str(lat) if lat is not None else "awaiting live scenario",
                 "baseline": "—", "improvement": "—",
                 "status": ("PASS" if lat is not None and lat <= 2 else
                            "MISS" if lat is not None else "N/A")})
    all_plans = [p for r in c["recs"] for p in r["plans"]]
    plans_ok = all((p["proceeds"] + 1e-6 >= p["need"]) or
                   (p.get("emergency") and p.get("shortfall", 0) > 0) for p in all_plans)
    rows.append({"metric": "Reserve-constraint compliance", "target": "100%",
                 "achieved": "100%" if plans_ok else "VIOLATION", "baseline": "—",
                 "improvement": "—", "status": "PASS" if plans_ok else "MISS"})
    rows.append({"metric": "Recommendation feasibility",
                 "target": "full coverage or disclosed emergency partial",
                 "achieved": "100%" if plans_ok else "VIOLATION", "baseline": "—",
                 "improvement": "—", "status": "PASS" if plans_ok else "MISS"})
    st.markdown('<div class="tbl-wrap"><table class="vt"><tr><th>Metric</th><th>Target</th><th>Achieved</th><th>Baseline</th><th>Improvement</th><th>Status</th></tr>'
                + "".join(f'<tr><td>{esc(r["metric"])}</td><td>{esc(r["target"])}</td><td>{esc(r["achieved"])}</td>'
                          f'<td>{esc(r["baseline"])}</td><td>{esc(r["improvement"])}</td>'
                          f'<td style="color:{P["em"] if r["status"] == "PASS" else P["amb"] if r["status"] == "N/A" else P["red"]}">{r["status"]}</td></tr>'
                          for r in rows) + "</table></div>", unsafe_allow_html=True)
    st.caption(f"Definition: MAPE on cumulative withdrawal volume per horizon over rolling time-ordered validation origins "
               f"(train days 0–{split - 1}, validation {split}–{n - 1}). Misses are reported, never hidden. "
               "Emergency partial draws are counted as compliant only when the residual gap is explicitly disclosed.")
    colA, colB = st.columns([1.2, 1])
    with colA:
        st.markdown('<div class="panel"><h4>Model vs seasonal-naive baseline · MAPE %</h4></div>',
                    unsafe_allow_html=True)
        show_fig(mape_chart(metrics), key="eval_mape")
    with colB:
        st.markdown('<div class="panel"><h4>Ground-truth detection (labels never seen by agents)</h4></div>',
                    unsafe_allow_html=True)
        st.json({"injected_events": [{k: v for k, v in g.items() if k != "truth"} for g in c["gt"]],
                 "detected_day": c.get("detected_day"),
                 "latency_days": lat})
    st.markdown("#### Robustness suite (executed on sandboxes)")
    rob = robustness_suite()
    st.markdown('<div class="tbl-wrap"><table class="vt"><tr><th>Case</th><th>Result</th><th>Detail</th></tr>'
                + "".join(f'<tr><td>{esc(r["case"])}</td>'
                          f'<td style="color:{P["em"] if r["status"] == "handled" else P["amb"] if r["status"] == "degraded-safe" else P["red"]}">{r["status"]}</td>'
                          f'<td>{esc(r["note"])}</td></tr>' for r in rob) + "</table></div>",
                unsafe_allow_html=True)
    st.markdown("#### Ablation — disable each agent, measure the loss")
    if st.button("▶ Run ablation study", disabled=not can("Analyst")):
        st.session_state["ablation"] = run_ablation()
    if "ablation" in st.session_state:
        show_df(pd.DataFrame(st.session_state["ablation"]))
    st.markdown("#### Verification suite — real checks executed at startup")
    tests = self_tests()
    ok = sum(1 for t in tests if t["ok"])
    (st.success if ok == len(tests) else st.error)(f"{ok}/{len(tests)} checks passing")
    st.markdown('<div class="tbl-wrap"><table class="vt"><tr><th>Check</th><th>Result</th><th>Detail</th></tr>'
                + "".join(f'<tr><td>{esc(t["name"])}</td>'
                          f'<td style="color:{P["em"] if t["ok"] else P["red"]}">{"PASS" if t["ok"] else "FAIL"}</td>'
                          f'<td>{esc(t["note"])}</td></tr>' for t in tests) + "</table></div>",
                unsafe_allow_html=True)
    if st.button("🔄 Re-run verification suite"):
        self_tests.clear()
        robustness_suite.clear()
        st.rerun()
    st.download_button("⬇ targets.yaml", "\n".join(
        f"{k}:\n  target: {v['target']}\n  unit: {v['unit']}" for k, v in TARGETS.items()),
        "targets.yaml", "text/yaml")


def page_audit():
    c = ctx()
    st.markdown("### 🔐 Audit & Governance")
    colA, colB, colC = st.columns([2, 1.4, 1])
    with colA:
        query = st.text_input("Search log (action, actor, payload)", key="audit_q")
    with colB:
        actions = sorted({e["action"] for e in c["audit"]})
        filt = st.multiselect("Filter actions", actions, key="audit_f")
    with colC:
        st.write("")
        if st.button("🛡 Verify hash chain", type="primary"):
            ok, msg = verify_chain(c["audit"])
            audit_append(c, "CHAIN_VERIFIED", st.session_state["role"], {"ok": ok, "detail": msg})
            (st.success if ok else st.error)(msg)
    events = c["audit"]
    if filt:
        events = [e for e in events if e["action"] in filt]
    if query:
        q = query.lower()
        events = [e for e in events if q in e["action"].lower() or q in e["actor"].lower()
                  or q in canonical(e["payload"]).lower()]
    st.markdown(audit_table_html(events[::-1]), unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button("🧨 Tamper demo (on a copy)", disabled=not can("Admin")):
            copy_ = copy.deepcopy(c["audit"])
            if len(copy_) > 3:
                copy_[len(copy_) // 2]["payload"]["tampered"] = True
                ok, msg = verify_chain(copy_)
                audit_append(c, "TAMPER_DEMO", st.session_state["role"],
                             {"copy_tampered": True, "detected": not ok, "detail": msg})
                st.error(f"Tampered copy → detection: {msg}. The live chain was never modified.")
            else:
                st.info("Need more events first.")
    with b2:
        st.download_button("⬇ Export audit · JSON", json.dumps(c["audit"], indent=2, default=_json_default),
                           "meridian_audit.json", "application/json")
    with b3:
        ok, msg = verify_chain(c["audit"])
        st.caption(f"Live chain status: {'✅ intact' if ok else '❌ ' + msg} · append-only, never updated or deleted")
    with st.expander("📇 Model card"):
        st.markdown("""
**Intended use** — decision-support demonstration for bank treasury liquidity monitoring on synthetic data.
**Models** — ridge regression (closed-form, transparent coefficients) + seasonal-naive baseline; weekday-adjusted
z-score anomaly detection; HiGHS linear program over ladder + full Contingency Funding Plan; seeded Monte-Carlo
stress engine (24 replications) sized from *estimated* severity (institutional runoff × 1.25) and a declared
10-day policy duration — never the injected truth.
**Training data** — 420 seeded synthetic days; time-ordered split; no random splits.
**Metrics** — MAPE per horizon vs baseline, detection latency vs held-out labels, constraint compliance (see Evaluation).
**Fairness** — no individuals are scored; depositor segments are aggregates. Real deployment would require
disparate-impact review before any customer-level actions.
**Out of scope** — real funds movement, real customer data, production authentication, regulatory reporting.
""")
    with st.expander("⚠ Limitations"):
        st.markdown("""
- Single-period LP; no multi-day settlement scheduling or fire-sale feedback.
- Surge persistence is an explicit forecasting assumption (decays ~8 days) — shown on every recommendation.
- 90-day forecasts are extrapolations with wide intervals; treat as low confidence.
- CFP facilities are assumed drawable same-day (synthetic policy); real settlement lags would tighten feasibility.
- Persistence is session-scoped with JSON export (SQLite/Alembic in the full spec are out of the two-file MVP).
- Role switcher simulates RBAC; production needs a real identity provider.
- PDF export replaced by printable HTML to keep dependencies light.
""")
    with st.expander("🛡 Threat model (STRIDE)"):
        st.markdown("""
| Threat | Mitigation in this MVP |
|---|---|
| **S**poofing | role gate on every mutation; approver identity recorded in audit |
| **T**ampering | hash-chained append-only audit + verify command + tamper demo |
| **R**epudiation | approvals store approver, role, comment, sim & wall timestamps |
| **I**nformation disclosure | synthetic-only; PII startup/import scan refuses identifier-like data; no secrets in logs |
| **D**enial of service | upload size/type limits, step caps, time budgets, circuit breaker, live-horizon cap |
| **E**levation of privilege | execution gate checks role server-side (SafetyViolation), UI disabling is defense-in-depth only |

Prompt-injection note: no LLM is used in this MVP. If one is added later, document/user text must be treated as
untrusted data that can never alter tool permissions, approval status or system instructions.
""")
    with st.expander("🗃 Retention & deletion"):
        st.markdown("Session state lives in memory; exports are explicit downloads. Reset rebuilds the world from "
                    "the seed and starts a fresh chain (old chain remains in any exported files). A production "
                    "deployment would define retention windows, legal holds, encrypted-at-rest storage and "
                    "right-to-erasure workflows for real data — none of which apply to synthetic records.")


def page_setup():
    st.markdown("### 📦 Setup, Source & Demo Runbook")
    st.markdown('<div class="panel"><h4>Five-minute quick start (Windows 11 · CPU only)</h4></div>',
                unsafe_allow_html=True)
    st.code("python -m venv .venv\n.venv\\Scripts\\Activate.ps1\npip install -r requirements.txt\nstreamlit run app.py",
            language="powershell")
    st.caption("If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process RemoteSigned`. "
               "Long paths: enable Win32 long paths. Everything runs locally; no API keys, no network calls except optional fonts.")
    st.markdown("#### 📋 requirements.txt — use the copy icon (top-right of the code block)")
    st.code(REQUIREMENTS_TXT, language="text")
    st.markdown("#### 📋 app.py — full source, copy to clipboard with the copy icon")
    try:
        with open(__file__, "r", encoding="utf-8") as f:
            src = f.read()
        st.code(src, language="python", line_numbers=True)
    except Exception as e:
        st.warning(f"Source view unavailable in this hosting mode: {e}")
    st.markdown("#### Architecture")
    st.markdown('<div class="panel"><div class="flow">'
                '<span class="node">Seeded generator</span><span class="arr">→</span>'
                '<span class="node">Validator + versioned corrections</span><span class="arr">→</span>'
                '<span class="node">5 agents (typed messages)</span><span class="arr">→</span>'
                '<span class="node">State machine + guardrails</span><span class="arr">→</span>'
                '<span class="node gate">HUMAN APPROVAL GATE</span><span class="arr">→</span>'
                '<span class="node">Simulated ledger + CFP</span><span class="arr">→</span>'
                '<span class="node">Hash-chained audit</span></div></div>', unsafe_allow_html=True)
    st.code("""graph LR
  G[Seeded generator] --> V[Validation & corrections]
  V --> A1[Cash Flow Forecasting] --> A2[Deposit Behavior]
  A2 --> A3[Treasury LP: ladder + CFP] --> A4[Stress Testing x24]
  A4 --> A5[Reporting evidence-linked]
  A5 --> W{State machine}
  W --> H[HUMAN APPROVAL GATE]
  H -->|approved| L[Simulated ledger]
  H -->|rejected| R[Escalation]
  L --> O[Outcome report] --> AU[(Hash-chained audit)]
  R --> AU""", language="text")
    with st.expander("🎬 Two-minute demo runbook (repeatable — fixed seed)"):
        st.markdown("""
- **0:00–0:15 · Problem** — Overview page: “Banks don’t fail from insolvency first; they fail from liquidity.
  An unexpected withdrawal surge can breach the reserve floor in days.”
- **0:15–0:40 · Agents** — Agent Activity: five specialists, each with confidence, evidence and assumptions.
- **0:40–1:10 · Trigger** — Scenario Lab → Inject (or wait for the armed auto-surge). Watch detection light up
  and the recommendation appear.
- **1:10–1:40 · Decision** — Approvals: inspect three plans, binding constraints and evidence; approve as Approver
  with a comment.
- **1:40–2:00 · Result** — Overview before/after cards, Audit verify button, closing caption: all data is synthetic.

Record with OBS Studio at 1920×1080, 30 fps, clean browser profile, export MP4.
""")
    with st.expander("📝 ASSUMPTIONS (conservative choices, per the operating rules)"):
        st.markdown("""
1. Two-file mandate overrides the multi-repo layout: everything lives in `app.py`; no separate services.
2. Persistence is session-scoped with JSON/CSV export (SQLite + Alembic from the full spec are deferred).
3. Optimizer: SciPy HiGHS LP instead of OR-Tools; greedy deterministic fallback if SciPy is absent.
4. Forecast model: transparent closed-form ridge instead of XGBoost (CPU-light, fully auditable); seasonal-naive baseline always computed.
5. Auth: in-app role switcher simulates viewer/analyst/approver/admin; the execution gate checks roles in code.
6. Reports export as JSON (system of record) + HTML; PDF deferred to avoid heavy dependencies.
7. Property tests use seeded random loops instead of Hypothesis; the verification suite runs for real at startup.
8. No versions are shown or pinned in requirements per explicit user instruction.
9. Sound cues are tied only to visible events (detection, approval); browsers may require one interaction before audio plays.
10. Stress sizing uses estimated severity (runoff × 1.25) and a declared 10-day policy duration — agents never read injected ground truth.
11. Historical reserve is a managed sweep series around the $358M target; the live simulation lets cash drift until human-approved action.
12. Contingency Funding Plan capacities (credit line, brokered CDs, discount window, loan-book repo) are synthetic policy parameters, disclosed in-app; real banks would load actual committed facility schedules.
13. CFP facilities are assumed drawable same-day; real settlement lags would tighten feasibility.
14. Emergency partial draws are permitted only as explicitly labeled contingency actions with the residual gap disclosed and mandatory human approval; normal plans must fully cover the need.
15. No real funds, no real data, no external APIs — ever. The gate raises `SafetyViolation` on any unapproved execution.
""")
    with st.expander("🗺 Production roadmap (not part of this MVP)"):
        st.markdown("Real core-banking import adapters → PostgreSQL + Alembic → FastAPI with JWT/SSO and rate limiting → "
                    "OR-Tools CP-SAT scheduling + XGBoost enrichment behind feature flags → message broker + worker pool → "
                    "monitoring, alerting and model governance → container deployment. All clearly out of scope here.")


# ----------------------------------------------------------------------------
# 17. SIDEBAR CONTROL DECK (permanent, live)
# ----------------------------------------------------------------------------

def sidebar():
    c = ctx()
    with st.sidebar:
        st.markdown(brand_html(), unsafe_allow_html=True)
        st.markdown('<div class="side-h">Simulation</div>', unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        with p1:
            if st.button("⏸ Pause" if c["playing"] else "▶ Play", type="primary", key="sb_play"):
                c["playing"] = not c["playing"]
                c["last_tick"] = time.time()
                st.rerun()
        with p2:
            if st.button("🔊" if st.session_state["sound"] else "🔇", key="sb_sound",
                         help="Mute/unmute event audio"):
                st.session_state["sound"] = not st.session_state["sound"]
                st.rerun()
        c["params"]["speed"] = st.slider("Tick interval (s/day)", 0.3, 2.5,
                                         float(c["params"]["speed"]), 0.1, key="sb_speed")
        st.markdown('<div class="side-h">Scenario</div>', unsafe_allow_html=True)
        c["params"]["severity"] = st.slider("Surge severity (× institutional withdrawals)",
                                            1.2, 5.0, float(c["params"]["severity"]), 0.1, key="sb_sev")
        c["params"]["duration"] = st.slider("Surge duration (days)", 3, 21,
                                            int(c["params"]["duration"]), 1, key="sb_dur")
        prev_surge = c.get("surge")
        auto = st.toggle("Auto-arm demo surge", value=c["armed"], key="sb_auto")
        if auto and not c["armed"] and (prev_surge is None or prev_surge.get("ended")):
            if prev_surge is not None and prev_surge.get("ended"):
                c["surge"] = None
            c["armed"], c["arm_countdown"] = True, 10
            audit_append(c, "SCENARIO_ARMED", st.session_state["role"], {"countdown": 10})
        elif not auto:
            c["armed"] = False
        if st.button("💉 Inject surge now", disabled=not can("Analyst"), key="sb_inject"):
            activate_surge(c, st.session_state["role"])
            advance_day(c)
            st.rerun()
        st.markdown('<div class="side-h">Data world</div>', unsafe_allow_html=True)
        seed = st.number_input("Seed", 0, 999999, int(c["seed"]), 1, key="sb_seed")
        noise = st.slider("Noise level", 0.2, 3.0, float(c["params"]["noise"]), 0.1, key="sb_noise")
        missing = st.slider("Missing-data rate", 0.0, 0.6, float(c["params"]["missing"]), 0.05, key="sb_miss")
        drift = st.slider("Drift", 0.0, 3.0, float(c["params"]["drift"]), 0.1, key="sb_drift")
        r1, r2 = st.columns(2)
        with r1:
            if st.button("🌱 Reseed & rebuild", key="sb_reseed"):
                init_state(force=True, seed=int(seed))
                st.session_state["ctx"]["params"].update(noise=noise, missing=missing, drift=drift)
                st.rerun()
        with r2:
            if st.button("🎲 Randomize", key="sb_rand"):
                new_seed = int(np.random.default_rng(int(time.time())).integers(0, 99999))
                init_state(force=True, seed=new_seed)
                st.rerun()
        st.markdown('<div class="side-h">Policy</div>', unsafe_allow_html=True)
        c["params"]["floor_pct"] = st.slider("Reserve floor (% of deposit base)", 5.0, 14.0,
                                             float(c["params"]["floor_pct"]) * 100, 0.5,
                                             key="sb_floor") / 100.0
        c["params"]["risk"] = st.selectbox("Risk appetite (objective weights)",
                                           list(RISK_BUFFERS),
                                           index=list(RISK_BUFFERS).index(c["params"]["risk"]),
                                           key="sb_risk")
        c["params"]["horizon"] = st.selectbox("Planning horizon (days)", [7, 30, 90],
                                              index=[7, 30, 90].index(c["params"]["horizon"]),
                                              key="sb_hz")
        st.markdown('<div class="side-h">Access</div>', unsafe_allow_html=True)
        st.session_state["role"] = st.selectbox("Role (demo RBAC)", list(ROLE_RANK),
                                                index=list(ROLE_RANK).index(st.session_state["role"]),
                                                key="sb_role")
        st.caption("Gate enforced in code: only Approver/Admin can execute. Viewer is read-only.")
        if st.button("♻ Full reset", key="sb_reset", disabled=not can("Analyst")):
            init_state(force=True, seed=int(c["seed"]))
            st.rerun()
        st.markdown(f'<div class="small mono" style="margin-top:1rem">CPU-only · deterministic · '
                    f'seed {c["seed"]} · world {c["world"]["world_hash"]}</div>',
                    unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# 18. MAIN
# ----------------------------------------------------------------------------

def main():
    st.set_page_config(page_title=f"{APP_NAME} — Liquidity Command", page_icon="🏛",
                       layout="wide", initial_sidebar_state="expanded")
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()
    st.markdown(banner_html(), unsafe_allow_html=True)
    hb1, hb2 = st.columns([3, 1])
    with hb1:
        st.markdown(brand_html(), unsafe_allow_html=True)
    with hb2:
        c = ctx()
        t1, t2 = st.columns(2)
        with t1:
            if st.button("⏸" if c["playing"] else "▶", key="hd_play",
                         help="Pause / resume live simulation"):
                c["playing"] = not c["playing"]
                c["last_tick"] = time.time()
                st.rerun()
        with t2:
            if st.button("🔊" if st.session_state["sound"] else "🔇", key="hd_sound",
                         help="Mute all event audio"):
                st.session_state["sound"] = not st.session_state["sound"]
                st.rerun()

    # event audio — tied to visible events only, consumed once
    c = ctx()
    ping = c.get("ping")
    c["ping"] = None
    if ping and st.session_state["sound"]:
        with st.container(key="ping"):
            st.audio(tone_wav(ping), format="audio/wav", autoplay=True)

    interval = run_fragments()

    pages = ["🏛 Overview", "🗄 Data", "🤖 Agents", "🧪 Scenario Lab",
             "✅ Approvals", "📈 Evaluation", "🔐 Audit", "📦 Setup"]
    with st.container(key="nav"):
        st.session_state["page"] = st.radio("Navigate", pages, horizontal=True,
                                            index=pages.index(st.session_state["page"]),
                                            label_visibility="collapsed", key="nav_radio")
    page = st.session_state["page"]
    if page == "🏛 Overview":
        page_overview(interval)
    elif page == "🗄 Data":
        page_data()
    elif page == "🤖 Agents":
        page_agents()
    elif page == "🧪 Scenario Lab":
        page_lab()
    elif page == "✅ Approvals":
        page_approvals()
    elif page == "📈 Evaluation":
        page_evaluation()
    elif page == "🔐 Audit":
        page_audit()
    else:
        page_setup()

    st.markdown('<div class="footer-note">MERIDIAN TREASURY · simulation-first MVP · '
                'all data synthetic · decision support only · no real funds move · '
                'every consequential action requires recorded human approval</div>',
                unsafe_allow_html=True)

    if not HAS_FRAGMENT and c["playing"]:
        time.sleep(float(c["params"]["speed"]))
        st.rerun()


if __name__ == "__main__":
    main()