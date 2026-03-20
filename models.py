"""
EXPIRYRANGE SIGNAL ENGINE — R_10
==================================
Same 4-model architecture as 1HZ10V ER bot, recalibrated for R_10.

R_10 differences vs 1HZ10V:
  Barrier       ±1.0  (vs ±1.6 — R_10 ~40% slower per tick)
  BB_VEL_RATIO  1.2   (vs 1.5 — tighter velocity gate)
  OU_MIN_THETA  0.12  (vs 0.05 — R_10 reverts faster)
  VOL_THRESH    0.12  (vs 0.15 — tighter spike filter)
  MODELS_REQ    3-of-4 (vs 2-of-4 — stricter confluence)
  WARMUP        120   (vs 250 — R_10 stabilises quickly)

Standalone normal_dist fix carried from 1HZ10V live data:
  nD alone → require prob ≥ 0.72 instead of 0.58.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict
from scipy.stats import norm as scipy_norm

import settings as S


@dataclass
class ModelResult:
    name:       str
    tradeable:  bool
    confidence: float
    detail:     Dict = field(default_factory=dict)


@dataclass
class ERSignal:
    tradeable:   bool
    confidence:  float
    score:       int
    reasons:     list
    models:      Dict = field(default_factory=dict)
    skip_reason: str  = ""


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def _ewma_vol(rets: np.ndarray, halflife: int = 20) -> float:
    alpha = 1.0 - np.exp(-np.log(2) / halflife)
    var   = float(rets[-1] ** 2)
    for r in reversed(rets[:-1]):
        var = alpha * r**2 + (1.0 - alpha) * var
    return float(np.sqrt(max(var, 1e-16)))


def _acf(r: np.ndarray, lag: int) -> float:
    if len(r) <= lag:
        return 0.0
    mu  = float(np.mean(r))
    var = float(np.var(r, ddof=1))
    if var == 0:
        return 0.0
    return float(np.mean((r[:-lag] - mu) * (r[lag:] - mu)) / var)


# ─────────────────────────────────────────────────────────────────
# MODEL A — Fat-Tail Adjusted Normal Distribution
# ─────────────────────────────────────────────────────────────────

def model_normal_dist(prices: np.ndarray) -> ModelResult:
    name = "normal_dist"
    fail = ModelResult(name, False, 0.0)

    if len(prices) < 25:
        return fail

    rets = np.diff(prices[-120:]) if len(prices) >= 121 else np.diff(prices)
    if len(rets) < 10:
        return fail

    sigma   = _ewma_vol(rets)
    if sigma == 0:
        return fail

    sigma_T = sigma * np.sqrt(S.EXPIRY_TICKS)
    prob    = float(scipy_norm.cdf(S.BARRIER_VALUE / sigma_T) -
                    scipy_norm.cdf(-S.BARRIER_VALUE / sigma_T))

    # Fat-tail correction
    excess_kurt = 0.0
    if len(rets) >= 20:
        mu_r = float(np.mean(rets))
        sd_r = float(np.std(rets, ddof=1)) or 1e-8
        kurt = float(np.mean(((rets - mu_r) / sd_r) ** 4))
        excess_kurt = max(0.0, kurt - 3.0)
        prob *= float(np.clip(1.0 - 0.04 * excess_kurt, 0.7, 1.0))

    # Spike gate
    recent_abs = np.abs(np.diff(prices[-21:])) if len(prices) >= 22 else np.abs(rets)
    spike_risk = float(recent_abs.max()) > S.BARRIER_VALUE * 0.4

    # Vol expansion gate
    vol_expanding = False
    if len(prices) >= 55:
        ra = np.abs(np.diff(prices))
        vol_expanding = (float(np.std(ra[-10:], ddof=1)) >
                         float(np.std(ra[-50:-10], ddof=1)) * 1.5)

    tradeable = (prob >= S.NORMAL_DIST_MIN_PROB
                 and not spike_risk
                 and not vol_expanding)

    confidence = float(np.clip(
        (prob - S.NORMAL_DIST_MIN_PROB) / (1.0 - S.NORMAL_DIST_MIN_PROB + 1e-6),
        0.0, 1.0))

    return ModelResult(name, tradeable, confidence, {
        "prob":          round(prob, 4),
        "sigma_T":       round(sigma_T, 5),
        "excess_kurt":   round(excess_kurt, 3),
        "spike_risk":    spike_risk,
        "vol_expanding": vol_expanding,
    })


# ─────────────────────────────────────────────────────────────────
# MODEL B — Bollinger Band Compression + Velocity
# ─────────────────────────────────────────────────────────────────

def model_bollinger(prices: np.ndarray, period: int = 20) -> ModelResult:
    name = "bollinger"
    fail = ModelResult(name, False, 0.0)

    if len(prices) < period + 10:
        return fail

    arr   = prices[-period:]
    mid   = float(np.mean(arr))
    std   = float(np.std(arr, ddof=1))
    if mid == 0 or std == 0:
        return fail

    upper = mid + 2 * std
    lower = mid - 2 * std
    price = float(prices[-1])
    width = (4 * std) / mid
    pct_b = (price - lower) / (upper - lower) if upper != lower else 0.5

    # Relative compression
    hist_len = min(len(prices), 400)
    segs     = np.arange(period, hist_len, max(1, hist_len // 60))
    hist_w   = []
    for i in segs:
        seg = prices[-i - period:-i] if i > 0 else prices[-period:]
        if len(seg) < period:
            continue
        sm = float(np.mean(seg))
        ss = float(np.std(seg, ddof=1))
        if sm > 0:
            hist_w.append((4 * ss) / sm)

    if len(hist_w) >= 8:
        ha         = np.array(hist_w)
        rank       = float(np.sum(ha <= width) / len(ha))
        ratio      = float(ha.max() / (ha.min() + 1e-12))
        compressed = (ratio < 2.0) or (rank <= S.BB_COMPRESSION_PCT)
    else:
        compressed = width < 0.010   # absolute fallback for R_10

    near_mid = S.BB_MIDZONE_LO <= pct_b <= S.BB_MIDZONE_HI

    # Velocity gate — tighter for R_10
    vel_danger = False
    if len(prices) >= 6:
        vel_danger = (abs(float(prices[-1]) - float(prices[-6])) /
                      (std + 1e-8) > S.BB_VEL_DANGER_RATIO)

    # Trend pressure
    trend_pressure = False
    if len(prices) >= 11:
        moves = np.diff(prices[-11:])
        frac  = float(np.sum(moves > 0)) / len(moves)
        trend_pressure = frac >= 0.7 or frac <= 0.3

    tradeable = compressed and near_mid and not vel_danger and not trend_pressure

    conf = 0.0
    if tradeable and hist_w:
        ha       = np.array(hist_w)
        comp_scr = 1.0 - float(np.sum(ha <= width) / len(ha))
        mid_scr  = 1.0 - 2 * abs(pct_b - 0.5)
        conf     = float((comp_scr + mid_scr) / 2.0)

    return ModelResult(name, tradeable, conf, {
        "width":          round(width, 6),
        "pct_b":          round(pct_b, 4),
        "compressed":     compressed,
        "near_mid":       near_mid,
        "vel_danger":     vel_danger,
        "trend_pressure": trend_pressure,
    })


# ─────────────────────────────────────────────────────────────────
# MODEL C — Ornstein-Uhlenbeck (de-meaned returns)
# ─────────────────────────────────────────────────────────────────

def _fit_ou(X: np.ndarray):
    Xlag = X[:-1]
    Xnow = X[1:]
    A    = np.vstack([np.ones(len(Xlag)), Xlag]).T
    c, _, _, _ = np.linalg.lstsq(A, Xnow, rcond=None)
    theta = 1.0 - float(c[1])
    if theta <= 0:
        return None, None
    return theta, float(np.log(2) / theta)


def model_ou(prices: np.ndarray) -> ModelResult:
    name = "ou"
    fail = ModelResult(name, False, 0.0)

    n = len(prices)
    if n < 40:
        return fail

    try:
        window = prices[-150:] if n >= 150 else prices
        rets   = np.diff(window)
        X      = rets - float(np.mean(rets))

        theta, hl = _fit_ou(X)
        if theta is None:
            return fail

        max_hl = S.EXPIRY_MINUTES * S.OU_HALFLIFE_MAX_RATIO * 60

        mid    = len(X) // 2
        t1, _  = _fit_ou(X[:mid])
        t2, _  = _fit_ou(X[mid:])
        stable = False
        if t1 and t2 and t1 > 0 and t2 > 0:
            ratio  = max(t1, t2) / (min(t1, t2) + 1e-8)
            stable = ratio < S.OU_THETA_STABILITY_RATIO

        residuals = X[1:] - (X[:-1] * (1.0 - theta))
        res_kurt  = 0.0
        if len(residuals) >= 10:
            rs       = float(np.std(residuals, ddof=1)) or 1e-8
            res_kurt = float(np.mean(((residuals - residuals.mean()) / rs) ** 4))

        tradeable = (
            hl     < max_hl
            and stable
            and theta >= S.OU_MIN_THETA
            and res_kurt < 20.0
        )

        confidence = float(np.clip(1.0 - hl / (max_hl + 1e-6), 0.0, 1.0))
        if not stable:
            confidence = 0.0

        return ModelResult(name, tradeable, confidence, {
            "theta":     round(theta, 6),
            "half_life": round(hl, 3),
            "max_hl":    round(max_hl, 1),
            "stable":    stable,
            "res_kurt":  round(res_kurt, 2),
        })

    except Exception:
        return fail


# ─────────────────────────────────────────────────────────────────
# MODEL D — Tick Autocorrelation
# ─────────────────────────────────────────────────────────────────

def model_autocorr(prices: np.ndarray) -> ModelResult:
    name = "autocorr"
    fail = ModelResult(name, False, 0.0)

    if len(prices) < 40:
        return fail

    rets = np.diff(prices[-120:] if len(prices) >= 120 else prices)
    if len(rets) < 20:
        return fail

    a1   = _acf(rets, 1)
    a2   = _acf(rets, 2)
    half = len(rets) // 2
    a1h1 = _acf(rets[:half], 1)
    a1h2 = _acf(rets[half:], 1)
    consistent = (a1h1 < 0 and a1h2 < 0)

    tradeable = (
        a1 < S.ACF_LAG1_THRESHOLD
        and consistent
        and a2 < S.ACF_LAG2_MAX
    )

    confidence = float(np.clip(-a1 * 2.0, 0.0, 1.0)) if tradeable else 0.0

    return ModelResult(name, tradeable, confidence, {
        "acf1":       round(a1, 5),
        "acf2":       round(a2, 5),
        "acf1_h1":    round(a1h1, 5),
        "acf1_h2":    round(a1h2, 5),
        "consistent": consistent,
    })


# ─────────────────────────────────────────────────────────────────
# VOL STABILITY PRE-FILTER
# ─────────────────────────────────────────────────────────────────

def vol_is_stable(prices: np.ndarray):
    n      = len(prices)
    needed = S.VOL_STABILITY_TICKS + 10
    if n < needed:
        return True, ""

    def ewma_v(p):
        rets  = np.diff(p[-40:]) if len(p) >= 41 else np.diff(p)
        if len(rets) == 0:
            return 0.0
        alpha = 1.0 - np.exp(-np.log(2) / 20.0)
        var   = float(rets[-1] ** 2)
        for r in reversed(rets[:-1]):
            var = alpha * r**2 + (1.0 - alpha) * var
        return float(np.sqrt(max(var, 1e-16)))

    vol_now  = ewma_v(prices)
    vol_then = ewma_v(prices[:-S.VOL_STABILITY_TICKS])

    if vol_then == 0:
        return True, ""

    change = abs(vol_now - vol_then) / vol_then
    if change > S.VOL_STABILITY_THRESHOLD:
        return False, f"VOL_UNSTABLE {change:.1%} in {S.VOL_STABILITY_TICKS}t"

    return True, ""


# ─────────────────────────────────────────────────────────────────
# CONFLUENCE ENGINE
# ─────────────────────────────────────────────────────────────────

def evaluate(prices: np.ndarray) -> ERSignal:
    stable, reason = vol_is_stable(prices)
    if not stable:
        return ERSignal(False, 0.0, 0, [], skip_reason=reason)

    mA = model_normal_dist(prices)
    mB = model_bollinger(prices)
    mC = model_ou(prices)
    mD = model_autocorr(prices)

    all_models = {"normal_dist": mA, "bollinger": mB, "ou": mC, "autocorr": mD}
    passing    = {k: v for k, v in all_models.items() if v.tradeable}
    score      = len(passing)

    # Standalone normal_dist penalty
    if mA.tradeable and not mB.tradeable and not mC.tradeable:
        if mA.detail.get("prob", 0.0) < S.NORMAL_DIST_STANDALONE_PROB:
            passing.pop("normal_dist", None)
            score = len(passing)

    if score < S.MODELS_REQUIRED:
        reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.confidence:.2f})"
                   for k, v in all_models.items()]
        return ERSignal(
            False, 0.0, score, reasons,
            models={k: v.detail for k, v in all_models.items()},
            skip_reason=f"MODELS_DISAGREE {score}/{len(all_models)}"
        )

    confs      = [v.confidence for v in passing.values()]
    confidence = float(np.mean(confs))

    if mD.tradeable:
        confidence = min(1.0, confidence + 0.05)

    if confidence < S.CONFIDENCE_MIN:
        reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.confidence:.2f})"
                   for k, v in all_models.items()]
        return ERSignal(
            False, confidence, score, reasons,
            models={k: v.detail for k, v in all_models.items()},
            skip_reason=f"LOW_CONF {confidence:.3f}<{S.CONFIDENCE_MIN}"
        )

    top_conf = max(v.confidence for v in passing.values())
    if top_conf < S.TOP_CONF_MIN:
        reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.confidence:.2f})"
                   for k, v in all_models.items()]
        return ERSignal(
            False, confidence, score, reasons,
            models={k: v.detail for k, v in all_models.items()},
            skip_reason=f"NO_STRONG_MODEL top={top_conf:.3f}<{S.TOP_CONF_MIN}"
        )

    reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.confidence:.2f})"
               for k, v in all_models.items()]
    return ERSignal(
        True, round(confidence, 4), score, reasons,
        models={k: v.detail for k, v in all_models.items()}
    )
