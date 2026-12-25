"""Feature extraction: raw transaction + user profile -> ML feature vector.

Every feature is expressed *relative to the transacting user's own
history*, which is what lets the model detect "small for the bank, huge
for this user" fraud and keeps false positives low compared with global
threshold rules.  The function also returns a human-readable context
(all the raw signals) which the engine turns into alert explanations.
"""

from __future__ import annotations

import math
from datetime import timedelta

from .data import city_country, city_distance_km

FEATURE_NAMES = [
    "log_amount",                 # log spend (standardised later)
    "amount_z",                   # z-score vs user's own spend distribution
    "log_amount_ratio",           # log(amount / user's median spend)
    "is_new_device",
    "is_new_merchant",
    "is_new_category",
    "is_new_location",
    "log_dist_from_home",         # log1p km from home city
    "is_foreign",
    "hour_sin",
    "hour_cos",
    "is_off_hours",               # outside user's learned active window
    "log_velocity_1h",            # txns in previous hour
    "log_velocity_24h",           # txns in previous 24 hours
    "log_amount_sum_1h_ratio",    # spend in last hour vs median
    "log_minutes_since_last",     # gap since previous txn (log)
    "log_travel_speed",           # implied speed from previous txn city
    "is_impossible_travel",       # speed > 900 km/h with a city change
    "is_online",
    "is_high_value_category",     # travel / electronics / cash
    "is_weekend",
]

HIGH_VALUE_CATEGORIES = {"travel", "electronics", "cash"}


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def extract_features(profile, txn):
    """Return (feature_vector, context_dict) for `txn` under `profile`.

    The profile must describe the user's history *before* this transaction
    (recent window may include earlier transactions only)."""
    now = txn["timestamp"]
    amount = float(txn["amount"])
    hour = now.hour

    median = max(profile.amount_median, 1.0)
    mean = max(profile.amount_mean, 1.0)
    std = max(profile.amount_std, 1.0)

    amount_ratio = amount / median
    amount_z = _clamp((amount - mean) / std, -3.0, 12.0)

    is_new_device = 0.0 if txn["device"] in profile.seen_devices else 1.0
    is_new_merchant = 0.0 if txn["merchant"] in profile.seen_merchants else 1.0
    is_new_category = 0.0 if txn["category"] in profile.seen_categories else 1.0
    is_new_location = 0.0 if txn["city"] in profile.seen_cities else 1.0

    dist_home = city_distance_km(txn["city"], profile.home_city)
    is_foreign = 1.0 if city_country(txn["city"]) != profile.home_country else 0.0
    off_hours = 0.0 if profile.is_active_hour(hour) else 1.0

    vel_1h = profile.velocity(now, 1)
    vel_24h = profile.velocity(now, 24)
    sum_1h = profile.amount_sum(now, 1)

    # Time since previous transaction + implied travel speed.
    if profile.last_txn is not None:
        last_ts, last_city = profile.last_txn
        minutes_since = max(0.0, (now - last_ts).total_seconds() / 60.0)
        dist_between = city_distance_km(txn["city"], last_city)
        hours_gap = max(minutes_since / 60.0, 1.0 / 60.0)
        speed = dist_between / hours_gap if dist_between > 0 else 0.0
    else:
        minutes_since = 24 * 60.0
        dist_between = 0.0
        speed = 0.0
    impossible = 1.0 if (speed > 900.0 and dist_between > 50.0) else 0.0

    angle = 2.0 * math.pi * hour / 24.0
    features = [
        math.log1p(amount),
        amount_z,
        math.log(amount_ratio),
        is_new_device,
        is_new_merchant,
        is_new_category,
        is_new_location,
        math.log1p(dist_home) / 10.0,
        is_foreign,
        math.sin(angle),
        math.cos(angle),
        off_hours,
        math.log1p(vel_1h),
        math.log1p(vel_24h),
        math.log1p(sum_1h / median),
        math.log1p(minutes_since),
        math.log1p(speed) / 10.0,
        impossible,
        1.0 if txn.get("channel") == "online" else 0.0,
        1.0 if txn["category"] in HIGH_VALUE_CATEGORIES else 0.0,
        1.0 if now.weekday() >= 5 else 0.0,
    ]

    context = {
        "amount": amount,
        "user_median": median,
        "amount_ratio": amount_ratio,
        "amount_z": amount_z,
        "is_new_device": bool(is_new_device),
        "is_new_merchant": bool(is_new_merchant),
        "is_new_category": bool(is_new_category),
        "is_new_location": bool(is_new_location),
        "dist_from_home_km": dist_home,
        "is_foreign": bool(is_foreign),
        "is_off_hours": bool(off_hours),
        "velocity_1h": vel_1h,
        "velocity_24h": vel_24h,
        "amount_sum_1h": sum_1h,
        "minutes_since_last": minutes_since,
        "travel_speed_kmh": speed,
        "dist_from_prev_km": dist_between,
        "is_impossible_travel": bool(impossible),
        "prev_city": profile.last_txn[1] if profile.last_txn else None,
        "hour": hour,
    }
    return features, context


def explain(ctx, txn):
    """Turn raw context signals into short, analyst-friendly reasons.

    Returned strongest-first; each item is (weight, text) where weight is
    only used for sorting."""
    reasons = []

    def add(w, text):
        reasons.append((w, text))

    if ctx["is_impossible_travel"]:
        add(0.95, f"Impossible travel: {ctx['prev_city']} → {txn['city']} "
                  f"({ctx['dist_from_prev_km']:,.0f} km) in "
                  f"{ctx['minutes_since_last']:.0f} min")
    if ctx["amount_ratio"] >= 3.0:
        add(0.85, f"Amount ₹{ctx['amount']:,.0f} is {ctx['amount_ratio']:.1f}× "
                  f"this user's typical ₹{ctx['user_median']:,.0f}")
    elif ctx["amount_ratio"] >= 2.0:
        add(0.5, f"Amount ₹{ctx['amount']:,.0f} is {ctx['amount_ratio']:.1f}× "
                 f"the user's typical spend")
    if ctx["velocity_1h"] >= 5:
        add(0.8, f"Velocity burst: {ctx['velocity_1h']} other transactions "
                 f"in the last hour")
    elif ctx["velocity_1h"] >= 3:
        add(0.45, f"{ctx['velocity_1h']} transactions in the last hour "
                  f"(unusually frequent)")
    if ctx["is_new_device"]:
        add(0.6, f"New device: {txn['device']} never used by this user")
    if ctx["is_foreign"]:
        add(0.6, f"Foreign transaction in {txn['city']} "
                 f"({ctx['dist_from_home_km']:,.0f} km from home)")
    elif ctx["is_new_location"]:
        add(0.4, f"First transaction in {txn['city']}")
    if ctx["is_off_hours"]:
        add(0.4, f"Occurs at {ctx['hour']:02d}:00, outside the user's "
                 f"usual active hours")
    if ctx["is_new_merchant"] and ctx["is_new_category"]:
        add(0.35, f"New merchant category ({txn['category']}) for this user")
    elif ctx["is_new_merchant"]:
        add(0.2, f"First transaction at {txn['merchant']}")
    if ctx["amount"] < 20 and ctx["velocity_24h"] >= 4:
        add(0.55, "Micro-amount probing pattern (possible card testing)")

    reasons.sort(key=lambda r: -r[0])
    return [{"weight": round(w, 2), "text": t} for w, t in reasons]
