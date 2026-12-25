"""Synthetic financial-transaction data generation.

Generates a realistic historical transaction ledger for a population of
bank customers.  ~94% of transactions are legitimate and follow each
user's personal behaviour profile (typical spend, usual cities, devices,
merchants and active hours).  The remaining ~6% are injected fraud events
drawn from five concrete attack patterns:

1. ``account_takeover``  - new (unseen) device, foreign city, large amount,
   odd hour.  Classic credential-stuffing / SIM-swap monetisation.
2. ``card_testing``      - a burst of many tiny purchases used to probe
   whether a stolen card number is still valid.
3. ``large_purchase``    - one purchase many times the user's median spend,
   often a new merchant / new category (e.g. high-value electronics).
4. ``impossible_travel`` - a transaction thousands of km from the previous
   one, minutes later (card cloned and used abroad).
5. ``velocity_drain``    - many medium purchases in a short window across
   different merchants, draining the account quickly.

Everything is seeded, so the dataset (and therefore every metric the
system reports) is fully reproducible.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta

# --------------------------------------------------------------------------
# Geography
# --------------------------------------------------------------------------

# city -> (country, latitude, longitude)
CITIES = {
    "Mumbai": ("IN", 19.0760, 72.8777),
    "Delhi": ("IN", 28.6139, 77.2090),
    "Bengaluru": ("IN", 12.9716, 77.5946),
    "Hyderabad": ("IN", 17.3850, 78.4867),
    "Chennai": ("IN", 13.0827, 80.2707),
    "Pune": ("IN", 18.5204, 73.8567),
    "Kolkata": ("IN", 22.5726, 88.3639),
    "Ahmedabad": ("IN", 23.0225, 72.5714),
    "Jaipur": ("IN", 26.9124, 75.7873),
    "Nagpur": ("IN", 21.1458, 79.0882),
    "Dubai": ("AE", 25.2048, 55.2708),
    "Singapore": ("SG", 1.3521, 103.8198),
    "London": ("GB", 51.5074, -0.1278),
    "New York": ("US", 40.7128, -74.0060),
    "Frankfurt": ("DE", 50.1109, 8.6821),
}

INDIAN_CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
    "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Nagpur",
]
FOREIGN_CITIES = ["Dubai", "Singapore", "London", "New York", "Frankfurt"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two lat/lon points, in km."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def city_distance_km(city_a, city_b):
    if city_a == city_b:
        return 0.0
    _, la1, lo1 = CITIES[city_a]
    _, la2, lo2 = CITIES[city_b]
    return haversine_km(la1, lo1, la2, lo2)


def city_country(city):
    return CITIES[city][0]


# --------------------------------------------------------------------------
# Catalogues
# --------------------------------------------------------------------------

MERCHANTS_BY_CATEGORY = {
    "groceries": ["BigBasket", "DMart", "Reliance Fresh", "Local Kirana Store", "Blinkit"],
    "dining": ["Swiggy", "Zomato", "Cafe Coffee Day", "Domino's", "Local Restaurant"],
    "transport": ["Uber", "Ola", "IRCTC", "Metro Card", "HP Petrol Pump"],
    "shopping": ["Amazon.in", "Flipkart", "Myntra", "Local Market", "Decathlon"],
    "utilities": ["Electricity Bill", "Water Bill", "Jio Recharge", "Broadband Bill", "Insurance Premium"],
    "entertainment": ["Netflix", "Spotify", "BookMyShow", "Steam Games", "PVR Cinemas"],
    "travel": ["MakeMyTrip", "IndiGo Airlines", "Hotel Booking", "Airbnb"],
    "healthcare": ["Apollo Pharmacy", "Local Clinic", "Practo", "MedPlus"],
    "electronics": ["Croma", "Vijay Sales", "Apple Store", "Reliance Digital"],
    "cash": ["ATM Withdrawal"],
}

ALL_CATEGORIES = sorted(MERCHANTS_BY_CATEGORY.keys())

# Typical spend multiplier per category relative to the user's base spend.
CATEGORY_MULTIPLIER = {
    "groceries": 1.0, "dining": 0.8, "transport": 0.5, "shopping": 1.8,
    "utilities": 1.2, "entertainment": 0.4, "travel": 3.5,
    "healthcare": 1.0, "electronics": 3.0, "cash": 1.5,
}

DEVICE_POOL = [
    "iPhone 15", "Samsung Galaxy S24", "OnePlus 12", "MacBook Pro",
    "Windows Laptop", "iPhone 13", "Redmi Note 13", "iPad Air",
]

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan",
    "Rohan", "Kabir", "Ananya", "Diya", "Aadhya", "Myra", "Sara", "Ira",
    "Priya", "Sneha", "Kavya", "Anika", "Rahul", "Neha", "Amit", "Pooja",
    "Vikram", "Meera", "Sanjay", "Divya", "Karan", "Nisha", "Manoj", "Rekha",
    "Ashish", "Komal", "Ravi", "Shreya", "Nikhil", "Tanvi", "Varun", "Ishita",
    "Akash", "Priti", "Deepak", "Monika", "Sandeep", "Ritu", "Hemant", "Seema",
]
LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Deshmukh", "Kulkarni", "Mehta", "Iyer", "Reddy",
    "Nair", "Gupta", "Singh", "Kumar", "Rao", "Joshi", "Pawar", "More",
    "Khan", "Das", "Bose", "Chatterjee", "Shah", "Trivedi", "Bansal", "Kapoor",
]

SCENARIOS = ["account_takeover", "card_testing", "large_purchase",
             "impossible_travel", "velocity_drain"]

# When a user's history is generated, a fraud event is injected after any
# given legitimate transaction with this probability (~4% fraud rate).
FRAUD_INJECTION_RATE = 0.04


# --------------------------------------------------------------------------
# Users
# --------------------------------------------------------------------------

class User:
    """A synthetic bank customer with a stable personal behaviour profile."""

    def __init__(self, user_id, name, home_city, rng):
        self.user_id = user_id
        self.name = name
        self.home_city = home_city
        self.home_country = city_country(home_city)

        # Personal spend level: median basket size in INR (log-normal source).
        self.base_spend = round(rng.uniform(300, 4500), 2)
        self.spend_sigma = rng.uniform(0.45, 0.85)

        # 2-3 trusted devices used for most transactions.
        k = rng.choice([2, 2, 3])
        self.devices = rng.sample(DEVICE_POOL, k)

        # Active window: most users are active roughly 07:00-23:00; a few are
        # night owls, which makes "off-hours" a personalised concept.
        if rng.random() < 0.15:
            self.active_start, self.active_end = rng.choice([(20, 2), (18, 1)])
        else:
            self.active_start = rng.choice([6, 7, 8])
            self.active_end = rng.choice([22, 23, 23, 0])

        # Personal category preferences (Dirichlet-ish via random weights).
        cats = rng.sample(ALL_CATEGORIES, rng.choice([5, 6, 7]))
        weights = [rng.uniform(0.5, 3.0) for _ in cats]
        dominant = rng.choice(cats)
        self.category_weights = dict(zip(cats, weights))
        self.category_weights[dominant] = self.category_weights.get(dominant, 1.0) * 2.5
        total = sum(self.category_weights.values())
        self.category_weights = {c: w / total for c, w in self.category_weights.items()}

        # A small personal merchant allow-list per category.
        self.merchants = {}
        for cat in self.category_weights:
            pool = MERCHANTS_BY_CATEGORY[cat]
            self.merchants[cat] = rng.sample(
                pool, min(len(pool), rng.choice([1, 2, 2, 3])))

        self.channels = ["pos", "online", "online", "atm"]

    def pick_category(self, rng):
        cats = sorted(self.category_weights.keys())
        weights = [self.category_weights[c] for c in cats]
        return rng.choices(cats, weights=weights, k=1)[0]

    def is_active_hour(self, hour):
        if self.active_start <= self.active_end:
            return self.active_start <= hour <= self.active_end
        return hour >= self.active_start or hour <= self.active_end


def generate_users(rng, n_users=48):
    users = []
    names = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES]
    rng.shuffle(names)
    for i in range(n_users):
        first, last = names[i]
        # Mostly Indian metros, a couple of users based abroad.
        if i % 16 == 15:
            home = rng.choice(FOREIGN_CITIES)
        else:
            home = rng.choice(INDIAN_CITIES)
        users.append(User(f"U{i+1:03d}", f"{first} {last}", home, rng))
    return users


# --------------------------------------------------------------------------
# Transaction generation
# --------------------------------------------------------------------------

def _hour_in_window(user, rng):
    """Sample an hour of day, biased into the user's active window."""
    if rng.random() < 0.93:
        if user.active_start <= user.active_end:
            span = user.active_end - user.active_start + 1
            return (user.active_start + rng.randrange(span)) % 24
        # window wraps past midnight
        span = (user.active_end + 24 - user.active_start) + 1
        return (user.active_start + rng.randrange(span)) % 24
    return rng.randrange(24)


def _legit_amount(user, category, rng):
    mult = CATEGORY_MULTIPLIER.get(category, 1.0)
    amt = rng.lognormvariate(math.log(user.base_spend * mult), user.spend_sigma)
    return round(max(10.0, min(amt, 250000.0)), 2)


def _make_txn(user, ts, amount, category, merchant, city, device, channel,
              label, scenario=None):
    return {
        "user_id": user.user_id,
        "user_name": user.name,
        "timestamp": ts,
        "amount": round(float(amount), 2),
        "category": category,
        "merchant": merchant,
        "city": city,
        "country": city_country(city),
        "device": device,
        "channel": channel,
        "label": label,            # ground truth for training/evaluation
        "scenario": scenario,      # fraud pattern name or None
    }


def legit_txn(user, ts, rng):
    category = user.pick_category(rng)
    merchant = rng.choice(user.merchants[category])
    # 90% at home, 8% another domestic city (a trip), 2% abroad.
    r = rng.random()
    if r < 0.90:
        city = user.home_city
    elif r < 0.98:
        city = rng.choice([c for c in INDIAN_CITIES if c != user.home_city])
    else:
        city = rng.choice(FOREIGN_CITIES)
    device = rng.choice(user.devices)
    channel = rng.choice(user.channels)
    if category == "cash":
        channel = "atm"
    amount = _legit_amount(user, category, rng)
    return _make_txn(user, ts, amount, category, merchant, city, device,
                     channel, label=0)


def fraud_txn(user, ts, prev_txn, rng, scenario=None):
    """Generate one fraudulent transaction for `user` under `scenario`."""
    scenario = scenario or rng.choice(SCENARIOS)
    usual_device = rng.choice(user.devices)
    foreign_city = rng.choice(FOREIGN_CITIES)
    unseen_device = rng.choice([d for d in DEVICE_POOL if d not in user.devices])

    if scenario == "account_takeover":
        category = rng.choice(["shopping", "electronics", "travel"])
        merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
        amount = user.base_spend * rng.uniform(3.0, 8.0) * CATEGORY_MULTIPLIER[category]
        city = foreign_city
        device = unseen_device
        channel = "online"
    elif scenario == "card_testing":
        category = rng.choice(["entertainment", "utilities", "shopping"])
        merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
        amount = rng.uniform(1.0, 15.0)
        city = user.home_city
        device = usual_device
        channel = "online"
    elif scenario == "large_purchase":
        category = rng.choice(["electronics", "travel", "shopping"])
        merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
        amount = user.base_spend * rng.uniform(8.0, 20.0) * CATEGORY_MULTIPLIER[category]
        # Usually same city/device: amount + merchant novelty must catch it.
        city = user.home_city if rng.random() < 0.7 else rng.choice(INDIAN_CITIES)
        device = usual_device if rng.random() < 0.8 else unseen_device
        channel = rng.choice(["online", "pos"])
    elif scenario == "impossible_travel":
        category = rng.choice(["shopping", "dining", "cash"])
        merchant = "ATM Withdrawal" if category == "cash" else rng.choice(MERCHANTS_BY_CATEGORY[category])
        amount = user.base_spend * rng.uniform(1.5, 4.0)
        # Opposite side of the world from the previous legitimate transaction.
        if prev_txn is not None and prev_txn["city"] in INDIAN_CITIES:
            city = rng.choice(FOREIGN_CITIES)
        else:
            pool = [c for c in FOREIGN_CITIES if c != user.home_city]
            city = rng.choice(pool)
        device = unseen_device
        channel = "online" if category != "cash" else "atm"
    else:  # velocity_drain
        category = rng.choice(ALL_CATEGORIES)
        merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
        amount = user.base_spend * rng.uniform(0.8, 2.5) * CATEGORY_MULTIPLIER.get(category, 1.0)
        city = user.home_city if rng.random() < 0.6 else rng.choice(INDIAN_CITIES)
        device = usual_device if rng.random() < 0.6 else unseen_device
        channel = rng.choice(["online", "pos"])

    return _make_txn(user, ts, amount, category, merchant, city, device,
                     channel, label=1, scenario=scenario)


# Base "simulation epoch".  Fixed so every run generates the same ledger.
HISTORY_START = datetime(2026, 9, 15, 0, 0, 0)
HISTORY_DAYS = 85
TRAIN_FRACTION = 0.72  # chronological train/test split (by simulated day)


def generate_history(users, rng):
    """Generate the full chronological ledger for all users."""
    all_txns = []
    for user in users:
        ts = HISTORY_START + timedelta(hours=rng.uniform(0, 48))
        end = HISTORY_START + timedelta(days=HISTORY_DAYS)
        prev = None
        while ts < end:
            txn = legit_txn(user, ts, rng)
            all_txns.append(txn)
            prev = txn
            # Gap to next legitimate transaction: mean ~8 hours.
            gap_h = min(rng.expovariate(1.0 / 8.0), 96.0)
            ts = ts + timedelta(hours=gap_h)

            # Occasionally inject a fraud event (or a small fraud burst).
            if rng.random() < FRAUD_INJECTION_RATE:
                scenario = rng.choice(SCENARIOS)
                n_burst = rng.choice([1, 1, 1, 2, 3, 4, 5]) if scenario in (
                    "card_testing", "velocity_drain") else 1
                fts = ts - timedelta(minutes=rng.uniform(5, 600))
                if fts <= prev["timestamp"]:
                    fts = prev["timestamp"] + timedelta(minutes=rng.uniform(2, 40))
                for _ in range(n_burst):
                    f = fraud_txn(user, fts, prev, rng, scenario=scenario)
                    all_txns.append(f)
                    fts = fts + timedelta(minutes=rng.uniform(1, 25))
    all_txns.sort(key=lambda t: t["timestamp"])
    return all_txns


def split_cutoff():
    return HISTORY_START + timedelta(days=HISTORY_DAYS * TRAIN_FRACTION)


# --------------------------------------------------------------------------
# Live stream generation
# --------------------------------------------------------------------------

class LiveGenerator:
    """Generates the real-time transaction stream shown on the dashboard.

    Maintains a simulation clock that advances a few minutes per event, so
    velocity / impossible-travel features behave exactly as they do on the
    historical ledger.  Fraud is injected more often than in training
    (~10% of events, plus occasional bursts) so the dashboard stays lively;
    the model itself is still tuned on the realistic ~4% historical rate.
    """

    def __init__(self, users, rng):
        self.users = users
        self.rng = rng
        self.clock = HISTORY_START + timedelta(days=HISTORY_DAYS, hours=1)
        self._burst_remaining = 0
        self._burst_user = None
        self._burst_scenario = None
        self._last_by_user = {}

    def _advance(self, max_minutes=25):
        self.clock += timedelta(minutes=self.rng.uniform(1, max_minutes))

    def next_txn(self, force_fraud=False):
        rng = self.rng

        # Continue an in-progress fraud burst (card testing / draining).
        if self._burst_remaining > 0 and self._burst_user is not None:
            self._burst_remaining -= 1
            user = self._burst_user
            self._advance(max_minutes=4)
            txn = fraud_txn(user, self.clock, self._last_by_user.get(user.user_id),
                            rng, scenario=self._burst_scenario)
            self._last_by_user[user.user_id] = txn
            return txn

        user = rng.choice(self.users)
        self._advance()
        # Bias the hour into the user's active window most of the time by
        # re-timing the timestamp to a plausible hour of the same day.
        if rng.random() < 0.9:
            hour = _hour_in_window(user, rng)
            self.clock = self.clock.replace(hour=hour % 24,
                                            minute=rng.randrange(60),
                                            second=rng.randrange(60))
        if force_fraud or rng.random() < 0.10:
            scenario = rng.choice(SCENARIOS)
            if scenario in ("card_testing", "velocity_drain") and rng.random() < 0.6:
                self._burst_remaining = rng.choice([2, 3, 4])
                self._burst_user = user
                self._burst_scenario = scenario
            txn = fraud_txn(user, self.clock, self._last_by_user.get(user.user_id),
                            rng, scenario=scenario)
        else:
            txn = legit_txn(user, self.clock, rng)
        self._last_by_user[user.user_id] = txn
        return txn


def txn_to_public(txn):
    """JSON-serialisable copy of a raw transaction."""
    out = dict(txn)
    out["timestamp"] = txn["timestamp"].isoformat()
    return out
