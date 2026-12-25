"""Per-user behaviour profiles.

A profile is *learned* from a user's historical (known-legitimate)
transactions and summarises everything the detector needs to answer
"is this transaction normal *for this user*?":

* typical spend (online mean/std via Welford, plus a robust median),
* devices, cities, merchants and categories the user normally uses,
* the hours of day the user is normally active,
* a rolling 24-hour window of recent transactions (for velocity and
  impossible-travel checks).

Profiles are updated online: in live operation only transactions the
system itself classifies as Legitimate are folded back into the profile,
so fraudsters cannot slowly "teach" the profile to accept their pattern
(profile poisoning).  Suspicious/Fraudulent transactions are held out.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from datetime import timedelta


class UserProfile:
    def __init__(self, user):
        self.user_id = user.user_id
        self.user_name = user.name
        self.home_city = user.home_city
        self.home_country = user.home_country

        # Online amount statistics (Welford).
        self._n = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._amounts = []          # kept for an exact median (profiles are small)

        self.seen_devices = set()
        self.seen_cities = set()
        self.seen_merchants = set()
        self.seen_categories = set()
        self.hour_counts = Counter()
        self.category_counts = Counter()
        self.city_counts = Counter()
        self.txn_count = 0

        # Rolling recent-transaction window (last 24h + margin).
        self.recent = deque()
        self.last_txn = None        # (datetime, city)

    # -- statistics ---------------------------------------------------------
    @property
    def amount_mean(self):
        return self._mean if self._n else 1000.0

    @property
    def amount_std(self):
        if self._n < 2:
            return max(100.0, 0.5 * self.amount_mean)
        var = self._m2 / (self._n - 1)
        return max(20.0, math.sqrt(var))

    @property
    def amount_median(self):
        if not self._amounts:
            return 1000.0
        s = sorted(self._amounts)
        m = len(s) // 2
        if len(s) % 2:
            return s[m]
        return 0.5 * (s[m - 1] + s[m])

    # -- learning -----------------------------------------------------------
    def observe(self, txn):
        """Fold one transaction into the profile (call only for trusted txns
        when learning online; for historical training, call for every
        legitimate transaction)."""
        amt = float(txn["amount"])
        self._n += 1
        delta = amt - self._mean
        self._mean += delta / self._n
        self._m2 += delta * (amt - self._mean)
        self._amounts.append(amt)

        self.seen_devices.add(txn["device"])
        self.seen_cities.add(txn["city"])
        self.seen_merchants.add(txn["merchant"])
        self.seen_categories.add(txn["category"])
        self.hour_counts[txn["timestamp"].hour] += 1
        self.category_counts[txn["category"]] += 1
        self.city_counts[txn["city"]] += 1
        self.txn_count += 1
        self._push_recent(txn)

    def _push_recent(self, txn):
        self.recent.append(txn)
        self.last_txn = (txn["timestamp"], txn["city"])
        cutoff = txn["timestamp"] - timedelta(hours=48)
        while self.recent and self.recent[0]["timestamp"] < cutoff:
            self.recent.popleft()

    def advance_clock_seen(self, txn):
        """Record that a transaction happened for velocity purposes without
        trusting it enough to update the behaviour profile (used for
        suspicious/fraudulent historical events)."""
        self._push_recent(txn)

    # -- queries used by feature extraction ---------------------------------
    def is_active_hour(self, hour):
        """True if this hour is inside the user's normal activity window.

        The window is learned: hours containing at least 2% of the user's
        transactions (with neighbouring hours included) count as active.
        """
        if self.txn_count < 20:
            return 6 <= hour <= 23
        threshold = max(1, int(0.02 * self.txn_count))
        active = {h for h, c in self.hour_counts.items() if c >= threshold}
        if not active:
            return 6 <= hour <= 23
        if hour in active:
            return True
        # One hour of grace on either side of a learned active hour.
        return (hour - 1) % 24 in active or (hour + 1) % 24 in active

    def velocity(self, now, hours):
        """Number of transactions in the trailing `hours` window at `now`.

        The stored window is trimmed to 48h relative to the latest observed
        transaction, which is >= `now` in chronological processing; entries
        after `now` cannot exist because we process in time order.
        """
        start = now - timedelta(hours=hours)
        return sum(1 for t in self.recent if t["timestamp"] >= start)

    def amount_sum(self, now, hours):
        start = now - timedelta(hours=hours)
        return sum(float(t["amount"]) for t in self.recent
                   if t["timestamp"] >= start)

    # -- presentation --------------------------------------------------------
    def summary(self):
        top_categories = [
            {"category": c, "count": n}
            for c, n in self.category_counts.most_common(5)
        ]
        return {
            "user_id": self.user_id,
            "user_name": self.user_name,
            "home_city": self.home_city,
            "home_country": self.home_country,
            "txn_count": self.txn_count,
            "typical_amount_median": round(self.amount_median, 2),
            "typical_amount_mean": round(self.amount_mean, 2),
            "typical_amount_std": round(self.amount_std, 2),
            "devices": sorted(self.seen_devices),
            "cities": sorted(self.seen_cities),
            "merchants": sorted(self.seen_merchants),
            "categories_seen": sorted(self.seen_categories),
            "hour_counts": [self.hour_counts.get(h, 0) for h in range(24)],
            "top_categories": top_categories,
        }
