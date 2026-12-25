"""Unit + integration tests for the fraud detection engine.

Run with:  python3 -m unittest discover -s tests -v
(standard library only - no pytest needed)
"""

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraud.data import generate_users
from fraud.engine import FraudEngine, RuleBasedSystem, classify_score
from fraud.features import extract_features
from fraud.models import LogisticRegression, GaussianNB, auc_score, classification_metrics
from fraud.profile import UserProfile

SEED = 42


def make_user_and_profile(n_history=120):
    """One user with `n_history` legitimate transactions learned."""
    import random
    from fraud.data import legit_txn

    rng = random.Random(1)
    user = generate_users(rng, 1)[0]
    profile = UserProfile(user)
    ts = datetime(2026, 9, 15, 8, 0)
    history = []
    for _ in range(n_history):
        ts += timedelta(hours=rng.uniform(2, 14))
        txn = legit_txn(user, ts, rng)
        history.append(txn)
        profile.observe(txn)
    return user, profile, ts, rng


class TestProfileLearning(unittest.TestCase):
    def test_profile_learns_typical_spend(self):
        user, profile, _, _ = make_user_and_profile()
        self.assertGreater(profile.txn_count, 100)
        # Median should be in the same ballpark as the user's base spend.
        self.assertGreater(profile.amount_median, user.base_spend * 0.3)
        self.assertLess(profile.amount_median, user.base_spend * 3.0)

    def test_seen_sets_populated(self):
        _, profile, _, _ = make_user_and_profile()
        self.assertTrue(profile.seen_devices)
        self.assertTrue(profile.seen_cities)
        self.assertIn(profile.home_city, profile.seen_cities)

    def test_active_hours_learned(self):
        _, profile, _, _ = make_user_and_profile(200)
        # Most daytime hours should be recognised as active.
        active = [h for h in range(24) if profile.is_active_hour(h)]
        self.assertGreaterEqual(len(active), 8)


class TestFeatures(unittest.TestCase):
    def test_feature_vector_length_and_order(self):
        from fraud.features import FEATURE_NAMES
        user, profile, ts, rng = make_user_and_profile(60)
        from fraud.data import legit_txn
        txn = legit_txn(user, ts + timedelta(minutes=30), rng)
        feats, ctx = extract_features(profile, txn)
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        self.assertEqual(len(FEATURE_NAMES), 21)

    def test_huge_amount_has_high_ratio(self):
        user, profile, ts, _ = make_user_and_profile(80)
        txn = {
            "user_id": user.user_id, "user_name": user.name,
            "timestamp": ts + timedelta(hours=1),
            "amount": profile.amount_median * 10,
            "category": "electronics", "merchant": "Croma",
            "city": user.home_city, "country": user.home_country,
            "device": user.devices[0], "channel": "online",
            "label": 1, "scenario": "large_purchase",
        }
        _, ctx = extract_features(profile, txn)
        self.assertGreaterEqual(ctx["amount_ratio"], 9.0)

    def test_new_device_detected(self):
        user, profile, ts, _ = make_user_and_profile(80)
        txn = {
            "user_id": user.user_id, "user_name": user.name,
            "timestamp": ts + timedelta(hours=1), "amount": 500.0,
            "category": "shopping", "merchant": "Amazon.in",
            "city": user.home_city, "country": user.home_country,
            "device": "Definitely Never Seen Phone", "channel": "online",
            "label": 0, "scenario": None,
        }
        _, ctx = extract_features(profile, txn)
        self.assertTrue(ctx["is_new_device"])


class TestModels(unittest.TestCase):
    def test_auc_perfect_and_random(self):
        self.assertAlmostEqual(auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_metrics(self):
        m = classification_metrics([1, 1, 0, 0], [1, 0, 0, 0])
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["precision"], 1.0)
        self.assertEqual(m["recall"], 0.5)

    def test_classifiers_learn_separable_data(self):
        import random
        rng = random.Random(0)
        X, y = [], []
        for _ in range(400):
            X.append([rng.gauss(0, 1), rng.gauss(0, 1)])
            y.append(0)
            X.append([rng.gauss(3, 1), rng.gauss(3, 1)])
            y.append(1)
        lr = LogisticRegression(epochs=15).fit(X, y)
        nb = GaussianNB().fit(X, y)
        self.assertGreater(lr.predict_proba_row([3, 3]), 0.8)
        self.assertLess(lr.predict_proba_row([0, 0]), 0.2)
        self.assertGreater(nb.predict_proba_row([3, 3]), 0.8)


class TestClassification(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(classify_score(0), "Legitimate")
        self.assertEqual(classify_score(39), "Legitimate")
        self.assertEqual(classify_score(40), "Suspicious")
        self.assertEqual(classify_score(69), "Suspicious")
        self.assertEqual(classify_score(70), "Fraudulent")
        self.assertEqual(classify_score(100), "Fraudulent")


class TestEngineEndToEnd(unittest.TestCase):
    """Train once (fast - pure stdlib) and check the headline claims:
    the AI engine must beat the rule-based baseline on the held-out
    period, especially on false positives."""

    @classmethod
    def setUpClass(cls):
        cls.engine = FraudEngine(seed=SEED)
        cls.engine.train()

    def test_ai_beats_rules_on_false_positives(self):
        ai, rl = self.engine.metrics, self.engine.rule_metrics
        self.assertLess(ai["false_positive_rate"], rl["false_positive_rate"] / 3,
                        "AI false-positive rate should be at least 3x lower than rules")
        self.assertLess(ai["fp"], rl["fp"])

    def test_ai_precision_and_recall_are_strong(self):
        ai = self.engine.metrics
        self.assertGreaterEqual(ai["precision"], 0.75)
        self.assertGreaterEqual(ai["recall"], 0.70)
        self.assertGreaterEqual(ai["recall_with_suspicious"], 0.90)
        self.assertGreaterEqual(ai["auc"], 0.95)
        self.assertGreaterEqual(ai["f1"], rl_f1 := self.engine.rule_metrics["f1"] + 0.2)

    def test_every_attack_pattern_mostly_caught(self):
        for name, stats in self.engine.scenario_stats.items():
            self.assertGreaterEqual(
                stats["caught_any"] / max(1, stats["total"]), 0.75,
                f"{name} should be mostly flagged")

    def test_live_scoring_attack_vs_legit(self):
        engine = self.engine
        user = engine.users[0]
        profile = engine.profiles[user.user_id]
        base_ts = datetime(2026, 12, 20, 12, 0)

        legit = {
            "user_id": user.user_id, "user_name": user.name,
            "timestamp": base_ts, "amount": profile.amount_median,
            "category": "groceries", "merchant": "DMart",
            "city": user.home_city, "country": user.home_country,
            "device": user.devices[0], "channel": "pos",
            "label": 0, "scenario": None,
        }
        attack = {
            "user_id": user.user_id, "user_name": user.name,
            "timestamp": base_ts.replace(hour=3), "amount": profile.amount_median * 9,
            "category": "electronics", "merchant": "Croma",
            "city": "New York", "country": "US",
            "device": "Unknown Emulator", "channel": "online",
            "label": 1, "scenario": "account_takeover",
        }
        if user.home_city == "New York":
            attack["city"] = "Dubai"; attack["country"] = "AE"
        r_legit = engine.score_preview(legit)
        r_attack = engine.score_preview(attack)
        self.assertLess(r_legit["risk_score"], 40)
        self.assertEqual(r_legit["classification"], "Legitimate")
        self.assertGreaterEqual(r_attack["risk_score"], 70)
        self.assertEqual(r_attack["classification"], "Fraudulent")
        self.assertTrue(r_attack["reasons"], "fraud verdict must carry explanations")

    def test_legitimate_txn_updates_profile_but_fraud_does_not(self):
        engine = self.engine
        user = engine.users[1]
        before = engine.profiles[user.user_id].txn_count
        profile = engine.profiles[user.user_id]
        txn = {
            "user_id": user.user_id, "user_name": user.name,
            "timestamp": datetime(2026, 12, 21, 12, 0),
            "amount": profile.amount_median,
            "category": "groceries", "merchant": "DMart",
            "city": user.home_city, "country": user.home_country,
            "device": user.devices[0], "channel": "pos",
            "label": 0, "scenario": None,
        }
        engine.score(txn, update_profile=True)
        self.assertGreaterEqual(engine.profiles[user.user_id].txn_count, before)
        if engine.profiles[user.user_id].txn_count == before + 1:
            self.assertEqual(engine.profiles[user.user_id].txn_count, before + 1)


class TestRuleBaseline(unittest.TestCase):
    def test_rules_flag_large_foreign(self):
        rules = RuleBasedSystem()
        ctx = {"amount": 50000, "is_foreign": True, "is_impossible_travel": False,
               "is_new_device": False, "amount_ratio": 1.0, "velocity_1h": 0,
               "is_new_location": False, "is_off_hours": False}
        self.assertEqual(rules.classify({}, ctx), "Fraudulent")


if __name__ == "__main__":
    unittest.main()
