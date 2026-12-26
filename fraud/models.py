"""Machine-learning models, implemented from scratch (stdlib only).

Two complementary supervised classifiers are trained on the historical
ledger and ensembled:

* **Logistic Regression** trained with mini-batch SGD (L2-regularised,
  class-weighted for the ~4% fraud imbalance).  Its coefficients also
  provide per-feature explanations for analysts.
* **Gaussian Naive Bayes** - a strong, fast generative baseline that
  models each feature's distribution separately for legit/fraud classes.

An **AUC-weighted ensemble** of the two probabilities is combined with an
unsupervised per-user **anomaly score** (see engine.py) to produce the
final 0-100 fraud risk score.  The supervised ensemble learns *global*
fraud patterns (new device + foreign + burst ...), while the anomaly
score captures "weird *for this user*" behaviour that may never have been
labelled fraud in training data - the combination is what keeps false
positives low: a single odd signal rarely pushes a transaction over the
fraud threshold on its own.

Also provides AUC + precision/recall/F1/FP-rate evaluation used to
benchmark the AI system against the rule-based baseline.
"""

from __future__ import annotations

import math
import random
from operator import mul


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class StandardScaler:
    def __init__(self):
        self.mean_ = []
        self.std_ = []

    def fit(self, X):
        n = len(X)
        d = len(X[0]) if n else 0
        self.mean_ = [0.0] * d
        self.std_ = [1.0] * d
        for x in X:
            for j, v in enumerate(x):
                self.mean_[j] += v
        self.mean_ = [m / n for m in self.mean_]
        var = [0.0] * d
        for x in X:
            for j, v in enumerate(x):
                diff = v - self.mean_[j]
                var[j] += diff * diff
        self.std_ = [math.sqrt(v / n) or 1.0 for v in var]
        return self

    def transform_row(self, x):
        return [(v - m) / s for v, m, s in zip(x, self.mean_, self.std_)]

    def transform(self, X):
        return [self.transform_row(x) for x in X]


class LogisticRegression:
    """Binary logistic regression, mini-batch SGD with L2 penalty."""

    def __init__(self, lr=0.15, epochs=28, l2=1e-4, batch_size=256, seed=7):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.batch_size = batch_size
        self.seed = seed
        self.weights_ = []
        self.bias_ = 0.0
        self.scaler_ = StandardScaler()

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.scaler_.fit(X)
        Xs = self.scaler_.transform(X)
        rng = random.Random(self.seed)

        # Balance the classes: fraud is rare, so each positive sample is
        # weighted so total positive weight == total negative weight.
        n_pos = sum(y)
        n_neg = n - n_pos
        w_pos = (n_neg / n_pos) if n_pos else 1.0
        sample_w = [w_pos if label else 1.0 for label in y]
        total_w = sum(sample_w)

        w = [0.0] * d
        b = 0.0
        idx = list(range(n))
        for epoch in range(self.epochs):
            rng.shuffle(idx)
            lr = self.lr / (1.0 + 0.08 * epoch)
            for start in range(0, n, self.batch_size):
                batch = idx[start:start + self.batch_size]
                grad_w = [0.0] * d
                grad_b = 0.0
                bw = 0.0
                for i in batch:
                    x = Xs[i]
                    p = _sigmoid(sum(map(mul, w, x)) + b)
                    sw = sample_w[i]
                    err = (p - y[i]) * sw
                    bw += sw
                    grad_b += err
                    for j in range(d):
                        grad_w[j] += err * x[j]
                if bw == 0:
                    continue
                scale = lr / bw
                for j in range(d):
                    w[j] -= scale * grad_w[j] + lr * self.l2 * w[j]
                b -= scale * grad_b
        self.weights_ = w
        self.bias_ = b
        return self

    def predict_proba_row(self, x_raw):
        x = self.scaler_.transform_row(x_raw)
        return _sigmoid(sum(map(mul, self.weights_, x)) + self.bias_)

    def contributions(self, x_raw):
        """Per-feature contribution (coef * standardised value)."""
        x = self.scaler_.transform_row(x_raw)
        return [wj * xj for wj, xj in zip(self.weights_, x)]


class GaussianNB:
    """Gaussian Naive Bayes with log-space probability computation."""

    def __init__(self, var_smoothing=1e-6):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        classes = sorted(set(y))
        self.classes_ = classes
        global_var = []
        for j in range(d):
            m = sum(x[j] for x in X) / n
            global_var.append(sum((x[j] - m) ** 2 for x in X) / n)
        eps = self.var_smoothing * (max(global_var) if global_var else 1.0)

        self.prior_ = {}
        self.mean_ = {}
        self.var_ = {}
        for c in classes:
            rows = [X[i] for i in range(n) if y[i] == c]
            nc = len(rows)
            self.prior_[c] = nc / n
            means, vars_ = [], []
            for j in range(d):
                m = sum(r[j] for r in rows) / nc
                v = sum((r[j] - m) ** 2 for r in rows) / nc + eps
                means.append(m)
                vars_.append(v)
            self.mean_[c] = means
            self.var_[c] = vars_
        return self

    def _log_prob(self, x, c):
        means, vars_ = self.mean_[c], self.var_[c]
        lp = math.log(self.prior_[c])
        for xj, mj, vj in zip(x, means, vars_):
            lp += -0.5 * math.log(2.0 * math.pi * vj) \
                  - ((xj - mj) ** 2) / (2.0 * vj)
        return lp

    def predict_proba_row(self, x):
        if len(self.classes_) == 1:
            return float(self.classes_[0])
        logs = {c: self._log_prob(x, c) for c in self.classes_}
        # probability of the positive class (label 1)
        if 1 not in logs:
            return 0.0
        if 0 not in logs:
            return 1.0
        l1, l0 = logs[1], logs[0]
        m = max(l1, l0)
        e1, e0 = math.exp(l1 - m), math.exp(l0 - m)
        return e1 / (e1 + e0)


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------

def auc_score(y_true, scores):
    """ROC-AUC via the Mann-Whitney U statistic (ties handled)."""
    pairs = sorted(zip(scores, y_true))
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0  # 1-based ranks i+1..j+1
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def classification_metrics(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "accuracy": round((tp + tn) / max(1, tp + fp + fn + tn), 4),
    }
