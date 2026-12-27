"""PauseUPI: flag payments that look like they are made under a scammer's pressure."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["amount_vs_usual", "balance_share", "payee_age_days", "payments_to_payee_24h",
            "amount_growth", "fd_broken_24h", "on_call", "night"]
REASONS = {"amount_vs_usual": "Much larger than your usual payment",
           "balance_share": "Takes a big part of your balance",
           "payee_age_days": "You added this payee very recently",
           "payments_to_payee_24h": "Repeated payments to this payee today",
           "amount_growth": "Amounts to this payee keep rising",
           "fd_broken_24h": "A fixed deposit was broken today",
           "on_call": "You are on a call while paying",
           "night": "Unusual late-night timing"}
# name: (share of rows, label)
KINDS = {"everyday": (.82, 0), "big_genuine": (.09, 0), "emergency": (.04, 0),
         "digital_arrest": (.025, 1), "investment_scam": (.025, 1)}


def one(kind, rng):
    u = rng.uniform
    flag = lambda p: int(rng.random() < p)
    # amount, balance share, payee age, count, growth, FD, call, night
    if kind == "everyday":
        v = [rng.lognormal(0, .7), u(0, .15), rng.exponential(200), rng.poisson(.3), u(.7, 1.3), flag(.01), flag(.08), flag(.06)]
    elif kind == "big_genuine":   # rent deposit, fees, purchases
        v = [u(3, 20), u(.15, .8), rng.exponential(30), rng.poisson(.3), u(.8, 1.4), flag(.12), flag(.15), flag(.03)]
    elif kind == "emergency":     # hospital: the hard case
        v = [u(4, 25), u(.3, .95), u(0, 5), rng.poisson(1), u(.8, 2), flag(.3), flag(.4), flag(.35)]
    elif kind == "digital_arrest":
        v = [u(6, 60), u(.4, 1), u(0, 2), rng.poisson(1.5), u(1, 3), flag(.6), flag(.8), flag(.25)]
    else:                         # starts small, then grows
        v = [u(1, 20), u(.05, .7), u(1, 30), rng.poisson(2), u(1.3, 4), flag(.2), flag(.2), flag(.15)]
    return v


def simulate(n=40000, seed=42):
    rng = np.random.default_rng(seed)
    kinds = rng.choice(list(KINDS), n, p=[s for s, _ in KINDS.values()])
    df = pd.DataFrame([one(k, rng) for k in kinds], columns=FEATURES)
    df["kind"] = kinds
    df["scam"] = [KINDS[k][1] for k in kinds]
    # a few wrong labels, as in real complaint data
    flip = rng.random(n) < .003
    df.loc[flip, "scam"] = 1 - df.loc[flip, "scam"]
    return df


def train(df):
    tr, te = train_test_split(df, test_size=.2, stratify=df.scam, random_state=1)
    tr, val = train_test_split(tr, test_size=.25, stratify=tr.scam, random_state=1)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=10, n_jobs=-1, random_state=0),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, random_state=0),
    }
    scores = {}
    for name, m in models.items():
        m.fit(tr[FEATURES], tr.scam)
        scores[name] = average_precision_score(val.scam, m.predict_proba(val[FEATURES])[:, 1])
    name = max(scores, key=scores.get)
    model = models[name]
    # warn on at most 2% of genuine validation payments
    p_val = model.predict_proba(val[FEATURES])[:, 1]
    threshold = float(np.quantile(p_val[val.scam == 0], .98))
    p = model.predict_proba(te[FEATURES])[:, 1]
    warn = p > threshold
    report = {"PR_AUC": average_precision_score(te.scam, p),
              "precision": precision_score(te.scam, warn),
              "recall": recall_score(te.scam, warn),
              "false_alarms_genuine": float(warn[te.scam == 0].mean())}
    by_kind = {k: float(warn[(te.kind == k).to_numpy()].mean()) for k in KINDS}
    return {"model": model, "name": name, "threshold": threshold, "validation": scores,
            "report": report, "warn_rate_by_kind": by_kind,
            "typical": df[df.kind == "everyday"][FEATURES].median()}


def assess(bundle, payment):
    model = bundle["model"]
    risk = lambda row: float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
    score = risk(payment)
    drop = {f: score - risk({**payment, f: bundle["typical"][f]}) for f in FEATURES}
    why = [REASONS[f] for f in sorted(drop, key=drop.get, reverse=True)[:3] if drop[f] > .02]
    t = bundle["threshold"]
    if score <= t:
        action = "ALLOW"
    elif score < max(.8, t):
        action = "ASK: Is anyone telling you to make this payment?"
    else:
        action = "PAUSE 30 minutes and call someone you trust. Cyber fraud helpline: 1930"
    return score, action, why


if __name__ == "__main__":
    b = train(simulate())
    print("Validation PR-AUC:", {k: round(v, 3) for k, v in b["validation"].items()})
    print("Selected:", b["name"], "| threshold:", round(b["threshold"], 3))
    print("Test:", {k: round(v, 3) for k, v in b["report"].items()})
    print("Warn rate by type:", {k: round(v, 3) for k, v in b["warn_rate_by_kind"].items()})
    demo = dict(zip(FEATURES, [30, .9, 0, 3, 2.2, 1, 1, 0]))
    print(assess(b, demo))
