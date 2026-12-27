"""PauseUPI terminal version: needs only numpy and pandas."""
import numpy as np
import pandas as pd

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


def prep(df):
    x = np.array(df[FEATURES], dtype=float)
    for i in (0, 2, 3, 4):              # squash large values
        x[:, i] = np.log1p(x[:, i])
    return x


def train(df):
    """Logistic regression written with NumPy."""
    cut = int(len(df) * .8)
    x, y = prep(df), df.scam.to_numpy()
    mean, std = x[:cut].mean(0), x[:cut].std(0)
    z = np.c_[np.ones(len(x)), (x - mean) / std]
    w = np.zeros(z.shape[1])
    for _ in range(3000):
        p = 1 / (1 + np.exp(-z[:cut] @ w))
        w -= .5 * z[:cut].T @ (p - y[:cut]) / cut
    p = 1 / (1 + np.exp(-z @ w))
    threshold = np.quantile(p[:cut][y[:cut] == 0], .98)
    warn, truth = p[cut:] > threshold, y[cut:] == 1
    print(f"Scams caught:            {warn[truth].mean():.1%}")
    print(f"Warnings that were scam: {truth[warn].mean():.1%}")
    print(f"Genuine wrongly warned:  {warn[~truth].mean():.1%}")
    return w, mean, std, threshold


def check(model, values):
    w, mean, std, threshold = model
    z = (prep(pd.DataFrame([values], columns=FEATURES))[0] - mean) / std
    score = 1 / (1 + np.exp(-(w[0] + z @ w[1:])))
    print(f"\nRisk score: {score:.0%}")
    if score <= threshold:
        print("ALLOW")
        return
    print("WARNING: Is anyone telling you to pay? Stop and call someone you trust. Helpline: 1930")
    for i in np.argsort(z * w[1:])[::-1][:3]:
        if z[i] * w[i + 1] > 0:
            print(" -", REASONS[FEATURES[i]])


def ask(question):
    while True:
        try:
            return float(input(question + ": "))
        except ValueError:
            print("Please type a number.")


if __name__ == "__main__":
    model = train(simulate())
    questions = ["Amount compared with usual (1 = normal)", "Share of balance sent (0 to 1)",
                 "Days since payee was added", "Earlier payments to this payee today",
                 "Times bigger than last payment to them (1 = same)", "FD broken today? (1 yes, 0 no)",
                 "On a call? (1 yes, 0 no)", "Late at night? (1 yes, 0 no)"]
    while True:
        print("\n--- Check a payment (Ctrl+C to exit) ---")
        check(model, [ask(q) for q in questions])
