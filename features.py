import pandas as pd

AS_OF = pd.Timestamp("2026-03-31")
WINDOW_START = AS_OF - pd.DateOffset(months=6)
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAK = ["next_cycle_recharge_inr", "closure_request_logged"]


def recharge_features(recharges):
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[(r["recharge_date"] > WINDOW_START) & (r["recharge_date"] <= AS_OF)]
    g = r.groupby("subscriber_id")
    return pd.DataFrame({
        "n_success_6m": g["status"].apply(lambda x: (x == "success").sum()),
        "n_failed_6m": g["status"].apply(lambda x: (x == "failed").sum()),
        "recency_days": (AS_OF - g["recharge_date"].max()).dt.days,
    }).reset_index()


def build_features(subscribers, recharges):
    f = subscribers.merge(recharge_features(recharges), on="subscriber_id", how="left")
    f[["n_success_6m", "n_failed_6m"]] = f[["n_success_6m", "n_failed_6m"]].fillna(0)
    return f


def model_matrix(f):
    return f.drop(columns=["subscriber_id", "churned"] + LEAK, errors="ignore")