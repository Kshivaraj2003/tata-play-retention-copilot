import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

s = pd.read_csv("data/clean/subscribers_clean.csv")
risk = pd.read_csv("data/clean/risk_scores.csv")
s = s.merge(risk[["subscriber_id", "risk_score", "risk_band"]], on="subscriber_id")

cols = ["tenure_months", "monthly_recharge_inr", "hours_watched_per_week",
        "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
        "add_on_count"]
Z = StandardScaler().fit_transform(s[cols])
s["segment"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Z)

print(s["segment"].value_counts())
print(s.groupby("segment")[cols + ["risk_score", "churned"]].mean().round(2).T)
names = {0: "Budget low-engagement", 1: "Premium power viewers",
         2: "New subscribers", 3: "Established mid-tier viewers"}
s["segment_name"] = s["segment"].map(names)
s["revenue_at_risk"] = s["monthly_recharge_inr"] * s["risk_score"]

print(round(s["revenue_at_risk"].sum()), s["monthly_recharge_inr"].sum())
print(s.groupby("segment_name").agg(
    subs=("subscriber_id", "count"),
    revenue=("monthly_recharge_inr", "sum"),
    at_risk=("revenue_at_risk", "sum"),
    churn=("churned", "mean")).round(2))

print(open("data/policies/retention_offers_policy.txt", encoding="utf-8").read())
r = pd.read_csv("data/clean/recharges_clean.csv")
failed = r[r["status"] == "failed"].groupby("subscriber_id").size()
s["n_failed"] = s["subscriber_id"].map(failed).fillna(0).astype(int)

closure = s["closure_request_logged"].str.lower() == "yes"
eligible = (s["risk_band"] == "High") | closure

def offer(row):
    if row["n_failed"] >= 3:
        return "Auto-renew setup call + 7-day grace extension"
    if row["tenure_months"] >= 12:
        return "15% loyalty discount on next 3 recharges"
    return "Free add-on pack for 2 months"

s["offer"] = None
s.loc[eligible, "offer"] = s[eligible].apply(offer, axis=1)
s.to_csv("data/clean/segments.csv", index=False)

call = s[s["offer"].notna()].sort_values("revenue_at_risk", ascending=False)
cols = ["subscriber_id", "segment_name", "risk_score",
        "monthly_recharge_inr", "revenue_at_risk", "offer"]
call[cols].head(50).to_csv("data/clean/priority_call_list.csv", index=False)

print(s["offer"].value_counts(dropna=False))
print(call[cols].head(5))