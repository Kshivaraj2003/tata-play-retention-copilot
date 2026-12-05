"""part_a_clean.py -- Part A: audit the raw tables, clean them, save data/clean/*.csv."""
import os
import pandas as pd

raw_s = pd.read_csv("data/raw/subscribers.csv")
raw_r = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# ---------- Task 2: audit ----------
for name, d in [("subscribers", raw_s), ("recharges", raw_r)]:
    print(f"\n=== AUDIT {name}: shape {d.shape}")
    print(d.dtypes.to_string())
    miss = pd.DataFrame({"missing": d.isna().sum(), "pct": (d.isna().mean() * 100).round(2)})
    print(miss.to_string())

print("\nsubscribers: exact duplicate rows", raw_s.duplicated().sum(),
      "| distinct subscriber_id", raw_s["subscriber_id"].nunique())
age_num = pd.to_numeric(raw_s["age"], errors="coerce")
print("age outside 10-100:", int(((age_num < 10) | (age_num > 100)).sum()))
print("distinct raw auto_renew:", raw_s["auto_renew"].nunique(), "| city:", raw_s["city"].nunique())
print("recharges: exact duplicate rows", raw_r.duplicated().sum(),
      "| distinct recharge_id", raw_r["recharge_id"].nunique())
amt_raw = pd.to_numeric(raw_r["amount_inr"], errors="coerce")
print("amount_inr not plain numbers:", int(amt_raw.isna().sum()),
      "| distinct raw status:", raw_r["status"].nunique())
print("recharge rows with unknown subscriber_id:",
      int((~raw_r["subscriber_id"].isin(raw_s["subscriber_id"])).sum()))

# ---------- Task 3: clean subscribers ----------
s = raw_s.drop_duplicates().copy()
print("\nsubscribers after dedupe:", len(s))

CITY = {"bangalore": "Bengaluru", "bengaluru": "Bengaluru", "bombay": "Mumbai",
        "mumbai": "Mumbai", "madras": "Chennai", "chennai": "Chennai",
        "calcutta": "Kolkata", "kolkata": "Kolkata", "new delhi": "Delhi",
        "delhi": "Delhi", "hyd": "Hyderabad", "hyderabad": "Hyderabad", "pune": "Pune"}
city_key = s["city"].astype(str).str.strip().str.lower()
s["city"] = city_key.map(CITY)
print("unmapped cities:", int(s["city"].isna().sum()))
print(s["city"].value_counts().to_string())

print("raw auto_renew spellings:", sorted(raw_s["auto_renew"].dropna().astype(str).unique()))
YES = {"yes", "y", "true", "1", "on", "enabled"}
NO = {"no", "n", "false", "0", "off", "disabled"}
ar = s["auto_renew"].astype(str).str.strip().str.lower()
s["auto_renew"] = ar.map(lambda v: "Yes" if v in YES else ("No" if v in NO else None))
print("unmapped auto_renew:", int(s["auto_renew"].isna().sum()))
print(s["auto_renew"].value_counts().to_string())

s["age"] = pd.to_numeric(s["age"], errors="coerce")
s.loc[(s["age"] < 10) | (s["age"] > 100), "age"] = float("nan")
print("missing age:", int(s["age"].isna().sum()),
      "| missing payment_mode:", int(s["payment_mode"].isna().sum()),
      "| churned:", int(pd.to_numeric(s["churned"]).sum()),
      f"({pd.to_numeric(s['churned']).mean():.2%})")

# ---------- Task 4: clean recharges ----------
r = raw_r.drop_duplicates().copy()
print("\nrecharges after dedupe:", len(r))
r = r[r["subscriber_id"].isin(s["subscriber_id"])].copy()
print("recharges after removing unknown subscribers:", len(r))
r["status"] = r["status"].astype(str).str.strip().str.lower()
r["amount_inr"] = pd.to_numeric(r["amount_inr"], errors="coerce")
bad = r["amount_inr"].isna()
monthly = s.set_index("subscriber_id")["monthly_recharge_inr"]
r.loc[bad, "amount_inr"] = r.loc[bad, "subscriber_id"].map(monthly)
print("amounts rebuilt:", int(bad.sum()))
r["recharge_date"] = pd.to_datetime(r["recharge_date"], errors="coerce")
print("unparsed dates:", int(r["recharge_date"].isna().sum()))
print(r["status"].value_counts().to_string())
print("total successful amount:", round(r.loc[r["status"] == "success", "amount_inr"].sum()))

os.makedirs("data/clean", exist_ok=True)
s.to_csv("data/clean/subscribers.csv", index=False)
r.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)
print("\nsaved data/clean/subscribers.csv, recharges.csv, plans.csv")