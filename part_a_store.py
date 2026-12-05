"""part_a_store.py -- write the clean tables to SQLite and run the four queries."""
import sqlite3
import pandas as pd

s = pd.read_csv("data/clean/subscribers.csv")
r = pd.read_csv("data/clean/recharges.csv", parse_dates=["recharge_date"])
p = pd.read_csv("data/clean/plans.csv")
r["recharge_date"] = r["recharge_date"].dt.strftime("%Y-%m-%d")

con = sqlite3.connect("data/tataplay.db")
s.to_sql("subscribers", con, if_exists="replace", index=False)
r.to_sql("recharges", con, if_exists="replace", index=False)
p.to_sql("plans", con, if_exists="replace", index=False)

blocks = [b.strip() for b in open("sql/queries.sql", encoding="utf-8").read().split(";") if b.strip()]
results = [pd.read_sql_query(b, con) for b in blocks]

print("Q1\n", results[0].to_string(index=False))

q2 = results[1]
print("\nQ2: never successfully recharged:", len(q2), "| tenure_months = 0:", int((q2["tenure_months"] == 0).sum()))

q3 = results[2]
print("\nQ3: subscribers with RANK() = 1 per city:")
print(q3[q3["rnk"] == 1].groupby("city").size().to_string())
print("ROW_NUMBER() = 1 per city:", q3[q3["row_num"] == 1].groupby("city").size().unique().tolist())
print("Kolkata first four rows:\n", q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

q4 = results[3]
print("\nQ4:", len(q4), "rows, running total ends at", q4["running_total"].iloc[-1])
print(q4.to_string(index=False))

# confirm one Q1 row with pandas
m = (r[r["status"] == "success"].merge(s[["subscriber_id", "plan_id"]], on="subscriber_id")
       .merge(p, on="plan_id"))
chk = m[m["plan_name"] == "Premium"]["amount_inr"]
print("\npandas check, Premium:", round(chk.sum()), round(chk.mean(), 2),
      m[m["plan_name"] == "Premium"]["subscriber_id"].nunique())
con.close()