import os
import pandas as pd

#load raw files
df = pd.read_csv("data//raw//recharges.csv", dtype=str)
subs=pd.read_csv("data//raw//subscribers.csv", dtype=str)

#1.drop exact duplicate rows
df = df.drop_duplicates()
#2.strip "INR" from amount and convert to number
df["amount_inr"] = df["amount_inr"].str.replace("INR","",regex=False)
df["amount_inr"] = pd.to_numeric(df["amount_inr"], errors="coerce")
#3.make status lowercase
df["status"] = df["status"].str.lower()
#4.drop rows whose subscriber_id is not in the subscriber file
df = df[df["subscriber_id"].isin(subs["subscriber_id"])]
#5.conver dates
df["recharge_date"]=pd.to_datetime(df["recharge_date"])

#save
os.makedirs("data//clean", exist_ok=True)
df.to_csv("data//clean//recharges_clean.csv", index=False)

print(df.shape)
print(df["amount_inr"].isna().sum())
print(df["status"].value_counts())

# ---- clean subscribers ----
s = pd.read_csv("data/raw/subscribers.csv", dtype=str)
s = s.drop_duplicates()

city_map = {
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "delhi": "Delhi", "new delhi": "Delhi",
    "chennai": "Chennai", "madras": "Chennai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
}
s["city"] = s["city"].str.strip().str.lower().map(city_map)

s["auto_renew"] = (
    s["auto_renew"].str.strip().str.lower()
    .map({"yes": "Yes", "y": "Yes", "no": "No", "n": "No"})
)

s["payment_mode"] = s["payment_mode"].fillna("Unknown")

s["age"] = pd.to_numeric(s["age"], errors="coerce")
s.loc[(s["age"] < 18) | (s["age"] > 100), "age"] = None

s.to_csv("data/clean/subscribers_clean.csv", index=False)

print(s.shape)
print(s["city"].value_counts(dropna=False))
print(s["auto_renew"].value_counts(dropna=False))
print(s["age"].describe())
print(s["age"].isna().sum())
# ---- clean tickets ----
t = pd.read_csv("data/raw/tickets.csv", dtype=str)
t["text"] = t["text"].str.strip()
t["is_usable"] = t["text"].str.replace(".", "", regex=False).str.strip().str.len() > 0
t["true_category"] = t["true_category"].str.strip().str.lower()

t.to_csv("data/clean/tickets_clean.csv", index=False)

print(t.shape)
print(t["is_usable"].sum())
print(t["true_category"].value_counts())
# ---- chunk policy files ----
import glob, re

rows = []
for f in sorted(glob.glob("data/policies/*.txt")):
    name = os.path.basename(f).replace(".txt", "")
    txt = open(f, encoding="utf-8").read().strip()
    sentences = [x.strip() for x in re.split(r"(?<=\.)\s+", txt) if x.strip()]
    sentences = sentences[1:]  # skip first sentence which is usually a title
    for i, sent in enumerate(sentences, start=1):
        rows.append({"chunk_id": f"{name}_{i}", "source": name, "text": sent})

chunks = pd.DataFrame(rows)
chunks.to_csv("data/clean/policy_chunks.csv", index=False)

print(chunks.shape)
print(chunks["source"].value_counts())