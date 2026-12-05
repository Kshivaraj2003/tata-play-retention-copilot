import pandas as pd
df = pd.read_csv("data//raw//recharges.csv")
print(df.shape)
print(df.head())
print(df.info())
print(df.duplicated().sum())
print(df[df.duplicated()].head())
df = df.drop_duplicates()
print(df.shape)
df["amount_inr"] = df["amount_inr"].str.replace("INR", "", regex=False)
df["amount_inr"] = pd.to_numeric(df["amount_inr"], errors="coerce")
print(df["amount_inr"].isnull().sum())
print(df[df["amount_inr"].isnull()].head())
print(df["status"].value_counts())
df["status"] = df["status"].str.lower()
print(df["status"].value_counts())
print(df[df["amount_inr"].isna()]["status"].value_counts())
print(df["amount_inr"].describe())
print(df["amount_inr"].value_counts().head(10))

raw = pd.read_csv("data//raw//recharges.csv", dtype=str)
bad=raw[pd.to_numeric(raw["amount_inr"], errors="coerce").isna()]
print(bad["amount_inr"].value_counts(dropna=False).head(20))

#check date format
print(df["recharge_date"].str.len().value_counts())
print(df[df["recharge_date"].str.len() !=10].head())
d=pd.to_datetime(df["recharge_date"], errors="coerce")
print(d.isna().sum(),d.min(),d.max())
#check subscriber id format
ok = df["subscriber_id"].str.match(r"^TP\d{5}$")
print(ok.sum(), (~ok). sum())
print(df[~ok]["subscriber_id"].head(10))

#check subsciber ids exist in subsciber file
subs = pd.read_csv("data//raw//subscribers.csv")
missing = ~df["subscriber_id"].isin(subs["subscriber_id"])
print(missing.sum())
print(df[missing]["subscriber_id"].head(10))

#explore subscribers
s = pd.read_csv("data//raw//subscribers.csv", dtype=str)
print(s.shape)
print(s.head())
print(s.duplicated().sum())
print(s.duplicated("subscriber_id").sum())
print(s.isna().sum())

#check subscriber values
s = s.drop_duplicates()
print(s.shape)
print(s["city"].value_counts())
print(s["payment_mode"].value_counts(dropna=False))
print(s["auto_renew"].value_counts(dropna=False))
print(s["age"].astype(float).describe())

#explore tickets
t = pd.read_csv("data//raw//tickets.csv", dtype=str)
print(t.shape)
print(t.head())
print(t.columns.tolist())
print(t.isna().sum())
print(t.duplicated().sum())
#check tickets
t["text_len"] = t["text"].str.strip().str.len()
print(t["text_len"].describe())
print(t[t["text_len"]<15][["ticket_id","text"]])
print(t["true_category"].value_counts())
print((~t["subscriber_id"].isin(s["subscriber_id"])).sum())
# explore policies
import glob
for f in sorted(glob.glob("data/policies/*")):
    txt = open(f, encoding="utf-8").read()
    print(f, len(txt), "chars,", len(txt.split("\n\n")), "paragraphs")
    print(txt[:300])
    print("-----")