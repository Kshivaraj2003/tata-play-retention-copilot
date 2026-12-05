import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from features import build_features, model_matrix, CAT

s = pd.read_csv("data/clean/subscribers_clean.csv")
r = pd.read_csv("data/clean/recharges_clean.csv")
s = build_features(s, r)

y = s["churned"]
X = model_matrix(s)
cat = CAT
num = [c for c in X.columns if c not in cat]

pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])
model = Pipeline([
    ("pre", pre),
    ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
model.fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
print("AUC:", round(roc_auc_score(y_te, p), 3))

# Part C input: out-of-fold scores for all subscribers
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
s["risk_score"] = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
s["risk_band"] = pd.cut(s["risk_score"], [-0.01, 0.15, 0.30, 1.0], labels=["Low", "Medium", "High"])
print(s.groupby("risk_band", observed=True)["churned"].agg(["count", "mean"]))
s[["subscriber_id", "risk_score", "risk_band", "churned"]].to_csv("data/clean/risk_scores.csv", index=False)

# Saved model = the one trained on the training split only
os.makedirs("outputs", exist_ok=True)
joblib.dump(model, "outputs/churn_model.joblib")

# Retention priority list: top 15 test-set subscribers by probability
te = s.loc[X_te.index, ["subscriber_id"]].copy()
te["churn_probability"] = p
te.sort_values("churn_probability", ascending=False).head(15).to_csv(
    "outputs/retention_priority.csv", index=False)
print("saved model and 15-row priority list")