"""
Term-Deposit Propensity Model (UCI Bank Marketing dataset, 41,188 customer contacts)
Goal: rank customers by likelihood of subscribing so campaigns can target the best deciles.
Run:  python bank_propensity.py   (needs banking.csv in the same folder; pandas, scikit-learn)
"""
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

df = pd.read_csv("banking.csv")
print("Rows:", len(df), "| Overall subscription rate: %.1f%%" % (df.y.mean()*100))

# --- Segment analysis (conversion rate by business segment) ---
for col in ["job", "contact", "poutcome", "month"]:
    t = df.groupby(col).y.agg(["mean", "size"]).sort_values("mean", ascending=False)
    t["mean"] = (t["mean"]*100).round(1)
    print("\nConversion % by", col); print(t.head(4).to_string())

# --- Model: 'duration' is only known AFTER the call, so it is excluded (data leakage) ---
X = df.drop(columns=["y", "duration"]); y = df.y
cat = X.select_dtypes(exclude="number").columns.tolist(); num = [c for c in X.columns if c not in cat]
prep = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat), ("n", StandardScaler(), num)])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

models = {
 "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
 "Decision Tree (depth 5)": DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, class_weight="balanced", random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
res = {}
for name, m in models.items():
    pipe = Pipeline([("p", prep), ("m", m)])
    cvauc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
    pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]
    res[name] = (pipe, p)
    print("\n%s: 5-fold CV AUC %.3f | hold-out AUC %.3f" % (name, cvauc, roc_auc_score(yte, p)))

# --- Decile lift on the hold-out set (best model) ---
best = max(res, key=lambda k: roc_auc_score(yte, res[k][1]))
p = res[best][1]
d = pd.DataFrame({"y": yte.values, "p": p})
d["decile"] = pd.qcut(d.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
g = d.groupby("decile", observed=True).y.agg(["sum", "mean", "size"])
g["lift"] = g["mean"] / d.y.mean(); g["cum_capture_%"] = (g["sum"].cumsum()/d.y.sum()*100).round(1)
print("\nBest model:", best); print(g.round(3).to_string())
print("\nTop 20%% of customers capture %.1f%% of subscribers" % g["cum_capture_%"].iloc[1])

# --- Coefficients (business drivers) from logistic regression ---
lr = res["Logistic Regression"][0]
names = lr.named_steps["p"].get_feature_names_out()
coef = pd.Series(lr.named_steps["m"].coef_[0], index=names).sort_values()
print("\nTop positive drivers:\n", coef.tail(5).round(2).to_string())
print("\nTop negative drivers:\n", coef.head(5).round(2).to_string())
