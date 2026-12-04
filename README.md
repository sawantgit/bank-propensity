# Term-Deposit Propensity Model

A propensity modeling script (`bank_propensity.py`) for the UCI Bank Marketing dataset (41,188 customer contacts). It ranks customers by likelihood of subscribing to a term deposit so marketing campaigns can prioritize the highest-converting deciles.

## What It Does

1. **Dataset Summary & Segment Analysis**
   - Loads `banking.csv` and reports total row count and overall subscription rate.
   - Prints top conversion segments (conversion `%` and count) across `job`, `contact`, `poutcome`, and `month`.
2. **Leakage-Free Preprocessing & Modeling**
   - Drops `duration` from the feature set because call duration is only known after a contact occurs.
   - Uses a stratified 75/25 train/test split (`random_state=42`) with a `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")` for categorical columns and `StandardScaler` for numeric columns).
   - Evaluates two models via 5-fold stratified cross-validation (`roc_auc`) and hold-out ROC AUC:
     - `LogisticRegression` (`max_iter=2000`, `class_weight="balanced"`)
     - `DecisionTreeClassifier` (`max_depth=5`, `min_samples_leaf=100`, `class_weight="balanced"`, `random_state=42`)
3. **Decile Lift & Business Drivers**
   - Selects the best model by hold-out ROC AUC and computes decile lift and cumulative subscriber capture `%` (including top 20% capture).
   - Outputs the top 5 positive and top 5 negative coefficients from the Logistic Regression model.

## Requirements

- Python 3
- `pandas`
- `numpy`
- `scikit-learn`
- `banking.csv` in the same folder as `bank_propensity.py`

## Usage

```bash
python bank_propensity.py
```
