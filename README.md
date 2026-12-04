# Term-Deposit Propensity Model

An end-to-end customer propensity modeling project built on the **UCI Bank Marketing** dataset (41,188 customer contacts). The pipeline ranks prospects by likelihood of subscribing to a bank term deposit so outbound campaigns can focus budget and agent capacity on the highest-converting deciles.

## Highlights & Verified Results

Running `python bank_propensity.py` on the 41,188-row dataset (11.3% overall subscription rate, 75/25 stratified split):

- **Top-decile targeting:** `4.542x` lift over random calling (`51.2%` subscription rate vs. `11.3%` baseline).
- **Top-20% efficiency:** Deciles 1–2 capture **`64.8%`** of all term-deposit subscribers on the hold-out set.
- **Leakage-free evaluation:** Excludes `duration` (call length, known only after a call finishes) so predictions reflect information available *before* contacting a customer.

### Model Comparison

| Model | 5-Fold CV ROC AUC | Hold-out ROC AUC | Hold-out PR AUC |
| --- | ---: | ---: | ---: |
| **Logistic Regression** (`class_weight="balanced"`) | **0.788** | **0.805** | **0.463** |
| Decision Tree (`max_depth=5`, `min_samples_leaf=100`) | 0.778 | 0.797 | 0.436 |

### Decile Lift & Cumulative Subscriber Capture (Hold-out Set)

![Decile Lift and Cumulative Subscriber Capture](outputs/decile_lift.png)

| Decile | Subscribers (`sum`) | Conversion Rate (`mean`) | Contacts (`size`) | Lift vs. Baseline | Cumulative Capture (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 527 | 51.2% | 1,030 | 4.542x | 45.4% |
| 2 | 225 | 21.8% | 1,030 | 1.939x | 64.8% |
| 3 | 97 | 9.4% | 1,029 | 0.837x | 73.2% |
| 4 | 52 | 5.0% | 1,030 | 0.448x | 77.7% |
| 5 | 58 | 5.6% | 1,030 | 0.500x | 82.7% |
| 6 | 53 | 5.2% | 1,029 | 0.457x | 87.2% |
| 7 | 46 | 4.5% | 1,030 | 0.396x | 91.2% |
| 8 | 44 | 4.3% | 1,029 | 0.380x | 95.0% |
| 9 | 32 | 3.1% | 1,030 | 0.276x | 97.8% |
| 10 | 26 | 2.5% | 1,030 | 0.224x | 100.0% |

### Segment & Driver Insights

- **Top conversion segments:**
  - Previous campaign outcome (`poutcome`): `success` (`65.1%`, n=1,373) vs. `failure` (`14.2%`, n=4,252) and `nonexistent` (`8.8%`, n=35,563)
  - Contact channel (`contact`): `cellular` (`14.7%`, n=26,144) vs. `telephone` (`5.2%`, n=15,044)
  - Job segment (`job`): `student` (`31.4%`, n=875), `retired` (`25.2%`, n=1,720)
  - Contact month (`month`): `mar` (`50.5%`), `dec` (`48.9%`), `sep` (`44.9%`), `oct` (`43.9%`)
- **Logistic Regression standardized drivers:**
  - **Top positive:** `month_mar` (`+1.28`), `cons.price.idx` (`+1.04`), `euribor3m` (`+0.54`), `month_aug` (`+0.45`), `month_dec` (`+0.42`)
  - **Top negative:** `emp.var.rate` (`-2.19`), `month_jun` (`-0.77`), `month_may` (`-0.65`), `month_nov` (`-0.58`), `contact_telephone` (`-0.31`)

## Dataset

The prepared dataset is included at [`data/banking.csv`](data/banking.csv) (41,188 rows, 21 columns) and generated from the official UCI Bank Marketing archive (`bank-additional/bank-additional-full.csv`). See [`data/README.md`](data/README.md) for the complete feature dictionary and preprocessing details.

## Project Structure

```text
bank-propensity/
├── bank_propensity.py            # Main entrypoint script
├── pyproject.toml                # Package metadata & pytest configuration
├── requirements.txt              # Python dependencies
├── data/
│   ├── banking.csv               # Prepared UCI Bank Marketing dataset (41,188 rows)
│   └── README.md                 # Feature dictionary & dataset provenance
├── scripts/
│   └── download_data.py          # Reproducible UCI dataset downloader/formatter
├── src/
│   └── bank_propensity/
│       ├── __init__.py
│       ├── config.py             # Pipeline defaults & constants
│       ├── data.py               # Loading, validation, leakage removal, segment summaries
│       ├── modeling.py           # Preprocessing, CV, model training, driver extraction
│       ├── evaluation.py         # Decile lift, cumulative capture, charts & JSON export
│       └── cli.py                # CLI runner & argument parser
├── outputs/
│   ├── decile_lift.csv           # Hold-out decile lift table
│   ├── decile_lift.png           # Decile lift & cumulative gains chart
│   └── metrics.json              # Machine-readable evaluation summary
└── tests/
    └── test_propensity.py        # Unit tests for leakage, lift, segments, and models
```

## Quickstart

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Optional) Re-download the dataset from UCI

`data/banking.csv` is already included in the repository. To regenerate it directly from the UCI Machine Learning Repository:

```bash
python scripts/download_data.py
```

### 3. Run the propensity pipeline

```bash
python bank_propensity.py
```

Optional CLI flags:

```bash
python bank_propensity.py --data data/banking.csv --output-dir outputs --save-model
```

- `--data`: Custom path to `banking.csv` (defaults to `data/banking.csv` or `./banking.csv`)
- `--output-dir`: Directory for `metrics.json`, `decile_lift.csv`, and `decile_lift.png`
- `--no-plots`: Skip PNG chart generation
- `--save-model`: Serialize the best fitted pipeline to `outputs/best_model.pkl`

### 4. Run tests

```bash
pytest -v
```

## Citation

> S. Moro, P. Cortez, and P. Rita. *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, Elsevier, 62:22–31, June 2014. UCI Machine Learning Repository (Bank Marketing Dataset, ID 222).
