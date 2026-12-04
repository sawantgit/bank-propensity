# Bank Marketing Dataset (`banking.csv`)

This directory stores the prepared dataset derived from the **UCI Machine Learning Repository — Bank Marketing** dataset (`bank-additional-full.csv`).

- **Source:** [UCI Bank Marketing Dataset (ID 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Archive used:** `bank-additional.zip` (`bank-additional/bank-additional-full.csv`)
- **Rows:** 41,188 customer contact records (May 2008 – November 2010)
- **Columns:** 20 input features + 1 binary target (`y`)
- **Preparation applied by `scripts/download_data.py`:**
  - Converted delimiter from `;` to `,`
  - Mapped target `y` from `"yes"` / `"no"` to `1` / `0`

To re-download and regenerate `data/banking.csv` from UCI:

```bash
python scripts/download_data.py
```

## Feature Dictionary

### Bank Client Data
| Column | Type | Description |
| --- | --- | --- |
| `age` | numeric | Client age in years |
| `job` | categorical | Job type (`admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician`, `unemployed`, `unknown`) |
| `marital` | categorical | Marital status (`divorced`, `married`, `single`, `unknown`) |
| `education` | categorical | Education level (`basic.4y`, `basic.6y`, `basic.9y`, `high.school`, `illiterate`, `professional.course`, `university.degree`, `unknown`) |
| `default` | categorical | Has credit in default? (`no`, `yes`, `unknown`) |
| `housing` | categorical | Has housing loan? (`no`, `yes`, `unknown`) |
| `loan` | categorical | Has personal loan? (`no`, `yes`, `unknown`) |

### Last Contact of Current Campaign
| Column | Type | Description |
| --- | --- | --- |
| `contact` | categorical | Communication type (`cellular`, `telephone`) |
| `month` | categorical | Last contact month (`jan` – `dec`) |
| `day_of_week` | categorical | Last contact day of week (`mon` – `fri`) |
| `duration` | numeric | Last contact duration in seconds (**excluded from model features** to prevent target leakage, since call duration is only known after the call ends) |

### Other Campaign Attributes
| Column | Type | Description |
| --- | --- | --- |
| `campaign` | numeric | Number of contacts performed during this campaign for this client |
| `pdays` | numeric | Days since client was last contacted from a previous campaign (`999` means not previously contacted) |
| `previous` | numeric | Number of contacts performed before this campaign |
| `poutcome` | categorical | Outcome of previous marketing campaign (`failure`, `nonexistent`, `success`) |

### Social & Economic Context Indicators
| Column | Type | Description |
| --- | --- | --- |
| `emp.var.rate` | numeric | Employment variation rate (quarterly indicator) |
| `cons.price.idx` | numeric | Consumer price index (monthly indicator) |
| `cons.conf.idx` | numeric | Consumer confidence index (monthly indicator) |
| `euribor3m` | numeric | Euribor 3-month rate (daily indicator) |
| `nr.employed` | numeric | Number of employees (quarterly indicator) |

### Target Variable
| Column | Type | Description |
| --- | --- | --- |
| `y` | binary (`0`/`1`) | Whether the client subscribed to a term deposit (`1` = yes, `0` = no) |
