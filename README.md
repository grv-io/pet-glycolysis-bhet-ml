# Predicting BHET Yield in Catalytic Glycolysis of Waste PET

Course project for **AI-ML in Chemical Engineering** (Department of Chemical Engineering, MNIT Jaipur).

Waste PET can be broken down with ethylene glycol (**glycolysis**) into the monomer **BHET**. How much BHET you get
depends on the catalyst and on the reaction conditions. We built a dataset of glycolysis runs from the published
literature and trained machine-learning models that take

- the **catalyst** (what it is made of: metal descriptors such as electronegativity and ionic radius, catalyst class,
  support, BET area, calcination temperature, ...) and
- the **conditions** (temperature, time, EG:PET ratio, catalyst loading)

and predict the **BHET yield**, including for a catalyst the model has never seen. The models are then applied to a
**ZnO-MgO** mixed-oxide catalyst prepared in the laboratory.

## Repository layout

| Folder | What is inside |
|---|---|
| `data/papers.csv` | the 70 literature sources (title, DOI, type, access, rows contributed) |
| `data/extraction/` | one JSON file per paper: extracted runs (`raw/`), the same runs after an independent second check against the source (`verified/`), and catalyst characterization (`catalyst_properties/`) |
| `data/processed/pet_glycolysis_dataset.csv` | the merged dataset, 922 runs, every row with its source table/figure and DOI |
| `src/` | `merge_dataset.py`, `apply_props.py` (build the CSV), `clean.py` (cleaning rules), `features.py` (feature engineering), `common.py` (shared helpers) |
| `notebooks/` | the four analysis notebooks (sources in `notebooks/_src/`) |
| `figures/`, `results/` | all figures (fig01-fig34) and result tables written by the notebooks |
| `report/` | project report and viva-preparation PDFs, with their build files |
| `docs/` | literature table, ZnO-MgO laboratory manuals, list of papers whose full text we could not access |
| `scripts/`, `experiments_log/` | earlier exploratory scripts and their outputs |

Full texts and PDFs of the papers are copyrighted and are not stored here; use the DOIs in `data/papers.csv`.

## Methods covered (syllabus mapping)

| Topic | Notebook |
|---|---|
| Dataset construction, cleaning, missing values, EDA | `01_dataset_and_eda` |
| Multiple linear regression (normal equation), gradient descent from scratch, Ridge and Lasso | `02_regression` |
| KNN, decision tree, random forest, SVR, XGBoost regression | `02_regression` |
| Logistic regression, KNN, Naive Bayes, SVM, decision tree, random forest (high-yield classification) | `03_classification` |
| Neural networks with TensorFlow/Keras, physics-informed kinetic-hybrid network, SHAP, lab-calibrated model | `04_neural_networks_and_application` |
| Application: predicted yield map for the ZnO-MgO catalyst | `04_neural_networks_and_application` |

## Data

- 70 sources (60 research papers, 9 reviews, 1 open high-throughput dataset); 922 runs extracted.
- Every value was checked a second time against the paper: 563 confirmed, 282 corrected, 34 added, 43 not verifiable.
- Cleaning (missing time, recycle runs, duplicates, missing yield or temperature) leaves **606 usable runs**.
- Main modelling subset, solid **metal-based heterogeneous catalysts** (the family ZnO-MgO belongs to):
  **268 runs, 32 papers, 86 catalysts**.

## Validation

Two schemes are reported for every model:

- **random 5-fold**: rows of the same catalyst can be in training and test (optimistic);
- **unseen catalyst** (GroupKFold by catalyst): the test catalyst never appears in training. This is the honest test
  for "how will a new catalyst behave?".

## Main results

**Regression of BHET yield (R² / MAE in % points)**

| Model | Random split | Unseen catalyst |
|---|---|---|
| Mean baseline | -0.006 / 23.9 | -0.013 / 23.9 |
| Linear regression (normal equation) | 0.147 / 19.9 | -1.248 / 33.7 |
| Lasso | 0.120 / 21.6 | 0.061 / 22.2 |
| KNN | 0.322 / 17.9 | 0.184 / 20.6 |
| Decision tree | 0.235 / 19.3 | 0.031 / 22.1 |
| **Random forest** | **0.451 / 15.6** | **0.194 / 19.1** |
| SVR (RBF) | 0.320 / 17.9 | 0.100 / 20.0 |
| XGBoost | 0.425 / 16.5 | 0.080 / 20.7 |
| Keras ANN (L2 + dropout + early stopping) | 0.258 / 19.2 | -0.564 / 26.8 |
| Lab-calibrated XGBoost (new catalyst, known lab) | - | 0.482 / 15.4 |

**Classification, high yield (≥ 80 %), unseen catalyst**: best SVM (RBF), F1 0.617, ROC-AUC 0.764;
random forest F1 0.609, AUC 0.734; logistic regression F1 0.538, AUC 0.681.

**What drives the yield (SHAP)**: EG:PET ratio, reaction time, catalyst loading and temperature, then calcination
temperature, Zn content, metal ionic radius and BET area.

**ZnO-MgO (180 °C, EG:PET 6, 4 wt %)**: predicted 69 % BHET after 2 h (10-90 % band 58-82 %), about 80 % at
EG:PET 8 or 197 °C.

**Key findings**

- A random split makes every model look much better than it is (random forest R² 0.45 → 0.19 for unseen catalysts).
- Lab-to-lab differences and missing catalyst characterization (BET missing in 62 % of runs, acid/base sites in 93 %)
  limit how well a new catalyst can be predicted from the literature alone.
- Knowing the laboratory (one or two reference runs) is what helps most; the model is a screening tool, not a
  replacement for experiments.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
python run_all.py                # rebuild the dataset CSV and run the four notebooks
```

`python run_all.py --skip-data` runs only the notebooks. The notebooks run in roughly 15 minutes on a laptop CPU.
