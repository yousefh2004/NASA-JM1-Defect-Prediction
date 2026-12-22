# NASA JM1 Software Defect Prediction

Data Mining & Machine Learning semester project, An-Najah National University.

**Decision supported:** which modules of a C code base should be prioritised for code
review and extra testing, using static code metrics only. A missed defective module is
assumed to cost five times as much as an unnecessary review.

## Result

| Final model | Test ROC-AUC | Recall | Precision | Modules flagged | Error cost (5·FN + 1·FP) |
|---|---:|---:|---:|---:|---:|
| Tuned Random Forest, 15 features, threshold 0.362 | 0.712 (95% CI 0.684–0.741) | 77% | 27% | 56% | 1,380 |
| Flag every module | 0.500 | 100% | 19% | 100% | 1,756 |
| Flag no module | 0.500 | 0% | — | 0% | 2,105 |

## Dataset
NASA Metrics Data Program JM1 (PROMISE repository): 10,885 modules of a real-time ground
system written in C, 21 static code metrics, 19.35% defective. The original file is
`data/jm1.arff`; definitions and data-quality checks are in `docs/data_dictionary.md`.

## Repository
| Path | Content |
|---|---|
| `data/` | original dataset |
| `docs/data_dictionary.md` | feature definitions, ranges, missing values, data-quality findings |
| `src/` | data loading, preprocessing, KNN from scratch, experiments |
| `results/tables/`, `results/figures/` | outputs of every experiment |
| `reports/technical_report.md` | technical report |
| `reports/experiment_log.md` | experiment log, including unsuccessful trials |
| `app.py` | Streamlit decision-support application |

## Source code (`src/`)
| Group | Files | Role |
|---|---|---|
| Shared modules | `load_data.py`, `preprocess_data.py`, `features.py`, `models.py`, `tuned_models.py` | loading, group-aware split, pipelines, classifiers, tuned models |
| KNN from scratch | `knn_scratch.py`, `verify_knn.py`, `trace_knn.py` | implementation, check against scikit-learn, step-by-step trace |
| Data analysis | `inspect_data.py`, `visualize_data.py`, `analyze_correlation.py`, `analyze_outliers.py`, `analyze_split_overlap.py`, `compare_group_split.py`, `build_data_dictionary.py` | data checks, figures, duplicate leakage, data dictionary |
| Experiments | `exp0_default_models.py` … `exp5_robustness.py`, `leakage_check.py` | Experiments 0–5 and the leakage measurement |

## Setup
Python 3.12. From the repository root:

```bash
python -m venv .venv
```

Activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere),
then:

```bash
pip install -r requirements.txt
```

## Reproduce the results
Run from the repository root, in this order (later scripts read earlier outputs):

```bash
python -m src.build_data_dictionary
python -m src.verify_knn
python -m src.trace_knn
python -m src.exp0_default_models
python -m src.exp1_scaling
python -m src.exp2_feature_selection
python -m src.exp3_validation_curves
python -m src.exp3b_tuning
python -m src.exp4a_threshold
python -m src.exp4b_final_test
python -m src.exp5_robustness
python -m src.leakage_check
```

All randomness uses seed 42. `exp3b_tuning` takes about 2.5 minutes on a 20-core desktop
and about 20 minutes on a laptop; every other script finishes in under two minutes.

## Run the application
```bash
python -m streamlit run app.py
```

The app loads `models/final_model.joblib` (created by `exp4b_final_test`) or trains the
model on first start. It shows a risk score, the decision threshold, how often training
modules with a similar score were actually defective, warnings for unusual inputs, and
the model's limitations. The score is a ranking score, not a probability.

## Team
- Yousef Yaser Hajeer
- Ahmad Al-Jabi