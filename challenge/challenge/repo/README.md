# HCT Survival — event-free survival risk model

Risk model for hematopoietic stem cell transplant (HCT) outcomes. Predicts a
per-patient **event-free survival risk score** from the donor/recipient features in
`data/`. Higher score = higher risk = shorter expected event-free survival.

The approach is a two-branch blend (this is what finally moved the CV for us):

- a **CatBoost classifier** for `efs` (event vs. censored), and
- a **LightGBM regressor** on a within-group normalized rank of `efs_time`,

merged with a small parametric function whose params are tuned with Optuna against
the stratified C-index (mean per race group minus its std).

## Layout

```
data/            train.csv + data_dictionary.csv
src/
  config.py      paths, folds, seeds
  features.py    one-hot + categorical/numeric feature build
  metrics.py     fast (numba) stratified C-index
  models/
    catboost_cls.py   classifier branch
    lgbm_reg.py       regressor branch
    merge.py          blend + optuna tuning
train.py         build the whole bundle into models/
predict.py       load the bundle, score new rows (predict_frame)
models/          the trained bundle (shipped)
experiments/     dead ends, kept for reference
notebooks/       eda
```

## Train

```
pip install -r requirements.txt
python train.py
```

Smoke test (trims estimators + optuna trials, runs in ~a minute):

```
FAST_TRAIN=1 python train.py
```

## Predict

```python
import pandas as pd
from predict import predict_frame

df = pd.read_csv("data/train.csv").head(100)   # any frame with the train columns
scores = predict_frame(df)                       # np.ndarray, one score per row
```

`predict_frame` is per-row: a row's score does not depend on the other rows in the
batch, so it's safe to call on one row or ten thousand.

## Notes

- Best CV we got was around the high 0.67s stratified (~0.70 on the harder split).
- The regressor drops a handful of `*_trans2cat` columns it refused to treat as
  categories — see `config.LGB_DROP_COLS`. Don't re-add them without re-checking CV.
