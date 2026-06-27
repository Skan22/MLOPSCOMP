# preload.py - loaded ONCE when the worker process starts
import json, pickle, sys
import numpy as np
import pandas as pd
from pathlib import Path

# --- import DS code as-is ---
sys.path.insert(0, str(Path(__file__).parents[2] / "repo"))
from src import config
from src.features import feature_engineering
from src.models.catboost_cls import cat_cls_seconde_process
from src.models.lgbm_reg import lgb_reg_seconde_process

# ── load everything into module globals ──────────────────────────────────────

# 1. one-hot encoder
with open(config.MODEL_DIR / "one_hot_encoder.pkl", "rb") as f:
    _OHE = pickle.load(f)

# 2. catboost fold models + categories
with open(config.MODEL_DIR / "categories_cat_cls.pkl", "rb") as f:
    _CAT_CATEGORIES = pickle.load(f)
_CAT_MODELS = []
for i in range(config.N_FOLDS):
    with open(config.MODEL_DIR / f"catboost_cls_fold{i}.pkl", "rb") as f:
        _CAT_MODELS.append(pickle.load(f)["model"])

# 3. lightgbm fold models + categories
with open(config.MODEL_DIR / "categories_lgb_reg.pkl", "rb") as f:
    _LGB_CATEGORIES = pickle.load(f)
_LGB_MODELS = []
for i in range(config.N_FOLDS):
    with open(config.MODEL_DIR / f"lightgbm_reg_fold{i}.pkl", "rb") as f:
        _LGB_MODELS.append(pickle.load(f)["model"])

# 4. merge params + data dict
with open(config.MODEL_DIR / "merge_params.json") as f:
    _MERGE_PARAMS = json.load(f)

_DATA_DICT = pd.read_csv(config.DATA_DICT)

# ── patched inference functions (no disk I/O) ────────────────────────────────

def _cls_predict_fast(data):
    data, _ = cat_cls_seconde_process(data)
    for col in data["X"].columns:
        if data["X"][col].dtype == "category":
            data["X"][col] = data["X"][col].cat.set_categories(_CAT_CATEGORIES.get(col, data["X"][col].cat.categories))
    for col in data["X"].columns:
        s = data["X"][col]
        if s.dtype.name == "category" and s.isna().any():
            if "-1" not in s.cat.categories:
                s = s.cat.add_categories(["-1"])
            data["X"][col] = s.fillna("-1")
    output = np.zeros(len(data["X"]))
    for model in _CAT_MODELS:
        output += model.predict_proba(data["X"])[:, 1] / config.N_FOLDS
    return output

def _reg_predict_fast(data):
    data, _ = lgb_reg_seconde_process(data)
    for col in data["X"].columns:
        if data["X"][col].dtype == "category":
            data["X"][col] = data["X"][col].cat.set_categories(_LGB_CATEGORIES.get(col, data["X"][col].dtype.categories))
    data["X"]["efs"] = 1
    data["X"]["efs"] = data["X"]["efs"].astype("category").cat.set_categories([0, 1])
    output = np.zeros(len(data["X"]))
    for model in _LGB_MODELS:
        output += model.predict(data["X"]) / config.N_FOLDS
    return output

def _feature_engineering_fast(df):
    # identical to original but uses preloaded _OHE and _DATA_DICT
    # copy the logic from features.py, replace the two pickle.load / read_csv calls
    ...  # (full implementation mirrors features.py exactly, just uses globals)

def _merge(y_hat_reg, y_hat_cls):
    from src.models.merge import merge_fun
    return np.mean([merge_fun(y_hat_reg, y_hat_cls, **p) for p in _MERGE_PARAMS], axis=0)

def predict_batch(df: pd.DataFrame) -> np.ndarray:
    data = _feature_engineering_fast(df)
    y_cls = _cls_predict_fast(data)
    y_reg = _reg_predict_fast(data)
    return 1 - _merge(y_reg, y_cls)