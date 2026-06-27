"""End-to-end training. Produces the full model bundle under models/.

    python train.py            # full run
    FAST_TRAIN=1 python train.py   # quick smoke test (trimmed estimators/trials)

Bundle written:
    models/one_hot_encoder.pkl
    models/categories_cat_cls.pkl, categories_lgb_reg.pkl
    models/catboost_cls_fold{0..4}.pkl
    models/lightgbm_reg_fold{0..4}.pkl
    models/merge_params.json
"""
import json
import time

import pandas as pd

from src import config
from src.features import fit_encoder, feature_engineering
from src.models.catboost_cls import cat_cls_train
from src.models.lgbm_reg import lgb_reg_train
from src.models.merge import search_best_merge_params


def main():
    t0 = time.time()
    print(f"[train] FAST_TRAIN={config.FAST_TRAIN}")

    train_df = pd.read_csv(config.TRAIN_CSV)

    print("[train] fitting one-hot encoder")
    fit_encoder(train_df)

    print("[train] feature engineering")
    data_train = feature_engineering(train_df, train=True)
    print("  cat:", len(data_train["feature_cat"]),
          "num:", len(data_train["feature_value"]),
          "onehot:", len(data_train["feature_onehot"]))

    print("[train] catboost classifier")
    cat_cls_train(data_train)

    print("[train] lightgbm regressor")
    lgb_reg_train(data_train)

    print("[train] tuning merge params")
    best_params = search_best_merge_params(data_train)

    # tiny manifest so we know what produced this bundle
    manifest = {
        "n_folds": config.N_FOLDS,
        "fast_train": config.FAST_TRAIN,
        "merge_params": best_params,
        "trained_seconds": round(time.time() - t0, 1),
    }
    with open(config.MODEL_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[train] done in {manifest['trained_seconds']}s -> {config.MODEL_DIR}")


if __name__ == "__main__":
    main()
