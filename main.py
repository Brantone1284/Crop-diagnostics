"""
 crop-yield model training pipeline (scikit-learn only).

Steps
-----
1. Load + validate data
2. Feature engineering (inside the pipeline, so there is no data leakage)
3. Compare several models with 5-fold cross-validation
4. Hyper-parameter tuning (RandomizedSearchCV) on the best candidates
5. Stacking ensemble of the tuned models
6. Final evaluation on a held-out test set
7. Permutation feature importance + diagnostic plots
8. Save the model (joblib) and metrics (json)

Usage:
    python train_crop_yield.py --data crop_yield_data.csv --out outputs
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform, loguniform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET = "crop_yield"
FEATURES = [
    "rainfall_mm",
    "soil_quality_index",
    "farm_size_hectares",
    "sunlight_hours",
    "fertilizer_kg",
]


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain-driven features. Stateless, so safe inside CV."""

    def fit(self, X, y=None):
        self.columns_in_ = list(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        size = X["farm_size_hectares"].clip(lower=1)
        X["fertilizer_per_ha"] = X["fertilizer_kg"] / size
        X["rain_x_soil"] = X["rainfall_mm"] * X["soil_quality_index"]
        X["sun_x_rain"] = X["sunlight_hours"] * X["rainfall_mm"]
        X["soil_x_fert"] = X["soil_quality_index"] * X["fertilizer_kg"]
        X["rain_sq"] = X["rainfall_mm"] ** 2  # captures too-much / too-little rain
        X["log_size"] = np.log1p(X["farm_size_hectares"])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(
            self.columns_in_
            + [
                "fertilizer_per_ha",
                "rain_x_soil",
                "sun_x_rain",
                "soil_x_fert",
                "rain_sq",
                "log_size",
            ]
        )


def make_pipeline(model):
    return Pipeline(
        [
            ("fe", FeatureEngineer()),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def load_data(path):
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.drop_duplicates().dropna()
    print(f"Loaded {len(df)} rows, {len(FEATURES)} features")
    return df


def plot_diagnostics(y_true, y_pred, importances, out_dir):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

    ax[0].scatter(y_true, y_pred, s=10, alpha=0.5)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax[0].plot(lims, lims, "r--")
    ax[0].set(xlabel="Actual yield", ylabel="Predicted yield", title="Actual vs predicted")

    resid = y_true - y_pred
    ax[1].scatter(y_pred, resid, s=10, alpha=0.5)
    ax[1].axhline(0, color="r", ls="--")
    ax[1].set(xlabel="Predicted yield", ylabel="Residual", title="Residuals")

    imp = importances.sort_values()
    ax[2].barh(imp.index, imp.values, xerr=None)
    ax[2].set(xlabel="Drop in R2 when shuffled", title="Permutation importance")

    plt.tight_layout()
    fig.savefig(out_dir / "diagnostics.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(data_path, out_dir, n_iter):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    # ---- 1. baseline model comparison -----------------------------------
    candidates = {
        "Ridge": make_pipeline(RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "RandomForest": make_pipeline(
            RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED)
        ),
        "HistGradientBoosting": make_pipeline(
            HistGradientBoostingRegressor(random_state=SEED)
        ),
    }
    print("\n=== 5-fold CV (train set) ===")
    cv_rows = {}
    for name, pipe in candidates.items():
        res = cross_validate(
            pipe, X_train, y_train, cv=cv, n_jobs=-1,
            scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        )
        cv_rows[name] = {
            "R2": res["test_r2"].mean(),
            "MAE": -res["test_neg_mean_absolute_error"].mean(),
            "RMSE": -res["test_neg_root_mean_squared_error"].mean(),
        }
        print(f"{name:22s} R2={cv_rows[name]['R2']:.4f}  "
              f"MAE={cv_rows[name]['MAE']:.2f}  RMSE={cv_rows[name]['RMSE']:.2f}")

    # ---- 2. hyper-parameter tuning --------------------------------------
    print("\n=== Tuning ===")
    searches = {
        "RandomForest": (
            make_pipeline(RandomForestRegressor(n_jobs=-1, random_state=SEED)),
            {
                "model__n_estimators": randint(200, 600),
                "model__max_depth": randint(6, 30),
                "model__min_samples_leaf": randint(1, 10),
                "model__max_features": uniform(0.4, 0.6),
            },
        ),
        "HistGradientBoosting": (
            make_pipeline(HistGradientBoostingRegressor(random_state=SEED)),
            {
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_iter": randint(200, 800),
                "model__max_leaf_nodes": randint(8, 64),
                "model__min_samples_leaf": randint(5, 60),
                "model__l2_regularization": loguniform(1e-3, 10),
                "model__early_stopping": [True],
            },
        ),
    }
    tuned = {}
    for name, (pipe, space) in searches.items():
        rs = RandomizedSearchCV(
            pipe, space, n_iter=n_iter, cv=cv, scoring="r2",
            n_jobs=-1, random_state=SEED, refit=True,
        )
        rs.fit(X_train, y_train)
        tuned[name] = rs.best_estimator_
        print(f"{name:22s} best CV R2={rs.best_score_:.4f}")
        print(f"  params: { {k.split('__')[1]: v for k, v in rs.best_params_.items()} }")

    # ---- 3. stacking ensemble -------------------------------------------
    stack = StackingRegressor(
        estimators=[
            ("ridge", candidates["Ridge"]),
            ("rf", tuned["RandomForest"]),
            ("hgb", tuned["HistGradientBoosting"]),
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 25)),
        cv=cv,
        n_jobs=-1,
    )
    stack_cv = cross_validate(stack, X_train, y_train, cv=cv, scoring="r2", n_jobs=1)
    print(f"\nStacking ensemble CV R2={stack_cv['test_score'].mean():.4f}")

    # ---- 4. pick the winner using CV only (test set stays untouched) ----
    final_candidates = {
        "Ridge": (candidates["Ridge"], cv_rows["Ridge"]["R2"]),
        "RandomForest (tuned)": (tuned["RandomForest"], None),
        "HistGradientBoosting (tuned)": (tuned["HistGradientBoosting"], None),
        "Stacking": (stack, stack_cv["test_score"].mean()),
    }
    scores = {}
    for name, (est, known) in final_candidates.items():
        scores[name] = known if known is not None else cross_validate(
            est, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1
        )["test_score"].mean()
    best_name = max(scores, key=scores.get)
    best_model = final_candidates[best_name][0]
    print(f"\nSelected model: {best_name} (CV R2={scores[best_name]:.4f})")

    best_model.fit(X_train, y_train)

    # ---- 5. final test evaluation ---------------------------------------
    pred = best_model.predict(X_test)
    test_metrics = regression_metrics(y_test, pred)
    print("\n=== Held-out test set ===")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    # ---- 6. interpretation ----------------------------------------------
    pi = permutation_importance(
        best_model, X_test, y_test, n_repeats=15, random_state=SEED,
        scoring="r2", n_jobs=-1,
    )
    importances = pd.Series(pi.importances_mean, index=FEATURES)
    print("\nPermutation importance (drop in R2):")
    print(importances.sort_values(ascending=False).round(4).to_string())

    plot_diagnostics(y_test.values, pred, importances, out_dir)

    # ---- 7. save --------------------------------------------------------
    joblib.dump(best_model, out_dir / "crop_yield_model.joblib")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "selected_model": best_name,
                "cv_r2": {k: float(v) for k, v in scores.items()},
                "test": test_metrics,
                "feature_importance": importances.to_dict(),
            },
            f, indent=2,
        )
    print(f"\nSaved model, metrics and plots to: {out_dir.resolve()}")


def predict_example(model_path):
    """Example of loading the saved model for new predictions."""
    model = joblib.load(model_path)
    new = pd.DataFrame(
        [{
            "rainfall_mm": 1300,
            "soil_quality_index": 7,
            "farm_size_hectares": 500,
            "sunlight_hours": 8,
            "fertilizer_kg": 1500,
        }]
    )
    return float(model.predict(new)[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="crop_yield_data.csv")
    p.add_argument("--out", default="outputs")
    p.add_argument("--n_iter", type=int, default=25, help="random-search iterations")
    args = p.parse_args()
    main(args.data, args.out, args.n_iter)