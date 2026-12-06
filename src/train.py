import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from config import MODELS_DIR, PROCESSED_DIR, RAW_DIR
from src.features import build_dataframe, build_feature_dataset
from src.models import (
    PoissonGoalModel,
    get_catboost,
    get_lightgbm,
    get_log_reg,
    get_xgboost,
)

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "home_pts_avg_5", "away_pts_avg_5", "diff_pts_5",
    "home_gf_avg_5", "away_gf_avg_5",
    "home_ga_avg_5", "away_ga_avg_5",
    "home_xg_avg_5", "away_xg_avg_5", "diff_xg_5",
    "home_xga_avg_5", "away_xga_avg_5", "diff_xga_5",
    "home_win_rate_5", "away_win_rate_5",
    "home_rest_days", "away_rest_days", "diff_rest",
    "home_position", "away_position", "diff_position",
    "h2h_home_wins_3", "h2h_draws_3", "h2h_away_wins_3",
    "p_home_market", "p_draw_market", "p_away_market",
]

MIN_VAL_SIZE = 400
MIN_TEST_SIZE = 400


def _load_raw() -> pd.DataFrame:
    enriched = RAW_DIR / "matches_enriched.json"
    plain = RAW_DIR / "matches.json"
    path = enriched if enriched.exists() else plain
    if not path.exists():
        raise FileNotFoundError("No raw data found. Run ingest first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return build_dataframe(data)


def _split_by_date(df: pd.DataFrame):
    """Split temporal por fecha: 70 / 15 / 15. Garantiza val/test no triviales."""
    df = df.sort_values("date").reset_index(drop=True).copy()
    n = len(df)
    if n < 500:
        raise ValueError(f"Dataset demasiado pequeño ({n} filas). Necesitas más datos.")
    i_val = int(n * 0.70)
    i_test = int(n * 0.85)
    train = df.iloc[:i_val].copy()
    val = df.iloc[i_val:i_test].copy()
    test = df.iloc[i_test:].copy()
    return train, val, test


def temporal_split(df: pd.DataFrame):
    """Intenta split por temporada; si val/test son pequeños, cae a split por fecha."""
    df = df.copy()
    df["season_id"] = df["season_id"].fillna(df["date"].dt.year.astype(str))
    df = df.sort_values("date").reset_index(drop=True)
    seasons = sorted(df["season_id"].unique())

    if len(seasons) < 4:
        logger.warning("Menos de 4 temporadas detectadas. Uso split por fecha.")
        train, val, test = _split_by_date(df)
    else:
        test_s, val_s = seasons[-1], seasons[-2]
        train = df[~df["season_id"].isin([test_s, val_s])].copy()
        val = df[df["season_id"] == val_s].copy()
        test = df[df["season_id"] == test_s].copy()

        if len(val) < MIN_VAL_SIZE or len(test) < MIN_TEST_SIZE:
            logger.warning(
                "Temporadas val/test demasiado pequeñas (val=%d, test=%d, mínimo %d/%d). "
                "Uso split por fecha.",
                len(val), len(test), MIN_VAL_SIZE, MIN_TEST_SIZE,
            )
            train, val, test = _split_by_date(df)
        else:
            logger.info("Split por temporada | test=%s  val=%s", test_s, val_s)

    logger.info(
        "Split final | train=%d  val=%d  test=%d  (rango: %s → %s)",
        len(train), len(val), len(test),
        df["date"].min().date(), df["date"].max().date(),
    )
    return train, val, test


def _brier_multiclass(proba: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def evaluate(name, proba, y):
    proba = np.clip(proba, 1e-9, 1 - 1e-9)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return {
        "name": name,
        "log_loss": float(log_loss(y, proba, labels=[0, 1, 2])),
        "accuracy": float(accuracy_score(y, proba.argmax(axis=1))),
        "brier": _brier_multiclass(proba, y),
        "n": int(len(y)),
    }


def market_baseline(df_test: pd.DataFrame, y: np.ndarray):
    proba = df_test[["p_home_market", "p_draw_market", "p_away_market"]].to_numpy(dtype=float)
    mask = ~np.isnan(proba).any(axis=1)
    if mask.sum() == 0:
        return None
    p = np.clip(proba[mask], 1e-9, 1 - 1e-9)
    p = p / p.sum(axis=1, keepdims=True)
    return {
        "name": "market_pinnacle_baseline",
        "log_loss": float(log_loss(y[mask], p, labels=[0, 1, 2])),
        "accuracy": float(accuracy_score(y[mask], p.argmax(axis=1))),
        "brier": _brier_multiclass(p, y[mask]),
        "n": int(mask.sum()),
    }


def train_all() -> list:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    logger.info("Cargando dataset...")
    df = _load_raw()
    logger.info("Construyendo features punto-en-el-tiempo...")
    df = build_feature_dataset(df)
    df.to_parquet(PROCESSED_DIR / "features.parquet")
    logger.info("Dataset: %d filas × %d columnas", *df.shape)

    train, val, test = temporal_split(df)
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]

    medians = train[feat_cols].median(numeric_only=True)
    for s in (train, val, test):
        for c in feat_cols:
            s[c] = s[c].fillna(medians.get(c, 0.0))

    X_tr, y_tr = train[feat_cols].values, train["result"].values.astype(int)
    X_va, y_va = val[feat_cols].values, val["result"].values.astype(int)
    X_te, y_te = test[feat_cols].values, test["result"].values.astype(int)

    models, results = {}, []

    logger.info("→ LogisticRegression")
    lr = get_log_reg()
    lr.fit(X_tr, y_tr)
    models["logistic_regression"] = lr
    results.append(evaluate("logistic_regression", lr.predict_proba(X_te), y_te))

    logger.info("→ XGBoost")
    xgb_m = get_xgboost()
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    models["xgboost"] = xgb_m
    results.append(evaluate("xgboost", xgb_m.predict_proba(X_te), y_te))

    logger.info("→ LightGBM")
    lgb_m = get_lightgbm()
    lgb_m.fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    models["lightgbm"] = lgb_m
    results.append(evaluate("lightgbm", lgb_m.predict_proba(X_te), y_te))

    logger.info("→ CatBoost")
    cb = get_catboost()
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    models["catboost"] = cb
    results.append(evaluate("catboost", cb.predict_proba(X_te), y_te))

    logger.info("→ Poisson Goal Model")
    pois = PoissonGoalModel()
    pois.fit(X_tr, train["home_goals"].values, train["away_goals"].values)
    models["poisson"] = pois
    results.append(evaluate("poisson", pois.predict_proba_1x2(X_te), y_te))

    base = market_baseline(test, y_te)
    if base:
        results.append(base)

    logger.info("→ Ensemble (avg xgb+lgb+cat)")
    ens = np.mean(
        [models[m].predict_proba(X_te) for m in ("xgboost", "lightgbm", "catboost")],
        axis=0,
    )
    results.append(evaluate("ensemble_avg", ens, y_te))

    with open(MODELS_DIR / "models.pkl", "wb") as f:
        pickle.dump(
            {"models": models, "feature_cols": feat_cols, "medians": medians.to_dict()},
            f,
        )
    (MODELS_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    logger.info("=== Resultados (test) ===")
    for r in sorted(results, key=lambda x: x["log_loss"]):
        logger.info(
            "%-28s log_loss=%.4f  acc=%.4f  brier=%.4f  n=%d",
            r["name"], r["log_loss"], r["accuracy"], r["brier"], r["n"],
        )
    return results


if __name__ == "__main__":
    train_all()
