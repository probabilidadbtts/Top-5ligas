import numpy as np
from scipy.stats import poisson
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from config import SEED


def get_log_reg():
    """sklearn >= 1.5: multinomial es automático con lbfgs y 3+ clases."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            LogisticRegression(max_iter=3000, C=1.0, random_state=SEED),
            cv=3, method="isotonic",
        )),
    ])


def get_xgboost():
    return xgb.XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        objective="multi:softprob", num_class=3,
        eval_metric="mlogloss", tree_method="hist",
        early_stopping_rounds=60, n_jobs=-1, random_state=SEED,
    )


def get_lightgbm():
    return lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.05, num_leaves=31,
        objective="multiclass", num_class=3, n_jobs=-1,
        random_state=SEED, verbosity=-1,
    )


def get_catboost():
    return CatBoostClassifier(
        iterations=900, learning_rate=0.05, depth=6,
        loss_function="MultiClass", verbose=0,
        random_seed=SEED, early_stopping_rounds=60,
    )


class PoissonGoalModel:
    """Modela goles local/visitante con Poisson y deriva P(1X2)."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.home_model = PoissonRegressor(max_iter=2000, alpha=1e-3)
        self.away_model = PoissonRegressor(max_iter=2000, alpha=1e-3)

    def fit(self, X, y_home, y_away):
        Xs = self.scaler.fit_transform(X)
        self.home_model.fit(Xs, y_home)
        self.away_model.fit(Xs, y_away)
        return self

    def predict_proba_1x2(self, X, max_goals: int = 10) -> np.ndarray:
        Xs = self.scaler.transform(X)
        lh = np.clip(self.home_model.predict(Xs), 1e-3, 8.0)
        la = np.clip(self.away_model.predict(Xs), 1e-3, 8.0)
        n = Xs.shape[0]
        grid = np.arange(max_goals + 1)
        p_home = np.zeros(n)
        p_draw = np.zeros(n)
        p_away = np.zeros(n)
        for i in range(n):
            ph = poisson.pmf(grid, lh[i])
            pa = poisson.pmf(grid, la[i])
            joint = np.outer(ph, pa)
            p_home[i] = np.tril(joint, -1).sum()
            p_draw[i] = np.trace(joint)
            p_away[i] = np.triu(joint, 1).sum()
        probs = np.vstack([p_home, p_draw, p_away]).T
        return probs / probs.sum(axis=1, keepdims=True)
