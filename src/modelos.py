"""Ajuste de Ridge y LightGBM por corte, con ajuste de hiperparámetros sin información futura (etapa 3).

Regla común: para cada corte, los hiperparámetros se eligen con una validación interna
(los últimos `innerDays` días objetivo de la historia del corte) usando la pérdida propia
del modelo; después el modelo se reajusta con toda la historia del corte y queda fijo
durante la semana evaluada. Ninguna función ve días del corte ni de `eval`.
"""

import time

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

seed = 42
ridgeAlphas = (1.0, 10.0, 100.0, 1000.0, 10000.0)
lgbmGrid = (  # (num_leaves, min_data_in_leaf)
    (15, 100), (31, 50), (31, 200), (63, 100), (63, 300), (127, 200),
)
lgbmBase = {
    "learning_rate": 0.1, "feature_fraction": 0.9, "bagging_fraction": 1.0, "lambda_l2": 1.0,
    "max_bin": 255, "seed": seed, "deterministic": True, "force_col_wise": True,
    "num_threads": 4, "verbose": -1, "feature_pre_filter": False,
}
maxRounds = 2000
earlyStopping = 50


def pinballLoss(y, q, alpha):
    """Pérdida pinball media del cuantil alpha."""
    diff = y - q
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def lossFor(objective, alpha=None):
    """Pérdida propia de cada objetivo (la que se usa para elegir hiperparámetros)."""
    if objective == "l2":
        return lambda y, p: float(np.mean((y - p) ** 2))
    if objective == "l1":
        return lambda y, p: float(np.mean(np.abs(y - p)))
    return lambda y, p: pinballLoss(y, p, alpha)


# ----------------------------- Ridge -----------------------------

def ridgePipeline(categorical, numeric, alpha):
    """One-hot disperso (categorías desconocidas ignoradas) + estandarización, ajustados en el entrenamiento."""
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical),
        ("num", StandardScaler(), numeric),
    ], sparse_threshold=1.0)
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha, solver="sparse_cg", tol=1e-6, max_iter=5000))])


def fitRidge(train, categorical, numeric, innerValid):
    """Elige alpha con la validación interna (MSE) y reajusta con toda la historia."""
    loss = lossFor("l2")
    fitInner = ~innerValid
    scores = {}
    start = time.perf_counter()
    for alpha in ridgeAlphas:
        model = ridgePipeline(categorical, numeric, alpha)
        model.fit(train.loc[fitInner, categorical + numeric], train.loc[fitInner, "y"])
        scores[alpha] = loss(train.loc[innerValid, "y"].to_numpy(), model.predict(train.loc[innerValid, categorical + numeric]))
    bestAlpha = min(scores, key=scores.get)
    model = ridgePipeline(categorical, numeric, bestAlpha)
    model.fit(train[categorical + numeric], train["y"])
    elapsed = time.perf_counter() - start
    return model, {"alpha": bestAlpha, "perdidaValidacionInterna": scores[bestAlpha], "perdidasGrid": scores}, elapsed


# ----------------------------- LightGBM -----------------------------

def lgbmParams(objective, alpha, numLeaves, minData):
    params = dict(lgbmBase, num_leaves=numLeaves, min_data_in_leaf=minData)
    if objective == "l2":
        params.update(objective="regression", metric="l2")
    elif objective == "l1":
        params.update(objective="regression_l1", metric="l1")
    else:
        params.update(objective="quantile", alpha=alpha, metric="quantile")
    return params


def fitLgbm(train, features, categorical, innerValid, objective, alpha=None):
    """Recorre la rejilla con parada temprana en la validación interna (pérdida propia);
    reajusta con toda la historia usando el mejor número de árboles."""
    loss = lossFor(objective, alpha)
    fitInner = ~innerValid
    xInner, yInner = train.loc[fitInner, features], np.ascontiguousarray(train.loc[fitInner, "y"].to_numpy(dtype="float64"))
    xValid, yValid = train.loc[innerValid, features], np.ascontiguousarray(train.loc[innerValid, "y"].to_numpy(dtype="float64"))
    dInner = lgb.Dataset(xInner, yInner, categorical_feature=categorical, free_raw_data=False)
    dValid = lgb.Dataset(xValid, yValid, categorical_feature=categorical, reference=dInner, free_raw_data=False)
    results = []
    start = time.perf_counter()
    for numLeaves, minData in lgbmGrid:
        params = lgbmParams(objective, alpha, numLeaves, minData)
        booster = lgb.train(params, dInner, num_boost_round=maxRounds, valid_sets=[dValid],
                            callbacks=[lgb.early_stopping(earlyStopping, verbose=False)])
        bestIter = booster.best_iteration
        score = loss(yValid, booster.predict(xValid, num_iteration=bestIter))
        results.append({"num_leaves": numLeaves, "min_data_in_leaf": minData, "nArboles": bestIter, "perdida": score})
        del booster
    best = min(results, key=lambda r: r["perdida"])
    del dInner, dValid, xInner, xValid
    dFull = lgb.Dataset(train[features], np.ascontiguousarray(train["y"].to_numpy(dtype="float64")),
                        categorical_feature=categorical, free_raw_data=False)
    model = lgb.train(lgbmParams(objective, alpha, best["num_leaves"], best["min_data_in_leaf"]), dFull,
                      num_boost_round=max(best["nArboles"], 1))
    elapsed = time.perf_counter() - start
    return model, {"num_leaves": best["num_leaves"], "min_data_in_leaf": best["min_data_in_leaf"],
                   "nArboles": best["nArboles"], "perdidaValidacionInterna": best["perdida"], "grid": results}, elapsed
