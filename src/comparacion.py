"""Comparación de modelos de regresión.

Agrega dos algoritmos a Ridge y LightGBM y calcula las métricas de regresión completas
(MAE, MSE/RMSE, R², WAPE y sesgo), sin modificar los módulos congelados (`modelos.py`, `features.py`, `evaluacion.py`,
`simulacion.py`), que solo se importan:

- Regresión lineal múltiple (OLS): mismo preprocesamiento que Ridge (one-hot + estandarización
  dentro del pipeline) y solución de mínimos cuadrados de norma mínima (seudoinversa), porque el
  one-hot completo es colineal con el intercepto y entre categorías anidadas (tienda -> ciudad,
  producto -> categorías). Sin hiperparámetros.
- Random Forest Regressor: categóricas como códigos enteros; rejilla pequeña elegida por MSE en
  la misma validación interna que la etapa 3 (los 7 días objetivo previos al corte).
- Reajuste de Ridge y LightGBM con hiperparámetros ya elegidos (para predicciones dentro de la
  muestra de entrenamiento), replicando el último paso de `modelos.fitRidge` y `modelos.fitLgbm`.
- Métricas: MAE, MSE, RMSE, R² agrupado, mediana del R² por serie, WAPE y sesgo; pinball y
  cobertura para cuantiles.
- Frontera faltante–excedente con el simulador congelado, con la misma rejilla y columnas que
  `reports/tables/04_frontera_rejilla_fina.csv`.
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

import modelos
import simulacion as sim

seed = 42
rfGrid = ((20, 0.3), (20, 0.6), (100, 0.3), (100, 0.6))  # (min_samples_leaf, max_features)
rfBase = {"n_estimators": 200, "max_samples": 0.3, "criterion": "squared_error",
          "bootstrap": True, "random_state": seed, "n_jobs": 6}
olsRcond = 1e-10   # autovalores de A'A menores que olsRcond * máximo se tratan como cero
minCellsR2 = 5     # celdas mínimas por serie para calcular su R²


# ----------------------------- OLS de norma mínima -----------------------------

class MinNormLeastSquares(BaseEstimator, RegressorMixin):
    """Mínimos cuadrados ordinarios con intercepto, solución de norma mínima.

    Resuelve las ecuaciones normales A'A b = A'y (A = [X, 1]) con la seudoinversa de A'A
    (descomposición espectral; autovalores relativos < rcond se tratan como cero). Entre todas
    las soluciones de mínimos cuadrados elige la de menor norma. Las predicciones de filas cuyas
    categorías aparecen en el entrenamiento no dependen de qué solución se elija, porque esas
    filas están en el espacio de filas de A (se comprueba con `nullShiftPredict`).
    """

    def __init__(self, rcond=olsRcond):
        self.rcond = rcond

    def fit(self, X, y):
        a = sparse.hstack([sparse.csr_matrix(X), sparse.csr_matrix(np.ones((X.shape[0], 1)))]).tocsr()
        y = np.asarray(y, dtype="float64")
        gram = np.asarray((a.T @ a).todense(), dtype="float64")
        rhs = np.asarray(a.T @ y, dtype="float64").ravel()
        eigval, eigvec = linalg.eigh(gram)
        top = eigval.max()
        keep = eigval > self.rcond * top
        coef = eigvec[:, keep] @ ((eigvec[:, keep].T @ rhs) / eigval[keep])
        self.coef_, self.intercept_ = coef[:-1], float(coef[-1])
        self.nColumns_ = len(eigval)
        self.rank_ = int(keep.sum())
        self.smallestKept_ = float(eigval[keep].min() / top)
        self.largestDropped_ = float(eigval[~keep].max() / top) if (~keep).any() else np.nan
        self.nullBasis_ = eigvec[:, ~keep]
        residual = y - a @ coef
        self.normalResidual_ = float(np.linalg.norm(a.T @ residual) / np.linalg.norm(rhs))
        return self

    def predict(self, X):
        return np.asarray(X @ self.coef_).ravel() + self.intercept_

    def nullShiftPredict(self, X, rng, scale=10.0):
        """Predicciones con otra solución de mínimos cuadrados (norma mínima + vector del espacio nulo)."""
        shift = self.nullBasis_ @ rng.normal(0.0, scale, self.nullBasis_.shape[1])
        return np.asarray(X @ (self.coef_ + shift[:-1])).ravel() + self.intercept_ + shift[-1]


def olsPipeline(categorical, numeric):
    """Mismo preprocesamiento que Ridge (copia del ColumnTransformer de modelos.ridgePipeline) + OLS."""
    pre = clone(modelos.ridgePipeline(categorical, numeric, 1.0).named_steps["pre"])
    return Pipeline([("pre", pre), ("ols", MinNormLeastSquares())])


def fitOls(train, categorical, numeric, innerValid):
    """OLS no tiene hiperparámetros: se ajusta con toda la historia del corte.

    Solo como referencia se informa el MSE en la validación interna de un ajuste con los días
    anteriores a ella (no se usa para elegir nada).
    """
    cols = categorical + numeric
    start = time.perf_counter()
    inner = olsPipeline(categorical, numeric).fit(train.loc[~innerValid, cols], train.loc[~innerValid, "y"])
    innerLoss = modelos.lossFor("l2")(train.loc[innerValid, "y"].to_numpy(), inner.predict(train.loc[innerValid, cols]))
    model = olsPipeline(categorical, numeric).fit(train[cols], train["y"])
    elapsed = time.perf_counter() - start
    ols = model.named_steps["ols"]
    info = {"perdidaValidacionInterna": innerLoss, "columnas": ols.nColumns_, "rango": ols.rank_,
            "autovalorMinConservado": ols.smallestKept_, "autovalorMaxDescartado": ols.largestDropped_,
            "residuoNormal": ols.normalResidual_}
    return model, info, elapsed


# ----------------------------- Random Forest -----------------------------

def rfModel(minSamplesLeaf, maxFeatures):
    return RandomForestRegressor(min_samples_leaf=minSamplesLeaf, max_features=maxFeatures, **rfBase)


def fitRf(train, features, innerValid):
    """Rejilla rfGrid elegida por MSE en la validación interna; reajuste con toda la historia."""
    loss = modelos.lossFor("l2")
    xInner = train.loc[~innerValid, features].to_numpy(dtype="float32")
    yInner = train.loc[~innerValid, "y"].to_numpy(dtype="float64")
    xValid = train.loc[innerValid, features].to_numpy(dtype="float32")
    yValid = train.loc[innerValid, "y"].to_numpy(dtype="float64")
    results = []
    start = time.perf_counter()
    for minLeaf, maxFeat in rfGrid:
        t0 = time.perf_counter()
        model = rfModel(minLeaf, maxFeat).fit(xInner, yInner)
        score = loss(yValid, model.predict(xValid))
        results.append({"min_samples_leaf": minLeaf, "max_features": maxFeat, "perdida": score,
                        "segundos": time.perf_counter() - t0})
        del model
    best = min(results, key=lambda r: r["perdida"])
    model = rfModel(best["min_samples_leaf"], best["max_features"]).fit(
        train[features].to_numpy(dtype="float32"), train["y"].to_numpy(dtype="float64"))
    elapsed = time.perf_counter() - start
    return model, {"min_samples_leaf": best["min_samples_leaf"], "max_features": best["max_features"],
                   "perdidaValidacionInterna": best["perdida"], "grid": results}, elapsed


def rfPredict(model, frame, features):
    return model.predict(frame[features].to_numpy(dtype="float32"))


# ----------------------------- Reajustes con hiperparámetros elegidos -----------------------------

def refitRidge(train, categorical, numeric, alpha):
    """Último paso de modelos.fitRidge: el pipeline con el alpha elegido, ajustado con toda la historia."""
    model = modelos.ridgePipeline(categorical, numeric, alpha)
    model.fit(train[categorical + numeric], train["y"])
    return model


def refitLgbm(train, features, categorical, objective, alpha, numLeaves, minData, nTrees):
    """Último paso de modelos.fitLgbm: misma construcción del Dataset y mismos parámetros."""
    dFull = lgb.Dataset(train[features], np.ascontiguousarray(train["y"].to_numpy(dtype="float64")),
                        categorical_feature=categorical, free_raw_data=False)
    return lgb.train(modelos.lgbmParams(objective, alpha, int(numLeaves), int(minData)), dFull,
                     num_boost_round=max(int(nTrees), 1))


# ----------------------------- Métricas -----------------------------

def regressionMetrics(y, yhat, series, minCells=minCellsR2):
    """Métricas agregadas (micro) y mediana del R² por serie.

    R² agrupado = 1 - SSE / SST con la media global; R² por serie = 1 - SSE_s / SST_s con la
    media de cada serie, solo en series con al menos `minCells` celdas y SST_s > 0.
    WAPE = sum|y - yhat| / sum y; sesgo = sum(yhat - y) / sum y.
    """
    y = np.asarray(y, dtype="float64")
    yhat = np.asarray(yhat, dtype="float64")
    if np.isnan(yhat).any():
        raise ValueError("Hay celdas sin pronóstico")
    err = y - yhat
    sse = float((err ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    _, inv = np.unique(np.asarray(series), return_inverse=True)
    nS = np.bincount(inv)
    meanS = np.bincount(inv, weights=y) / nS
    sstS = np.bincount(inv, weights=(y - meanS[inv]) ** 2)
    sseS = np.bincount(inv, weights=err ** 2)
    valid = (nS >= minCells) & (sstS > 1e-12)
    r2S = 1.0 - sseS[valid] / sstS[valid]
    sumY = y.sum()
    return {
        "n": int(len(y)), "sumaVentas": float(sumY),
        "MAE": float(np.abs(err).mean()), "MSE": sse / len(y), "RMSE": float(np.sqrt(sse / len(y))),
        "R2": 1.0 - sse / sst, "R2serieMediana": float(np.median(r2S)) if valid.any() else np.nan,
        "seriesR2": int(valid.sum()), "seriesTotal": int(len(nS)),
        "WAPE": float(np.abs(err).sum() / sumY), "sesgo": float(-err.sum() / sumY),
    }


def quantileMetrics(y, q, tau):
    """Pérdida pinball, cobertura empírica (proporción y <= q) y sesgo relativo de un cuantil."""
    y = np.asarray(y, dtype="float64")
    q = np.asarray(q, dtype="float64")
    return {"n": int(len(y)), "pinball": modelos.pinballLoss(y, q, tau), "cobertura": float((y <= q).mean()),
            "sesgo": float((q - y).sum() / y.sum())}


# ----------------------------- Frontera faltante–excedente -----------------------------

def frontierRows(sales, forecast, windows, shelfLife, kValues):
    """Replica la rejilla fina del notebook 04 para un pronóstico: una fila por k.

    windows: ventanas elegibles de la vida útil (serieIdx, inicio, longitud) en la rejilla de
    validación. Devuelve tasas sobre la demanda de los días evaluados: faltante, caducidad
    (columna tasaMerma, como en 04) y excedente conservador (caducidad + inventario final).
    """
    rows = windows["serieIdx"].to_numpy()
    starts = windows["inicio"].to_numpy()
    lengths = windows["longitud"].to_numpy()
    demandW, active = sim.windowMatrix(sales, rows, starts, lengths)
    offsets = np.arange(demandW.shape[1])[None, :]
    evalMask = active & (offsets >= shelfLife - 1)
    forecastW, _ = sim.windowMatrix(forecast, rows, starts, lengths)
    out, maxGap = [], 0.0
    for k in kValues:
        res = sim.simulateWindows(demandW, k * forecastW, active, shelfLife)
        maxGap = max(maxGap, float(np.abs(sim.balanceGap(res)).max()))
        sums = sim.windowSums(res, demandW, evalMask)
        dSum, uSum = sums["demanda"].sum(), sums["noAtendido"].sum()
        wSum, fSum = sums["merma"].sum(), sums["inventarioFinalVentana"].sum()
        out.append({"k": k, "tasaFaltante": uSum / dSum, "tasaMerma": wSum / dSum,
                    "tasaMermaConservadora": (wSum + fSum) / dSum})
    if maxGap >= 1e-9:
        raise ValueError("El balance de inventario no cuadra")
    return pd.DataFrame(out)
