"""Calendario de cortes temporales, máscaras de elegibilidad, métricas y referencia estacional (etapa 2).

Trabaja con matrices serie x día como las que devuelve datos.loadDailyMatrices.
Las mismas funciones se reutilizarán con los modelos de etapas posteriores para
que todos los métodos se evalúen con el mismo calendario y las mismas máscaras.
"""

import numpy as np
import pandas as pd


def buildFoldCalendar(dates, foldStarts, foldLength=7):
    """Calendario de cortes de validación consecutivos.

    Para cada corte: días de validación [inicio, inicio + foldLength - 1] e historia de
    entrenamiento = todos los días de `dates` anteriores al inicio del corte.
    """
    dates = pd.DatetimeIndex(dates)
    rows = []
    for k, start in enumerate(pd.to_datetime(foldStarts), start=1):
        end = start + pd.Timedelta(days=foldLength - 1)
        if start not in dates or end not in dates:
            raise ValueError(f"El corte {k} ({start.date()} a {end.date()}) no está dentro de las fechas disponibles")
        history = dates[dates < start]
        rows.append({
            "corte": k,
            "inicioValidacion": start.date(), "finValidacion": end.date(),
            "inicioHistoria": history.min().date(), "finHistoria": history.max().date(),
            "diasHistoria": len(history), "diasValidacion": foldLength,
        })
    calendar = pd.DataFrame(rows)
    starts = pd.to_datetime(calendar["inicioValidacion"])
    ends = pd.to_datetime(calendar["finValidacion"])
    if ((starts.iloc[1:].to_numpy() - ends.iloc[:-1].to_numpy()) != np.timedelta64(1, "D")).any():
        raise ValueError("Los cortes no son consecutivos")
    return calendar


def foldDayIndex(dates, calendar):
    """Vector con el número de corte de cada día (0 = fuera de los cortes)."""
    dates = pd.DatetimeIndex(dates)
    foldOfDay = np.zeros(len(dates), dtype=int)
    for _, row in calendar.iterrows():
        inFold = (dates >= pd.Timestamp(row["inicioValidacion"])) & (dates <= pd.Timestamp(row["finValidacion"]))
        foldOfDay[inFold] = row["corte"]
    return foldOfDay


def seasonalForecast(sales, lag=7):
    """Referencia estacional: pronóstico del día t = venta observada de la misma serie en t - lag.

    Los primeros `lag` días no tienen pronóstico (NaN).
    """
    forecast = np.full(sales.shape, np.nan, dtype="float64")
    forecast[:, lag:] = sales[:, :-lag]
    return forecast


def eligibilityMasks(stockCnt):
    """Máscaras de días objetivo elegibles, definidas solo con la anotación de faltantes (nunca con errores).

    principal: días sin faltante registrado en la ventana 6-22 (stock_hour6_22_cnt == 0).
    complementario: todos los días (ventas bajo la disponibilidad registrada).
    """
    return {
        "principal": stockCnt == 0,
        "complementario": np.ones(stockCnt.shape, dtype=bool),
    }


def pooledMetrics(actual, forecast, mask):
    """Métricas agregadas (micro) sobre las celdas de `mask`.

    MAE = media |y - yhat|; WAPE = suma |y - yhat| / suma y; sesgo = suma (yhat - y) / suma y;
    errorMedio = media (yhat - y). WAPE y sesgo quedan como NaN si suma y = 0.
    """
    if np.isnan(forecast[mask]).any():
        raise ValueError("Hay celdas elegibles sin pronóstico")
    y = actual[mask].astype("float64")
    yhat = forecast[mask].astype("float64")
    sumY = y.sum()
    absError = np.abs(y - yhat)
    return {
        "n": int(mask.sum()),
        "sumaVentas": sumY,
        "MAE": absError.mean(),
        "WAPE": absError.sum() / sumY if sumY > 0 else np.nan,
        "sesgo": (yhat - y).sum() / sumY if sumY > 0 else np.nan,
        "errorMedio": (yhat - y).mean(),
    }


def perSeriesWape(actual, forecast, mask):
    """WAPE por serie sobre las celdas de `mask`.

    Devuelve (wape, nObs, sumY): wape es NaN cuando la serie no tiene celdas elegibles
    o cuando la suma de sus ventas elegibles es 0 (WAPE indefinido).
    """
    m = mask.astype(bool)
    if np.isnan(forecast[m]).any():
        raise ValueError("Hay celdas elegibles sin pronóstico")
    absError = np.where(m, np.abs(actual - np.nan_to_num(forecast)), 0.0).sum(axis=1)
    sumY = np.where(m, actual, 0.0).sum(axis=1)
    nObs = m.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wape = np.where(sumY > 0, absError / sumY, np.nan)
    return wape, nObs, sumY
