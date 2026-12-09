"""Variables predictoras para pronóstico diario con h = 1 (etapa 3).

Todas las variables del día objetivo t se construyen solo con información disponible
al cierre de t - 1: ventas observadas e indicadores de faltante hasta t - 1, el día de
la semana de t (se deduce de la fecha) y, solo en la variante "con actividad",
activity_flag de t (supuesto del experimento: la actividad planificada se conoce).

Trabaja con matrices serie x día como las de datos.loadDailyMatrices. Una variable
queda como NaN cuando su ventana necesita días anteriores al inicio de los datos.
"""

import numpy as np
import pandas as pd

saleLags = (1, 2, 3, 7, 14)
rollWindows = (7, 14, 28)
stdWindows = (7, 28)
sameWeekdayWeeks = 4
staticFeatures = ["store_id", "product_id", "city_id", "management_group_id",
                  "first_category_id", "second_category_id", "third_category_id"]
calendarFeatures = ["dayOfWeek"]
activityFeature = "activity_flag"

# Documentación: nombre -> (definición, último día usado respecto de t, fuente)
featureDocs = {}
for k in saleLags:
    featureDocs[f"saleLag{k}"] = (f"Venta observada en t-{k}", f"t-{k}", "sale_amount")
for w in rollWindows:
    featureDocs[f"saleMean{w}"] = (f"Media de la venta observada en t-{w} ... t-1", "t-1", "sale_amount")
for w in stdWindows:
    featureDocs[f"saleStd{w}"] = (f"Desviación estándar de la venta observada en t-{w} ... t-1", "t-1", "sale_amount")
featureDocs[f"sameWeekdayMean{sameWeekdayWeeks}"] = (
    f"Media de la venta observada en t-7, t-14, ..., t-{7 * sameWeekdayWeeks} (mismo día de la semana)", "t-7", "sale_amount")
featureDocs["stockHoursLag1"] = ("Horas con faltante (6-22) en t-1", "t-1", "stock_hour6_22_cnt")
featureDocs["stockHoursLag7"] = ("Horas con faltante (6-22) en t-7", "t-7", "stock_hour6_22_cnt")
for w in (7, 28):
    featureDocs[f"stockoutDayShare{w}"] = (f"Proporción de días con faltante (stock_hour6_22_cnt > 0) en t-{w} ... t-1", "t-1", "stock_hour6_22_cnt")
    featureDocs[f"stockoutHourShare{w}"] = (f"Proporción de horas 6-22 con faltante en t-{w} ... t-1", "t-1", "stock_hour6_22_cnt")
featureDocs["dayOfWeek"] = ("Día de la semana de t (0 = lunes), deducido de la fecha", "t (conocido de antemano)", "dt")
featureDocs["activity_flag"] = ("Indicador de actividad promocional de t (solo variante con actividad; supuesto: planificada y conocida)",
                                "t (supuesto)", "activity_flag")
for c in staticFeatures:
    featureDocs[c] = ("Identificador fijo de la serie (categórica)", "fijo", c)

numericFeatures = ([f"saleLag{k}" for k in saleLags] + [f"saleMean{w}" for w in rollWindows]
                   + [f"saleStd{w}" for w in stdWindows] + [f"sameWeekdayMean{sameWeekdayWeeks}"]
                   + ["stockHoursLag1", "stockHoursLag7"]
                   + [f"{name}{w}" for w in (7, 28) for name in ("stockoutDayShare", "stockoutHourShare")])
maxLookback = max(max(saleLags), max(rollWindows), 7 * sameWeekdayWeeks)


def featureTable():
    """Tabla con la definición, el último día usado y la fuente de cada variable."""
    return pd.DataFrame([{"variable": k, "definicion": v[0], "ultimoDiaUsado": v[1], "fuente": v[2]}
                         for k, v in featureDocs.items()])


def shifted(matrix, k):
    """Matriz con el valor de t - k en la columna t (NaN si t - k < 0)."""
    out = np.full(matrix.shape, np.nan, dtype="float64")
    out[:, k:] = matrix[:, :-k]
    return out


def windowStat(matrix, w, stat):
    """Estadístico sobre la ventana t-w ... t-1 (NaN si la ventana no está completa)."""
    out = np.full(matrix.shape, np.nan, dtype="float64")
    for t in range(w, matrix.shape[1]):
        window = matrix[:, t - w:t]
        out[:, t] = window.mean(axis=1) if stat == "mean" else window.std(axis=1, ddof=1)
    return out


def buildFeatureMatrices(sales, stockCnt):
    """Variables dinámicas como matrices (nSeries, nDays) en float32; la columna t usa datos hasta t - 1."""
    sales = sales.astype("float64")
    stockDay = (stockCnt > 0).astype("float64")
    stockHourShare = stockCnt.astype("float64") / 16.0
    feats = {}
    for k in saleLags:
        feats[f"saleLag{k}"] = shifted(sales, k)
    for w in rollWindows:
        feats[f"saleMean{w}"] = windowStat(sales, w, "mean")
    for w in stdWindows:
        feats[f"saleStd{w}"] = windowStat(sales, w, "std")
    feats[f"sameWeekdayMean{sameWeekdayWeeks}"] = np.mean(
        [shifted(sales, 7 * j) for j in range(1, sameWeekdayWeeks + 1)], axis=0)
    feats["stockHoursLag1"] = shifted(stockCnt.astype("float64"), 1)
    feats["stockHoursLag7"] = shifted(stockCnt.astype("float64"), 7)
    for w in (7, 28):
        feats[f"stockoutDayShare{w}"] = windowStat(stockDay, w, "mean")
        feats[f"stockoutHourShare{w}"] = windowStat(stockHourShare, w, "mean")
    return {k: v.astype("float32") for k, v in feats.items()}


def rowsForDays(dayIndex, featureMatrices, seriesInfo, dates, sales, stockCnt, activity):
    """Tabla larga (serie x día objetivo) para los índices de día dados.

    Incluye variables, objetivo (venta observada de t), stock_hour6_22_cnt de t (solo para
    las máscaras de evaluación, nunca como predictor) y actividad de t.
    """
    dayIndex = np.asarray(dayIndex)
    nSeries = sales.shape[0]
    rowSeries = np.repeat(np.arange(nSeries), len(dayIndex))
    rowDay = np.tile(dayIndex, nSeries)
    frame = pd.DataFrame({"serie": rowSeries.astype("int32"), "dia": rowDay.astype("int16")})
    for c in staticFeatures:
        frame[c] = seriesInfo[c].to_numpy()[rowSeries]
    frame["dayOfWeek"] = np.asarray(dates.dayofweek)[rowDay].astype("int8")
    frame["activity_flag"] = activity[rowSeries, rowDay].astype("int8")
    for name in numericFeatures:
        frame[name] = featureMatrices[name][rowSeries, rowDay]
    frame["y"] = sales[rowSeries, rowDay].astype("float64")
    frame["stockCntTarget"] = stockCnt[rowSeries, rowDay].astype("int8")
    return frame
