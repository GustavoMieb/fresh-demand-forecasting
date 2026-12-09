"""Funciones de apoyo para el EDA complementario (etapa 6a).

Leen `train.parquet` por lotes, sin modificarlo, y calculan resúmenes descriptivos:
conteo de valores nulos, ventas y estado horarios de series concretas, z robusto e
IQR por serie y correlación de Spearman por serie. `eval.parquet` no se usa aquí.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata

from datos import hourlyArrays, seriesKey

madToSigma = 1.4826    # MAD * 1.4826 estima la desviación estándar con datos normales
meanAdToSigma = 1.2533  # desviación absoluta media * sqrt(pi/2), respaldo cuando la MAD es 0


def columnSummary(path, batchSize=250_000):
    """Recorre el archivo completo y resume cada columna.

    Cuenta nulos de Arrow por columna, nulos y NaN dentro de las listas horarias, NaN en las
    columnas reales, mínimo y máximo (escalares numéricas) y número de valores distintos
    (columnas enteras y de texto). Devuelve un DataFrame con una fila por columna; el número
    de filas leídas queda en table.attrs["filas"].
    """
    parquetFile = pq.ParquetFile(path)
    schema = parquetFile.schema_arrow
    names = schema.names
    stats = {n: {"nulos": 0, "NaN": 0, "nulosEnElementos": 0, "NaNEnElementos": 0,
                 "minimo": np.inf, "maximo": -np.inf, "distintos": set()} for n in names}
    rows = 0
    for batch in parquetFile.iter_batches(batch_size=batchSize):
        rows += batch.num_rows
        for n in names:
            column, entry = batch.column(n), stats[n]
            entry["nulos"] += column.null_count
            if isListColumn(column):
                flat = pc.list_flatten(column)
                entry["nulosEnElementos"] += flat.null_count
                values = flat.to_numpy(zero_copy_only=False)
                if values.dtype.kind == "f":
                    entry["NaNEnElementos"] += int(np.isnan(values).sum())
                entry["minimo"] = min(entry["minimo"], float(np.nanmin(values)))
                entry["maximo"] = max(entry["maximo"], float(np.nanmax(values)))
                continue
            values = column.to_numpy(zero_copy_only=False)
            if values.dtype.kind == "f":
                entry["NaN"] += int(np.isnan(values).sum())
            if values.dtype.kind in "iuf":
                entry["minimo"] = min(entry["minimo"], float(np.nanmin(values)))
                entry["maximo"] = max(entry["maximo"], float(np.nanmax(values)))
            if values.dtype.kind in "iuO":
                entry["distintos"].update(np.unique(values).tolist())
    table = pd.DataFrame([{"columna": n, "tipoArrow": str(schema.field(n).type), "nulos": stats[n]["nulos"],
                           "NaN": stats[n]["NaN"], "nulosEnElementos": stats[n]["nulosEnElementos"],
                           "NaNEnElementos": stats[n]["NaNEnElementos"],
                           "minimo": stats[n]["minimo"] if np.isfinite(stats[n]["minimo"]) else np.nan,
                           "maximo": stats[n]["maximo"] if np.isfinite(stats[n]["maximo"]) else np.nan,
                           "valoresDistintos": len(stats[n]["distintos"]) or np.nan} for n in names])
    table.attrs["filas"] = rows
    return table


def isListColumn(column):
    """True si la columna de Arrow es una lista (las horarias)."""
    return pa.types.is_list(column.type) or pa.types.is_large_list(column.type)


def loadHourly(path, seriesFilter, nDays, seriesPerBatch=2000):
    """Ventas y estado horarios de las series pedidas, en el orden del archivo.

    Devuelve (keys, hoursSale, hoursStatus): keys es un DataFrame (store_id, product_id) en el
    mismo orden que datos.loadDailyMatrices; las matrices tienen forma (nSeries, nDays, 24).
    """
    keepKeys = set(map(tuple, seriesFilter[seriesKey].to_numpy().tolist()))
    parquetFile = pq.ParquetFile(path)
    keyParts, saleParts, statusParts = [], [], []
    for batch in parquetFile.iter_batches(batch_size=nDays * seriesPerBatch,
                                          columns=seriesKey + ["hours_sale", "hours_stock_status"]):
        n = batch.num_rows
        if n % nDays:
            raise ValueError("El lote no contiene series completas")
        nSeriesBatch = n // nDays
        keys = np.column_stack([batch.column(k).to_numpy() for k in seriesKey]).reshape(nSeriesBatch, nDays, 2)
        if not (keys == keys[:, :1, :]).all():
            raise ValueError("Las filas de una serie no son consecutivas")
        firstKeys = keys[:, 0, :]
        mask = np.array([tuple(k) in keepKeys for k in firstKeys.tolist()])
        if not mask.any():
            continue
        hoursSale, hoursStatus = hourlyArrays(batch)
        keyParts.append(pd.DataFrame(firstKeys[mask], columns=seriesKey))
        saleParts.append(hoursSale.reshape(nSeriesBatch, nDays, 24)[mask].astype("float64"))
        statusParts.append(hoursStatus.reshape(nSeriesBatch, nDays, 24)[mask])
    keys = pd.concat(keyParts, ignore_index=True)
    if len(keys) != len(keepKeys):
        raise ValueError("No se encontraron todas las series del filtro")
    return keys, np.concatenate(saleParts), np.concatenate(statusParts)


def robustZ(matrix):
    """z robusto por fila: (x - mediana) / escala, con escala = 1.4826 * MAD.

    Si la MAD de la fila es 0 (más de la mitad de los días con el mismo valor, casi siempre 0),
    usamos como respaldo 1.2533 * desviación absoluta media respecto de la mediana. Si también
    es 0 (serie constante), el z queda en NaN: la serie no tiene días atípicos evaluables.
    Devuelve (z, mediana, escala, usaRespaldo).
    """
    median = np.median(matrix, axis=1, keepdims=True)
    absDev = np.abs(matrix - median)
    mad = np.median(absDev, axis=1, keepdims=True)
    meanAd = absDev.mean(axis=1, keepdims=True)
    useFallback = mad == 0
    scale = np.where(useFallback, meanAdToSigma * meanAd, madToSigma * mad)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(scale > 0, (matrix - median) / scale, np.nan)
    return z, median.ravel(), scale.ravel(), useFallback.ravel()


def iqrUpperFence(matrix, factor=3.0):
    """Cerca superior de Tukey por fila: Q3 + factor * (Q3 - Q1)."""
    q1, q3 = np.percentile(matrix, [25, 75], axis=1, keepdims=True)
    return q3 + factor * (q3 - q1)


def spearmanByRow(x, y):
    """Correlación de Spearman fila por fila entre dos matrices de la misma forma.

    Las filas en las que alguna de las dos variables es constante quedan en NaN.
    """
    rx = rankdata(x, axis=1)
    ry = rankdata(y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    denom = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, (rx * ry).sum(axis=1) / denom, np.nan)


def variationLevel(matrix, seriesInfo):
    """Nivel al que varía una variable diaria (matriz serie x día) dentro de las series dadas.

    Devuelve "día (común a todas las series)", "ciudad–día", "tienda–día" o "serie–día":
    el nivel más agregado en el que la variable es constante dentro de cada grupo y día.
    """
    if (matrix == matrix[:1]).all():
        return "día (común a todas las series)"
    for column, label in (("city_id", "ciudad–día"), ("store_id", "tienda–día")):
        codes = seriesInfo[column].to_numpy()
        order = np.argsort(codes, kind="stable")
        sortedMatrix = matrix[order]
        starts = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1]
        mins = np.minimum.reduceat(sortedMatrix, starts, axis=0)
        maxs = np.maximum.reduceat(sortedMatrix, starts, axis=0)
        if (mins == maxs).all():
            return label
    return "serie–día"


def stockoutUntilClose(hoursStatus, start=6, end=22, minHours=3, maxHours=10):
    """Días con agotamiento a media jornada dentro de la ventana start..end-1.

    El producto tiene existencias en la primera hora de la ventana, se agota en algún momento y
    sigue agotado hasta el cierre (un solo bloque de faltante que llega a la última hora), con
    entre minHours y maxHours horas de faltante. hoursStatus: (nSeries, nDays, 24).
    """
    window = hoursStatus[:, :, start:end] == 1
    width = end - start
    nOut = window.sum(axis=2)
    firstOut = np.where(nOut > 0, window.argmax(axis=2), width)
    return (~window[:, :, 0]) & (nOut == width - firstOut) & (nOut >= minHours) & (nOut <= maxHours)
