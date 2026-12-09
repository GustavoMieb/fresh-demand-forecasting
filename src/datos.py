"""Lectura compacta de FreshRetailNet-50K como matrices serie x día (etapa 2).

Los parquet vienen ordenados por serie (store_id, product_id) y, dentro de cada
serie, por fecha, y forman una rejilla completa (cada serie tiene todos los días;
comprobado en la etapa 1). Aprovechamos eso para guardar cada variable diaria
como una matriz de forma (nSeries, nDays), que ocupa poco y permite calcular
rezagos con un simple desplazamiento de columnas. La función verifica el orden y
la rejilla antes de devolver las matrices; si no se cumplen, falla.

Los datos originales no se modifican.
"""

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

seriesKey = ["store_id", "product_id"]
staticColumns = ["city_id", "store_id", "management_group_id", "first_category_id",
                 "second_category_id", "third_category_id", "product_id"]
dailyTypes = {
    "sale_amount": "float64",  # float64 evita artefactos de redondeo (p. ej. 0.30000000298)
    "stock_hour6_22_cnt": "int8",
    "discount": "float32",
    "activity_flag": "int8",
    "holiday_flag": "int8",
}
# Ventana 6:00-22:00 de stock_hour6_22_cnt: horas 6..21 (16 horas), verificado en la etapa 1.
windowStart, windowEnd = 6, 22


def iterBatches(path, columns, nDays, seriesPerBatch=2000):
    """Recorre el parquet en lotes que contienen series completas (múltiplos de nDays filas)."""
    parquetFile = pq.ParquetFile(path)
    yield from parquetFile.iter_batches(batch_size=nDays * seriesPerBatch, columns=columns)


def hourlyArrays(batch):
    """Convierte las listas horarias de un lote en matrices (filas, 24)."""
    n = batch.num_rows
    hoursSale = pc.list_flatten(batch.column("hours_sale")).to_numpy(zero_copy_only=False).reshape(n, 24)
    hoursStatus = pc.list_flatten(batch.column("hours_stock_status")).to_numpy(zero_copy_only=False).reshape(n, 24)
    return hoursSale, hoursStatus.astype(np.int8)


def loadDailyMatrices(path, variables=("sale_amount", "stock_hour6_22_cnt"), seriesFilter=None,
                      seriesPerBatch=2000):
    """Lee variables diarias como matrices (nSeries, nDays).

    seriesFilter: DataFrame opcional con columnas store_id y product_id; si se da,
    solo se conservan esas series (se filtra en cada lote, antes de acumular).

    Devuelve (seriesInfo, dates, matrices):
      seriesInfo: DataFrame con los atributos fijos de cada serie, en el orden de las filas.
      dates: DatetimeIndex con los días (columnas).
      matrices: dict variable -> np.ndarray (nSeries, nDays).
    """
    parquetFile = pq.ParquetFile(path)
    firstDates = parquetFile.read_row_group(0, columns=["store_id", "product_id", "dt"]).to_pandas()
    firstKey = tuple(firstDates.loc[0, seriesKey])
    nDays = int(((firstDates["store_id"] == firstKey[0]) & (firstDates["product_id"] == firstKey[1])).sum())
    if nDays >= len(firstDates):
        raise ValueError("No se pudo deducir el número de días por serie desde el primer grupo de filas")

    keepKeys = None
    if seriesFilter is not None:
        keepKeys = set(map(tuple, seriesFilter[seriesKey].to_numpy().tolist()))

    columns = staticColumns + ["dt"] + list(variables)
    infoParts, matrixParts = [], {v: [] for v in variables}
    dates = None
    for batch in iterBatches(path, columns, nDays, seriesPerBatch):
        frame = batch.to_pandas()
        n = len(frame)
        if n % nDays:
            raise ValueError("El lote no contiene series completas")
        nSeriesBatch = n // nDays
        keys = frame[seriesKey].to_numpy().reshape(nSeriesBatch, nDays, 2)
        if not (keys == keys[:, :1, :]).all():
            raise ValueError("Las filas de una serie no son consecutivas")
        batchDates = pd.to_datetime(frame["dt"].to_numpy().reshape(nSeriesBatch, nDays)[0], format="%Y-%m-%d")
        if dates is None:
            dates = pd.DatetimeIndex(batchDates)
            if not (np.diff(dates.values).astype("timedelta64[D]") == np.timedelta64(1, "D")).all():
                raise ValueError("Las fechas no son consecutivas")
        allDates = frame["dt"].to_numpy().reshape(nSeriesBatch, nDays)
        if not (allDates == allDates[:1, :]).all() or not (pd.DatetimeIndex(batchDates) == dates).all():
            raise ValueError("Las series no comparten el mismo calendario ordenado")
        info = frame[staticColumns].iloc[::nDays].reset_index(drop=True)
        if keepKeys is not None:
            mask = np.array([k in keepKeys for k in map(tuple, info[seriesKey].to_numpy().tolist())])
        else:
            mask = np.ones(nSeriesBatch, dtype=bool)
        infoParts.append(info.loc[mask])
        for v in variables:
            values = frame[v].to_numpy().astype(dailyTypes.get(v, "float32")).reshape(nSeriesBatch, nDays)
            matrixParts[v].append(values[mask])
        del frame
    seriesInfo = pd.concat(infoParts, ignore_index=True).astype("int16")
    matrices = {v: np.concatenate(parts, axis=0) for v, parts in matrixParts.items()}
    if keepKeys is not None and len(seriesInfo) != len(keepKeys):
        raise ValueError("No se encontraron todas las series del filtro")
    return seriesInfo, dates, matrices


def runLengths(mask):
    """Longitudes de las rachas de True consecutivos en cada fila de una matriz booleana.

    Devuelve un DataFrame con una fila por racha: fila (serie), inicio (índice de día) y longitud.
    """
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    change = np.diff(padded, axis=1)
    startRow, startCol = np.nonzero(change == 1)
    endRow, endCol = np.nonzero(change == -1)
    # np.nonzero recorre por filas y columnas en orden, así que inicios y finales quedan emparejados.
    return pd.DataFrame({"fila": startRow, "inicio": startCol, "longitud": endCol - startCol})
