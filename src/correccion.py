"""Corrección del historial de ventas por faltantes con un perfil horario (etapa 7).

Método de la propuesta del proyecto (sección 3.1), inspirado en el trabajo previo de
Wang et al. (2025), que recupera la demanda latente durante faltantes con modelos más
complejos. No es un aporte propio: aquí usamos la versión simple de la propuesta.

1. Perfil horario por serie: proporción de la venta de la ventana 6-22 (horas 6..21) que cae en
   cada hora, calculada con días sin faltante registrado (stock_hour6_22_cnt == 0) y venta
   positiva en la ventana. Si la serie tiene menos de `minCleanDays` días útiles se usa el perfil
   de su categoría (first_category_id), con los mismos días.
2. Día con faltante parcial: venta de las horas disponibles de la ventana dividida entre la
   proporción del perfil que representan esas horas, más la venta fuera de la ventana. Si esa
   proporción es menor que `minShare`, el escalamiento no se usa y se aplica el respaldo.
3. Día con faltante en toda la ventana (o proporción < minShare): respaldo = media de la venta
   observada de los días sin faltante del mismo día de la semana en las 4 semanas previas
   (t-7, t-14, t-21, t-28); si no hay ninguno, media de los días sin faltante de t-28 ... t-1;
   si tampoco hay, se escala con el multiplicador tope 1 / minShare (o no se corrige si no hay
   horas disponibles con peso en el perfil).
4. La demanda corregida nunca es menor que la venta observada del día.

Sin información futura: el perfil de cada corte se calcula solo con días anteriores al corte
(argumento `dayMask`); el respaldo de un día solo usa días anteriores a ese día, y la
corrección de un día solo usa sus propios datos horarios. La demanda corregida es una
**demanda estimada**: sirve como objetivo y como historial de entrenamiento, nunca como verdad
de referencia en métricas ni en la simulación.

Trabaja con matrices serie x día (como datos.loadDailyMatrices) y con arreglos horarios
(serie x día x 24).
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import modelos
from datos import hourlyArrays, iterBatches, seriesKey, windowEnd, windowStart

nWindowHours = windowEnd - windowStart  # 16 horas (6..21)

# Códigos del método usado en cada celda
methodNames = {
    0: "sin faltante (sin cambio)",
    1: "perfil horario (escalamiento)",
    2: "respaldo: mismo día de la semana, 4 semanas",
    3: "respaldo: días sin faltante, 28 días",
    4: "escalamiento con tope (sin respaldo)",
    5: "sin corrección (sin información)",
}


# ----------------------------- Lectura -----------------------------

def loadHourly(path, seriesInfo, nDays):
    """Listas horarias (hours_sale, hours_stock_status) de las series de seriesInfo, en su orden.

    Devuelve hoursSale (nSeries, nDays, 24) float64 y hoursStatus (nSeries, nDays, 24) int8.
    Comprueba que las series aparecen en el mismo orden que seriesInfo (orden del parquet).
    """
    wanted = seriesInfo[seriesKey].to_numpy().astype(np.int64)
    wantedSet = set(map(tuple, wanted.tolist()))
    saleParts, statusParts, keyParts = [], [], []
    for batch in iterBatches(path, ["store_id", "product_id", "hours_sale", "hours_stock_status"], nDays):
        store = batch.column("store_id").to_numpy()
        product = batch.column("product_id").to_numpy()
        if len(store) % nDays:
            raise ValueError("El lote no contiene series completas")
        firstStore, firstProduct = store[::nDays], product[::nDays]
        keep = np.array([(s, p) in wantedSet for s, p in zip(firstStore, firstProduct)])
        if not keep.any():
            continue
        hoursSale, hoursStatus = hourlyArrays(batch)
        rowKeep = np.repeat(keep, nDays)
        saleParts.append(hoursSale[rowKeep].reshape(-1, nDays, 24).astype("float64"))
        statusParts.append(hoursStatus[rowKeep].reshape(-1, nDays, 24))
        keyParts.append(np.c_[firstStore[keep], firstProduct[keep]])
    keys = np.concatenate(keyParts).astype(np.int64)
    if keys.shape != wanted.shape or not (keys == wanted).all():
        raise ValueError("Las series horarias no están en el mismo orden que seriesInfo")
    return np.concatenate(saleParts), np.concatenate(statusParts)


# ----------------------------- Perfil horario -----------------------------

def profileSums(hoursSale, stockCnt, dayMask):
    """Sumas horarias de la ventana en días sin faltante dentro de dayMask y número de días útiles.

    dayMask: vector booleano (nDays,) con los días permitidos (p. ej., anteriores al corte).
    Día útil = sin faltante registrado y con venta positiva en la ventana.
    Devuelve (sums (nSeries, 16), nUseful (nSeries,)).
    """
    clean = (stockCnt == 0) & np.asarray(dayMask, dtype=bool)[None, :]
    window = hoursSale[:, :, windowStart:windowEnd]
    sums = np.einsum("sd,sdh->sh", clean.astype("float64"), window)
    nUseful = (clean & (window.sum(axis=2) > 0)).sum(axis=1)
    return sums, nUseful


def categorySums(sums, category):
    """Suma de las sumas horarias por categoría; devuelve (códigos de categoría, matriz por categoría)."""
    codes, inverse = np.unique(np.asarray(category), return_inverse=True)
    catSums = np.zeros((len(codes), sums.shape[1]))
    np.add.at(catSums, inverse, sums)
    return codes, inverse, catSums


def normalize(sums):
    """Filas que suman 1 (NaN si la fila suma 0)."""
    total = sums.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, sums / np.where(total > 0, total, 1.0), np.nan)


def buildProfiles(hoursSale, stockCnt, category, dayMask, minCleanDays):
    """Perfil horario (nSeries, 16) de cada serie con los días de dayMask.

    Serie con al menos minCleanDays días útiles: perfil propio. Si no: perfil de su categoría
    (first_category_id), sumando las ventas horarias de los días útiles de todas las series de la
    categoría. Devuelve (profile, ownProfile (bool por serie), nUseful).
    """
    sums, nUseful = profileSums(hoursSale, stockCnt, dayMask)
    _, inverse, catSums = categorySums(sums, category)
    own = nUseful >= minCleanDays
    profile = np.where(own[:, None], normalize(sums), normalize(catSums)[inverse])
    if np.isnan(profile).any():
        raise ValueError("Hay series sin perfil propio ni de categoría")
    return profile, own, nUseful


# ----------------------------- Respaldo -----------------------------

def fallbackMatrices(sales, stockCnt, weeks=4, window=28):
    """Respaldo de cada (serie, día) con días anteriores a ese día.

    sameWeekday: media de la venta observada de los días sin faltante entre t-7, ..., t-7*weeks.
    recent: media de la venta observada de los días sin faltante entre t-window ... t-1.
    NaN si no hay ningún día sin faltante en el conjunto correspondiente.
    """
    nSeries, nDays = sales.shape
    clean = stockCnt == 0
    cleanSales = np.where(clean, sales, 0.0)
    sumSame = np.zeros((nSeries, nDays))
    nSame = np.zeros((nSeries, nDays))
    for j in range(1, weeks + 1):
        lag = 7 * j
        sumSame[:, lag:] += cleanSales[:, :-lag]
        nSame[:, lag:] += clean[:, :-lag]
    cumSales = np.concatenate([np.zeros((nSeries, 1)), np.cumsum(cleanSales, axis=1)], axis=1)
    cumClean = np.concatenate([np.zeros((nSeries, 1)), np.cumsum(clean, axis=1)], axis=1)
    lo = np.maximum(np.arange(nDays) - window, 0)
    hi = np.arange(nDays)  # días lo ... t-1
    sumRecent = cumSales[:, hi] - cumSales[:, lo]
    nRecent = cumClean[:, hi] - cumClean[:, lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        sameWeekday = np.where(nSame > 0, sumSame / np.maximum(nSame, 1), np.nan)
        recent = np.where(nRecent > 0, sumRecent / np.maximum(nRecent, 1), np.nan)
    return sameWeekday, recent


# ----------------------------- Corrección -----------------------------

def correctCells(hoursSale, windowAvailable, profile, fallbackSame, fallbackRecent, minShare):
    """Demanda corregida de un conjunto de celdas (serie-día) dadas como arreglos planos.

    hoursSale (n, 24): ventas horarias observadas (en horas con faltante, lo que se haya registrado).
    windowAvailable (n, 16): True en las horas de la ventana sin faltante.
    profile (n, 16): perfil horario de la serie de cada celda.
    fallbackSame, fallbackRecent (n,): respaldos (NaN si no existen).
    Devuelve (corregida (n,), método (n,) con los códigos de methodNames, proporción del perfil
    disponible (n,)).
    """
    observed = hoursSale.sum(axis=1)
    windowSales = hoursSale[:, windowStart:windowEnd]
    outside = observed - windowSales.sum(axis=1)
    nAvailable = windowAvailable.sum(axis=1)
    share = (profile * windowAvailable).sum(axis=1)
    availableSales = (windowSales * windowAvailable).sum(axis=1)
    clean = nAvailable == nWindowHours
    scale = ~clean & (nAvailable > 0) & (share >= minShare)
    needFallback = ~clean & ~scale
    useSame = needFallback & ~np.isnan(fallbackSame)
    useRecent = needFallback & np.isnan(fallbackSame) & ~np.isnan(fallbackRecent)
    capped = needFallback & np.isnan(fallbackSame) & np.isnan(fallbackRecent) & (share > 0)
    estimate = observed.copy()
    method = np.zeros(len(observed), dtype=np.int8)
    with np.errstate(divide="ignore", invalid="ignore"):
        estimate[scale] = availableSales[scale] / share[scale] + outside[scale]
    estimate[useSame] = fallbackSame[useSame]
    estimate[useRecent] = fallbackRecent[useRecent]
    estimate[capped] = availableSales[capped] / minShare + outside[capped]
    method[scale], method[useSame], method[useRecent], method[capped] = 1, 2, 3, 4
    method[needFallback & ~useSame & ~useRecent & ~capped] = 5
    return np.maximum(estimate, observed), method, share


def correctHistory(hoursSale, hoursStatus, stockCnt, profile, minShare, sales=None):
    """Historial corregido (nSeries, nDays) y método por celda, con un perfil fijo por serie.

    Los días sin faltante registrado quedan igual (venta observada). El respaldo de cada día usa
    solo días anteriores a ese día; el perfil lo decide quien llama (calculado antes del corte).
    """
    nSeries, nDays, _ = hoursSale.shape
    if sales is None:
        sales = hoursSale.sum(axis=2)
    sameWeekday, recent = fallbackMatrices(sales, stockCnt)
    available = hoursStatus[:, :, windowStart:windowEnd] == 0
    corrected = sales.astype("float64").copy()
    method = np.zeros((nSeries, nDays), dtype=np.int8)
    share = np.ones((nSeries, nDays))
    rows, cols = np.nonzero(stockCnt > 0)
    est, meth, sh = correctCells(hoursSale[rows, cols], available[rows, cols], profile[rows],
                                 sameWeekday[rows, cols], recent[rows, cols], minShare)
    corrected[rows, cols] = est
    method[rows, cols] = meth
    share[rows, cols] = sh
    return corrected, method, share


# ----------------------------- Validación por ocultamiento -----------------------------

def patternType(flags):
    """Tipo de patrón de faltante en la ventana (flags (n, 16), 1 = faltante).

    'toda la ventana' (16 h); un solo tramo que incluye la primera hora: 'inicio'; que incluye la
    última: 'fin'; que no toca ningún extremo: 'interior'; dos o más tramos: 'varios tramos'.
    """
    flags = np.asarray(flags, dtype=np.int8)
    n = flags.sum(axis=1)
    padded = np.concatenate([np.zeros((len(flags), 1), np.int8), flags, np.zeros((len(flags), 1), np.int8)], axis=1)
    blocks = (np.diff(padded, axis=1) == 1).sum(axis=1)
    out = np.full(len(flags), "interior", dtype=object)
    out[flags[:, -1] == 1] = "fin"
    out[flags[:, 0] == 1] = "inicio"
    out[blocks > 1] = "varios tramos"
    out[n == nWindowHours] = "toda la ventana"
    out[n == 0] = "sin faltante"
    return out


def maskingValidation(hoursSale, hoursStatus, sales, stockCnt, category, dayLimit, minCleanDays, minShare, seed):
    """Validación de la corrección ocultando horas de días sin faltante anteriores a dayLimit.

    A cada día sin faltante (stockCnt == 0) con índice < dayLimit se le asigna, al azar (semilla
    `seed`), el patrón horario de faltante de la ventana de un día real con faltante (stockCnt > 0)
    anterior a dayLimit (de cualquier serie del conjunto). Las ventas de las horas ocultas se ponen
    en cero y se reconstruye el día con correctCells. El perfil es "dejando uno fuera": días sin
    faltante anteriores a dayLimit, sin el propio día. El respaldo usa días anteriores al día.

    Devuelve un DataFrame con una fila por día validado: serie, dia, tipo, horasOcultas,
    perfilPropio, metodo, verdad (venta observada real), observadoOculto (venta visible tras
    ocultar) y reconstruido.
    """
    rng = np.random.default_rng(seed)
    nSeries, nDays, _ = hoursSale.shape
    dayMask = np.arange(nDays) < dayLimit
    windowFlags = hoursStatus[:, :, windowStart:windowEnd] == 1
    poolRows, poolCols = np.nonzero((stockCnt > 0) & dayMask[None, :])
    pool = windowFlags[poolRows, poolCols]
    rows, cols = np.nonzero((stockCnt == 0) & dayMask[None, :])
    patterns = pool[rng.integers(0, len(pool), size=len(rows))]

    # Perfil dejando fuera el propio día
    sums, nUseful = profileSums(hoursSale, stockCnt, dayMask)
    _, inverse, catSums = categorySums(sums, category)
    daySales = hoursSale[rows, cols][:, windowStart:windowEnd]
    ownLoo = sums[rows] - daySales
    usefulLoo = nUseful[rows] - (daySales.sum(axis=1) > 0)
    catLoo = catSums[inverse[rows]] - daySales
    profile = np.where((usefulLoo >= minCleanDays)[:, None], normalize(ownLoo), normalize(catLoo))
    if np.isnan(profile).any():
        raise ValueError("Perfil indefinido en la validación")

    sameWeekday, recent = fallbackMatrices(sales, stockCnt)
    maskedSale = hoursSale[rows, cols].copy()
    window = maskedSale[:, windowStart:windowEnd]
    window[patterns] = 0.0
    maskedSale[:, windowStart:windowEnd] = window
    est, meth, share = correctCells(maskedSale, ~patterns, profile, sameWeekday[rows, cols], recent[rows, cols], minShare)
    return pd.DataFrame({
        "serie": rows.astype("int32"), "dia": cols.astype("int16"), "tipo": patternType(patterns),
        "horasOcultas": patterns.sum(axis=1).astype("int8"), "perfilPropio": usefulLoo >= minCleanDays,
        "metodo": meth, "proporcionPerfilVisible": share,
        "verdad": sales[rows, cols].astype("float64"), "observadoOculto": maskedSale.sum(axis=1),
        "reconstruido": est,
    })


# ----------------------------- Entrenamiento -----------------------------

def fitLgbmCleanValidation(train, features, categorical, innerValid, cleanTarget, objective, alpha=None):
    """LightGBM con el procedimiento de la etapa 3 (modelos.fitLgbm, sin cambios) y validación interna
    solo en días sin faltante registrado.

    Con historial corregido, el objetivo de los días con faltante es demanda estimada, que no puede
    ser verdad de referencia. Por eso: (1) la rejilla y la parada temprana se evalúan solo en las
    filas de la semana interna con stock_hour6_22_cnt == 0 (allí demanda corregida = venta
    observada); (2) las filas con faltante de la semana interna no entran al ajuste interno (serían
    días posteriores al ajuste); (3) el reajuste final usa todas las filas de `train` con la
    configuración y el número de árboles elegidos, igual que el último paso de modelos.fitLgbm.
    El reajuste que modelos.fitLgbm hace sobre las filas reducidas se descarta.
    """
    innerValid = np.asarray(innerValid, dtype=bool)
    keep = ~innerValid | np.asarray(cleanTarget, dtype=bool)
    reduced = train.loc[keep].reset_index(drop=True)
    _, choice, innerTime = modelos.fitLgbm(reduced, features, categorical, innerValid[keep], objective, alpha)
    start = time.perf_counter()
    dFull = lgb.Dataset(train[features], np.ascontiguousarray(train["y"].to_numpy(dtype="float64")),
                        categorical_feature=categorical, free_raw_data=False)
    model = lgb.train(modelos.lgbmParams(objective, alpha, choice["num_leaves"], choice["min_data_in_leaf"]), dFull,
                      num_boost_round=max(choice["nArboles"], 1))
    choice = dict(choice, filasValidacionInterna=int((innerValid & keep).sum()),
                  filasExcluidasSemanaInterna=int((~keep).sum()))
    return model, choice, innerTime + time.perf_counter() - start


# ----------------------------- Métricas -----------------------------

def pointMetrics(actual, forecast, mask):
    """MAE, RMSE, R², WAPE y sesgo agregados (micro) sobre las celdas de mask.

    R² = 1 - SSE / SST con la media de las celdas evaluadas; WAPE = sum|y - yhat| / sum y;
    sesgo = sum(yhat - y) / sum y.
    """
    y = actual[mask].astype("float64")
    yhat = forecast[mask].astype("float64")
    if np.isnan(yhat).any():
        raise ValueError("Hay celdas sin pronóstico")
    err = yhat - y
    sse = float((err ** 2).sum())
    return {"n": int(mask.sum()), "MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt(sse / len(y))),
            "R2": 1.0 - sse / float(((y - y.mean()) ** 2).sum()), "WAPE": float(np.abs(err).sum() / y.sum()),
            "sesgo": float(err.sum() / y.sum())}


def interpolateAtShortage(shortage, other, level):
    """Valor de `other` (excedente o k) donde una curva k alcanza una tasa de faltante `level`.

    shortage y other siguen el orden de k creciente; la curva debe tener faltante estrictamente
    decreciente. Interpolación lineal; NaN si el nivel cae fuera del rango (no se extrapola) o si
    la curva no es monótona.
    """
    shortage = np.asarray(shortage, dtype="float64")
    other = np.asarray(other, dtype="float64")
    if not (np.diff(shortage) < 0).all() or level > shortage[0] or level < shortage[-1]:
        return np.nan
    return float(np.interp(level, shortage[::-1], other[::-1]))
