"""Proyecto final de Aprendizaje Automático: pronóstico de la demanda de productos frescos y su aplicación a la
decisión de pedido, con FreshRetailNet-50K (regresión supervisada).

Objetivo principal: pronosticar la venta del día siguiente de cada producto en cada tienda y comparar cuatro
algoritmos de regresión (regresión lineal múltiple, Ridge, Random Forest y LightGBM) contra una referencia
estacional, con la misma partición temporal y las mismas métricas (MAE, MSE/RMSE, R², WAPE y sesgo).

Aplicación: usar cada pronóstico para simular el pedido de un perecedero y medir qué parte del faltante y del
excedente depende del modelo y qué parte de cuánto se pide por encima del pronóstico (factor de margen k).
Secundaria: si entrenar con un historial corregido por faltantes cambia esa decisión.

El script ejecuta el flujo completo en el orden de la historia, con una función por paso:

    1. descargarDatos          FreshRetailNet-50K desde Hugging Face, con comprobación de SHA256.
    2. construirPiloto         4,998 series tienda–producto, estratificadas por categoría (semilla 42).
    3. explorarDatos           EDA: diccionario, valores nulos, atípicos, correlación y días con faltante.
    4. construirVariables      calendario de cortes temporales y variables con datos hasta t−1.
    5. entrenarYEvaluarModelos referencia t−7, OLS, Ridge, Random Forest y LightGBM (L2, L1, cuantiles):
                               4 cortes de validación y métricas en entrenamiento, validación y prueba.
    6. simularInventario       simulación de reabastecimiento y frontera faltante–excedente.
    7. seleccionarYProbar      tres formas de elegir (por precisión, por cuantil, por decisión), comprobación
                               contra las selecciones congeladas y evaluación única en la prueba ciega.
    8. historialCorregido      pregunta secundaria: historial corregido por faltantes (idea de Wang et al., 2025),
                               en validación y como análisis secundario posterior en la prueba ciega.
    9. generarFiguras          las figuras centrales del informe y la presentación.

Uso:
    python proyecto_final.py                     # todo, reutilizando lo ya calculado en data/interim/
    python proyecto_final.py --paso modelos      # solo un paso (usa la caché de los anteriores)
    python proyecto_final.py --desde inventario  # desde un paso hasta el final
    python proyecto_final.py --recalcular        # ignora la caché de los pasos que se ejecuten

Reglas que respeta el código (ausencia de fuga de información):
    - Partición temporal: cada modelo se ajusta solo con días anteriores a su corte; las variables del día t
      usan ventas y faltantes hasta t−1. No hay validación cruzada k-fold porque mezclaría días futuros.
    - Hiperparámetros elegidos con los 7 días previos a cada corte (validación interna), nunca con el corte.
    - La semana de prueba ciega (2024-06-26 a 2024-07-02) no interviene en ninguna elección: las selecciones
      se reproducen solo con validación y se comparan con las congeladas antes de abrir esa semana.
    - Semilla 42 en el piloto, LightGBM (deterministic=True), Random Forest y el remuestreo bootstrap.

Distinguimos siempre ventas observadas (censuradas por los faltantes), demanda estimada y parámetros
simulados (vida útil, plazo de entrega cero, regla de pedido): la simulación usa ventas observadas en días
sin faltante registrado como demanda, nunca demanda reconstruida.
"""

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

rootDir = Path(__file__).resolve().parent
sys.path.insert(0, str(rootDir / "src"))
import comparacion as comp  # noqa: E402
import congelado  # noqa: E402
import correccion as cor  # noqa: E402
import eda  # noqa: E402
import estilo  # noqa: E402
import features as feat  # noqa: E402
import modelos  # noqa: E402
import seleccion as sel  # noqa: E402
import simulacion as sim  # noqa: E402
from datos import loadDailyMatrices, seriesKey, staticColumns  # noqa: E402
from evaluacion import buildFoldCalendar, eligibilityMasks, foldDayIndex, pooledMetrics, seasonalForecast  # noqa: E402

# ----------------------------------------------------------------------------------------------------
# Configuración general
# ----------------------------------------------------------------------------------------------------
seed = 42
rawDir = rootDir / "data" / "raw"
interimDir = rootDir / "data" / "interim"
tablesDir = rootDir / "reports" / "tables"
figuresDir = rootDir / "reports" / "figures"
trainPath = rawDir / "train.parquet"
evalPath = rawDir / "eval.parquet"

# Datos: Dingdong-Inc. (2025), FreshRetailNet-50K, licencia CC-BY-4.0. SHA256 registrados al descargar
# (coinciden con la etiqueta X-Linked-ETag que publica Hugging Face).
dataUrls = {
    "train.parquet": "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet",
    "eval.parquet": "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/eval.parquet",
}
dataSha256 = {
    "train.parquet": "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d",
    "eval.parquet": "1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e",
}

foldStarts = ["2024-05-29", "2024-06-05", "2024-06-12", "2024-06-19"]  # 4 semanas de validación dentro de train
nTrainDays = 90                # 2024-03-28 a 2024-06-25
shelfLives = [1, 2, 3]         # vida útil m (parámetro simulado), un escenario por valor
shortageLimit = 0.05           # objetivo de servicio supuesto: faltante <= 5 % de la demanda
nReplicates = 1000             # réplicas bootstrap por series

variants = {"sin_actividad": feat.numericFeatures, "con_actividad": feat.numericFeatures + [feat.activityFeature]}
categoricalCols = feat.staticFeatures + feat.calendarFeatures
lgbmObjectives = {"lgbm_l2": ("l2", None), "lgbm_l1": ("l1", None), "lgbm_q0.75": ("quantile", 0.75),
                  "lgbm_q0.90": ("quantile", 0.90), "lgbm_q0.95": ("quantile", 0.95)}
quantileOf = {"lgbm_q0.75": 0.75, "lgbm_q0.90": 0.90, "lgbm_q0.95": 0.95}
quantModels = list(quantileOf)
pointModels = ["ols", "ridge", "rf", "lgbm_l2", "lgbm_l1"]

# Etiquetas cortas de configuraciones (las mismas que usan las tablas de selección)
modelLabel = {"estacional_t-7": "Referencia t−7", "ridge": "Ridge", "lgbm_l2": "LGBM-L2", "lgbm_l1": "LGBM-L1",
              "lgbm_q0.75": "LGBM-q0.75", "lgbm_q0.90": "LGBM-q0.90", "lgbm_q0.95": "LGBM-q0.95",
              "ols": "OLS", "rf": "Random Forest"}
variantLabel = {"no_aplica": "", "sin_actividad": " (sin act.)", "con_actividad": " (con act.)"}
criterionOrder = ["C1", "C1_ingenuo", "C2", "C3"]       # claves internas; nombres en estilo.criterionLabels
criterionName = dict(estilo.criterionLabels)
testNote = "prueba: métricas de comparación de modelos; no se usan para seleccionar nada; las selecciones de inventario siguen siendo las congeladas"


def sha256File(path):
    """SHA256 de un archivo, leído por bloques."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def saveTable(frame, name, index=False):
    """Guarda una tabla en reports/tables/ y devuelve su ruta."""
    path = tablesDir / name
    frame.to_csv(path, index=index)
    return path


def requireFiles(*paths):
    """Falla con un mensaje claro si falta una salida de un paso anterior."""
    missing = [str(p.relative_to(rootDir)) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Faltan resultados de pasos anteriores: " + ", ".join(missing)
                                + ". Ejecute el script sin --paso o con --desde en un paso anterior.")


def configLabel(model, variant, k=None):
    """Etiqueta de una configuración, p. ej. 'LGBM-L1 (con act.) ×1.40'."""
    return modelLabel[model] + variantLabel[variant] + (f" ×{k:.2f}" if k is not None else "")


# ----------------------------------------------------------------------------------------------------
# Lectura común del piloto
# ----------------------------------------------------------------------------------------------------
def loadPilotMatrices():
    """Matrices serie × día del piloto en el orden del archivo (90 días de train + 7 de prueba ciega)."""
    data = np.load(interimDir / "matrices_piloto.npz", allow_pickle=False)
    seriesInfo = pd.DataFrame({c: data[c] for c in staticColumns})
    dates = pd.DatetimeIndex(data["dates"].astype("datetime64[D]"))
    return seriesInfo, dates, data["sales"], data["stockCnt"], data["activity"]


def loadCalendar(dates):
    """Calendario de los cuatro cortes de validación reconstruido con evaluacion.buildFoldCalendar."""
    calendar = buildFoldCalendar(dates[:nTrainDays], foldStarts, foldLength=7)
    calendar["diaSemanaInicio"] = pd.to_datetime(calendar["inicioValidacion"]).dt.day_name()
    return calendar


def loadSortedValidation():
    """Predicciones de validación como matrices (series ordenadas por tienda y producto, 28 días).

    Es la representación con la que se simula el inventario: una matriz por modelo y variante con el
    pronóstico final (recortado en 0 y, en los cuantiles, reordenado), más la venta observada y las horas
    con faltante de cada celda.
    """
    table = pd.read_parquet(interimDir / "predicciones_validacion.parquet",
                            columns=["store_id", "product_id", "date", "modelo", "variante", "prediccionFinal",
                                     "y", "stock_hour6_22_cnt", "elegiblePrincipal"])
    keyCode = table["store_id"].to_numpy().astype(np.int64) * 100_000 + table["product_id"].to_numpy()
    seriesKeys = np.unique(keyCode)
    seriesIdx = np.searchsorted(seriesKeys, keyCode)
    dayNum = pd.to_datetime(table["date"]).to_numpy().astype("datetime64[D]").astype(np.int64)
    dayIdx = dayNum - dayNum.min()
    nSeries, nDays = len(seriesKeys), int(dayIdx.max()) + 1
    dates = pd.date_range(pd.Timestamp(np.datetime64(int(dayNum.min()), "D")), periods=nDays, freq="D")
    forecasts, sales, stockCnt = {}, None, None
    for (m, v), idx in table.groupby(["modelo", "variante"], sort=False).indices.items():
        matrix = np.full((nSeries, nDays), np.nan)
        matrix[seriesIdx[idx], dayIdx[idx]] = table["prediccionFinal"].to_numpy()[idx]
        assert not np.isnan(matrix).any() and (matrix >= 0).all(), (m, v)
        forecasts[(m, v)] = matrix
        if sales is None:
            sales = np.full((nSeries, nDays), np.nan)
            sales[seriesIdx[idx], dayIdx[idx]] = table["y"].to_numpy()[idx]
            stockCnt = np.zeros((nSeries, nDays), dtype=np.int8)
            stockCnt[seriesIdx[idx], dayIdx[idx]] = table["stock_hour6_22_cnt"].to_numpy()[idx]
    assert dates[0] == pd.Timestamp("2024-05-29") and dates[-1] == pd.Timestamp("2024-06-25")
    return {"forecasts": forecasts, "sales": sales, "stockCnt": stockCnt, "principal": stockCnt == 0, "dates": dates,
            "store": (seriesKeys // 100_000).astype("int16"), "product": (seriesKeys % 100_000).astype("int16")}


# ----------------------------------------------------------------------------------------------------
# 1. Datos
# ----------------------------------------------------------------------------------------------------
def descargarDatos(forzar=False):
    """Descarga train.parquet y eval.parquet de Hugging Face y comprueba su SHA256.

    Si un archivo ya existe y su SHA256 coincide, no se vuelve a descargar. Si no coincide tras la descarga,
    el script se detiene: trabajar con otros datos invalidaría la reproducción.
    """
    rawDir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, url in dataUrls.items():
        path = rawDir / name
        if path.exists() and sha256File(path) == dataSha256[name]:
            print(f"  {name}: ya está en data/raw/ y su SHA256 coincide; no se descarga")
        else:
            print(f"  Descargando {name} ({url}) ...")
            partial = path.with_suffix(".part")
            request = urllib.request.Request(url, headers={"User-Agent": "proyecto-final-demanda-perecederos"})
            with urllib.request.urlopen(request, timeout=300) as response, open(partial, "wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
            digest = sha256File(partial)
            if digest != dataSha256[name]:
                partial.unlink()
                raise RuntimeError(f"SHA256 distinto en {name}: {digest} (esperado {dataSha256[name]})")
            partial.replace(path)
            print(f"  {name}: descargado ({path.stat().st_size / 1e6:.1f} MB), SHA256 correcto")
        rows.append({"archivo": name, "bytes": path.stat().st_size, "MB": round(path.stat().st_size / 1e6, 2),
                     "sha256": sha256File(path), "coincideConHF": True})
    saveTable(pd.DataFrame(rows), "datos_archivos.csv")


# ----------------------------------------------------------------------------------------------------
# 2. Piloto
# ----------------------------------------------------------------------------------------------------
def construirPiloto(forzar=False):
    """Piloto de 4,998 series: 10 % de las series de cada categoría de nivel 1, semilla 42.

    Solo usa un atributo fijo del producto (first_category_id), nunca ventas ni faltantes, para que la
    elección de series no use información de ningún periodo evaluado. Guarda también las matrices diarias
    del piloto (train + prueba ciega) que usan los pasos siguientes.
    """
    pilotPath = interimDir / "piloto_series_semilla42.csv"
    matricesPath = interimDir / "matrices_piloto.npz"
    if not forzar and pilotPath.exists() and matricesPath.exists():
        print("  Reutilizando el piloto guardado en data/interim/")
        return
    interimDir.mkdir(parents=True, exist_ok=True)
    keys = pq.read_table(trainPath, columns=seriesKey + ["first_category_id"]).to_pandas()
    seriesTable = keys.drop_duplicates(seriesKey).sort_values(seriesKey).reset_index(drop=True)
    assert len(seriesTable) == 50_000 and keys.groupby(seriesKey)["first_category_id"].nunique().max() == 1
    pilot = (seriesTable.groupby("first_category_id", group_keys=False)
             .apply(lambda g: g.sample(frac=0.1, random_state=seed))
             .sort_values(seriesKey).reset_index(drop=True))
    pilot.to_csv(pilotPath, index=False)
    print(f"  Piloto: {len(pilot):,} series de {pilot['store_id'].nunique()} tiendas y {pilot['product_id'].nunique()} productos")

    # Matrices diarias (orden del archivo); la prueba ciega se guarda aparte en las columnas 90 a 96 y
    # ningún paso de ajuste o selección la lee.
    dailyVars = ("sale_amount", "stock_hour6_22_cnt", "activity_flag")
    seriesInfo, trainDates, trainDaily = loadDailyMatrices(trainPath, dailyVars, seriesFilter=pilot)
    evalInfo, evalDates, evalDaily = loadDailyMatrices(evalPath, dailyVars, seriesFilter=pilot)
    assert len(trainDates) == nTrainDays and len(evalDates) == 7 and (evalInfo == seriesInfo).all().all()
    dates = trainDates.append(evalDates)
    assert (np.diff(dates.values).astype("timedelta64[D]") == np.timedelta64(1, "D")).all()
    np.savez_compressed(
        matricesPath, dates=dates.values.astype("datetime64[D]"),
        sales=np.hstack([trainDaily["sale_amount"], evalDaily["sale_amount"]]).astype("float64"),
        stockCnt=np.hstack([trainDaily["stock_hour6_22_cnt"], evalDaily["stock_hour6_22_cnt"]]).astype("int16"),
        activity=np.hstack([trainDaily["activity_flag"], evalDaily["activity_flag"]]).astype("int8"),
        **{c: seriesInfo[c].to_numpy() for c in feat.staticFeatures})
    print(f"  Matrices del piloto: {len(seriesInfo):,} series × {len(dates)} días ({dates[0].date()} a {dates[-1].date()})")


# ----------------------------------------------------------------------------------------------------
# 3. Análisis exploratorio
# ----------------------------------------------------------------------------------------------------
def explorarDatos(forzar=False):
    """EDA del piloto con los 90 días de train (la prueba ciega no se usa aquí).

    Tablas: diccionario de variables, valores nulos del archivo completo, atípicos (z robusto > 3.5 por serie,
    con Tukey Q3 + 3·IQR como contraste), correlación de Spearman, días con faltante y la serie de ejemplo
    de la censura. Decisión sobre atípicos: se conservan (son picos de demanda reales, más frecuentes con
    promoción y en fin de semana).
    """
    cachePath = interimDir / "eda_figuras.npz"
    if not forzar and cachePath.exists():
        print("  Reutilizando las tablas de EDA")
        return
    requireFiles(interimDir / "piloto_series_semilla42.csv")
    pilot = pd.read_csv(interimDir / "piloto_series_semilla42.csv")
    dailyColumns = ("sale_amount", "stock_hour6_22_cnt", "activity_flag", "holiday_flag", "discount",
                    "precpt", "avg_temperature", "avg_humidity", "avg_wind_level")
    seriesInfo, dates, daily = loadDailyMatrices(trainPath, dailyColumns, seriesFilter=pilot)
    sales = daily["sale_amount"].astype("float64")
    stockCnt = daily["stock_hour6_22_cnt"]
    activity = daily["activity_flag"]
    nSeries, nDays = sales.shape
    hourKeys, hoursSale, hoursStatus = eda.loadHourly(trainPath, pilot, nDays)
    assert (hourKeys[seriesKey].to_numpy() == seriesInfo[seriesKey].to_numpy()).all()
    firstCutDay = int(np.searchsorted(dates, pd.Timestamp(foldStarts[0])))
    featureMatrices = feat.buildFeatureMatrices(sales, stockCnt)

    # --- Diccionario de variables ---
    schema = pq.ParquetFile(trainPath).schema_arrow
    weatherReason = ("No: el clima del día t no se conoce al emitir el pronóstico (cierre de t−1) y no tenemos "
                     "pronósticos meteorológicos; tampoco usamos el clima de días anteriores")
    idReason = "Sí: categórica fija de la serie (one-hot en modelos lineales; código entero en árboles)"
    rawRows = [
        ("city_id", "categórica (identificador)", "Ciudad (codificada)", idReason),
        ("store_id", "categórica (identificador)", "Tienda (codificada); con product_id forma la llave de la serie", idReason),
        ("management_group_id", "categórica (identificador)", "Grupo de gestión del producto (nivel más alto de la jerarquía)", idReason),
        ("first_category_id", "categórica (identificador)", "Categoría de nivel 1 (estratos del piloto)", idReason),
        ("second_category_id", "categórica (identificador)", "Categoría de nivel 2", idReason),
        ("third_category_id", "categórica (identificador)", "Categoría de nivel 3", idReason),
        ("product_id", "categórica (identificador)", "Producto (codificado); con store_id forma la llave de la serie", idReason),
        ("dt", "temporal (fecha)", "Fecha del registro (texto AAAA-MM-DD)",
         "Indirecto: ordena los días, define los cortes temporales y el día de la semana (dayOfWeek)"),
        ("sale_amount", "numérica continua (≥ 0)", "Venta diaria observada; README: \"after global normalization (Multiplied by a specific coefficient)\" (no sabemos si el coeficiente varía por serie); censurada cuando hay faltante",
         "Sí: es el objetivo (venta observada de t) y la fuente de rezagos, medias y desviaciones (hasta t−1)"),
        ("hours_sale", "arreglo horario (24 valores continuos)", "Venta observada por hora; su suma reproduce sale_amount",
         "No directamente: pronosticamos el total diario; se usa para verificar la venta diaria y en las figuras de censura"),
        ("stock_hour6_22_cnt", "conteo (0 a 16 horas)", "Horas con faltante de inventario entre las 6:00 y las 22:00",
         "Sí, solo de días anteriores (faltantes previos); la de t define las máscaras de evaluación y nunca es predictor"),
        ("hours_stock_status", "arreglo horario (24 valores binarios)", "Estado horario de inventario (1 = faltante)",
         "No directamente: reproduce stock_hour6_22_cnt y se usa en las figuras de censura"),
        ("discount", "numérica continua (razón de precios)", "Razón precio con descuento / precio normal (1 = sin descuento)",
         "No: excluido; el valor 0 tiene dos patrones incompatibles entre productos y el descuento parece depender de las ventas del día"),
        ("holiday_flag", "binaria", "Indicador de día festivo",
         "No: excluida; difiere del calendario oficial el 2024-04-28 y el 2024-05-11 sin forma de resolverlo con los datos; usamos el día de la semana"),
        ("activity_flag", "binaria", "Indicador de actividad promocional",
         "Solo en la variante con actividad: supuesto del experimento de que la actividad planificada de t se conoce al pronosticar"),
        ("precpt", "numérica continua (≥ 0)", "Precipitación total del día", weatherReason),
        ("avg_temperature", "numérica continua", "Temperatura media del día", weatherReason),
        ("avg_humidity", "numérica continua", "Humedad media del día", weatherReason),
        ("avg_wind_level", "numérica continua", "Nivel medio de viento del día", weatherReason),
    ]
    rawDictionary = pd.DataFrame(rawRows, columns=["variable", "tipo", "descripcion", "usoEnModelos"])
    assert rawDictionary["variable"].tolist() == schema.names, "El diccionario no sigue el esquema del archivo"
    rawDictionary.insert(1, "tipoArrow", [str(schema.field(n).type) for n in schema.names])
    levels = {c: "fijo por serie" for c in feat.staticFeatures}
    levels["dt"] = "día"
    for name in dailyColumns:
        levels[name] = eda.variationLevel(daily[name], seriesInfo)
    levels["hours_sale"] = levels["hours_stock_status"] = "serie–día–hora"
    rawDictionary.insert(3, "nivel", rawDictionary["variable"].map(levels))
    rawDictionary.insert(0, "origen", "conjunto de datos")

    def builtType(name):
        if name == "dayOfWeek":
            return "categórica (calendario, 7 niveles)"
        if name == feat.activityFeature:
            return "binaria"
        if name.startswith("stockHoursLag"):
            return "conteo (0 a 16 horas)"
        if name.startswith("stockout"):
            return "proporción (0 a 1)"
        return "numérica continua (≥ 0)"

    built = feat.featureTable()
    built = built[~built["variable"].isin(feat.staticFeatures)]
    builtDictionary = pd.DataFrame({
        "origen": "construida (src/features.py)", "variable": built["variable"], "tipoArrow": "",
        "tipo": built["variable"].map(builtType), "nivel": "serie–día",
        "descripcion": built["definicion"] + " | último día usado: " + built["ultimoDiaUsado"] + " | fuente: " + built["fuente"],
        "usoEnModelos": np.where(built["variable"] == feat.activityFeature,
                                 "Solo variante con actividad (es activity_flag de t; supuesto)", "Sí: ambas variantes")})
    dictionary = pd.concat([rawDictionary, builtDictionary], ignore_index=True)
    saveTable(dictionary, "eda_diccionario_variables.csv")
    print(f"  Diccionario: {len(rawDictionary)} columnas del conjunto de datos y {len(builtDictionary)} variables construidas")

    # --- Valores nulos (archivo completo, 4.5 millones de filas) ---
    nullTable = eda.columnSummary(trainPath)
    saveTable(nullTable, "eda_valores_nulos.csv")
    nNull = int(nullTable[["nulos", "NaN", "nulosEnElementos", "NaNEnElementos"]].to_numpy().sum())
    print(f"  Valores nulos en train ({nullTable.attrs['filas']:,} filas, incluidas las listas horarias): {nNull}")

    # --- Atípicos (umbrales fijados antes de mirar los resultados) ---
    zThreshold, iqrFactor = 3.5, 3.0

    def outlierSummary(matrix, label):
        z, median, scale, fallback = eda.robustZ(matrix)
        high, low = z > zThreshold, z < -zThreshold
        iqrHigh = matrix > eda.iqrUpperFence(matrix, iqrFactor)
        return {"periodo": label, "series": matrix.shape[0], "dias": matrix.shape[1], "celdas": matrix.size,
                "seriesConRespaldoMad": int(fallback.sum()), "seriesSinEscala": int(np.isnan(z).all(axis=1).sum()),
                "atipicosAltos": int(high.sum()), "pctAtipicosAltos": high.mean(),
                "seriesConAtipicoAlto": int(high.any(axis=1).sum()), "pctSeriesConAtipicoAlto": high.any(axis=1).mean(),
                "atipicosBajos": int(low.sum()), "pctAtipicosBajos": low.mean(),
                "atipicosIqr": int(iqrHigh.sum()), "pctAtipicosIqr": iqrHigh.mean(),
                "iqrTambienZ": int((iqrHigh & high).sum())}, z, scale

    summaryAll, zAll, scaleAll = outlierSummary(sales, "train completo (2024-03-28 a 06-25)")
    summaryPre, _, _ = outlierSummary(sales[:, :firstCutDay], "antes del primer corte (2024-03-28 a 05-28)")
    saveTable(pd.DataFrame([summaryAll, summaryPre]).set_index("periodo").T, "eda_atipicos_resumen.csv", index=True)
    highOutlier = zAll > zThreshold
    weekend = np.broadcast_to((dates.dayofweek >= 5)[None, :], sales.shape)
    contexts = {
        "actividad promocional (activity_flag = 1)": activity == 1,
        "fin de semana (sábado o domingo)": weekend,
        "día con algún faltante registrado (6–22 h)": stockCnt > 0,
        "  faltante parcial (1 a 15 h)": (stockCnt > 0) & (stockCnt < 16),
        "  faltante en toda la ventana (16 h)": stockCnt == 16,
    }
    contextTable = pd.DataFrame([{"contexto": name, "propDias": inside.mean(), "propAtipicos": inside[highOutlier].mean(),
                                  "tasaEnContexto": highOutlier[inside].mean(), "tasaFueraContexto": highOutlier[~inside].mean()}
                                 for name, inside in contexts.items()])
    contextTable["razonTasas"] = contextTable["tasaEnContexto"] / contextTable["tasaFueraContexto"]
    saveTable(contextTable, "eda_atipicos_contexto.csv")
    positive = sales > 0
    maxHourShare = hoursSale.max(axis=2) / np.where(positive, sales, 1)
    hoursWithSale = (hoursSale > 0).sum(axis=2)
    coherence = pd.DataFrame([{"grupo": name, "dias": int(group.sum()),
                               "medianaHorasConVenta": float(np.median(hoursWithSale[group])),
                               "medianaPropHoraMaxima": float(np.median(maxHourShare[group])),
                               "propDiasConMas80PctEnUnaHora": float((maxHourShare[group] > 0.8).mean()),
                               "difMaxSumaHorariaVsDiaria": float(np.abs(hoursSale.sum(axis=2) - sales)[group].max())}
                              for name, group in (("atípicos altos", highOutlier), ("resto de días con venta > 0", positive & ~highOutlier))])
    saveTable(coherence, "eda_atipicos_coherencia_horaria.csv")
    print(f"  Atípicos (z robusto > {zThreshold}): {summaryAll['atipicosAltos']:,} días serie–día "
          f"({summaryAll['pctAtipicosAltos']:.2%}); se conservan")

    # --- Correlación de Spearman (días objetivo anteriores al primer corte) ---
    corrDays = np.arange(feat.maxLookback, firstCutDay)
    columns = {"venta(t)": sales[:, corrDays]}
    for name in feat.numericFeatures:
        columns[name] = featureMatrices[name][:, corrDays].astype("float64")
    columns[feat.activityFeature] = activity[:, corrDays].astype("float64")
    corrFrame = pd.DataFrame({k: v.ravel() for k, v in columns.items()})
    assert not corrFrame.isna().any().any()
    spearman = corrFrame.corr(method="spearman")
    saveTable(spearman, "eda_correlacion_spearman.csv", index=True)
    weekendMatrix = np.broadcast_to((dates.dayofweek >= 5)[None, :], sales.shape).astype("float64")
    candidates = {name: (featureMatrices[name], "sí (ambas variantes)") for name in feat.numericFeatures}
    candidates[feat.activityFeature] = (activity, "solo variante con actividad")
    candidates["finDeSemana"] = (weekendMatrix, "sí (vía dayOfWeek)")
    for name in ("holiday_flag", "discount", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"):
        candidates[name] = (daily[name], "no")
    target = sales[:, corrDays]
    pooledRanks = pd.Series(target.ravel()).rank().to_numpy()
    corrRows = []
    for name, (matrix, use) in candidates.items():
        x = matrix[:, corrDays].astype("float64")
        pooled = np.corrcoef(pooledRanks, pd.Series(x.ravel()).rank().to_numpy())[0, 1]
        bySeries = eda.spearmanByRow(x, target)
        valid = ~np.isnan(bySeries)
        corrRows.append({"variable": name, "usoEnModelos": use, "spearmanAgrupado": pooled,
                         "medianaPorSerie": np.median(bySeries[valid]), "p25PorSerie": np.percentile(bySeries[valid], 25),
                         "p75PorSerie": np.percentile(bySeries[valid], 75), "seriesValidas": int(valid.sum())})
    saveTable(pd.DataFrame(corrRows), "eda_correlacion_venta_variables.csv")
    print(f"  Correlación de Spearman sobre {len(corrFrame):,} celdas serie–día ({dates[corrDays[0]].date()} a {dates[corrDays[-1]].date()})")

    # --- Días con faltante (todas las series de train y piloto) ---
    _, allDates, allDaily = loadDailyMatrices(trainPath, ("stock_hour6_22_cnt",))
    allStockDay = allDaily["stock_hour6_22_cnt"] > 0
    seriesShare = allStockDay.mean(axis=1)
    dateShare = allStockDay.mean(axis=0)
    pilotShare = (stockCnt > 0).mean(axis=1)
    stockoutSummary = pd.DataFrame([
        {"conjunto": "train, 50,000 series", "propDiasConFaltante": allStockDay.mean(), "medianaPorSerie": np.median(seriesShare),
         "p10PorSerie": np.percentile(seriesShare, 10), "p90PorSerie": np.percentile(seriesShare, 90),
         "propSeriesSinFaltante": (seriesShare == 0).mean(), "propSeriesMasMitadDias": (seriesShare > 0.5).mean(),
         "seriesSinFaltante": int((seriesShare == 0).sum()), "minPorSerie": seriesShare.min(),
         "minPorFecha": dateShare.min(), "maxPorFecha": dateShare.max()},
        {"conjunto": "piloto, 4,998 series", "propDiasConFaltante": (stockCnt > 0).mean(), "medianaPorSerie": np.median(pilotShare),
         "p10PorSerie": np.percentile(pilotShare, 10), "p90PorSerie": np.percentile(pilotShare, 90),
         "propSeriesSinFaltante": (pilotShare == 0).mean(), "propSeriesMasMitadDias": (pilotShare > 0.5).mean(),
         "seriesSinFaltante": int((pilotShare == 0).sum()), "minPorSerie": pilotShare.min(),
         "minPorFecha": (stockCnt > 0).mean(axis=0).min(), "maxPorFecha": (stockCnt > 0).mean(axis=0).max()}])
    saveTable(stockoutSummary, "eda_dias_con_faltante_resumen.csv")
    bins = np.linspace(0, 1, 21)
    counts, _ = np.histogram(seriesShare, bins=bins)
    saveTable(pd.DataFrame({"desde": bins[:-1], "hasta": bins[1:], "series": counts, "propSeries": counts / len(seriesShare)}),
              "eda_dias_con_faltante_distribucion.csv")
    print(f"  Días tienda–producto con algún faltante (train, 50,000 series): {allStockDay.mean():.2%}")
    del allDaily, allStockDay

    # --- Serie de ejemplo para la figura de censura (regla reproducible con semilla 42) ---
    untilClose = eda.stockoutUntilClose(hoursStatus) & (sales > 0)
    meanSale = sales.mean(axis=1)
    eligible = (meanSale >= np.percentile(meanSale, 90)) & (untilClose.sum(axis=1) >= 5) & ((stockCnt == 0).sum(axis=1) >= 20)
    eligibleOriginal = (meanSale >= np.median(meanSale)) & (untilClose.sum(axis=1) >= 5) & ((stockCnt == 0).sum(axis=1) >= 20)
    chosenOriginal = int(np.random.default_rng(seed).choice(np.flatnonzero(eligibleOriginal)))
    rng = np.random.default_rng(seed)
    chosen = int(rng.choice(np.flatnonzero(eligible)))
    stockoutDay = int(rng.choice(np.flatnonzero(untilClose[chosen])))
    offsets = sorted([o for o in range(-91, 92, 7) if o != 0], key=lambda o: (abs(o), o))
    compareDay = next(stockoutDay + o for o in offsets if 0 <= stockoutDay + o < nDays and stockCnt[chosen, stockoutDay + o] == 0)
    exampleInfo = pd.DataFrame([{
        "regla": "series del piloto con venta media >= p90 del piloto, >= 5 días con agotamiento a media jornada "
                 "(3 a 10 h de faltante seguidas hasta las 22:00, con existencias a las 6:00 y venta > 0) y >= 20 días sin faltante; "
                 "serie al azar con semilla 42; día con agotamiento al azar (mismo generador); día de comparación = mismo día de la "
                 "semana más cercano sin faltante",
        "seriesElegibles": int(eligible.sum()), "indicePiloto": chosen, "store_id": int(seriesInfo.loc[chosen, "store_id"]),
        "product_id": int(seriesInfo.loc[chosen, "product_id"]), "first_category_id": int(seriesInfo.loc[chosen, "first_category_id"]),
        "diaConAgotamiento": dates[stockoutDay].date(), "horasFaltanteAgotamiento": int(stockCnt[chosen, stockoutDay]),
        "ventaDiaAgotamiento": sales[chosen, stockoutDay], "diaSinFaltante": dates[compareDay].date(),
        "ventaDiaSinFaltante": sales[chosen, compareDay], "ventaMediaSerie": meanSale[chosen],
        "propDiasConFaltanteSerie": (stockCnt[chosen] > 0).mean(),
        "reglaOriginalUmbral": "venta media >= mediana de la venta media por serie del piloto (descartada: serie ilegible)",
        "reglaOriginalSeriesElegibles": int(eligibleOriginal.sum()), "reglaOriginalIndicePiloto": chosenOriginal,
        "reglaOriginalStore_id": int(seriesInfo.loc[chosenOriginal, "store_id"]),
        "reglaOriginalProduct_id": int(seriesInfo.loc[chosenOriginal, "product_id"]),
        "reglaOriginalVentaMedia": meanSale[chosenOriginal]}])
    saveTable(exampleInfo, "eda_serie_ejemplo.csv")
    print(f"  Serie de ejemplo: tienda {exampleInfo.store_id[0]}, producto {exampleInfo.product_id[0]} "
          f"(se agotó el {dates[stockoutDay].date()}; comparación sin faltante: {dates[compareDay].date()})")

    # Series de ejemplo de atípicos (semilla 42) y datos que necesitan las figuras
    perSeriesCount = highOutlier.sum(axis=1)
    outlierExamples = np.sort(np.random.default_rng(seed).choice(np.flatnonzero(perSeriesCount > 0), size=3, replace=False))
    np.savez_compressed(
        cachePath, dates=dates.values.astype("datetime64[D]"),
        censusSales=sales[chosen], censusStock=stockCnt[chosen], censusHoursSale=hoursSale[chosen],
        censusHoursStatus=hoursStatus[chosen], censusDays=np.array([stockoutDay, compareDay]),
        outlierSeries=outlierExamples, outlierSales=sales[outlierExamples], outlierStock=stockCnt[outlierExamples],
        outlierActivity=activity[outlierExamples], outlierHigh=highOutlier[outlierExamples],
        outlierThreshold=np.median(sales[outlierExamples], axis=1) + zThreshold * scaleAll[outlierExamples],
        outlierStore=seriesInfo["store_id"].to_numpy()[outlierExamples],
        outlierProduct=seriesInfo["product_id"].to_numpy()[outlierExamples])


# ----------------------------------------------------------------------------------------------------
# 4. Variables
# ----------------------------------------------------------------------------------------------------
def construirVariables(forzar=False):
    """Calendario de cortes y tabla larga de variables (serie × día objetivo).

    Validación temporal: cuatro semanas consecutivas (2024-05-29 a 2024-06-25) dentro de train, con 62 a 83
    días de historia. Cada variable del día t usa solo ventas y faltantes observados hasta t−1 (rezagos 1, 2,
    3, 7 y 14; medias de 7, 14 y 28 días; desviaciones; media del mismo día de la semana; proporción de días
    y horas con faltante), el día de la semana y, en la variante con actividad, activity_flag de t (supuesto:
    la promoción planificada se conoce). Sin descuento, clima ni festivos. Se construye sobre la rejilla de
    97 días (train + prueba ciega): las variables de un día dependen solo de días anteriores, así que las de
    train son idénticas con o sin la semana de prueba (se comprueba).
    """
    rowsPath = interimDir / "variables_filas.parquet"
    if not forzar and rowsPath.exists():
        print("  Reutilizando la tabla de variables")
        return
    requireFiles(interimDir / "matrices_piloto.npz")
    seriesInfo, dates, sales, stockCnt, activity = loadPilotMatrices()
    calendar = loadCalendar(dates)
    saveTable(calendar, "variables_calendario_cortes.csv")
    featureDoc = feat.featureTable()
    featureDoc["variante"] = np.where(featureDoc["variable"] == feat.activityFeature, "solo con actividad", "ambas")
    saveTable(featureDoc, "variables_definiciones.csv")

    featureMatrices = feat.buildFeatureMatrices(sales, stockCnt)
    trainOnly = feat.buildFeatureMatrices(sales[:, :nTrainDays], stockCnt[:, :nTrainDays])
    assert all(np.array_equal(featureMatrices[n][:, :nTrainDays], trainOnly[n], equal_nan=True) for n in feat.numericFeatures)
    del trainOnly
    rows = feat.rowsForDays(np.arange(feat.maxLookback, len(dates)), featureMatrices, seriesInfo, dates, sales, stockCnt, activity)
    assert not rows[feat.numericFeatures].isna().any().any()
    rows.to_parquet(rowsPath, index=False)
    print(f"  Cortes: {', '.join(f'{r.inicioValidacion}–{r.finValidacion} ({r.diasHistoria} días de historia)' for r in calendar.itertuples())}")
    print(f"  Variables: {len(feat.numericFeatures)} numéricas, {len(categoricalCols)} categóricas (+ activity_flag) | "
          f"filas serie–día: {len(rows):,} (días objetivo {dates[feat.maxLookback].date()} a {dates[-1].date()})")


# ----------------------------------------------------------------------------------------------------
# 5. Modelos
# ----------------------------------------------------------------------------------------------------
def entrenarYEvaluarModelos(forzar=False):
    """Ajusta y compara los modelos de regresión con la misma partición temporal.

    Para cada corte k (4) y variante (sin / con actividad): referencia t−7, OLS (norma mínima), Ridge (α por
    MSE interno), Random Forest (rejilla por MSE interno) y LightGBM con pérdida L2, L1 y cuantílica
    (0.75, 0.90, 0.95; rejilla y parada temprana con la pérdida propia). El modelo queda fijo durante la
    semana evaluada. Después reentrena con todo train (validación interna 2024-06-19 a 06-25) los modelos
    con actividad y pronostica la semana de prueba ciega. Las predicciones negativas se recortan en 0 y los
    tres cuantiles se reordenan en cada celda.

    Métricas (MAE, MSE, RMSE, R², mediana del R² por serie, WAPE, sesgo; pinball y cobertura en cuantiles) en
    entrenamiento (dentro de la muestra), validación y prueba, en dos análisis con las mismas celdas para
    todos los métodos: principal (días sin faltante registrado) y complementario (todos los días, ventas bajo
    la disponibilidad registrada). Las métricas de prueba no se usan para elegir nada.
    """
    valPath, testPath = interimDir / "predicciones_validacion.parquet", interimDir / "predicciones_prueba.parquet"
    if not forzar and valPath.exists() and testPath.exists():
        print("  Reutilizando las predicciones y métricas de los modelos")
        return
    requireFiles(interimDir / "variables_filas.parquet", interimDir / "matrices_piloto.npz")
    checkFrozenFiles()   # antes de pronosticar la prueba ciega, los archivos congelados deben estar intactos
    seriesInfo, dates, sales, stockCnt, activity = loadPilotMatrices()
    rows = pd.read_parquet(interimDir / "variables_filas.parquet")
    calendar = loadCalendar(dates)
    nSeries, nDays = sales.shape
    evalStart = nTrainDays
    foldOfDay = foldDayIndex(dates, calendar)
    allFolds = np.broadcast_to(foldOfDay > 0, sales.shape)
    masks = eligibilityMasks(stockCnt)
    reference = seasonalForecast(sales, lag=7)
    allModels = ["ridge"] + list(lgbmObjectives) + ["ols", "rf"]
    rawVal = {(m, v): np.full((nSeries, nDays), np.nan) for m in allModels for v in variants}
    trainPreds, trainCells, hpRows = {}, {}, []
    gridText = {"ols": "sin hiperparámetros (mínimos cuadrados de norma mínima)",
                "ridge": "alpha ∈ {1, 10, 100, 1000, 10000}",
                "rf": "min_samples_leaf ∈ {20, 100} × max_features ∈ {0.3, 0.6}; 200 árboles, max_samples = 0.3",
                "lgbm": "(num_leaves, min_data_in_leaf) ∈ {(15,100), (31,50), (31,200), (63,100), (63,300), (127,200)}; árboles por parada temprana (≤ 2000, 50 rondas)"}

    def hpRow(algoritmo, variante, corte, elegido, perdida):
        rejilla = gridText["lgbm"] if algoritmo.startswith("lgbm") else gridText[algoritmo]
        return {"algoritmo": algoritmo, "variante": variante, "corte": str(corte), "rejilla": rejilla, "elegido": elegido,
                "perdidaValidacionInterna": perdida}

    def fitAll(train, innerValid, test, variant, corte, models):
        """Ajusta los modelos pedidos con la historia `train`; devuelve predicciones de test y de train."""
        numericCols = variants[variant]
        cols = categoricalCols + numericCols
        out = {}
        for name in models:
            t0 = time.perf_counter()
            if name == "ridge":
                model, choice, _ = modelos.fitRidge(train, categoricalCols, numericCols, innerValid)
                hpRows.append(hpRow("ridge", variant, corte, f"alpha={choice['alpha']:g}", choice["perdidaValidacionInterna"]))
                predTest, predTrain = model.predict(test[cols]), model.predict(train[cols])
            elif name == "ols":
                model, info, _ = comp.fitOls(train, categoricalCols, numericCols, innerValid)
                text = (f"rango {info['rango']} de {info['columnas']} columnas" if corte != "final"
                        else f"sin hiperparámetros (rango {info['rango']} de {info['columnas']})")
                hpRows.append(hpRow("ols", variant, corte, text, info["perdidaValidacionInterna"]))
                predTest, predTrain = model.predict(test[cols]), model.predict(train[cols])
            elif name == "rf":
                model, choice, _ = comp.fitRf(train, cols, innerValid)
                hpRows.append(hpRow("rf", variant, corte, f"min_samples_leaf={choice['min_samples_leaf']}, max_features={choice['max_features']}",
                                    choice["perdidaValidacionInterna"]))
                predTest, predTrain = comp.rfPredict(model, test, cols), comp.rfPredict(model, train, cols)
            else:
                objective, tau = lgbmObjectives[name]
                model, choice, _ = modelos.fitLgbm(train, cols, categoricalCols, innerValid, objective, tau)
                hpRows.append(hpRow(name, variant, corte, f"hojas={choice['num_leaves']}, minHoja={choice['min_data_in_leaf']}, "
                                    f"árboles={choice['nArboles']}", choice["perdidaValidacionInterna"]))
                predTest, predTrain = model.predict(test[cols]), model.predict(train[cols])
            out[name] = (predTest, predTrain)
            print(f"    corte {corte} | {variant:13s} | {name:10s} {time.perf_counter() - t0:6.1f} s")
            del model
            gc.collect()
        return out

    # --- Cuatro cortes de validación ---
    for k in calendar["corte"]:
        start = int(np.searchsorted(dates, pd.Timestamp(calendar.set_index("corte").loc[k, "inicioValidacion"])))
        train = rows[rows["dia"] < start].reset_index(drop=True)
        innerValid = (train["dia"] >= start - 7).to_numpy()
        test = rows[rows["dia"].isin(np.nonzero(foldOfDay == k)[0])]
        testSeries, testDay = test["serie"].to_numpy(), test["dia"].to_numpy()
        trainCells[k] = {"serie": train["serie"].to_numpy(), "dia": train["dia"].to_numpy(), "y": train["y"].to_numpy(),
                         "stock": train["stockCntTarget"].to_numpy()}
        trainPreds[(k, "estacional_t-7", "no_aplica")] = reference[train["serie"], train["dia"]]
        for variant in variants:
            fitted = fitAll(train, innerValid, test, variant, k, ["ols", "ridge"] + list(lgbmObjectives) + ["rf"])
            for name, (predTest, predTrain) in fitted.items():
                rawVal[(name, variant)][testSeries, testDay] = predTest
                trainPreds[(k, name, variant)] = predTrain
        del train, test
        gc.collect()
    for key, pred in rawVal.items():
        assert not np.isnan(pred[allFolds]).any() and np.isnan(pred[~allFolds]).all(), key

    # --- Reentrenamiento final con todo train y pronóstico de la prueba ciega ---
    finalTrain = rows[rows["dia"] < evalStart].reset_index(drop=True)
    finalInner = (finalTrain["dia"] >= evalStart - 7).to_numpy()
    evalTest = rows[rows["dia"] >= evalStart].reset_index(drop=True)
    assert dates[finalTrain["dia"].min()] == pd.Timestamp("2024-04-25") and dates[finalTrain.loc[finalInner, "dia"].min()] == pd.Timestamp("2024-06-19")
    evalSeries, evalDay = evalTest["serie"].to_numpy(), evalTest["dia"].to_numpy()
    fittedFinal = fitAll(finalTrain, finalInner, evalTest, "con_actividad", "final", list(lgbmObjectives) + ["ols", "ridge", "rf"])
    finalTrainPreds = {("estacional_t-7", "no_aplica"): reference[finalTrain["serie"], finalTrain["dia"]]}
    for name in ["ols", "ridge"] + list(lgbmObjectives) + ["rf"]:
        finalTrainPreds[(name, "con_actividad")] = fittedFinal[name][1]
    rawEval = {name: fittedFinal[name][0] for name in fittedFinal}
    del rows
    gc.collect()

    # --- Recorte en 0 y reordenamiento de cuantiles ---
    valFinal = {("estacional_t-7", "no_aplica"): reference}
    for v in variants:
        clipped = {m: np.clip(rawVal[(m, v)], 0, None) for m in allModels}
        stacked = np.sort(np.stack([clipped[q] for q in quantModels]), axis=0)  # reordenamiento monótono por celda
        for i, q in enumerate(quantModels):
            clipped[q] = stacked[i]
        for m in pointModels + quantModels:
            valFinal[(m, v)] = clipped[m]
    for key in list(trainPreds):
        trainPreds[key] = np.clip(trainPreds[key], 0, None)
    for k in calendar["corte"]:
        for v in variants:
            stacked = np.sort(np.stack([trainPreds[(k, q, v)] for q in quantModels]), axis=0)
            for i, q in enumerate(quantModels):
                trainPreds[(k, q, v)] = stacked[i]
    for key in list(finalTrainPreds):
        finalTrainPreds[key] = np.clip(finalTrainPreds[key], 0, None)
    stacked = np.sort(np.stack([finalTrainPreds[(q, "con_actividad")] for q in quantModels]), axis=0)
    for i, q in enumerate(quantModels):
        finalTrainPreds[(q, "con_actividad")] = stacked[i]
    evalClipped = {m: np.clip(p, 0, None) for m, p in rawEval.items()}
    stacked = np.sort(np.stack([evalClipped[q] for q in quantModels]), axis=0)
    for i, q in enumerate(quantModels):
        evalClipped[q] = stacked[i]
    evalFinal = {("estacional_t-7", "no_aplica"): reference[evalSeries, evalDay]}
    for m in list(lgbmObjectives) + ["ols", "ridge", "rf"]:
        evalFinal[(m, "con_actividad")] = evalClipped[m]

    # --- Predicciones guardadas (caché para los pasos siguientes) ---
    cellSeries, cellDay = np.nonzero(allFolds)
    writer = None
    outputs = [(("estacional_t-7", "no_aplica"), reference, reference)]
    outputs += [((m, v), rawVal[(m, v)], valFinal[(m, v)]) for m in ["ridge"] + list(lgbmObjectives) + ["ols", "rf"] for v in variants]
    for (m, v), raw, final in outputs:
        table = pa.table({
            "store_id": seriesInfo["store_id"].to_numpy()[cellSeries].astype("int16"),
            "product_id": seriesInfo["product_id"].to_numpy()[cellSeries].astype("int16"),
            "date": dates[cellDay].values.astype("datetime64[D]"), "fold": foldOfDay[cellDay].astype("int8"),
            "modelo": np.repeat(m, len(cellSeries)), "variante": np.repeat(v, len(cellSeries)),
            "cuantil": np.full(len(cellSeries), quantileOf.get(m, np.nan)),
            "prediccion": raw[cellSeries, cellDay], "prediccionFinal": final[cellSeries, cellDay],
            "y": sales[cellSeries, cellDay], "stock_hour6_22_cnt": stockCnt[cellSeries, cellDay].astype("int8"),
            "elegiblePrincipal": masks["principal"][cellSeries, cellDay],
            "elegibleComplementario": masks["complementario"][cellSeries, cellDay]})
        if writer is None:
            writer = pq.ParquetWriter(valPath, table.schema)
        writer.write_table(table)
    writer.close()
    writer = None
    testOutputs = [(("estacional_t-7", "no_aplica"), evalFinal[("estacional_t-7", "no_aplica")], evalFinal[("estacional_t-7", "no_aplica")])]
    testOutputs += [((m, "con_actividad"), rawEval[m], evalFinal[(m, "con_actividad")]) for m in list(lgbmObjectives) + ["ols", "ridge", "rf"]]
    for (m, v), raw, final in testOutputs:
        table = pa.table({
            "store_id": seriesInfo["store_id"].to_numpy()[evalSeries].astype("int16"),
            "product_id": seriesInfo["product_id"].to_numpy()[evalSeries].astype("int16"),
            "date": dates[evalDay].values.astype("datetime64[D]"), "y": sales[evalSeries, evalDay],
            "stock_hour6_22_cnt": stockCnt[evalSeries, evalDay].astype("int8"),
            "elegiblePrincipal": stockCnt[evalSeries, evalDay] == 0,
            "modelo": np.repeat(m, len(evalSeries)), "variante": np.repeat(v, len(evalSeries)),
            "cuantil": np.full(len(evalSeries), quantileOf.get(m, np.nan)), "prediccion": raw, "prediccionFinal": final})
        if writer is None:
            writer = pq.ParquetWriter(testPath, table.schema)
        writer.write_table(table)
    writer.close()

    # --- Métricas en entrenamiento, validación y prueba ---
    def pointRows(conjunto, corte, y, series, stock, preds):
        out = []
        for analysis in ("principal", "complementario"):
            keep = (stock == 0) if analysis == "principal" else np.ones(len(y), dtype=bool)
            for (m, v), p in preds.items():
                if m not in quantileOf:
                    out.append({"conjunto": conjunto, "corte": corte, "analisis": analysis, "modelo": m, "variante": v,
                                **comp.regressionMetrics(y[keep], p[keep], series[keep])})
        return out

    def quantRows(conjunto, corte, y, stock, preds):
        out = []
        for analysis in ("principal", "complementario"):
            keep = (stock == 0) if analysis == "principal" else np.ones(len(y), dtype=bool)
            for (m, v), p in preds.items():
                if m in quantileOf:
                    out.append({"conjunto": conjunto, "corte": corte, "analisis": analysis, "modelo": m, "variante": v,
                                "cuantil": quantileOf[m], **comp.quantileMetrics(y[keep], p[keep], quantileOf[m])})
        return out

    metricRows, qRows = [], []
    pooledCells = {name: [] for name in ("y", "serie", "stock")}
    pooledPreds = {}
    for k in calendar["corte"]:
        c = trainCells[k]
        preds = {(m, v): p for (kk, m, v), p in trainPreds.items() if kk == k}
        metricRows += pointRows("entrenamiento", str(k), c["y"], c["serie"], c["stock"], preds)
        qRows += quantRows("entrenamiento", str(k), c["y"], c["stock"], preds)
        for name in pooledCells:
            pooledCells[name].append(c[name])
        for key, p in preds.items():
            pooledPreds.setdefault(key, []).append(p)
    pooledCells = {name: np.concatenate(parts) for name, parts in pooledCells.items()}
    pooledPreds = {key: np.concatenate(parts) for key, parts in pooledPreds.items()}
    metricRows += pointRows("entrenamiento", "total", pooledCells["y"], pooledCells["serie"], pooledCells["stock"], pooledPreds)
    qRows += quantRows("entrenamiento", "total", pooledCells["y"], pooledCells["stock"], pooledPreds)
    del pooledPreds, trainPreds
    for fold in ["1", "2", "3", "4", "total"]:
        cells = allFolds if fold == "total" else np.broadcast_to(foldOfDay == int(fold), sales.shape)
        sIdx, dIdx = np.nonzero(cells)
        preds = {key: p[sIdx, dIdx] for key, p in valFinal.items()}
        metricRows += pointRows("validacion", fold, sales[sIdx, dIdx], sIdx, stockCnt[sIdx, dIdx], preds)
        qRows += quantRows("validacion", fold, sales[sIdx, dIdx], stockCnt[sIdx, dIdx], preds)
    metricRows += pointRows("entrenamientoFinal", "final", finalTrain["y"].to_numpy(), finalTrain["serie"].to_numpy(),
                            finalTrain["stockCntTarget"].to_numpy(), finalTrainPreds)
    qRows += quantRows("entrenamientoFinal", "final", finalTrain["y"].to_numpy(), finalTrain["stockCntTarget"].to_numpy(), finalTrainPreds)
    yEval, stockEval = sales[evalSeries, evalDay], stockCnt[evalSeries, evalDay]
    metricRows += pointRows("prueba", "prueba ciega", yEval, evalSeries, stockEval, evalFinal)
    qRows += quantRows("prueba", "prueba ciega", yEval, stockEval, evalFinal)
    metricTable, quantTable = pd.DataFrame(metricRows), pd.DataFrame(qRows)
    metricTable["nota"] = np.where(metricTable["conjunto"] == "prueba", testNote, "")
    quantTable["nota"] = np.where(quantTable["conjunto"] == "prueba", testNote, "")
    assert metricTable.groupby(["conjunto", "corte", "analisis"])["n"].nunique().eq(1).all()  # mismas celdas para todos
    saveTable(metricTable, "modelos_metricas_puntuales.csv")
    saveTable(quantTable, "modelos_metricas_cuantiles.csv")

    hpTable = pd.DataFrame(hpRows)
    hpTable["corte"] = pd.Categorical(hpTable["corte"], ["1", "2", "3", "4", "final"], ordered=True)
    saveTable(hpTable.sort_values(["algoritmo", "variante", "corte"]).reset_index(drop=True), "modelos_hiperparametros.csv")

    # Sobreajuste: entrenamiento frente a validación y prueba
    modelOrder = ["estacional_t-7", "ols", "ridge", "rf", "lgbm_l2", "lgbm_l1"]
    gapRows = []
    for analysis in ("principal", "complementario"):
        sub = metricTable[(metricTable["analisis"] == analysis) & metricTable["variante"].isin(["con_actividad", "no_aplica"])]
        for m in modelOrder:
            def get(conj, cor, met):
                return float(sub[(sub["conjunto"] == conj) & (sub["corte"] == cor) & (sub["modelo"] == m)][met].iloc[0])
            gapRows.append({"analisis": analysis, "modelo": m,
                            "RMSE_entrenamiento": get("entrenamiento", "total", "RMSE"), "RMSE_validacion": get("validacion", "total", "RMSE"),
                            "RMSE_entrenamientoFinal": get("entrenamientoFinal", "final", "RMSE"), "RMSE_prueba": get("prueba", "prueba ciega", "RMSE"),
                            "MAE_entrenamiento": get("entrenamiento", "total", "MAE"), "MAE_validacion": get("validacion", "total", "MAE"),
                            "MAE_prueba": get("prueba", "prueba ciega", "MAE"),
                            "R2serie_entrenamiento": get("entrenamiento", "total", "R2serieMediana"),
                            "R2serie_validacion": get("validacion", "total", "R2serieMediana"),
                            "R2serie_prueba": get("prueba", "prueba ciega", "R2serieMediana")})
    gapTable = pd.DataFrame(gapRows)
    gapTable["cocienteRMSE_validacion"] = gapTable["RMSE_validacion"] / gapTable["RMSE_entrenamiento"]
    gapTable["cocienteRMSE_prueba"] = gapTable["RMSE_prueba"] / gapTable["RMSE_entrenamientoFinal"]
    gapTable["cocienteMAE_validacion"] = gapTable["MAE_validacion"] / gapTable["MAE_entrenamiento"]
    gapTable["nota"] = "columnas de prueba: " + testNote
    saveTable(gapTable, "modelos_sobreajuste.csv")

    # Mejor modelo por métrica (la referencia no compite)
    setOrder = [("entrenamiento", "total"), ("validacion", "total"), ("entrenamientoFinal", "final"), ("prueba", "prueba ciega")]
    lowerBetter = {"MAE": True, "MSE": True, "RMSE": True, "WAPE": True, "sesgo": True, "R2": False, "R2serieMediana": False}
    winnerRows = []
    for analysis in ("principal", "complementario"):
        for conjunto, corte in setOrder:
            sub = metricTable[(metricTable["analisis"] == analysis) & (metricTable["conjunto"] == conjunto) & (metricTable["corte"] == corte)
                              & (metricTable["variante"] == "con_actividad")].set_index("modelo")
            for met, low in lowerBetter.items():
                vals = sub[met].abs() if met == "sesgo" else sub[met]
                best = vals.idxmin() if low else vals.idxmax()
                second = vals.drop(best).idxmin() if low else vals.drop(best).idxmax()
                winnerRows.append({"analisis": analysis, "conjunto": conjunto, "metrica": met, "mejor": best,
                                   "valorMejor": float(sub.loc[best, met]), "segundo": second, "valorSegundo": float(sub.loc[second, met])})
    winnerTable = pd.DataFrame(winnerRows)
    winnerTable["nota"] = np.where(winnerTable["conjunto"] == "prueba", testNote, "")
    saveTable(winnerTable, "modelos_ganador_por_metrica.csv")

    # Diferencias frente a LightGBM-L2 con IC 95 % bootstrap por series (análisis principal)
    counts = sim.bootstrapCounts(nSeries, nReplicates, seed)
    evalCellMask = np.zeros((nSeries, nDays), dtype=bool)
    evalCellMask[:, evalStart:] = True
    evalGrid = {key: np.full((nSeries, nDays), np.nan) for key in evalFinal}
    for key, p in evalFinal.items():
        evalGrid[key][evalSeries, evalDay] = p
    bootRows = []
    for conjunto, predSrc, cellMask in [("validacion", valFinal, masks["principal"] & allFolds),
                                        ("prueba", evalGrid, masks["principal"] & evalCellMask)]:
        sIdx, dIdx = np.nonzero(cellMask)
        yv = sales[sIdx, dIdx]
        nPer = np.bincount(sIdx, minlength=nSeries).astype("float64")
        stats = {}
        for m in pointModels:
            e = yv - predSrc[(m, "con_actividad")][sIdx, dIdx]
            stats[m] = (np.bincount(sIdx, weights=np.abs(e), minlength=nSeries), np.bincount(sIdx, weights=e ** 2, minlength=nSeries))
        nB = counts @ nPer
        for m in ["ols", "ridge", "rf", "lgbm_l1"]:
            for met, j in (("MAE", 0), ("RMSE", 1)):
                def point(s):
                    return (s[j].sum() / nPer.sum()) if met == "MAE" else np.sqrt(s[j].sum() / nPer.sum())

                def boot(s):
                    return (counts @ s[j]) / nB if met == "MAE" else np.sqrt((counts @ s[j]) / nB)
                diff = boot(stats[m]) - boot(stats["lgbm_l2"])
                lo, hi = np.percentile(diff, [2.5, 97.5])
                bootRows.append({"conjunto": conjunto, "metrica": met, "modelo": m, "frente_a": "lgbm_l2",
                                 "diferencia": point(stats[m]) - point(stats["lgbm_l2"]), "ic95Inf": lo, "ic95Sup": hi,
                                 "distinguible": bool(lo > 0 or hi < 0)})
    bootTable = pd.DataFrame(bootRows)
    bootTable["nota"] = np.where(bootTable["conjunto"] == "prueba", testNote, "")
    saveTable(bootTable, "modelos_bootstrap_diferencias.csv")

    # Residuales (análisis principal, con actividad)
    residualRows = []
    for conjunto, predSrc, cellMask in [("validacion", valFinal, masks["principal"] & allFolds),
                                        ("prueba", evalGrid, masks["principal"] & evalCellMask)]:
        sIdx, dIdx = np.nonzero(cellMask)
        yv = sales[sIdx, dIdx]
        for m in pointModels:
            p = predSrc[(m, "con_actividad")][sIdx, dIdx]
            e = yv - p
            residualRows.append({"conjunto": conjunto, "modelo": m, "n": len(e), "media": e.mean(), "mediana": np.median(e),
                                 "p05": np.percentile(e, 5), "p95": np.percentile(e, 95), "asimetria": float(pd.Series(e).skew()),
                                 "propPositivos": (e > 0).mean(), "propAbsMayor2": (np.abs(e) > 2).mean(),
                                 "corrResidualPred": float(np.corrcoef(p, e)[0, 1])})
    residualTable = pd.DataFrame(residualRows)
    residualTable["nota"] = np.where(residualTable["conjunto"] == "prueba", testNote, "")
    saveTable(residualTable, "modelos_residuales_resumen.csv")

    # Parte de la varianza que es diferencia entre series (explica por qué el R² agrupado es alto)
    sIdx, dIdx = np.nonzero(masks["principal"] & allFolds)
    yv = sales[sIdx, dIdx]
    nS = np.bincount(sIdx, minlength=nSeries)
    meanS = np.bincount(sIdx, weights=yv, minlength=nSeries) / np.maximum(nS, 1)
    shareBetween = 1 - ((yv - meanS[sIdx]) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    saveTable(pd.DataFrame([{"celdas": len(yv), "series": int((nS > 0).sum()), "propVarianzaEntreSeries": shareBetween,
                             "propVarianzaDentroSeries": 1 - shareBetween}]), "modelos_varianza_entre_series.csv")

    main = metricTable[(metricTable["analisis"] == "principal") & metricTable["variante"].isin(["con_actividad", "no_aplica"])
                       & metricTable["corte"].isin(["total", "prueba ciega"]) & (metricTable["conjunto"] != "entrenamiento")]
    print("  WAPE del análisis principal (variante con actividad), validación | prueba ciega:")
    for m in modelOrder:
        v = main[(main["modelo"] == m) & (main["conjunto"] == "validacion")]["WAPE"].iloc[0]
        t = main[(main["modelo"] == m) & (main["conjunto"] == "prueba")]["WAPE"].iloc[0]
        print(f"    {estilo.modelLabels[m]:24s} {v:.3f} | {t:.3f}")


# ----------------------------------------------------------------------------------------------------
# 6. Simulación de inventario
# ----------------------------------------------------------------------------------------------------
def simularInventario(forzar=False):
    """Simula el reabastecimiento diario en validación y traza la frontera faltante–excedente.

    Parámetros simulados (supuestos, no datos): ventanas de días consecutivos sin faltante registrado,
    demanda = ventas observadas, pedido q_t = max(0, k·ŷ_t − inventario) recibido antes de las ventas
    (plazo cero), salida FIFO, demanda no atendida perdida, caducidad al cierre con vida útil m ∈ {1, 2, 3},
    inventario inicial cero y m − 1 días de calentamiento. El margen k recorre 0.8 y 0.90–1.50 (paso 0.02).
    Excedente = caducidad + inventario final vigente al cerrar la ventana. Las conclusiones valen solo para
    este subconjunto de días sin faltante.
    """
    marker = interimDir / "inventario_ok.json"
    if not forzar and marker.exists() and (interimDir / "ventanas_validacion.parquet").exists():
        print("  Reutilizando la simulación de inventario")
        return
    requireFiles(interimDir / "predicciones_validacion.parquet")
    val = loadSortedValidation()
    sales, stockCnt, dates = val["sales"], val["stockCnt"], val["dates"]
    forecasts, principalMask = val["forecasts"], val["principal"]
    nSeries, nDays = sales.shape
    minEvalDays, minEvalDaysLong = 3, 7

    # --- Ventanas: rachas de días consecutivos sin faltante registrado ---
    runs = sim.findWindows(stockCnt == 0)
    runs.insert(0, "ventanaId", np.arange(len(runs), dtype=np.int32))
    runs["store_id"] = val["store"][runs["fila"]]
    runs["product_id"] = val["product"][runs["fila"]]
    runs["fechaInicio"] = dates[runs["inicio"]]
    runs["fechaFin"] = dates[runs["inicio"] + runs["longitud"] - 1]
    for m in shelfLives:
        runs[f"elegible_m{m}"] = runs["longitud"] >= (m - 1) + minEvalDays
        runs[f"elegibleLarga_m{m}"] = runs["longitud"] >= (m - 1) + minEvalDaysLong
    assert runs["longitud"].sum() == int((stockCnt == 0).sum())
    runs.drop(columns=["inicio"]).rename(columns={"fila": "serieIdx"}).to_parquet(interimDir / "ventanas_validacion.parquet", index=False)

    totalSales, principalSales = sales.sum(), sales[principalMask].sum()
    coverageRows = []
    for m in shelfLives:
        for minName, column in [("eval >= 3", f"elegible_m{m}"), ("eval >= 7", f"elegibleLarga_m{m}")]:
            w = runs[runs[column]]
            evalCells = np.zeros((nSeries, nDays), dtype=bool)
            for start, length, row in zip(w["inicio"], w["longitud"], w["fila"]):
                evalCells[row, start + (m - 1):start + length] = True
            covered = np.zeros(nSeries, dtype=bool)
            covered[w["fila"].unique()] = True
            coverageRows.append({
                "m": m, "longitudMinima": minName.replace("eval", "días evaluados"),
                "diasMinimos": (m - 1) + (minEvalDays if minName == "eval >= 3" else minEvalDaysLong),
                "ventanas": len(w), "series": int(covered.sum()), "propSeries": covered.mean(),
                "diasEnVentanas": int(w["longitud"].sum()), "diasEvaluacion": int(evalCells.sum()),
                "propCeldasValidacion": evalCells.sum() / sales.size, "propCeldasSinFaltante": evalCells.sum() / principalMask.sum(),
                "propVentasValidacion": sales[evalCells].sum() / totalSales, "propVentasSinFaltante": sales[evalCells].sum() / principalSales,
                "longitudMediana": w["longitud"].median()})
    saveTable(pd.DataFrame(coverageRows), "inventario_cobertura_ventanas.csv")

    # --- Políticas: pronósticos puntuales × k y cuantiles con k = 1 ---
    variantNames = list(variants)
    pointKeys = [("estacional_t-7", "no_aplica")] + [(mName, v) for mName in ["ridge", "lgbm_l2", "lgbm_l1"] for v in variantNames]
    quantileKeys = [(f"lgbm_q{q}", v) for q in ["0.75", "0.90", "0.95"] for v in variantNames]
    kGrid = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5]
    kFine = sorted(set(kGrid) | {round(0.90 + 0.02 * i, 2) for i in range(31)})
    policyRows = [{"modelo": key[0], "variante": key[1], "tipo": "puntual", "k": k} for key in pointKeys for k in kGrid]
    policyRows += [{"modelo": key[0], "variante": key[1], "tipo": "cuantil", "k": 1.0} for key in quantileKeys]
    policies = pd.DataFrame(policyRows)
    policies["etiqueta"] = [modelLabel[mName] + variantLabel[v] for mName, v in zip(policies["modelo"], policies["variante"])]
    policies["politica"] = [lab + (f" ×{k:g}" if t == "puntual" and k != 1.0 else "")
                            for lab, t, k in zip(policies["etiqueta"], policies["tipo"], policies["k"])]
    policies["base"] = policies["k"] == 1.0
    policies.insert(0, "politicaId", np.arange(len(policies), dtype=np.int16))
    quantities = ["diasEvaluacion", "demanda", "vendido", "noAtendido", "merma", "recibido", "inventarioFinalDia",
                  "diasConFaltante", "inventarioFinalVentana", "recibidoTotal", "vendidoTotal", "mermaTotal",
                  "errorAbs", "errorFirmado", "diasArrastreMayorQueS"]
    fineQuantities = ["demanda", "noAtendido", "merma", "inventarioFinalVentana"]
    qIndex = {q: i for i, q in enumerate(quantities)}
    seriesSums, fineSums = {}, {}
    for m in shelfLives:
        w = runs[runs[f"elegible_m{m}"]].reset_index(drop=True)
        rows, starts, lengths = w["fila"].to_numpy(), w["inicio"].to_numpy(), w["longitud"].to_numpy()
        demandW, active = sim.windowMatrix(sales, rows, starts, lengths)
        evalMask = active & (np.arange(demandW.shape[1])[None, :] >= m - 1)
        uniqueSeries, seriesLocal = np.unique(rows, return_inverse=True)
        sumsM = np.zeros((len(policies), len(uniqueSeries), len(quantities)))
        for p in policies.itertuples():
            forecastW, _ = sim.windowMatrix(forecasts[(p.modelo, p.variante)], rows, starts, lengths)
            targetW = p.k * forecastW
            out = sim.simulateWindows(demandW, targetW, active, m)
            assert np.abs(sim.balanceGap(out)).max() < 1e-9, "El balance de inventario no cuadra"
            sums = sim.windowSums(out, demandW, evalMask)
            sums["errorAbs"] = np.where(evalMask, np.abs(demandW - targetW), 0.0).sum(axis=1)
            sums["errorFirmado"] = np.where(evalMask, targetW - demandW, 0.0).sum(axis=1)
            sums["diasArrastreMayorQueS"] = (evalMask & (out["inventarioInicial"] > targetW + 1e-12)).sum(axis=1)
            assert np.allclose(sums["merma"], sums["mermaTotal"]), "Hubo caducidad en días de calentamiento"
            for q in quantities:
                sumsM[p.politicaId, :, qIndex[q]] = np.bincount(seriesLocal, weights=sums[q], minlength=len(uniqueSeries))
        seriesSums[m] = sumsM
        fineSums[m] = np.zeros((len(pointKeys), len(kFine), len(uniqueSeries), len(fineQuantities)))
        for c, key in enumerate(pointKeys):
            forecastW, _ = sim.windowMatrix(forecasts[key], rows, starts, lengths)
            for j, k in enumerate(kFine):
                out = sim.simulateWindows(demandW, k * forecastW, active, m)
                assert np.abs(sim.balanceGap(out)).max() < 1e-9
                sums = sim.windowSums(out, demandW, evalMask)
                for qi, q in enumerate(fineQuantities):
                    fineSums[m][c, j, :, qi] = np.bincount(seriesLocal, weights=sums[q], minlength=len(uniqueSeries))
        print(f"  m = {m}: {len(w):,} ventanas de {len(uniqueSeries):,} series, {int(evalMask.sum()):,} días evaluados; "
              f"{len(policies)} políticas y {len(pointKeys) * len(kFine)} puntos de la rejilla fina")

    def metricsFromTotals(totals, finalAsWaste=False):
        sums = {q: totals[..., qIndex[q]] for q in quantities}
        out = sim.rateMetrics(sums, finalAsWaste=finalAsWaste)
        out["inventarioFinal/demanda"] = sim.safeRatio(sums["inventarioFinalVentana"], sums["demanda"])
        out["WAPE"] = sim.safeRatio(sums["errorAbs"], sums["demanda"])
        out["MAE"] = sim.safeRatio(sums["errorAbs"], sums["diasEvaluacion"])
        out["sesgo"] = sim.safeRatio(sums["errorFirmado"], sums["demanda"])
        out["propDiasArrastreMayorQueS"] = sim.safeRatio(sums["diasArrastreMayorQueS"], sums["diasEvaluacion"])
        return out

    metricRows = []
    for m in shelfLives:
        totals = seriesSums[m].sum(axis=1)
        metricsM = metricsFromTotals(totals)
        metricsM["tasaMermaConservadora"] = metricsFromTotals(totals, finalAsWaste=True)["tasaMerma"]
        for p in policies.itertuples():
            metricRows.append({"m": m, "politicaId": p.politicaId, "politica": p.politica, "modelo": p.modelo, "variante": p.variante,
                               "etiqueta": p.etiqueta, "tipo": p.tipo, "k": p.k, "base": p.base,
                               "diasEvaluacion": int(totals[p.politicaId, qIndex["diasEvaluacion"]]),
                               **{name: float(values[p.politicaId]) for name, values in metricsM.items()}})
    metrics = pd.DataFrame(metricRows)
    metrics.loc[metrics["k"] != 1.0, ["WAPE", "MAE", "sesgo"]] = np.nan
    saveTable(metrics, "inventario_metricas_politicas.csv")

    # --- Rejilla fina de k (frontera): siete pronósticos de la comparación inicial + OLS y Random Forest ---
    fineRows = []
    for m in shelfLives:
        for c, key in enumerate(pointKeys):
            for j, k in enumerate(kFine):
                dSum, uSum, wSum, fSum = fineSums[m][c, j].sum(axis=0)
                fineRows.append({"m": m, "modelo": key[0], "variante": key[1], "curva": modelLabel[key[0]] + variantLabel[key[1]], "k": k,
                                 "tasaFaltante": uSum / dSum, "tasaMerma": wSum / dSum, "tasaMermaConservadora": (wSum + fSum) / dSum})
    windows = runs.rename(columns={"fila": "serieIdx"})
    for m in shelfLives:
        for model in ("ols", "rf"):
            for v in variantNames:
                f = comp.frontierRows(sales, forecasts[(model, v)], windows[windows[f"elegible_m{m}"]], m, kFine)
                f.insert(0, "curva", modelLabel[model] + variantLabel[v])
                f.insert(0, "variante", v)
                f.insert(0, "modelo", model)
                f.insert(0, "m", m)
                fineRows.extend(f.to_dict("records"))
    fine = pd.DataFrame(fineRows)
    saveTable(fine, "inventario_frontera_rejilla_fina.csv")

    # Resumen por curva: k = 1 (pedir lo que dice el modelo) y menor k con faltante <= 5 %
    frontRows = []
    for (m, model, v), g in fine.groupby(["m", "modelo", "variante"], sort=False):
        g = g.sort_values("k")
        at1 = g[np.isclose(g["k"], 1.0)].iloc[0]
        ok = g[g["tasaFaltante"] <= shortageLimit]
        row = {"m": m, "modelo": model, "variante": v, "faltante_k1": at1["tasaFaltante"], "caducidad_k1": at1["tasaMerma"],
               "excedente_k1": at1["tasaMermaConservadora"]}
        if len(ok):
            first = ok.iloc[0]
            row.update({"kMinimo5pct": first["k"], "faltante_kMinimo": first["tasaFaltante"], "caducidad_kMinimo": first["tasaMerma"],
                        "excedente_kMinimo": first["tasaMermaConservadora"]})
        else:
            row.update({"kMinimo5pct": np.nan, "faltante_kMinimo": np.nan, "caducidad_kMinimo": np.nan, "excedente_kMinimo": np.nan})
        f, kk = g["tasaFaltante"].to_numpy(), g["k"].to_numpy()
        below = np.nonzero(f <= shortageLimit)[0]
        if len(below) and below[0] > 0 and (np.diff(f) < 0).all():
            i = below[0]
            w = (f[i - 1] - shortageLimit) / (f[i - 1] - f[i])   # interpolación lineal entre los dos k que rodean el 5 %
            cad, exc = g["tasaMerma"].to_numpy(), g["tasaMermaConservadora"].to_numpy()
            row.update({"kInterp5pct": kk[i - 1] + w * (kk[i] - kk[i - 1]), "caducidadInterp5pct": cad[i - 1] + w * (cad[i] - cad[i - 1]),
                        "excedenteInterp5pct": exc[i - 1] + w * (exc[i] - exc[i - 1])})
        else:
            row.update({"kInterp5pct": np.nan, "caducidadInterp5pct": np.nan, "excedenteInterp5pct": np.nan})
        frontRows.append(row)
    frontTable = pd.DataFrame(frontRows)
    saveTable(frontTable, "inventario_frontera_resumen.csv")

    # --- ¿El error de pronóstico ordena las políticas como el faltante o como la caducidad? ---
    rankRows, spearmanRows = [], []
    for m in shelfLives:
        base = metrics[(metrics["m"] == m) & metrics["base"]].copy()
        for groupName, group in [("puntuales (7)", base[base["tipo"] == "puntual"]), ("todas las base (13)", base)]:
            group = group.copy()
            group["rangoWAPE"] = group["WAPE"].rank(method="min")
            group["rangoFaltante"] = group["tasaFaltante"].rank(method="min")
            group["rangoMerma"] = group["tasaMerma"].rank(method="min")
            group["rangoFaltante+Merma"] = (group["tasaFaltante"] + group["tasaMerma"]).rank(method="min")
            if groupName == "puntuales (7)":
                rankRows.append(group[["m", "politica", "WAPE", "MAE", "sesgo", "tasaFaltante", "tasaMerma", "rangoWAPE",
                                       "rangoFaltante", "rangoMerma", "rangoFaltante+Merma"]])
            for other in ["tasaFaltante", "tasaMerma"]:
                spearmanRows.append({"m": m, "grupo": groupName, "comparacion": f"WAPE vs {other}",
                                     "spearman": spearmanr(group["WAPE"], group[other]).statistic})
            spearmanRows.append({"m": m, "grupo": groupName, "comparacion": "WAPE vs faltante+merma (suma sin pesos)",
                                 "spearman": spearmanr(group["WAPE"], group["tasaFaltante"] + group["tasaMerma"]).statistic})
    saveTable(pd.concat(rankRows, ignore_index=True), "inventario_ranking_wape.csv")
    saveTable(pd.DataFrame(spearmanRows), "inventario_spearman_rankings.csv")
    l1 = frontTable[(frontTable["modelo"] == "lgbm_l1") & (frontTable["variante"] == "con_actividad")]
    marker.write_text(json.dumps({"paso": "simularInventario", "terminado": True}), encoding="utf-8")
    print("  LightGBM L1 con actividad, faltante a k = 1 por m: " + ", ".join(f"{r.faltante_k1:.1%}" for r in l1.itertuples())
          + " | menor k con faltante ≤ 5 %: " + ", ".join(f"{r.kMinimo5pct:.2f}" for r in l1.itertuples()))


# ----------------------------------------------------------------------------------------------------
# 7. Selección y prueba ciega
# ----------------------------------------------------------------------------------------------------
def seleccionarYProbar(forzar=False):
    """Reproduce las tres formas de elegir con validación y repite su evaluación congelada en la prueba ciega.

    Criterio operativo (objetivo experimental supuesto, no un requisito observado): mínimo excedente sujeto
    a faltante <= 5 % de la demanda, por vida útil m. Tres formas de elegir, todas con validación:
      - por precisión: el pronóstico puntual de menor WAPE y luego el margen k con la regla operativa;
      - por cuantil: el mejor de cada nivel τ por pinball y luego el nivel con la regla operativa;
      - por decisión: la regla operativa sobre las 230 candidatas (pronóstico × k).
    Las selecciones reproducidas deben coincidir con las congeladas (src/congelado.py, cuyo JSON se comprueba
    por SHA256). La prueba ciega repite el cálculo congelado del protocolo: no es un nuevo uso de esa semana y
    debe dar cifras idénticas. Intervalos: bootstrap por series, 1,000 réplicas, semilla 42.
    """
    marker = interimDir / "seleccion_ok.json"
    if not forzar and marker.exists():
        print("  Reutilizando la selección y la prueba ciega (data/interim/seleccion_ok.json)")
        return
    requireFiles(interimDir / "predicciones_validacion.parquet", interimDir / "ventanas_validacion.parquet", interimDir / "inventario_ok.json",
                 interimDir / "predicciones_prueba.parquet")
    checkFrozenFiles()

    # ===== Validación: reproducir las selecciones =====
    val = loadSortedValidation()
    sales, stockCnt, forecasts, principalMask, dates = val["sales"], val["stockCnt"], val["forecasts"], val["principal"], val["dates"]
    nSeries, nDays = sales.shape
    variantNames = list(variants)
    pointKeys = [("estacional_t-7", "no_aplica")] + [(mName, v) for mName in ["ridge", "lgbm_l2", "lgbm_l1"] for v in variantNames]
    quantileKeys = [(f"lgbm_q{q}", v) for q in ["0.75", "0.90", "0.95"] for v in variantNames]
    kGrid = sorted({0.8} | {round(0.90 + 0.02 * i, 2) for i in range(31)})
    candidates = sel.candidateTable(pointKeys, quantileKeys, kGrid, quantileOf)
    candidates["etiqueta"] = [modelLabel[mo] + variantLabel[va] + (f" ×{k:.2f}" if t == "puntual" else "")
                              for mo, va, t, k in zip(candidates["modelo"], candidates["variante"], candidates["tipo"], candidates["k"])]
    candKey = list(zip(candidates["modelo"], candidates["variante"]))
    candK = candidates["k"].to_numpy()
    simplicity = candidates["sencillez"].to_numpy()
    nCand = len(candidates)
    isQuantile = (candidates["tipo"] == "cuantil").to_numpy()

    # Paso de pronóstico: WAPE (puntuales) y pinball (cuantiles) en el análisis principal
    salesMain = np.where(principalMask, sales, 0.0).sum()
    cellsMain = principalMask.sum()
    wapePooled = np.array([np.where(principalMask, np.abs(sales - forecasts[key]), 0.0).sum() for key in pointKeys]) / salesMain
    pinballPooled = []
    for key in quantileKeys:
        tau, diff = quantileOf[key[0]], sales - forecasts[key]
        pinballPooled.append(np.where(principalMask, np.maximum(tau * diff, (tau - 1.0) * diff), 0.0).sum() / cellsMain)
    pinballPooled = np.array(pinballPooled)
    pointSimplicity = np.array([sel.variantOrder[v] * 10 + sel.modelOrder[mo] for mo, v in pointKeys])
    wapeKey = pointKeys[sel.selectMinimum(wapePooled, pointSimplicity)]
    tauKeys = []
    for q in ["0.75", "0.90", "0.95"]:
        pos = [i for i, key in enumerate(quantileKeys) if key[0] == f"lgbm_q{q}"]
        best = sel.selectMinimum(pinballPooled[pos], [sel.variantOrder[quantileKeys[i][1]] for i in pos])
        tauKeys.append(quantileKeys[pos[best]])
    forecastStep = pd.DataFrame(
        [{"criterio": f"{criterionName['C1']} (WAPE)", "configuracion": configLabel(*k), "metrica": "WAPE",
          "valor": wapePooled[i], "ganador": k == wapeKey} for i, k in enumerate(pointKeys)]
        + [{"criterio": f"{criterionName['C2']} (pinball, tau = {quantileOf[k[0]]:.2f})", "configuracion": configLabel(*k),
            "metrica": "pinball", "valor": pinballPooled[i], "ganador": k in tauKeys} for i, k in enumerate(quantileKeys)])
    saveTable(forecastStep, "seleccion_paso_pronostico.csv")

    # Simulación de las 230 candidatas en las ventanas de validación
    windowsAll = pd.read_parquet(interimDir / "ventanas_validacion.parquet")
    dayPosition = pd.Series(np.arange(nDays), index=dates)
    windowsAll["inicio"] = dayPosition.loc[pd.DatetimeIndex(windowsAll["fechaInicio"])].to_numpy()
    ratesByM, rateRows = {}, []
    for m in shelfLives:
        w = windowsAll[windowsAll[f"elegible_m{m}"]].reset_index(drop=True)
        sums, _ = sel.simulateCandidates(sales, forecasts, w, m, candidates, nSeries)
        ratesByM[m] = sel.ratesFromSums(sums.sum(axis=1))
        for c in candidates.itertuples():
            rateRows.append({"m": m, "candidatoId": c.candidatoId, "etiqueta": c.etiqueta, "modelo": c.modelo, "variante": c.variante,
                             "tipo": c.tipo, "cuantil": c.cuantil, "k": c.k,
                             **{name: float(values[c.candidatoId]) for name, values in ratesByM[m].items()}})
    candRates = pd.DataFrame(rateRows)
    candRates["cumpleRestriccion"] = candRates["tasaFaltante"].round(sel.roundDigits) <= shortageLimit
    saveTable(candRates, "seleccion_candidatos_validacion.csv")

    def runSelections(rates, objectiveName):
        """Aplica los tres criterios (y el uso del mejor modelo tal cual, k = 1) a las tasas por candidata."""
        def pick(mask):
            idx = np.nonzero(mask)[0]
            pos, ok = sel.selectOperational(rates["tasaFaltante"][idx], rates[objectiveName][idx], rates["tasaCaducidad"][idx],
                                            simplicity[idx], shortageLimit)
            return int(idx[pos]), ok
        isC1 = np.array([key == wapeKey for key in candKey])
        isC2 = np.array([key in tauKeys for key in candKey]) & isQuantile
        naive = int(np.nonzero(isC1 & (candK == 1.0))[0][0])
        return {"C1": pick(isC1), "C1_ingenuo": (naive, bool(round(float(rates["tasaFaltante"][naive]), sel.roundDigits) <= shortageLimit)),
                "C2": pick(isC2), "C3": pick(np.ones(nCand, dtype=bool))}

    objectives = {"excedente": "tasaExcedente", "caducidad": "tasaCaducidad"}
    selRows, checkRows = [], []
    for m in shelfLives:
        for objName, objCol in objectives.items():
            chosen = runSelections(ratesByM[m], objCol)
            for crit, (cid, ok) in chosen.items():
                c = candidates.loc[cid]
                rates = {name: float(values[cid]) for name, values in ratesByM[m].items()}
                selRows.append({"m": m, "objetivo": objName, "criterio": criterionName[crit], "candidatoId": cid,
                                "configuracion": c["etiqueta"], "modelo": c["modelo"], "variante": c["variante"],
                                "cuantil": c["cuantil"], "k": c["k"], **rates, "estado": "cumple" if ok else "no cumple"})
                frozen = congelado.seleccion(m, objName, crit)
                diffRates = max(abs(rates[n] - frozen["validacion"][n]) for n in congelado.nombresTasas)
                same = (cid == frozen["candidatoId"] and c["etiqueta"] == frozen["configuracion"]
                        and ("cumple" if ok else "no cumple") == frozen["estado"] and diffRates < 1e-9)
                checkRows.append({"m": m, "objetivo": objName, "criterio": criterionName[crit], "reproducida": c["etiqueta"],
                                  "congelada": frozen["configuracion"], "candidatoReproducido": cid,
                                  "candidatoCongelado": frozen["candidatoId"], "difMaxTasasValidacion": diffRates, "coincide": same})
    saveTable(pd.DataFrame(selRows), "seleccion_selecciones.csv")
    checkTable = pd.DataFrame(checkRows)
    saveTable(checkTable, "seleccion_comprobacion_congeladas.csv")
    if wapeKey != congelado.ganadorWape or tauKeys != congelado.ganadoresPinball:
        raise RuntimeError("El paso de pronóstico no coincide con el congelado; no se abre la prueba ciega")
    if not checkTable["coincide"].all():
        raise RuntimeError("Las selecciones reproducidas no coinciden con las congeladas; no se abre la prueba ciega")
    print(f"  Selecciones reproducidas con validación: {len(checkTable)} de {len(checkTable)} coinciden con las congeladas "
          f"(diferencia máxima de tasas {checkTable['difMaxTasasValidacion'].max():.1e})")
    for m in shelfLives:
        d = {crit: congelado.seleccion(m, "excedente", crit)["configuracion"] for crit in ("C1", "C2", "C3")}
        print(f"    m = {m}: por precisión {d['C1']} | por cuantil {d['C2']} | por decisión {d['C3']}")

    # Métricas de validación usadas como referencia en las tablas de la prueba ciega
    valPoint, valQuant = {}, {}
    for analysis, mask in (("principal", principalMask), ("complementario", np.ones_like(principalMask))):
        for key in [("estacional_t-7", "no_aplica"), ("lgbm_l2", "con_actividad"), ("lgbm_l1", "con_actividad")]:
            valPoint[(key, analysis)] = pooledMetrics(sales, forecasts[key], mask)
        for q in quantModels:
            y, qhat = sales[mask], forecasts[(q, "con_actividad")][mask]
            valQuant[(q, analysis)] = {"pinball": modelos.pinballLoss(y, qhat, quantileOf[q]), "cobertura": (y <= qhat).mean()}
    del val, forecasts, sales, stockCnt

    # ===== Prueba ciega: evaluación única con las selecciones congeladas =====
    seriesInfo, dates, sales, stockCnt, _ = loadPilotMatrices()
    nSeries, nDays = sales.shape
    evalStart = nTrainDays
    testTable = pd.read_parquet(interimDir / "predicciones_prueba.parquet")
    keyOfSeries = seriesInfo["store_id"].to_numpy().astype(np.int64) * 100_000 + seriesInfo["product_id"].to_numpy()
    seriesPos = pd.Series(np.arange(nSeries), index=keyOfSeries)
    testTable["serie"] = seriesPos.loc[testTable["store_id"].to_numpy().astype(np.int64) * 100_000 + testTable["product_id"].to_numpy()].to_numpy()
    testTable["dia"] = np.searchsorted(dates.values, pd.to_datetime(testTable["date"]).values)
    reference = seasonalForecast(sales, lag=7)
    testForecasts = {("estacional_t-7", "no_aplica"): reference}
    for (m, v), part in testTable.groupby(["modelo", "variante"]):
        if m in lgbmObjectives:
            pred = np.full((nSeries, nDays), np.nan)
            pred[part["serie"], part["dia"]] = part["prediccionFinal"].to_numpy()
            testForecasts[(m, v)] = pred
    evalMask = np.zeros((nSeries, nDays), dtype=bool)
    evalMask[:, evalStart:] = True
    masksEval = {"principal": evalMask & (stockCnt == 0), "complementario": evalMask}
    selMain = {m: {crit: congelado.seleccion(m, "excedente", crit) for crit in criterionOrder} for m in shelfLives}

    # Calidad del pronóstico en la prueba ciega
    pointRows, quantRows = [], []
    with np.errstate(invalid="ignore"):
        for analysis, mask in masksEval.items():
            units = np.nonzero(mask.any(axis=1))[0]
            counts = sim.bootstrapCounts(len(units), nReplicates, seed).astype("float64")
            ySer = np.where(mask, sales, 0.0).sum(axis=1)[units]
            nSer = mask.sum(axis=1)[units].astype("float64")
            for key in [("estacional_t-7", "no_aplica"), ("lgbm_l2", "con_actividad"), ("lgbm_l1", "con_actividad")]:
                pred = testForecasts[key]
                pm = pooledMetrics(sales, pred, mask)
                absSer = np.where(mask, np.abs(sales - pred), 0.0).sum(axis=1)[units]
                errSer = np.where(mask, pred - sales, 0.0).sum(axis=1)[units]
                reps = {"WAPE": (counts @ absSer) / (counts @ ySer), "MAE": (counts @ absSer) / (counts @ nSer),
                        "sesgo": (counts @ errSer) / (counts @ ySer)}
                row = {"analisis": analysis, "modelo": key[0], "variante": key[1], "configuracion": configLabel(*key),
                       "celdas": pm["n"], "series": len(units), "sumaVentas": pm["sumaVentas"]}
                for metric in ["WAPE", "MAE", "sesgo"]:
                    lo, hi = np.percentile(reps[metric], [2.5, 97.5])
                    row.update({metric: pm[metric], f"{metric}_ic95Inf": lo, f"{metric}_ic95Sup": hi,
                                f"{metric}_validacion": valPoint[(key, analysis)][metric]})
                pointRows.append(row)
            for q in quantModels:
                tau, qhat = quantileOf[q], testForecasts[(q, "con_actividad")]
                diff = sales - qhat
                pinSer = np.where(mask, np.maximum(tau * diff, (tau - 1.0) * diff), 0.0).sum(axis=1)[units]
                covSer = np.where(mask, sales <= qhat, False).sum(axis=1)[units].astype("float64")
                reps = {"pinball": (counts @ pinSer) / (counts @ nSer), "cobertura": (counts @ covSer) / (counts @ nSer)}
                row = {"analisis": analysis, "modelo": q, "variante": "con_actividad", "cuantil": tau,
                       "configuracion": configLabel(q, "con_actividad") + (f" (selección {criterionName['C2'].lower()})" if q == "lgbm_q0.90" else ""),
                       "celdas": int(nSer.sum()), "series": len(units)}
                for metric, value in [("pinball", pinSer.sum() / nSer.sum()), ("cobertura", covSer.sum() / nSer.sum())]:
                    lo, hi = np.percentile(reps[metric], [2.5, 97.5])
                    row.update({metric: value, f"{metric}_ic95Inf": lo, f"{metric}_ic95Sup": hi,
                                f"{metric}_validacion": valQuant[(q, analysis)][metric]})
                quantRows.append(row)
    saveTable(pd.DataFrame(pointRows), "prueba_metricas_puntuales.csv")
    saveTable(pd.DataFrame(quantRows), "prueba_metricas_cuantiles.csv")

    # Inventario en la prueba ciega: ventanas sin faltante registrado dentro de la semana
    stockFree = stockCnt == 0
    windowsByM, simSums, simChecks, cfgByM, windowRows = {}, {}, {}, {}, []
    for m in shelfLives:
        w = sel.weekWindows(stockFree, evalStart, 7, m + 2)
        windowsByM[m] = w
        cfg = pd.DataFrame([{"candidatoId": i, "criterio": crit, "configuracion": selMain[m][crit]["configuracion"],
                             "modelo": selMain[m][crit]["modelo"], "variante": selMain[m][crit]["variante"],
                             "k": float(selMain[m][crit]["k"])} for i, crit in enumerate(criterionOrder)])
        cfgByM[m] = cfg
        simSums[m], simChecks[m] = sel.simulateCandidates(sales, testForecasts, w, m, cfg, nSeries)
        windowRows.append({"m": m, "longitudMinima": m + 2, "ventanas": simChecks[m]["ventanas"], "series": simChecks[m]["series"],
                           "diasEvaluacion": simChecks[m]["diasEvaluacion"], "demandaEvaluada": simChecks[m]["demandaEvaluada"],
                           "longitudMediana": w["longitud"].median(), "propVentanas7dias": (w["longitud"] == 7).mean(),
                           "propVentanasDesde0626": (w["inicio"] == evalStart).mean(), "brechaBalanceMax": simChecks[m]["brechaBalanceMax"]})
    saveTable(pd.DataFrame(windowRows), "prueba_ventanas.csv")

    def constraintLabel(lo, hi):
        if hi <= shortageLimit:
            return "cumple con margen"
        if lo > shortageLimit:
            return "incumple claramente"
        return "indeterminado"

    rateNames = list(congelado.nombresTasas)
    rateRows, diffRows, adequacyRows, labelRows = [], [], [], []
    rules = congelado.reglasAdecuacion
    for m in shelfLives:
        cfg = cfgByM[m]
        withWindow = np.unique(windowsByM[m]["serieIdx"].to_numpy())
        sumsW = simSums[m][:, withWindow, :]
        counts = sim.bootstrapCounts(len(withWindow), nReplicates, seed).astype("float64")
        rep = sel.ratesFromSums((counts @ sumsW.transpose(1, 0, 2).reshape(len(withWindow), -1)).reshape(nReplicates, len(cfg), len(sel.sumNames)))
        point = sel.ratesFromSums(sumsW.sum(axis=1))
        pos = {crit: i for i, crit in enumerate(cfg["criterio"])}
        for crit in criterionOrder:
            i = pos[crit]
            row = {"m": m, "criterio": criterionName[crit], "configuracion": cfg.loc[i, "configuracion"]}
            for rn in rateNames:
                lo, hi = np.percentile(rep[rn][:, i], [2.5, 97.5])
                row.update({rn: float(point[rn][i]), f"{rn}_ic95Inf": lo, f"{rn}_ic95Sup": hi,
                            f"{rn}_validacion": selMain[m][crit]["validacion"][rn]})
            rateRows.append(row)
            lo, hi = row["tasaFaltante_ic95Inf"], row["tasaFaltante_ic95Sup"]
            inRange, rangeText = None, ""
            if crit != "C1_ingenuo":
                wlo, whi = congelado.rangoSemanalFaltante[(m, crit)]
                inRange = bool(wlo <= row["tasaFaltante"] <= whi)
                rangeText = f"[{wlo:.4f}, {whi:.4f}]"
            labelRows.append({"m": m, "criterio": criterionName[crit], "configuracion": row["configuracion"], "faltante": row["tasaFaltante"],
                              "ic95Inf": lo, "ic95Sup": hi, "semiancho": (hi - lo) / 2,
                              "etiqueta5pct": constraintLabel(lo, hi) + (" (solo descriptivo)" if crit == "C1_ingenuo" else ""),
                              "rangoSemanalValidacion": rangeText, "dentroDelRangoSemanal": inRange})
        for a in ["C1", "C2"]:
            ia, ib = pos[a], pos["C3"]
            for rn in rateNames:
                d = rep[rn][:, ib] - rep[rn][:, ia]
                lo, hi = np.percentile(d, [2.5, 97.5])
                diffRows.append({"m": m, "comparacion": f"{criterionName['C3']} − {criterionName[a]}", "A": cfg.loc[ia, "configuracion"],
                                 "B": cfg.loc[ib, "configuracion"], "metrica": rn, "diferencia": float(point[rn][ib] - point[rn][ia]),
                                 "ic95Inf": lo, "ic95Sup": hi,
                                 "lectura": "distinguible bajo el bootstrap por series" if (lo > 0 or hi < 0) else "no distinguible de cero",
                                 "diferenciaValidacion": selMain[m]["C3"]["validacion"][rn] - selMain[m][a]["validacion"][rn]})
        semi = {crit: [r for r in labelRows if r["m"] == m and r["criterio"] == criterionName[crit]][0]["semiancho"] for crit in ["C1", "C2", "C3"]}
        cond1 = len(withWindow) >= rules["minSeriesConVentana"]
        cond2 = simChecks[m]["diasEvaluacion"] >= rules["minDiasEvaluacion"]
        cond3 = all(v <= rules["maxSemiAnchoIC95Faltante"] for v in semi.values())
        adequacyRows.append({"m": m, "seriesConVentana": len(withWindow), "cumpleSeries>=200": cond1,
                             "diasEvaluacion": simChecks[m]["diasEvaluacion"], "cumpleDias>=600": cond2,
                             "semianchoPorPrecision": semi["C1"], "semianchoPorCuantil": semi["C2"], "semianchoPorDecision": semi["C3"],
                             "cumpleSemiancho<=1.5pp": cond3,
                             "veredicto": "adecuada" if (cond1 and cond2 and cond3) else "insuficiente / no concluyente"})
    saveTable(pd.DataFrame(rateRows), "prueba_inventario_tasas.csv")
    saveTable(pd.DataFrame(diffRows), "prueba_inventario_diferencias.csv")
    saveTable(pd.DataFrame(adequacyRows), "prueba_adecuacion.csv")
    labels = pd.DataFrame(labelRows)
    saveTable(labels, "prueba_cumplimiento_5pct.csv")

    # Resultados por serie (el agregado lo dominan las series de mayor volumen)
    perSeriesRows = []
    for m in shelfLives:
        cfg = cfgByM[m]
        for i, crit in enumerate(cfg["criterio"]):
            ps = sel.perSeriesRates(simSums[m][i])
            pooled = sel.ratesFromSums(simSums[m][i].sum(axis=0))
            perSeriesRows.append({
                "m": m, "criterio": criterionName[crit], "configuracion": cfg.loc[i, "configuracion"], "series": len(ps),
                "faltanteAgregado": float(pooled["tasaFaltante"]), "faltanteMediaSeries": ps["tasaFaltante"].mean(),
                "faltanteMedianaSeries": ps["tasaFaltante"].median(), "faltanteP90Series": ps["tasaFaltante"].quantile(0.90),
                "propSeriesFaltante<=5%": (ps["tasaFaltante"].round(sel.roundDigits) <= shortageLimit).mean(),
                "propSeriesSinFaltante": (ps["tasaFaltante"] == 0).mean(),
                "excedenteAgregado": float(pooled["tasaExcedente"]), "excedenteMediaSeries": ps["tasaExcedente"].mean(),
                "excedenteMedianaSeries": ps["tasaExcedente"].median(), "excedenteP90Series": ps["tasaExcedente"].quantile(0.90)})
    saveTable(pd.DataFrame(perSeriesRows), "prueba_por_serie.csv")
    checkFrozenFiles()
    marker.write_text(json.dumps({"paso": "seleccionarYProbar", "seleccionesCoinciden": True, "comprobaciones": len(checkTable)}), encoding="utf-8")
    print("  Prueba ciega (2024-06-26 a 07-02), faltante [IC 95 %] y etiqueta del 5 %:")
    for r in labels.itertuples():
        print(f"    m = {r.m} | {r.criterio:30s} {r.faltante:6.2%} [{r.ic95Inf:.2%}, {r.ic95Sup:.2%}] {r.etiqueta5pct}")


def checkFrozenFiles():
    """Comprueba el SHA256 del protocolo y del JSON de selecciones congeladas (copias byte a byte)."""
    for relPath, expected in congelado.sha256Congelados.items():
        path = rootDir / relPath
        if not path.exists():
            raise FileNotFoundError(f"Falta {relPath}: es parte del protocolo congelado de la prueba ciega")
        if sha256File(path) != expected:
            raise RuntimeError(f"SHA256 distinto en {relPath}: el archivo congelado cambió")
    with open(rootDir / "reports" / "selecciones_congeladas.json", encoding="utf-8") as f:
        frozen = json.load(f)
    for (m, objetivo), crits in congelado.selecciones.items():
        for crit, cid in crits.items():
            entry = frozen["selecciones"][f"m{m}"][objetivo][crit]
            if entry["candidatoId"] != cid or entry["configuracion"] != congelado.configuraciones[cid][0] or any(
                    entry["validacion"][n] != congelado.tasasValidacion[(m, cid)][j] for j, n in enumerate(congelado.nombresTasas)):
                raise RuntimeError(f"El JSON congelado no coincide con src/congelado.py (m = {m}, {objetivo}, {crit}); no se abre la prueba ciega")


# ----------------------------------------------------------------------------------------------------
# 8. Historial corregido por faltantes
# ----------------------------------------------------------------------------------------------------
def historialCorregido(forzar=False):
    """Pregunta secundaria: ¿corregir el historial por faltantes cambia la decisión de pedido?

    La corrección retoma la idea de Wang et al. (2025) con el método simple de la propuesta (no es un aporte
    propio): en cada día con faltante, la venta de las horas con existencias se divide entre la proporción
    del perfil horario de la serie que representan (perfil calculado solo con días sin faltante anteriores a
    cada corte; perfil de la categoría si la serie tiene menos de 7 días útiles); si esa proporción es menor
    que 20 % o el faltante cubre toda la ventana, se usa la media de los días sin faltante del mismo día de la
    semana en las 4 semanas previas (respaldo). Nunca baja de la venta observada. El resultado es una
    **demanda estimada**: se usa como historial y objetivo de entrenamiento, nunca como verdad de referencia.

    Pasos: (1) corrección por corte y validación por ocultamiento (días sin faltante a los que se les ocultan
    horas con patrones reales); (2) reentrenamiento de LightGBM L1, L2 y q0.90 con actividad en los 4 cortes
    con historial corregido y con un control (historial original con la misma validación interna, solo días
    sin faltante); (3) comparación de pronósticos (con ventas observadas) y de decisiones (frontera, margen k
    y excedente necesarios para 5 % de faltante, con IC bootstrap); (4) sensibilidad al umbral (3 %, 5 %,
    10 %); (5) análisis secundario posterior en la prueba ciega, que ya se había usado: se reentrenan L1 y
    q0.90 corregidos una vez y se evalúan las configuraciones elegidas en validación, según el protocolo
    congelado `reports/protocolo_prueba_secundaria.md`. No se elige ni ajusta nada con la prueba ciega.
    """
    if not forzar and (interimDir / "historial_predicciones_validacion.parquet").exists() and (interimDir / "prueba_secundaria_predicciones.parquet").exists():
        print("  Reutilizando el análisis del historial corregido (data/interim/)")
        return
    # Lee los datos crudos, las predicciones y ventanas de los pasos 5 y 6 y las tablas que escribe el paso 7 (que
    # corresponden a esta ejecución porque data/interim/seleccion_ok.json solo existe si el paso 7 terminó)
    requireFiles(trainPath, evalPath, interimDir / "matrices_piloto.npz", interimDir / "predicciones_validacion.parquet",
                 interimDir / "predicciones_prueba.parquet", interimDir / "ventanas_validacion.parquet", interimDir / "seleccion_ok.json",
                 tablesDir / "seleccion_candidatos_validacion.csv", tablesDir / "prueba_inventario_tasas.csv",
                 tablesDir / "prueba_metricas_puntuales.csv", tablesDir / "prueba_metricas_cuantiles.csv")
    for relPath, expected in {**congelado.sha256Congelados, **congelado.sha256CongeladosHistorial}.items():
        if not (rootDir / relPath).exists() or sha256File(rootDir / relPath) != expected:
            raise RuntimeError(f"Falta o cambió {relPath}: es parte de los protocolos congelados")
    minCleanDays, minShare = 7, 0.20           # perfil propio con >= 7 días útiles; escalar si el perfil disponible >= 20 %
    alternativeLimits = (0.03, 0.10)          # sensibilidad al umbral
    kGrid = sorted({0.8} | {round(0.90 + 0.02 * i, 2) for i in range(31)})
    kArray = np.asarray(kGrid)
    rateNames = list(congelado.nombresTasas)
    label2 = congelado.etiquetaSecundaria

    # --- Datos: piloto en el orden del archivo, 90 días de train y listas horarias ---
    seriesInfo, datesAll, salesAll, stockAll, activityAll = loadPilotMatrices()
    dates = datesAll[:nTrainDays]
    sales, stockCnt, activity = salesAll[:, :nTrainDays], stockAll[:, :nTrainDays], activityAll[:, :nTrainDays]
    nSeries, nDays = sales.shape
    hoursSale, hoursStatus = cor.loadHourly(trainPath, seriesInfo, nDays)
    assert np.abs(hoursSale.sum(axis=2) - sales).max() < 1e-9
    assert np.array_equal((hoursStatus[:, :, 6:22] == 1).sum(axis=2), stockCnt)
    category = seriesInfo["first_category_id"].to_numpy()
    dayIdx = np.arange(nDays)
    calendar = loadCalendar(datesAll)
    foldOfDay = foldDayIndex(dates, calendar)
    foldStart = {int(r.corte): int(np.searchsorted(dates, pd.Timestamp(r.inicioValidacion))) for r in calendar.itertuples()}
    validationDayLimit = foldStart[1]
    masks = eligibilityMasks(stockCnt)
    allFolds = np.broadcast_to(foldOfDay > 0, sales.shape)
    keyCode = seriesInfo["store_id"].to_numpy().astype(np.int64) * 100_000 + seriesInfo["product_id"].to_numpy()
    sortOrder = np.argsort(keyCode)
    posOfKey = pd.Series(np.arange(nSeries), index=keyCode)

    # Predicciones de la comparación de modelos (historial original), en el orden del archivo
    predFrame = pd.read_parquet(interimDir / "predicciones_validacion.parquet",
                                columns=["store_id", "product_id", "date", "modelo", "variante", "prediccion", "prediccionFinal"])
    predRow = posOfKey.loc[predFrame["store_id"].to_numpy().astype(np.int64) * 100_000 + predFrame["product_id"].to_numpy()].to_numpy()
    predCol = dates.get_indexer(pd.to_datetime(predFrame["date"]))
    frozenFinal, frozenRaw = {}, {}
    for (mo, va), idx in predFrame.groupby(["modelo", "variante"]).indices.items():
        for store, column in [(frozenFinal, "prediccionFinal"), (frozenRaw, "prediccion")]:
            matrix = np.full((nSeries, nDays), np.nan)
            matrix[predRow[idx], predCol[idx]] = predFrame[column].to_numpy()[idx]
            store[(mo, va)] = matrix
    del predFrame, predRow, predCol

    # ===== 1. Corrección por corte (perfil solo con días anteriores al corte) =====
    correctedByFold, ownByFold, corrRows, longParts = {}, {}, [], []
    for k, start in foldStart.items():
        profile, own, _ = cor.buildProfiles(hoursSale, stockCnt, category, dayIdx < start, minCleanDays)
        corrected, method, share = cor.correctHistory(hoursSale, hoursStatus, stockCnt, profile, minShare, sales=sales)
        usable = dayIdx < start + 7
        corrected[:, ~usable] = np.nan
        method[:, ~usable] = -1
        assert (corrected[:, usable] >= sales[:, usable] - 1e-9).all()
        clean = (stockCnt == 0) & usable[None, :]
        assert np.array_equal(corrected[clean], sales[clean]) and (method[clean] == 0).all()
        correctedByFold[k], ownByFold[k] = corrected, own
        for period, days in [("historia (antes del corte)", dayIdx < start), ("semana del corte (solo rezagos)", (dayIdx >= start) & usable)]:
            cells = np.broadcast_to(days, sales.shape)
            so = cells & (stockCnt > 0)
            row = {"corte": k, "periodo": period, "seriesPerfilPropio": int(own.sum()), "seriesPerfilCategoria": int((~own).sum()),
                   "diasConFaltante": int(so.sum()), "diasFaltanteParcial": int((so & (stockCnt < 16)).sum()),
                   "diasFaltanteTodaVentana": int((so & (stockCnt == 16)).sum())}
            for code, name in cor.methodNames.items():
                if code > 0:
                    row[name] = int((method[so] == code).sum())
            multiplier = 1.0 / share[so & (method == 1)]
            row["multiplicadorMediana"], row["multiplicadorP90"], row["multiplicadorMax"] = (
                float(np.median(multiplier)), float(np.percentile(multiplier, 90)), float(multiplier.max()))
            row["ventaObservada"], row["demandaCorregida"] = float(sales[cells].sum()), float(corrected[cells].sum())
            row["aumentoTotal"] = row["demandaCorregida"] / row["ventaObservada"] - 1
            row["aumentoEnDiasConFaltante"] = float(corrected[so].sum() / sales[so].sum() - 1)
            corrRows.append(row)
        rr, cc = np.nonzero((stockCnt > 0) & usable[None, :])
        longParts.append(pd.DataFrame({
            "corte": np.int8(k), "store_id": seriesInfo["store_id"].to_numpy()[rr], "product_id": seriesInfo["product_id"].to_numpy()[rr],
            "fecha": dates[cc], "stock_hour6_22_cnt": stockCnt[rr, cc].astype("int8"), "ventaObservada": sales[rr, cc],
            "demandaCorregida": corrected[rr, cc], "metodo": method[rr, cc], "proporcionPerfilDisponible": share[rr, cc],
            "perfilPropio": own[rr]}))
    saveTable(pd.DataFrame(corrRows), "historial_correccion_por_corte.csv")
    pd.concat(longParts, ignore_index=True).to_parquet(interimDir / "historial_corregido.parquet", index=False)
    del longParts

    # Sin información futura: alterar los días desde el corte 2 no cambia el perfil ni la corrección anterior
    rng = np.random.default_rng(seed)
    start = foldStart[2]
    hsP, stP = hoursSale.copy(), hoursStatus.copy()
    stP[:, start:, :] = rng.integers(0, 2, size=stP[:, start:, :].shape)
    hsP[:, start:, :] = rng.uniform(0, 3, size=hsP[:, start:, :].shape)
    cntP = stockCnt.copy()
    cntP[:, start:] = (stP[:, start:, 6:22] == 1).sum(axis=2)
    salesP = sales.copy()
    salesP[:, start:] = hsP[:, start:, :].sum(axis=2)
    profileP, _, _ = cor.buildProfiles(hsP, cntP, category, dayIdx < start, minCleanDays)
    correctedP, _, _ = cor.correctHistory(hsP, stP, cntP, profileP, minShare, sales=salesP)
    assert np.array_equal(correctedP[:, :start], correctedByFold[2][:, :start]), "La corrección usa información futura"
    del hsP, stP, cntP, salesP, correctedP, profileP

    # Validación por ocultamiento (días sin faltante anteriores al primer corte)
    maskVal = cor.maskingValidation(hoursSale, hoursStatus, sales, stockCnt, category, validationDayLimit, minCleanDays, minShare, seed)
    countsVal = sim.bootstrapCounts(nSeries, nReplicates, seed).astype("float64")

    def validationSummary(frame, label):
        cols = {"y": frame["verdad"], "absErr": (frame["reconstruido"] - frame["verdad"]).abs(), "err": frame["reconstruido"] - frame["verdad"],
                "absErr0": (frame["observadoOculto"] - frame["verdad"]).abs(), "err0": frame["observadoOculto"] - frame["verdad"],
                "oculta": frame["verdad"] - frame["observadoOculto"]}
        ss = {c: np.bincount(frame["serie"], weights=v, minlength=nSeries) for c, v in cols.items()}
        rep = {c: countsVal @ v for c, v in ss.items()}
        stats = {"WAPE": ("absErr", "y"), "sesgo": ("err", "y"), "WAPE sin corrección": ("absErr0", "y"),
                 "sesgo sin corrección": ("err0", "y"), "error / venta oculta": ("absErr", "oculta")}
        row = {"grupo": label, "dias": len(frame), "propDias": len(frame) / len(maskVal), "horasOcultasMedia": frame["horasOcultas"].mean(),
               "propVentaOculta": ss["oculta"].sum() / ss["y"].sum()}
        for name, (num, den) in stats.items():
            row[name] = ss[num].sum() / ss[den].sum()
            lo, hi = np.percentile(rep[num] / rep[den], [2.5, 97.5])
            row[name + " IC95"] = f"[{lo:.4f}, {hi:.4f}]"
            row[name + " inf"], row[name + " sup"] = lo, hi
        return row

    typeOrder = ["inicio", "fin", "interior", "varios tramos", "toda la ventana"]
    valRows = [validationSummary(maskVal, "todos los patrones")] + [validationSummary(maskVal[maskVal["tipo"] == t], t) for t in typeOrder]
    partialVal = maskVal[maskVal["tipo"] != "toda la ventana"]
    valRows += [validationSummary(partialVal[partialVal["perfilPropio"]], "parciales, perfil propio"),
                validationSummary(partialVal[~partialVal["perfilPropio"]], "parciales, perfil de categoría")]
    for code in sorted(maskVal["metodo"].unique()):
        valRows.append(validationSummary(maskVal[maskVal["metodo"] == code], "regla: " + cor.methodNames[int(code)]))
    valTable = pd.DataFrame(valRows)
    saveTable(valTable, "historial_validacion_correccion.csv")
    v0 = valTable.iloc[0]
    print(f"  Validación por ocultamiento ({len(maskVal):,} días): WAPE {v0['WAPE']:.3f} y sesgo {v0['sesgo']:+.2%} "
          f"(sin corregir: {v0['WAPE sin corrección']:.3f} y {v0['sesgo sin corrección']:+.2%})")


    # ===== 2. Reentrenamiento en los 4 cortes: control (original) y corregido =====
    numericCols = feat.numericFeatures + [feat.activityFeature]
    lgbmCols = categoricalCols + numericCols
    modelSpecs = {"lgbm_l2": ("l2", None), "lgbm_l1": ("l1", None), "lgbm_q0.90": ("quantile", 0.90)}
    historyNames = ["control", "corregido"]
    rawPredictions = {(h, name): np.full((nSeries, nDays), np.nan) for h in historyNames for name in modelSpecs}
    choiceRows = []

    def foldRows(history, start):
        hist = history.astype("float64").copy()
        hist[:, start + 7:] = np.nan
        fm = feat.buildFeatureMatrices(hist, stockCnt)
        rows = feat.rowsForDays(np.arange(feat.maxLookback, start + 7), fm, seriesInfo, dates, hist, stockCnt, activity)
        train = rows[rows["dia"] < start].reset_index(drop=True)
        test = rows[rows["dia"] >= start].reset_index(drop=True)
        assert not train[numericCols].isna().any().any() and not test[numericCols].isna().any().any()
        return train, test

    for k, start in foldStart.items():
        t0 = time.perf_counter()
        for h in historyNames:
            train, test = foldRows(sales if h == "control" else correctedByFold[k], start)
            innerValid = (train["dia"] >= start - 7).to_numpy()
            cleanTarget = (train["stockCntTarget"] == 0).to_numpy()
            observedTarget = sales[train["serie"], train["dia"]]
            assert np.array_equal(train["y"].to_numpy()[cleanTarget], observedTarget[cleanTarget])
            for name, (objective, alpha) in modelSpecs.items():
                model, choice, _ = cor.fitLgbmCleanValidation(train, lgbmCols, categoricalCols, innerValid, cleanTarget, objective, alpha)
                rawPredictions[(h, name)][test["serie"], test["dia"]] = model.predict(test[lgbmCols])
                choiceRows.append({"corte": k, "historial": h, "modelo": name, "num_leaves": choice["num_leaves"],
                                   "min_data_in_leaf": choice["min_data_in_leaf"], "nArboles": choice["nArboles"],
                                   "perdidaValidacionInterna": choice["perdidaValidacionInterna"], "filasEntrenamiento": len(train),
                                   "filasValidacionInterna": choice["filasValidacionInterna"],
                                   "filasExcluidasSemanaInterna": choice["filasExcluidasSemanaInterna"]})
                del model
            del train, test
            gc.collect()
        print(f"    corte {k}: historial original (control) y corregido, 3 modelos | {time.perf_counter() - t0:.0f} s")
    finalPredictions = {key: np.clip(pred, 0, None) for key, pred in rawPredictions.items()}  # q0.90 corregido se entrena solo: sin reordenar
    saveTable(pd.DataFrame(choiceRows), "historial_ajuste_elecciones.csv")
    rr, cc = np.nonzero(allFolds)
    pd.concat([pd.DataFrame({
        "store_id": seriesInfo["store_id"].to_numpy()[rr], "product_id": seriesInfo["product_id"].to_numpy()[rr],
        "date": dates[cc].strftime("%Y-%m-%d"), "fold": foldOfDay[cc].astype("int8"), "historial": h, "modelo": name,
        "variante": "con_actividad", "cuantil": modelSpecs[name][1] if modelSpecs[name][1] else np.nan,
        "prediccion": pred[rr, cc], "prediccionFinal": finalPredictions[(h, name)][rr, cc], "y": sales[rr, cc],
        "stock_hour6_22_cnt": stockCnt[rr, cc].astype("int8"), "elegiblePrincipal": stockCnt[rr, cc] == 0})
        for (h, name), pred in rawPredictions.items()], ignore_index=True).to_parquet(interimDir / "historial_predicciones_validacion.parquet", index=False)

    # ===== 3. Pronósticos: original, control y corregido (siempre contra ventas observadas) =====
    pointNames = ["lgbm_l1", "lgbm_l2"]
    histOrder = ["original", "control", "corregido"]
    versions = {"original": {name: frozenFinal[(name, "con_actividad")] for name in modelSpecs},
                "control": {name: finalPredictions[("control", name)] for name in modelSpecs},
                "corregido": {name: finalPredictions[("corregido", name)] for name in modelSpecs}}
    versions["original"]["lgbm_q0.90 sin reordenar"] = np.clip(frozenRaw[("lgbm_q0.90", "con_actividad")], 0, None)
    metricRows = []
    for analysis, eligible in masks.items():
        for fold in list(calendar["corte"]) + ["total"]:
            cellMask = eligible & (allFolds if fold == "total" else np.broadcast_to(foldOfDay == fold, sales.shape))
            for v, preds in versions.items():
                for name, pred in preds.items():
                    row = {"analisis": analysis, "corte": fold, "historial": v, "modelo": name}
                    if name in pointNames:
                        row.update(cor.pointMetrics(sales, pred, cellMask))
                    else:
                        y, q = sales[cellMask], pred[cellMask]
                        row.update({"n": int(cellMask.sum()), "pinball": modelos.pinballLoss(y, q, 0.90),
                                    "cobertura": float((y <= q).mean()), "sesgo": float((q - y).sum() / y.sum())})
                    metricRows.append(row)
    metricTable = pd.DataFrame(metricRows)
    saveTable(metricTable, "historial_metricas_pronostico.csv")
    total = metricTable[metricTable["corte"] == "total"]
    countsAll = sim.bootstrapCounts(nSeries, nReplicates, seed).astype("float64")

    def bootMetrics(pred, mask):
        m_, y_, p_ = mask[sortOrder], sales[sortOrder], pred[sortOrder]
        e = np.where(m_, p_ - y_, 0.0)
        ss = {"absErr": np.abs(e).sum(axis=1), "err": e.sum(axis=1), "sqErr": (e ** 2).sum(axis=1),
              "y": np.where(m_, y_, 0.0).sum(axis=1), "n": m_.sum(axis=1).astype("float64")}
        rep = {c: countsAll @ v for c, v in ss.items()}
        point = {"WAPE": ss["absErr"].sum() / ss["y"].sum(), "sesgo": ss["err"].sum() / ss["y"].sum(), "RMSE": np.sqrt(ss["sqErr"].sum() / ss["n"].sum())}
        reps = {"WAPE": rep["absErr"] / rep["y"], "sesgo": rep["err"] / rep["y"], "RMSE": np.sqrt(rep["sqErr"] / rep["n"])}
        return point, reps

    diffRows = []
    for analysis, eligible in masks.items():
        for name in pointNames:
            boot = {v: bootMetrics(versions[v][name], eligible & allFolds) for v in versions}
            for a, b in [("original", "corregido"), ("original", "control"), ("control", "corregido")]:
                for metric in ["WAPE", "sesgo", "RMSE"]:
                    lo, hi = np.percentile(boot[b][1][metric] - boot[a][1][metric], [2.5, 97.5])
                    diffRows.append({"analisis": analysis, "modelo": name, "comparacion": f"{b} − {a}", "metrica": metric,
                                     "diferencia": boot[b][0][metric] - boot[a][0][metric], "ic95Inf": lo, "ic95Sup": hi,
                                     "excluyeCero": bool(lo > 0 or hi < 0)})
    forecastDiff = pd.DataFrame(diffRows)
    saveTable(forecastDiff, "historial_metricas_diferencias.csv")

    # ===== 4. Decisiones en validación: 65 candidatas (L1 y L2 × k, q0.90) por historial =====
    valDays = np.nonzero(foldOfDay > 0)[0]

    def toSim(matrix):
        """Orden de series y días de la simulación (ordenadas por tienda y producto; 28 días de validación)."""
        return matrix[sortOrder][:, valDays]

    salesSim = toSim(sales)
    windowsAll = pd.read_parquet(interimDir / "ventanas_validacion.parquet")
    dayPosition = pd.Series(np.arange(len(valDays)), index=dates[valDays])
    windowsAll["inicio"] = dayPosition.loc[pd.DatetimeIndex(windowsAll["fechaInicio"])].to_numpy()
    windowsByM = {m: windowsAll[windowsAll[f"elegible_m{m}"]].reset_index(drop=True) for m in shelfLives}

    def labelOf(c):
        return modelLabel[c.modelo] + variantLabel[c.variante] + (f" ×{c.k:.2f}" if c.tipo == "puntual" else "")

    cand65 = sel.candidateTable([("lgbm_l2", "con_actividad"), ("lgbm_l1", "con_actividad")], [("lgbm_q0.90", "con_actividad")], kGrid, quantileOf)
    cand65["etiqueta"] = [labelOf(c) for c in cand65.itertuples()]
    nCand65 = len(cand65)
    simplicity65 = cand65["sencillez"].to_numpy()
    simForecasts = {v: {(name, "con_actividad"): toSim(versions[v][name]) for name in modelSpecs} for v in histOrder}
    sums65, rates65 = {}, {}
    for v in histOrder:
        for m in shelfLives:
            sums65[(v, m)], _ = sel.simulateCandidates(salesSim, simForecasts[v], windowsByM[m], m, cand65, nSeries)
            rates65[(v, m)] = sel.ratesFromSums(sums65[(v, m)].sum(axis=1))
    saveTable(pd.DataFrame([{"historial": v, "m": m, "modelo": c.modelo, "k": c.k, **{rn: float(rates65[(v, m)][rn][c.candidatoId]) for rn in rateNames}}
                            for v in histOrder for m in shelfLives for c in cand65.itertuples()]), "historial_curvas_k.csv")
    cand05 = pd.read_csv(tablesDir / "seleccion_candidatos_validacion.csv")
    ref05 = cand05.assign(k=cand05["k"].round(2)).set_index(["m", "modelo", "variante", "k"])
    maxDiff = max(abs(float(rates65[("original", m)][rn][c.candidatoId]) - float(ref05.loc[(m, c.modelo, c.variante, round(c.k, 2)), rn]))
                  for m in shelfLives for c in cand65.itertuples() for rn in rateNames)
    if maxDiff >= 1e-12:
        raise RuntimeError("El historial original no reproduce la selección con validación; se detiene el análisis")
    modelIdx = {name: cand65.index[cand65["modelo"] == name].to_numpy() for name in modelSpecs}

    def pickRule(rates, idx, limit=shortageLimit):
        pos, ok = sel.selectOperational(rates["tasaFaltante"][idx], rates["tasaExcedente"][idx], rates["tasaCaducidad"][idx],
                                        simplicity65[idx], limit)
        return int(idx[pos]), ok

    mainTotal = total[total["analisis"] == "principal"].set_index(["historial", "modelo"])["WAPE"]
    wapeMain = {v: {name: float(mainTotal.loc[(v, name)]) for name in pointNames} for v in histOrder}
    selection7, selRows = {}, []
    for v in histOrder:
        for m in shelfLives:
            rates = rates65[(v, m)]
            precisionModel = min(pointNames, key=lambda n: (wapeMain[v][n], n != "lgbm_l2"))
            q90 = int(modelIdx["lgbm_q0.90"][0])
            picks = {"LGBM-L1 (regla)": pickRule(rates, modelIdx["lgbm_l1"]), "LGBM-L2 (regla)": pickRule(rates, modelIdx["lgbm_l2"]),
                     "por precisión": pickRule(rates, modelIdx[precisionModel]),
                     "por cuantil": (q90, bool(round(float(rates["tasaFaltante"][q90]), 12) <= shortageLimit)),
                     "por decisión": pickRule(rates, np.arange(nCand65)),
                     "por precisión con k = 1": (int(modelIdx[precisionModel][kGrid.index(1.0)]), None)}
            for crit, (cid, ok) in picks.items():
                selection7[(v, m, crit)] = cid
                selRows.append({"historial": v, "m": m, "criterio": crit, "candidatoId": cid, "configuracion": cand65.loc[cid, "etiqueta"],
                                "modelo": cand65.loc[cid, "modelo"], "k": cand65.loc[cid, "k"], **{rn: float(rates[rn][cid]) for rn in rateNames},
                                "estado": "descriptivo" if ok is None else ("cumple" if ok else "no cumple")})
    selTable7 = pd.DataFrame(selRows)
    saveTable(selTable7, "historial_selecciones_validacion.csv")
    for m in shelfLives:  # con el historial original se recuperan las selecciones congeladas
        for crit, key in [("por precisión", "C1"), ("por cuantil", "C2"), ("por decisión", "C3")]:
            if cand65.loc[selection7[("original", m, crit)], "etiqueta"] != congelado.seleccion(m, "excedente", key)["configuracion"]:
                raise RuntimeError("Con el historial original no se recuperan las selecciones congeladas; no se abre la prueba ciega")

    def replicateRates(sums):
        rep = (countsAll @ sums.transpose(1, 0, 2).reshape(nSeries, -1)).reshape(nReplicates, sums.shape[0], len(sel.sumNames))
        return sel.ratesFromSums(rep)

    needRows, needDiffRows, kStabRows, selCiRows, selDiffRows = [], [], [], [], []
    for m in shelfLives:
        rep = {v: replicateRates(sums65[(v, m)]) for v in histOrder}
        curves = {}
        for v in histOrder:
            for name in pointNames:
                idx = modelIdx[name]
                r = rates65[(v, m)]
                point = {"excedente": cor.interpolateAtShortage(r["tasaFaltante"][idx], r["tasaExcedente"][idx], shortageLimit),
                         "caducidad": cor.interpolateAtShortage(r["tasaFaltante"][idx], r["tasaCaducidad"][idx], shortageLimit),
                         "k": cor.interpolateAtShortage(r["tasaFaltante"][idx], kArray, shortageLimit)}
                rv = rep[v]
                reps = {"excedente": np.array([cor.interpolateAtShortage(rv["tasaFaltante"][b, idx], rv["tasaExcedente"][b, idx], shortageLimit) for b in range(nReplicates)]),
                        "caducidad": np.array([cor.interpolateAtShortage(rv["tasaFaltante"][b, idx], rv["tasaCaducidad"][b, idx], shortageLimit) for b in range(nReplicates)]),
                        "k": np.array([cor.interpolateAtShortage(rv["tasaFaltante"][b, idx], kArray, shortageLimit) for b in range(nReplicates)])}
                curves[(v, name)] = (point, reps)
                row = {"m": m, "historial": v, "modelo": name}
                for q, value in point.items():
                    lo, hi = np.nanpercentile(reps[q], [2.5, 97.5])
                    row.update({f"{q}Al5": value, f"{q}Al5Inf": lo, f"{q}Al5Sup": hi, f"replicasNaN_{q}": int(np.isnan(reps[q]).sum())})
                chosenK = np.array([kArray[np.nonzero(idx == pickRule({rn: rv[rn][b] for rn in rateNames}, idx)[0])[0][0]] for b in range(nReplicates)])
                row.update({"kElegido": cand65.loc[selection7[(v, m, "LGBM-L1 (regla)" if name == "lgbm_l1" else "LGBM-L2 (regla)")], "k"],
                            "kElegidoP2.5": np.percentile(chosenK, 2.5), "kElegidoP97.5": np.percentile(chosenK, 97.5)})
                curves[(v, name, "chosenK")] = chosenK
                needRows.append(row)
        for name in pointNames:
            for a, b in [("original", "corregido"), ("original", "control"), ("control", "corregido")]:
                for q in ["excedente", "caducidad", "k"]:
                    d = curves[(b, name)][1][q] - curves[(a, name)][1][q]
                    lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    needDiffRows.append({"m": m, "modelo": name, "comparacion": f"{b} − {a}", "magnitud": f"{q} al 5 %",
                                         "diferencia": curves[(b, name)][0][q] - curves[(a, name)][0][q], "ic95Inf": lo, "ic95Sup": hi,
                                         "replicasNaN": int(np.isnan(d).sum()), "excluyeCero": bool(lo > 0 or hi < 0)})
                dk = curves[(b, name, "chosenK")] - curves[(a, name, "chosenK")]
                kStabRows.append({"m": m, "modelo": name, "comparacion": f"{b} − {a}", "propReplicasKMenor": float((dk < 0).mean()),
                                  "propReplicasKIgual": float((dk == 0).mean()), "propReplicasKMayor": float((dk > 0).mean())})
        for crit in ["por precisión", "por cuantil", "por decisión", "por precisión con k = 1"]:
            for v in histOrder:
                cid = selection7[(v, m, crit)]
                for rn in rateNames:
                    lo, hi = np.percentile(rep[v][rn][:, cid], [2.5, 97.5])
                    selCiRows.append({"m": m, "criterio": crit, "historial": v, "configuracion": cand65.loc[cid, "etiqueta"], "metrica": rn,
                                      "estimacion": float(rates65[(v, m)][rn][cid]), "ic95Inf": lo, "ic95Sup": hi})
            for a, b in [("original", "corregido"), ("original", "control")]:
                ca, cb = selection7[(a, m, crit)], selection7[(b, m, crit)]
                for rn in rateNames:
                    lo, hi = np.percentile(rep[b][rn][:, cb] - rep[a][rn][:, ca], [2.5, 97.5])
                    selDiffRows.append({"m": m, "criterio": crit, "comparacion": f"{b} − {a}", "metrica": rn,
                                        "diferencia": float(rates65[(b, m)][rn][cb] - rates65[(a, m)][rn][ca]), "ic95Inf": lo, "ic95Sup": hi,
                                        "excluyeCero": bool(lo > 0 or hi < 0)})
    needTable, needDiff, selCi, selDiff = pd.DataFrame(needRows), pd.DataFrame(needDiffRows), pd.DataFrame(selCiRows), pd.DataFrame(selDiffRows)
    saveTable(needTable, "historial_necesario_al_5pct.csv")
    saveTable(needDiff, "historial_necesario_al_5pct_diferencias.csv")
    saveTable(pd.DataFrame(kStabRows), "historial_estabilidad_k.csv")
    saveTable(selCi, "historial_bootstrap_selecciones.csv")
    saveTable(selDiff, "historial_bootstrap_diferencias_selecciones.csv")

    # q0.90: efecto del reordenamiento y del historial corregido
    candQ = cand65.loc[modelIdx["lgbm_q0.90"]].reset_index(drop=True).assign(candidatoId=0)
    qRows = []
    for m in shelfLives:
        for label, matrix in [("original (reordenado, congelado)", versions["original"]["lgbm_q0.90"]),
                              ("original sin reordenar", versions["original"]["lgbm_q0.90 sin reordenar"]),
                              ("corregido", versions["corregido"]["lgbm_q0.90"])]:
            s_, _ = sel.simulateCandidates(salesSim, {("lgbm_q0.90", "con_actividad"): toSim(matrix)}, windowsByM[m], m, candQ, nSeries)
            r = sel.ratesFromSums(s_.sum(axis=1))
            qRows.append({"m": m, "q0.90": label, **{rn: float(r[rn][0]) for rn in rateNames}})
    saveTable(pd.DataFrame(qRows), "historial_q090_reordenamiento.csv")

    # Cuánto del margen se explica por el sesgo del pronóstico
    biasRows = []
    for m in shelfLives:
        w = windowsByM[m]
        rows_, starts_, lengths_ = w["serieIdx"].to_numpy(), w["inicio"].to_numpy(), w["longitud"].to_numpy()
        demandW, active = sim.windowMatrix(salesSim, rows_, starts_, lengths_)
        evalMask = active & (np.arange(demandW.shape[1])[None, :] >= m - 1)
        for v in histOrder:
            for name in pointNames:
                fW = sim.windowMatrix(simForecasts[v][(name, "con_actividad")], rows_, starts_, lengths_)[0]
                bias = float((fW[evalMask] - demandW[evalMask]).sum() / demandW[evalMask].sum())
                kBias = 1.0 / (1.0 + bias)
                k5 = float(needTable.query("m == @m and historial == @v and modelo == @name")["kAl5"].iloc[0])
                biasRows.append({"m": m, "historial": v, "modelo": name, "sesgoVentanas": bias, "kSoloSesgo": kBias,
                                 "faltanteConKSoloSesgo": float(np.interp(kBias, kArray, rates65[(v, m)]["tasaFaltante"][modelIdx[name]])),
                                 "kAl5": k5, "propMargenPorSesgo": (kBias - 1.0) / (k5 - 1.0), "margenSobrePronosticoCentrado": k5 * (1.0 + bias)})
    saveTable(pd.DataFrame(biasRows), "historial_margen_y_sesgo.csv")

    # ===== 5. Sensibilidad al umbral (3 %, 5 %, 10 %) con las 230 candidatas del historial original =====
    pointKeys7 = [("estacional_t-7", "no_aplica")] + [(mo, v) for mo in ["ridge", "lgbm_l2", "lgbm_l1"] for v in variants]
    quantileKeys6 = [(f"lgbm_q{q}", v) for q in ["0.75", "0.90", "0.95"] for v in variants]
    cand230 = sel.candidateTable(pointKeys7, quantileKeys6, kGrid, quantileOf)
    cand230["etiqueta"] = [labelOf(c) for c in cand230.itertuples()]
    val = loadSortedValidation()   # mismas matrices que la selección (orden ordenado, 28 días)
    forecasts230 = {key: val["forecasts"][key] for key in pointKeys7 + quantileKeys6}
    assert np.array_equal(val["sales"], salesSim)
    sums230, rates230 = {}, {}
    for m in shelfLives:
        sums230[m], _ = sel.simulateCandidates(salesSim, forecasts230, windowsByM[m], m, cand230, nSeries)
        rates230[m] = sel.ratesFromSums(sums230[m].sum(axis=1))
    simplicity230 = cand230["sencillez"].to_numpy()
    candKey230 = list(zip(cand230["modelo"], cand230["variante"]))
    candK230 = cand230["k"].to_numpy()
    isQuantile230 = (cand230["tipo"] == "cuantil").to_numpy()
    wapeKey, tauKeys = congelado.ganadorWape, congelado.ganadoresPinball

    def runSelectionsB(rates, limit):
        def pick(mask):
            idx = np.nonzero(mask)[0]
            pos, ok = sel.selectOperational(rates["tasaFaltante"][idx], rates["tasaExcedente"][idx], rates["tasaCaducidad"][idx],
                                            simplicity230[idx], limit)
            return int(idx[pos]), ok
        isC1 = np.array([key == wapeKey for key in candKey230])
        isC2 = np.array([key in tauKeys for key in candKey230]) & isQuantile230
        return {"C1": pick(isC1), "C2": pick(isC2), "C3": pick(np.ones(len(cand230), dtype=bool))}

    critLower = {"C1": "por precisión", "C2": "por cuantil", "C3": "por decisión"}
    limits = sorted((shortageLimit,) + alternativeLimits)
    selB, rowsB, ciB, diffB = {}, [], [], []
    for limit in limits:
        for m in shelfLives:
            selB[(limit, m)] = runSelectionsB(rates230[m], limit)
            for crit, (cid, ok) in selB[(limit, m)].items():
                rowsB.append({"umbral": limit, "m": m, "criterio": critLower[crit], "configuracion": cand230.loc[cid, "etiqueta"],
                              "k": cand230.loc[cid, "k"], **{rn: float(rates230[m][rn][cid]) for rn in rateNames},
                              "estado": "cumple" if ok else "no cumple (sin candidata factible: menor faltante)"})
    for m in shelfLives:
        for crit in ("C1", "C2", "C3"):
            if cand230.loc[selB[(shortageLimit, m)][crit][0], "etiqueta"] != congelado.seleccion(m, "excedente", crit)["configuracion"]:
                raise RuntimeError("La sensibilidad al umbral no recupera las selecciones congeladas al 5 %")
    for m in shelfLives:
        repB = replicateRates(sums230[m])
        for limit in limits:
            for crit, (cid, _) in selB[(limit, m)].items():
                for rn in ["tasaFaltante", "tasaExcedente"]:
                    lo, hi = np.percentile(repB[rn][:, cid], [2.5, 97.5])
                    ciB.append({"umbral": limit, "m": m, "criterio": critLower[crit], "metrica": rn, "estimacion": float(rates230[m][rn][cid]),
                                "ic95Inf": lo, "ic95Sup": hi})
            for a in ["C1", "C2"]:
                ca, cb = selB[(limit, m)][a][0], selB[(limit, m)]["C3"][0]
                for rn in ["tasaFaltante", "tasaExcedente"]:
                    lo, hi = np.percentile(repB[rn][:, cb] - repB[rn][:, ca], [2.5, 97.5])
                    diffB.append({"umbral": limit, "m": m, "comparacion": f"por decisión − {critLower[a]}", "metrica": rn,
                                  "diferencia": float(rates230[m][rn][cb] - rates230[m][rn][ca]), "ic95Inf": lo, "ic95Sup": hi,
                                  "excluyeCero": bool(lo > 0 or hi < 0)})
    saveTable(pd.DataFrame(rowsB), "historial_sensibilidad_umbral_selecciones.csv")
    saveTable(pd.DataFrame(ciB), "historial_sensibilidad_umbral_bootstrap.csv")
    saveTable(pd.DataFrame(diffB), "historial_sensibilidad_umbral_diferencias.csv")
    modelRowsB = []
    for limit in limits:
        for m in shelfLives:
            for key in pointKeys7:
                idx = np.nonzero(np.array([ck == key for ck in candKey230]) & ~isQuantile230)[0]
                pos, ok = sel.selectOperational(rates230[m]["tasaFaltante"][idx], rates230[m]["tasaExcedente"][idx],
                                                rates230[m]["tasaCaducidad"][idx], simplicity230[idx], limit)
                cid, k1 = int(idx[pos]), int(idx[np.nonzero(np.isclose(candK230[idx], 1.0))[0][0]])
                modelRowsB.append({"umbral": limit, "m": m, "modelo": configLabel(*key), "k": candK230[cid], "cumple": ok,
                                   "faltante": float(rates230[m]["tasaFaltante"][cid]), "excedente": float(rates230[m]["tasaExcedente"][cid]),
                                   "faltanteK1": float(rates230[m]["tasaFaltante"][k1]), "excedenteK1": float(rates230[m]["tasaExcedente"][k1]),
                                   "excedenteAlUmbral": cor.interpolateAtShortage(rates230[m]["tasaFaltante"][idx], rates230[m]["tasaExcedente"][idx], limit)})
            for key in quantileKeys6:
                cid = int(np.nonzero(np.array([ck == key for ck in candKey230]))[0][0])
                modelRowsB.append({"umbral": limit, "m": m, "modelo": configLabel(*key), "k": 1.0,
                                   "cumple": bool(round(float(rates230[m]["tasaFaltante"][cid]), 12) <= limit),
                                   "faltante": float(rates230[m]["tasaFaltante"][cid]), "excedente": float(rates230[m]["tasaExcedente"][cid])})
    modelTableB = pd.DataFrame(modelRowsB)
    saveTable(modelTableB, "historial_sensibilidad_umbral_modelos.csv")
    summaryB = []
    for (limit, m), g in modelTableB[~modelTableB["modelo"].str.contains("q0")].groupby(["umbral", "m"]):
        ml = g[g["modelo"] != "Referencia t−7"]
        refRow = g[g["modelo"] == "Referencia t−7"].iloc[0]
        feasibleMl = ml[ml["cumple"]]
        l1Row = ml[ml["modelo"] == "LGBM-L1 (con act.)"].iloc[0]
        summaryB.append({"umbral": limit, "m": m, "modelosMLQueCumplen": f"{len(feasibleMl)} de {len(ml)}",
                         "rangoK_ML": f"{ml['k'].min():.2f}–{ml['k'].max():.2f}",
                         "excedenteML_min": feasibleMl["excedente"].min() if len(feasibleMl) else np.nan,
                         "excedenteML_max": feasibleMl["excedente"].max() if len(feasibleMl) else np.nan,
                         "dispersionExcedenteML": (feasibleMl["excedente"].max() - feasibleMl["excedente"].min()) if len(feasibleMl) else np.nan,
                         "cambioExcedentePorMargen_L1": float(l1Row["excedente"] - l1Row["excedenteK1"]),
                         "referenciaCumple": bool(refRow["cumple"]), "referenciaK": refRow["k"], "referenciaFaltante": refRow["faltante"],
                         "referenciaExcedente": refRow["excedente"]})
    saveTable(pd.DataFrame(summaryB), "historial_sensibilidad_umbral_resumen.csv")
    del val, forecasts230, sums230

    # Configuraciones con historial corregido elegidas en validación: deben coincidir con las congeladas
    configs = {}
    for m in shelfLives:
        for crit in ["por precisión", "por cuantil", "por decisión"]:
            for v in ["corregido", "original"]:
                cid = selection7[(v, m, crit)]
                ci = selCi.query("m == @m and criterio == @crit and historial == @v")
                configs[(m, crit, v)] = {"configuracion": cand65.loc[cid, "etiqueta"], "modelo": cand65.loc[cid, "modelo"], "k": float(cand65.loc[cid, "k"]),
                                         "validacion": {rn: float(ci[ci["metrica"] == rn]["estimacion"].iloc[0]) for rn in rateNames}}
            frozen = congelado.configuracionesCorregidas[(m, crit)]
            mine = configs[(m, crit, "corregido")]
            if ((mine["configuracion"], mine["modelo"]) != frozen[:2] or abs(mine["k"] - frozen[2]) > 1e-12
                    or abs(mine["validacion"]["tasaFaltante"] - frozen[3]) > 1e-9 or abs(mine["validacion"]["tasaExcedente"] - frozen[4]) > 1e-9):
                raise RuntimeError(f"Las configuraciones con historial corregido no coinciden con las congeladas (m = {m}, {crit}); "
                                   "no se abre la prueba ciega")
    frozenJson = json.loads((rootDir / "reports" / "configuraciones_historial_corregido.json").read_text(encoding="utf-8"))["configuraciones"]
    for (m, crit, v), d in configs.items():
        if frozenJson[f"m{m}"][crit][v]["configuracion"] != d["configuracion"]:
            raise RuntimeError(f"configuraciones_historial_corregido.json no coincide (m = {m}, {crit}, {v}); no se abre la prueba ciega")
    nl1 = needTable.query("modelo == 'lgbm_l1' and historial in ['original', 'corregido']").pivot_table(index="m", columns="historial", values="kAl5")
    print("  Validación: k necesario para 5 % de faltante (LightGBM L1), original → corregido: "
          + ", ".join(f"m={m} {r['original']:.2f} → {r['corregido']:.2f}" for m, r in nl1.iterrows()))
    print("  Configuraciones con historial corregido: coinciden con las congeladas antes del análisis en la prueba ciega")

    # ===== 6. Análisis secundario posterior en la prueba ciega (una sola vez, protocolo congelado) =====
    print(f"  Prueba ciega — {label2}")
    hoursSaleEv, hoursStatusEv = cor.loadHourly(evalPath, seriesInfo, 7)
    datesE = datesAll
    nDaysE, evalStart = len(datesE), nDays
    evalColsE = np.arange(evalStart, nDaysE)
    salesE, stockE, activityE = salesAll, stockAll, activityAll
    hoursSaleE = np.concatenate([hoursSale, hoursSaleEv], axis=1)
    hoursStatusE = np.concatenate([hoursStatus, hoursStatusEv], axis=1)
    del hoursSaleEv, hoursStatusEv
    assert np.abs(hoursSaleE.sum(axis=2) - salesE).max() < 1e-9
    profileE, _, _ = cor.buildProfiles(hoursSaleE, stockE, category, np.arange(nDaysE) < evalStart, minCleanDays)
    correctedE, _, _ = cor.correctHistory(hoursSaleE, hoursStatusE, stockE, profileE, minShare, sales=salesE)
    featE = feat.buildFeatureMatrices(correctedE, stockE)
    rowsE = feat.rowsForDays(np.arange(feat.maxLookback, nDaysE), featE, seriesInfo, datesE, correctedE, stockE, activityE)
    trainE = rowsE[rowsE["dia"] < evalStart].reset_index(drop=True)
    testE = rowsE[rowsE["dia"] >= evalStart].reset_index(drop=True)
    del rowsE, featE
    innerValidE = (trainE["dia"] >= evalStart - 7).to_numpy()
    cleanTargetE = (trainE["stockCntTarget"] == 0).to_numpy()
    assert datesE[trainE["dia"].min()] == pd.Timestamp("2024-04-25") and datesE[trainE.loc[innerValidE, "dia"].min()] == pd.Timestamp("2024-06-19")
    evalSpecs = {"lgbm_l1": ("l1", None), "lgbm_q0.90": ("quantile", 0.90)}   # L2 corregido no se eligió: no se reentrena
    rawEval, evalChoices = {}, []
    for name, (objective, alpha) in evalSpecs.items():
        model, choice, fitTime = cor.fitLgbmCleanValidation(trainE, lgbmCols, categoricalCols, innerValidE, cleanTargetE, objective, alpha)
        pred = np.full((nSeries, nDaysE), np.nan)
        pred[testE["serie"], testE["dia"]] = model.predict(testE[lgbmCols])
        rawEval[name] = pred
        evalChoices.append({"modelo": name, "num_leaves": choice["num_leaves"], "min_data_in_leaf": choice["min_data_in_leaf"],
                            "nArboles": choice["nArboles"], "perdidaValidacionInterna": choice["perdidaValidacionInterna"],
                            "filasEntrenamiento": len(trainE), "filasValidacionInterna": choice["filasValidacionInterna"],
                            "filasExcluidasSemanaInterna": choice["filasExcluidasSemanaInterna"], "segAjuste": fitTime})
        del model
        gc.collect()
    evalChoiceTable = pd.DataFrame(evalChoices)
    evalChoiceTable["nota"] = label2
    saveTable(evalChoiceTable, "prueba_secundaria_ajuste.csv")
    corrEval = {name: np.clip(pred, 0, None) for name, pred in rawEval.items()}
    del trainE, testE

    # Predicciones originales de la prueba ciega (evaluación principal)
    p5 = pd.read_parquet(interimDir / "predicciones_prueba.parquet")
    p5Row = posOfKey.loc[p5["store_id"].to_numpy().astype(np.int64) * 100_000 + p5["product_id"].to_numpy()].to_numpy()
    p5Col = datesE.get_indexer(pd.to_datetime(p5["date"]))
    origEval = {}
    for key in [("lgbm_l1", "con_actividad"), ("lgbm_l2", "con_actividad"), ("lgbm_q0.90", "con_actividad")]:
        sub = np.nonzero(((p5["modelo"] == key[0]) & (p5["variante"] == key[1])).to_numpy())[0]
        matrix = np.full((nSeries, nDaysE), np.nan)
        matrix[p5Row[sub], p5Col[sub]] = p5["prediccionFinal"].to_numpy()[sub]
        assert not np.isnan(matrix[:, evalColsE]).any()
        origEval[key] = matrix
    del p5
    evalMaskE = np.zeros((nSeries, nDaysE), dtype=bool)
    evalMaskE[:, evalColsE] = True
    masksE = {"principal": evalMaskE & (stockE == 0), "complementario": evalMaskE}
    pt5 = pd.read_csv(tablesDir / "prueba_metricas_puntuales.csv").set_index(["analisis", "modelo"])
    qt5 = pd.read_csv(tablesDir / "prueba_metricas_cuantiles.csv").set_index(["analisis", "modelo"])
    pairsE = {"lgbm_l1": (origEval[("lgbm_l1", "con_actividad")], corrEval["lgbm_l1"]),
              "lgbm_q0.90": (origEval[("lgbm_q0.90", "con_actividad")], corrEval["lgbm_q0.90"])}
    evalMetricRows, evalDiffRows = [], []
    with np.errstate(invalid="ignore", divide="ignore"):
        for analysis, mask in masksE.items():
            units = np.nonzero(mask.any(axis=1))[0]
            counts = sim.bootstrapCounts(len(units), nReplicates, seed).astype("float64")   # réplicas pareadas
            yS = np.where(mask, salesE, 0.0).sum(axis=1)[units]
            y2S = np.where(mask, salesE ** 2, 0.0).sum(axis=1)[units]
            nS = mask.sum(axis=1)[units].astype("float64")
            rY, rY2, rN = counts @ yS, counts @ y2S, counts @ nS
            for name, (orig, corr) in pairsE.items():
                reps = {}
                for version, pred in [("original", orig), ("corregido", corr)]:
                    if name == "lgbm_l1":
                        e = np.where(mask, pred - salesE, 0.0)
                        absS, errS, sqS = np.abs(e).sum(axis=1)[units], e.sum(axis=1)[units], (e ** 2).sum(axis=1)[units]
                        point = cor.pointMetrics(salesE, pred, mask)
                        rA, rE, rQ = counts @ absS, counts @ errS, counts @ sqS
                        reps[version] = {"MAE": rA / rN, "RMSE": np.sqrt(rQ / rN), "R2": 1 - rQ / (rY2 - rY ** 2 / rN), "WAPE": rA / rY, "sesgo": rE / rY}
                        metricsHere = ["MAE", "RMSE", "R2", "WAPE", "sesgo"]
                        if version == "original":   # reproduce la evaluación principal en la prueba ciega
                            ref = pt5.loc[(analysis, "lgbm_l1")]
                            for mt in ["WAPE", "MAE", "sesgo"]:
                                lo, hi = np.percentile(reps[version][mt], [2.5, 97.5])
                                assert abs(point[mt] - ref[mt]) < 1e-12 and abs(lo - ref[f"{mt}_ic95Inf"]) < 1e-12 and abs(hi - ref[f"{mt}_ic95Sup"]) < 1e-12
                    else:
                        diff = salesE - pred
                        pinS = np.where(mask, np.maximum(0.9 * diff, -0.1 * diff), 0.0).sum(axis=1)[units]
                        covS = np.where(mask, salesE <= pred, False).sum(axis=1)[units].astype("float64")
                        errS = np.where(mask, pred - salesE, 0.0).sum(axis=1)[units]
                        point = {"pinball": pinS.sum() / nS.sum(), "cobertura": covS.sum() / nS.sum(), "sesgo": errS.sum() / yS.sum()}
                        reps[version] = {"pinball": (counts @ pinS) / rN, "cobertura": (counts @ covS) / rN, "sesgo": (counts @ errS) / rY}
                        metricsHere = ["pinball", "cobertura", "sesgo"]
                        if version == "original":
                            ref = qt5.loc[(analysis, "lgbm_q0.90")]
                            for mt in ["pinball", "cobertura"]:
                                lo, hi = np.percentile(reps[version][mt], [2.5, 97.5])
                                assert abs(point[mt] - ref[mt]) < 1e-12 and abs(lo - ref[f"{mt}_ic95Inf"]) < 1e-12 and abs(hi - ref[f"{mt}_ic95Sup"]) < 1e-12
                    row = {"analisis": analysis, "modelo": name, "historial": version, "celdas": int(mask.sum()), "series": len(units)}
                    for mt in metricsHere:
                        lo, hi = np.percentile(reps[version][mt], [2.5, 97.5])
                        row.update({mt: float(point[mt]), f"{mt}_ic95Inf": lo, f"{mt}_ic95Sup": hi})
                    evalMetricRows.append(row)
                for mt in metricsHere:
                    lo, hi = np.percentile(reps["corregido"][mt] - reps["original"][mt], [2.5, 97.5])
                    get = lambda v: [r for r in evalMetricRows if r["analisis"] == analysis and r["modelo"] == name and r["historial"] == v][0][mt]  # noqa: E731
                    vd = forecastDiff.query("analisis == @analysis and modelo == @name and comparacion == 'corregido − original' and metrica == @mt")
                    evalDiffRows.append({"analisis": analysis, "modelo": name, "metrica": mt, "diferencia": get("corregido") - get("original"),
                                         "ic95Inf": lo, "ic95Sup": hi,
                                         "lectura": "distinguible bajo el bootstrap por series" if (lo > 0 or hi < 0) else "no distinguible de cero",
                                         "diferenciaValidacion": float(vd["diferencia"].iloc[0]) if len(vd) else np.nan})
    for frame, name in ((pd.DataFrame(evalMetricRows), "prueba_secundaria_metricas_pronostico.csv"),
                        (pd.DataFrame(evalDiffRows), "prueba_secundaria_metricas_diferencias.csv")):
        frame["nota"] = label2
        saveTable(frame, name)

    # Inventario: mismas ventanas de la evaluación principal; originales re-simulados y corregidos
    stockFreeE = stockE == 0
    forecastsE = {**origEval, ("lgbm_l1", "corregido"): corrEval["lgbm_l1"], ("lgbm_q0.90", "corregido"): corrEval["lgbm_q0.90"]}
    inv5 = pd.read_csv(tablesDir / "prueba_inventario_tasas.csv")
    critEval = {"C1": "por precisión", "C1_ingenuo": "mejor modelo tal cual (k = 1)", "C2": "por cuantil", "C3": "por decisión"}
    invRowsE, invDiffRowsE, adequacyRowsE, perSeriesRowsE, labelRowsE = [], [], [], [], []
    windowsE, countsE, unitsE, maxRepro = {}, {}, {}, 0.0
    rules = congelado.reglasAdecuacion
    for m in shelfLives:
        w = sel.weekWindows(stockFreeE, evalStart, 7, m + 2)
        windowsE[m] = w
        rowsCfg = []
        for crit in criterionOrder:
            d = congelado.seleccion(m, "excedente", crit)
            rowsCfg.append({"grupo": "original", "criterio": critEval[crit], "clave": crit, "configuracion": d["configuracion"],
                            "modelo": d["modelo"], "variante": d["variante"], "k": float(d["k"])})
        for crit in ["por precisión", "por cuantil", "por decisión"]:
            d = configs[(m, crit, "corregido")]
            rowsCfg.append({"grupo": "corregido", "criterio": crit, "clave": crit, "configuracion": d["configuracion"] + " [corregido]",
                            "modelo": d["modelo"], "variante": "corregido", "k": d["k"]})
        cfg = pd.DataFrame(rowsCfg)
        cfg.insert(0, "candidatoId", np.arange(len(cfg)))
        sumsE, chk = sel.simulateCandidates(salesE, forecastsE, w, m, cfg, nSeries)
        units = np.unique(w["serieIdx"].to_numpy())
        counts = sim.bootstrapCounts(len(units), nReplicates, seed).astype("float64")
        countsE[m], unitsE[m] = counts, units
        sumsW = sumsE[:, units, :]
        rep = sel.ratesFromSums((counts @ sumsW.transpose(1, 0, 2).reshape(len(units), -1)).reshape(nReplicates, len(cfg), len(sel.sumNames)))
        point = sel.ratesFromSums(sumsW.sum(axis=1))
        for c in cfg.itertuples():
            row = {"m": m, "grupo": c.grupo, "criterio": c.criterio, "configuracion": c.configuracion}
            for rn in rateNames:
                lo, hi = np.percentile(rep[rn][:, c.candidatoId], [2.5, 97.5])
                row.update({rn: float(point[rn][c.candidatoId]), f"{rn}_ic95Inf": lo, f"{rn}_ic95Sup": hi})
            if c.grupo == "original":   # la re-simulación reproduce la evaluación principal
                ref = inv5[(inv5["m"] == m) & (inv5["criterio"] == criterionName[c.clave])].iloc[0]
                assert ref["configuracion"] == c.configuracion
                maxRepro = max(maxRepro, max(abs(row[rn + s] - ref[rn + s]) for rn in rateNames for s in ["", "_ic95Inf", "_ic95Sup"]))
            else:
                vv = configs[(m, c.criterio, "corregido")]["validacion"]
                row.update({f"{rn}_validacion": vv[rn] for rn in rateNames})
                lo, hi = row["tasaFaltante_ic95Inf"], row["tasaFaltante_ic95Sup"]
                labelRowsE.append({"m": m, "criterio": c.criterio, "configuracion": c.configuracion, "faltante": row["tasaFaltante"],
                                   "ic95Inf": lo, "ic95Sup": hi, "semiancho": (hi - lo) / 2,
                                   "etiqueta5pct": "cumple con margen" if hi <= shortageLimit else ("incumple claramente" if lo > shortageLimit else "indeterminado"),
                                   "faltanteValidacion": vv["tasaFaltante"]})
            ps = sel.perSeriesRates(sumsE[c.candidatoId])
            perSeriesRowsE.append({"m": m, "grupo": c.grupo, "criterio": c.criterio, "configuracion": c.configuracion, "series": len(ps),
                                   "faltanteMedianaSeries": ps["tasaFaltante"].median(),
                                   "propSeriesFaltante<=5%": (ps["tasaFaltante"].round(sel.roundDigits) <= shortageLimit).mean(),
                                   "excedenteMedianaSeries": ps["tasaExcedente"].median()})
            invRowsE.append(row)
        pos = {(c.grupo, c.clave): c.candidatoId for c in cfg.itertuples()}
        for crit, key in [("por precisión", "C1"), ("por cuantil", "C2"), ("por decisión", "C3")]:
            ia, ib = pos[("original", key)], pos[("corregido", crit)]
            for rn in rateNames:
                lo, hi = np.percentile(rep[rn][:, ib] - rep[rn][:, ia], [2.5, 97.5])
                vd = selDiff.query("m == @m and criterio == @crit and comparacion == 'corregido − original' and metrica == @rn")["diferencia"].iloc[0]
                invDiffRowsE.append({"m": m, "criterio": crit, "A (original)": cfg.loc[ia, "configuracion"], "B (corregido)": cfg.loc[ib, "configuracion"],
                                     "metrica": rn, "diferencia": float(point[rn][ib] - point[rn][ia]), "ic95Inf": lo, "ic95Sup": hi,
                                     "lectura": "distinguible bajo el bootstrap por series" if (lo > 0 or hi < 0) else "no distinguible de cero",
                                     "diferenciaValidacion": float(vd)})
        semis = [r["semiancho"] for r in labelRowsE if r["m"] == m]
        adequacyRowsE.append({"m": m, "ventanas": chk["ventanas"], "seriesConVentana": len(units), "diasEvaluacion": chk["diasEvaluacion"],
                              "semianchoMaxCorregidas": max(semis),
                              "veredicto": "adecuada" if (len(units) >= rules["minSeriesConVentana"] and chk["diasEvaluacion"] >= rules["minDiasEvaluacion"]
                                                          and max(semis) <= rules["maxSemiAnchoIC95Faltante"]) else "insuficiente / no concluyente"})
    if maxRepro >= 1e-12:
        raise RuntimeError("La re-simulación de las configuraciones originales no reproduce la evaluación principal; se detiene el análisis")
    for frame, name in ((pd.DataFrame(invRowsE), "prueba_secundaria_inventario_tasas.csv"),
                        (pd.DataFrame(invDiffRowsE), "prueba_secundaria_inventario_diferencias.csv"),
                        (pd.DataFrame(adequacyRowsE), "prueba_secundaria_adecuacion.csv"),
                        (pd.DataFrame(labelRowsE), "prueba_secundaria_cumplimiento_5pct.csv"),
                        (pd.DataFrame(perSeriesRowsE), "prueba_secundaria_por_serie.csv")):
        frame["nota"] = label2
        saveTable(frame, name)

    # Paso descriptivo (no se usa para elegir nada): k y excedente necesarios para 5 % en la prueba ciega
    curveCfg = pd.DataFrame([{"candidatoId": i, "modelo": "lgbm_l1", "variante": v, "k": k}
                             for i, (v, k) in enumerate([(v, k) for v in ["con_actividad", "corregido"] for k in kGrid])])
    curveIdx = {"original": np.arange(len(kGrid)), "corregido": np.arange(len(kGrid), 2 * len(kGrid))}
    descRows, descDiffRows, curveRows = [], [], []
    for m in shelfLives:
        sums, _ = sel.simulateCandidates(salesE, forecastsE, windowsE[m], m, curveCfg, nSeries)
        units, counts = unitsE[m], countsE[m]
        sumsW = sums[:, units, :]
        rep = sel.ratesFromSums((counts @ sumsW.transpose(1, 0, 2).reshape(len(units), -1)).reshape(nReplicates, len(curveCfg), len(sel.sumNames)))
        point = sel.ratesFromSums(sumsW.sum(axis=1))
        est, reps = {}, {}
        for v, idx in curveIdx.items():
            curveRows += [{"m": m, "historial": v, "k": kk, "tasaFaltante": float(point["tasaFaltante"][i]),
                           "tasaExcedente": float(point["tasaExcedente"][i])} for kk, i in zip(kGrid, idx)]
            est[v] = {"k": cor.interpolateAtShortage(point["tasaFaltante"][idx], kArray, shortageLimit),
                      "excedente": cor.interpolateAtShortage(point["tasaFaltante"][idx], point["tasaExcedente"][idx], shortageLimit)}
            reps[v] = {"k": np.array([cor.interpolateAtShortage(rep["tasaFaltante"][b, idx], kArray, shortageLimit) for b in range(nReplicates)]),
                       "excedente": np.array([cor.interpolateAtShortage(rep["tasaFaltante"][b, idx], rep["tasaExcedente"][b, idx], shortageLimit)
                                              for b in range(nReplicates)])}
            row = {"m": m, "historial": v, "faltanteK0.80": float(point["tasaFaltante"][idx][0]), "faltanteK1.50": float(point["tasaFaltante"][idx][-1])}
            for q in ["k", "excedente"]:
                lo, hi = np.nanpercentile(reps[v][q], [2.5, 97.5])
                row.update({f"{q}Al5": est[v][q], f"{q}Al5Inf": lo, f"{q}Al5Sup": hi, f"replicasNaN_{q}": int(np.isnan(reps[v][q]).sum())})
            vrow = needTable.query("m == @m and modelo == 'lgbm_l1' and historial == @v").iloc[0]
            row.update({"kAl5Validacion": vrow["kAl5"], "excedenteAl5Validacion": vrow["excedenteAl5"]})
            descRows.append(row)
        for q in ["k", "excedente"]:
            d = reps["corregido"][q] - reps["original"][q]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            qName = f"{q} al 5 %"
            vd = needDiff.query("m == @m and modelo == 'lgbm_l1' and comparacion == 'corregido − original' and magnitud == @qName")["diferencia"].iloc[0]
            descDiffRows.append({"m": m, "magnitud": qName, "diferencia": est["corregido"][q] - est["original"][q], "ic95Inf": lo, "ic95Sup": hi,
                                 "replicasNaN": int(np.isnan(d).sum()),
                                 "lectura": "distinguible bajo el bootstrap por series" if (lo > 0 or hi < 0) else "no distinguible de cero",
                                 "diferenciaValidacion": float(vd), "nota": "descriptivo, no se usa para elegir nada"})
    saveTable(pd.DataFrame(curveRows).assign(nota=label2), "prueba_secundaria_curvas_k.csv")
    frame = pd.DataFrame(descRows)
    frame["nota"] = label2
    saveTable(frame, "prueba_secundaria_descriptivo_k.csv")
    saveTable(pd.DataFrame(descDiffRows), "prueba_secundaria_descriptivo_k_diferencias.csv")
    rr, cc = np.nonzero(evalMaskE)
    pd.concat([pd.DataFrame({"store_id": seriesInfo["store_id"].to_numpy()[rr], "product_id": seriesInfo["product_id"].to_numpy()[rr],
                             "date": datesE[cc].strftime("%Y-%m-%d"), "modelo": name, "variante": "con_actividad", "historial": "corregido",
                             "prediccion": rawEval[name][rr, cc], "prediccionFinal": corrEval[name][rr, cc], "demandaCorregidaDia": correctedE[rr, cc],
                             "y": salesE[rr, cc], "stock_hour6_22_cnt": stockE[rr, cc].astype("int8"), "elegiblePrincipal": stockE[rr, cc] == 0})
               for name in evalSpecs], ignore_index=True).to_parquet(interimDir / "prueba_secundaria_predicciones.parquet", index=False)
    for r in labelRowsE:
        print(f"    m = {r['m']} | {r['criterio']:14s} {r['configuracion']:36s} faltante {r['faltante']:.2%} "
              f"[{r['ic95Inf']:.2%}, {r['ic95Sup']:.2%}] {r['etiqueta5pct']}")
    for r in descRows:
        print(f"    m = {r['m']} | k necesario para 5 % ({r['historial']}): {r['kAl5']:.2f} (descriptivo)")


# ----------------------------------------------------------------------------------------------------
# 9. Figuras
# ----------------------------------------------------------------------------------------------------
def pct(x, d=1):
    """Porcentaje con espacio (no separable) antes del signo, p. ej. 0.1643 -> '16.4 %'."""
    return f"{100 * x:.{d}f}\u00a0%"


def shortConfig(label, withActivity=False):
    """Etiqueta de configuración con los nombres de estilo.modelLabels, p. ej. 'LightGBM (L1) × 1.40'."""
    names = {"LGBM-L1": "LightGBM (L1)", "LGBM-L2": "LightGBM (L2)", "LGBM-q0.90": "LightGBM q0.90", "LGBM-q0.75": "LightGBM q0.75",
             "LGBM-q0.95": "LightGBM q0.95", "Referencia t−7": "Referencia (t−7)"}
    text = label.replace(" [corregido]", "")
    for short, full in names.items():
        text = text.replace(short, full)
    return text.replace(" (con act.)", ", con actividad" if withActivity else "").replace(" (sin act.)", ", sin actividad").replace(" ×", " × ")


def generarFiguras(forzar=False):
    """Figuras centrales (fig01 a fig09) y una complementaria de atípicos, con los colores de src/estilo.py.

    Pensadas para leerse a una columna de texto (~16 cm): 7.5 pulgadas de ancho y texto de al menos 10 pt, que
    impreso queda en 8 pt o más. Cada figura tiene un mensaje y un título que lo afirma; las cifras de títulos y
    anotaciones se leen de las tablas que produce este script. Los detalles van en el pie del informe.
    """
    import textwrap
    requireFiles(interimDir / "eda_figuras.npz", interimDir / "predicciones_prueba.parquet", interimDir / "seleccion_ok.json",
                 *[tablesDir / f"{name}.csv" for name in (
                     "eda_serie_ejemplo", "eda_dias_con_faltante_resumen", "eda_dias_con_faltante_distribucion", "eda_correlacion_spearman",
                     "eda_atipicos_resumen", "modelos_metricas_puntuales", "modelos_residuales_resumen", "inventario_frontera_rejilla_fina",
                     "inventario_ranking_wape", "inventario_spearman_rankings", "prueba_inventario_tasas", "prueba_cumplimiento_5pct")])
    figuresDir.mkdir(parents=True, exist_ok=True)
    estilo.applyStyle()
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11, "axes.labelsize": 10.5, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "legend.fontsize": 10, "figure.titlesize": 12})
    width = 7.5
    edaData = np.load(interimDir / "eda_figuras.npz")
    edaDates = pd.DatetimeIndex(edaData["dates"].astype("datetime64[D]"))
    dayNames = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    mStar = 2   # vida útil que se muestra en las figuras de una sola vida útil (las otras están en las tablas)
    saved = []

    def title(fig, text, y=1.0):
        fig.suptitle("\n".join(textwrap.wrap(text, 78)), fontweight="bold", x=0.01, y=y, ha="left", fontsize=12, va="bottom")

    def subtitle(ax, text):
        ax.set_title("\n".join(textwrap.wrap(text, 95)), loc="left", fontweight="normal", fontsize=10, color="#444444")

    def save(fig, name):
        fig.savefig(figuresDir / name)
        plt.close(fig)
        saved.append(name)

    # --- Figura 1: la censura en una serie real ---
    example = pd.read_csv(tablesDir / "eda_serie_ejemplo.csv").iloc[0]
    salesS, stockS = edaData["censusSales"], edaData["censusStock"]
    hoursSale, hoursStatus = edaData["censusHoursSale"], edaData["censusHoursStatus"]
    stockoutDay, compareDay = (int(x) for x in edaData["censusDays"])
    firstOut = 6 + int(np.argmax(hoursStatus[stockoutDay, 6:22] == 1))
    fig = plt.figure(figsize=(width, 6.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    axTop = fig.add_subplot(grid[0, :])
    dayPos = np.arange(len(salesS))
    for t in np.flatnonzero(stockS > 0):
        axTop.axvspan(t - 0.5, t + 0.5, color=estilo.conceptColors["faltanteSombreado"], lw=0)
    barColors = np.full(len(salesS), "#9a9a9a", dtype=object)
    barColors[[compareDay, stockoutDay]] = estilo.conceptColors["venta"]
    axTop.bar(dayPos, salesS, width=0.8, color=barColors)
    for d, label in ((compareDay, "sin faltante"), (stockoutDay, "se agotó")):
        axTop.annotate(label, (d, salesS[d]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10,
                       fontweight="bold", arrowprops={"arrowstyle": "-", "color": "#111111", "lw": 0.8})
    ticks = dayPos[::21]
    axTop.set_xticks(ticks, [edaDates[t].strftime("%m-%d") for t in ticks])
    axTop.set_ylabel("Venta diaria")
    axTop.set_title(f"Tienda {int(example['store_id'])}, producto {int(example['product_id'])}: sombreado = día con faltante "
                    f"({pct(example['propDiasConFaltanteSerie'], 0)})", loc="left", fontweight="normal")
    axLeft = fig.add_subplot(grid[1, 0])
    axRight = fig.add_subplot(grid[1, 1], sharey=axLeft)
    for ax, d, label in ((axLeft, compareDay, "Sin faltante"), (axRight, stockoutDay, "Se agotó")):
        for h in np.flatnonzero(hoursStatus[d] == 1):
            ax.axvspan(h - 0.5, h + 0.5, color=estilo.conceptColors["faltanteSombreado"], lw=0)
        ax.bar(np.arange(24), hoursSale[d], width=0.8, color=estilo.conceptColors["venta"])
        ax.set_xticks(range(0, 24, 6))
        ax.set_xlabel("Hora del día")
        ax.set_title(f"{label}: {dayNames[edaDates[d].dayofweek]} {edaDates[d].strftime('%m-%d')}, venta {salesS[d]:.1f}",
                     loc="left", fontweight="normal")
    axLeft.set_ylabel("Venta por hora")
    axRight.text(firstOut - 0.6, axRight.get_ylim()[1] * 0.97, f"sin existencias\ndesde las {firstOut}:00", fontsize=10,
                 color=estilo.conceptColors["faltante"], ha="right", va="top")
    title(fig, "Cuando el producto se agota, la venta se detiene: lo registrado no muestra toda la demanda")
    save(fig, "fig01_censura_serie.png")

    # --- Figura 2: proporción de días con faltante ---
    summary = pd.read_csv(tablesDir / "eda_dias_con_faltante_resumen.csv").iloc[0]
    dist = pd.read_csv(tablesDir / "eda_dias_con_faltante_distribucion.csv")
    fig, ax = plt.subplots(figsize=(width, 3.8), layout="constrained")
    ax.bar(dist["desde"] + 0.025, dist["series"], width=0.046, color=estilo.conceptColors["faltante"], alpha=0.85)
    ax.axvline(summary["medianaPorSerie"], color="#111111", lw=1, ls="--")
    ax.text(summary["medianaPorSerie"] + 0.015, ax.get_ylim()[1] * 0.9, f"mediana por serie: {pct(summary['medianaPorSerie'], 0)}")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Proporción de los 90 días con algún faltante (por serie)")
    ax.set_ylabel("Series tienda–producto")
    noStockout = int(summary["seriesSinFaltante"])
    title(fig, f"En {pct(summary['propDiasConFaltante'], 0)} de los días tienda–producto hubo algún faltante, y "
          + ("ninguna serie se libra" if noStockout == 0 else f"solo {noStockout:,} de 50,000 series no tuvieron ninguno"))
    save(fig, "fig02_dias_con_faltante.png")

    # --- Figura 3: matriz de correlación ---
    spearman = pd.read_csv(tablesDir / "eda_correlacion_spearman.csv", index_col=0)
    corrSales = spearman["venta(t)"].drop("venta(t)")
    history = corrSales[[c for c in corrSales.index if c.startswith(("saleMean", "saleLag", "sameWeekday"))]]
    stockout = corrSales[[c for c in corrSales.index if c.startswith("stock")]]
    fig, ax = plt.subplots(figsize=(width, 7.2), layout="constrained")
    values = spearman.to_numpy()
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = spearman.columns.tolist()
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=10)
    ax.set_yticks(range(len(labels)), labels, fontsize=10)
    # Las cifras de la fila del objetivo van como etiquetas del eje superior (no se pisan con las celdas)
    top = ax.secondary_xaxis("top")
    top.set_xticks(range(len(labels)), ["" if c == 0 else f"{values[0, c]:.2f}" for c in range(len(labels))],
                   rotation=90, fontsize=10)
    top.tick_params(length=0)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), len(labels), 1, fill=False, ec="#111111", lw=1.4))
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, shrink=0.7).set_label("ρ de Spearman")
    title(fig, f"La venta del día sigue a su historial reciente (ρ de {history.min():.2f} a {history.max():.2f}) y casi no a los "
          f"faltantes previos (ρ de {stockout.min():.2f} a {stockout.max():.2f}); arriba, ρ de cada variable con la venta", y=1.02)
    save(fig, "fig03_matriz_correlacion.png")

    # --- Figura 4: métricas por modelo en entrenamiento, validación y prueba ---
    metrics = pd.read_csv(tablesDir / "modelos_metricas_puntuales.csv")
    main = metrics[(metrics["analisis"] == "principal") & metrics["variante"].isin(["con_actividad", "no_aplica"])]
    sets = [("entrenamiento", "total", "Entrenamiento", "white", 1.0), ("validacion", "total", "Validación", "fill", 0.45),
            ("prueba", "prueba ciega", "Prueba ciega", "fill", 1.0)]
    order = ["estacional_t-7", "ols", "ridge", "rf", "lgbm_l2", "lgbm_l1"]
    fig, axes = plt.subplots(1, 3, figsize=(width + 0.5, 3.9), sharey=True, layout="constrained")

    def metricValue(conjunto, corte, model, met):
        return float(main[(main["conjunto"] == conjunto) & (main["corte"] == corte) & (main["modelo"] == model)][met].iloc[0])

    for ax, met in zip(axes, ["MAE", "RMSE", "WAPE"]):
        for yPos, m in enumerate(order):
            vals = [metricValue(c, k, m, met) for c, k, _, _, _ in sets]
            color = estilo.modelColors[m]
            ax.plot(vals, [yPos] * 3, color=color, lw=1, alpha=0.5)
            for (c, k, label, fill, alpha), v in zip(sets, vals):
                ax.plot(v, yPos, "o", ms=8, color=color, markerfacecolor="white" if fill == "white" else color, alpha=alpha, markeredgewidth=1.5)
        ax.set_title(met)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    axes[0].set_yticks(range(len(order)), [estilo.modelLabels[m].replace("Regresión lineal (OLS)", "OLS") for m in order])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker="o", ls="", ms=8, color="#444444", markerfacecolor="white" if fill == "white" else "#444444",
                      alpha=alpha, markeredgewidth=1.5, label=label) for _, _, label, fill, alpha in sets]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    others = [metricValue("validacion", "total", m, "WAPE") for m in order[1:]]
    title(fig, f"Los cinco modelos bajan el error de la referencia (WAPE de {metricValue('validacion', 'total', 'estacional_t-7', 'WAPE'):.2f} "
          f"a {min(others):.2f}–{max(others):.2f} en validación); entre ellos la diferencia es pequeña")
    save(fig, "fig04_metricas_por_modelo.png")

    # --- Figura 5: y frente a ŷ y residuales del mejor modelo (prueba ciega) ---
    test = pd.read_parquet(interimDir / "predicciones_prueba.parquet")
    best = test[(test["modelo"] == "lgbm_l1") & test["elegiblePrincipal"]]
    y, yhat = best["y"].to_numpy(), best["prediccionFinal"].to_numpy()
    resid = pd.read_csv(tablesDir / "modelos_residuales_resumen.csv")
    r = resid[(resid["conjunto"] == "prueba") & (resid["modelo"] == "lgbm_l1")].iloc[0]
    mt = main[(main["conjunto"] == "prueba") & (main["modelo"] == "lgbm_l1")].iloc[0]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(width, 3.9), layout="constrained")
    top = float(np.percentile(y, 99.5))
    axA.hexbin(y, yhat, gridsize=35, extent=(0, top, 0, top), bins="log", mincnt=1, cmap="viridis", linewidths=0)
    axA.plot([0, top], [0, top], color=estilo.conceptColors["faltante"], lw=1.2)
    axA.set_xlabel("Venta observada y")
    axA.set_ylabel("Pronóstico ŷ")
    axA.set_title("LightGBM (L1), prueba ciega", loc="left", fontweight="normal")
    axA.text(0.04, 0.96, f"RMSE {mt['RMSE']:.2f}\nMAE {mt['MAE']:.2f}\nR² {mt['R2']:.2f}", transform=axA.transAxes, va="top")
    e = y - yhat
    bins = np.linspace(-3, 3, 61)
    axB.hist(np.clip(e, bins[0], bins[-1]), bins=bins, color=estilo.modelColors["lgbm_l1"], alpha=0.85)
    axB.axvline(0, color="#333333", lw=0.8)
    axB.set_xlabel("Residual y − ŷ (recortado a ±3)")
    axB.set_ylabel("Celdas")
    axB.set_title("Residuales", loc="left", fontweight="normal")
    axB.text(0.97, 0.96, f"mediana {r['mediana']:+.2f}\nmedia {r['media']:+.2f}\np05 {r['p05']:+.2f}\np95 {r['p95']:+.2f}",
             transform=axB.transAxes, va="top", ha="right")
    title(fig, "El mejor modelo sigue la diagonal: la mitad de los errores son por exceso, pero los grandes son por defecto")
    save(fig, "fig05_y_vs_yhat_residuales.png")

    # --- Figura 6 (estrella): frontera faltante–excedente en validación ---
    fine = pd.read_csv(tablesDir / "inventario_frontera_rejilla_fina.csv")
    fig, ax = plt.subplots(figsize=(width, 5.0), layout="constrained")
    curvesF = [("estacional_t-7", "no_aplica")] + [(m, "con_actividad") for m in ["ols", "ridge", "rf", "lgbm_l2", "lgbm_l1"]]
    for model, v in curvesF:
        g = fine[(fine["m"] == mStar) & (fine["modelo"] == model) & (fine["variante"] == v)].sort_values("k")
        highlight = model == "lgbm_l1"
        ax.plot(g["tasaMermaConservadora"] * 100, g["tasaFaltante"] * 100, color=estilo.modelColors[model] if highlight else "#b5b5b5",
                lw=2.6 if highlight else 1.1, zorder=5 if highlight else 2, ls="--" if model == "estacional_t-7" else "-",
                label=estilo.modelLabels[model] if highlight else None)
    ax.plot([], [], color="#b5b5b5", lw=1.1, label="Otros cuatro modelos")
    ax.plot([], [], color="#b5b5b5", lw=1.1, ls="--", label="Referencia (t−7)")
    ax.axhline(shortageLimit * 100, color=estilo.conceptColors["objetivo"], ls=":", lw=1)
    ax.text(0.99, shortageLimit * 100 + 0.5, "objetivo: 5 %", transform=ax.get_yaxis_transform(), ha="right",
            color=estilo.conceptColors["objetivo"])
    l1 = fine[(fine["m"] == mStar) & (fine["modelo"] == "lgbm_l1") & (fine["variante"] == "con_actividad")].set_index("k")
    chosen = congelado.seleccion(mStar, "excedente", "C1")

    def at(kk):
        return l1.iloc[int(np.argmin(np.abs(l1.index - kk)))]

    p1, pk = at(1.0), at(chosen["k"])
    ax.plot(p1["tasaMermaConservadora"] * 100, p1["tasaFaltante"] * 100, "o", ms=11, color=estilo.criterionColors["C1_ingenuo"], zorder=6)
    ax.annotate(f"k = 1 (pedir lo que dice\nel modelo): {pct(p1['tasaFaltante'])}\nde faltante",
                (p1["tasaMermaConservadora"] * 100, p1["tasaFaltante"] * 100), xytext=(22, 4), textcoords="offset points",
                fontweight="bold", color="#333333", arrowprops={"arrowstyle": "-", "color": "#333333", "lw": 0.8})
    ax.plot(pk["tasaMermaConservadora"] * 100, pk["tasaFaltante"] * 100, "o", ms=11, color=estilo.criterionColors["C1"], zorder=6)
    ax.annotate(f"k = {chosen['k']:.2f}: {pct(pk['tasaFaltante'])} de faltante,\n{pct(pk['tasaMermaConservadora'])} de excedente",
                (pk["tasaMermaConservadora"] * 100, pk["tasaFaltante"] * 100), xytext=(12, 30), textcoords="offset points",
                fontweight="bold", color=estilo.criterionColors["C1"], arrowprops={"arrowstyle": "-", "color": estilo.criterionColors["C1"], "lw": 0.8})
    ax.set_xlabel("Excedente (caducidad + inventario final), % de la demanda")
    ax.set_ylabel("Faltante, % de la demanda")
    ax.legend(loc="upper right")
    ax.set_ylim(0, None)
    ax.set_xlim(0, None)
    subtitle(ax, f"Validación (4 semanas), vida útil {mStar} días")
    title(fig, f"Pedir lo que dice el mejor modelo deja {pct(p1['tasaFaltante'], 0)} de la demanda sin atender; "
          "lo que lo lleva por debajo del 5 % es el margen, no el modelo")
    save(fig, "fig06_frontera_faltante_excedente.png")

    # --- Figura 7: orden por WAPE frente a caducidad y frente a faltante ---
    ranking = pd.read_csv(tablesDir / "inventario_ranking_wape.csv")
    rho = pd.read_csv(tablesDir / "inventario_spearman_rankings.csv")
    rk = ranking[ranking["m"] == mStar]
    rhoM = rho[(rho["m"] == mStar) & (rho["grupo"] == "puntuales (7)")].set_index("comparacion")["spearman"]
    modelOfPolicy = {row["politica"]: m for m in ["estacional_t-7", "ridge", "lgbm_l2", "lgbm_l1"]
                     for _, row in rk.iterrows() if row["politica"].startswith(modelLabel[m])}
    fig, ax = plt.subplots(figsize=(width, 4.6), layout="constrained")
    half = 0.42
    for _, row in rk.iterrows():
        model = modelOfPolicy[row["politica"]]
        color = estilo.modelColors[model]
        dashed = "con act." in row["politica"]
        for side, rankCol in ((-1, "rangoMerma"), (1, "rangoFaltante")):
            ax.plot([side * half, side * 1.0], [row["rangoWAPE"], row[rankCol]], color=color, lw=2, ls="--" if dashed else "-",
                    marker=None)
            ax.plot(side * 1.0, row[rankCol], "o", ms=7, color=color, markerfacecolor="white" if dashed else color)
            ax.text(side * 1.07, row[rankCol], f"{row[rankCol]:.0f}", ha="left" if side > 0 else "right", va="center", color="#444444")
        ax.text(0, row["rangoWAPE"], f"{row['rangoWAPE']:.0f}. {shortConfig(row['politica'], withActivity=True)}", ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": color, "lw": 1})
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(7.6, 0.4)
    ax.set_xticks([-1, 0, 1], [f"Orden por caducidad\nρ = {rhoM['WAPE vs tasaMerma']:.2f}", "Orden por WAPE\n(1 = más preciso)",
                               f"Orden por faltante\nρ = {rhoM['WAPE vs tasaFaltante']:.2f}"])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    subtitle(ax, f"Validación (4 semanas), vida útil {mStar} días; siete pronósticos puntuales con k = 1")
    title(fig, "El error de pronóstico ordena los modelos como la caducidad, no como el faltante: la precisión no avisa cuánto faltará")
    save(fig, "fig07_wape_vs_caducidad_y_faltante.png")

    # --- Figura 8: los tres criterios en la prueba ciega ---
    rates = pd.read_csv(tablesDir / "prueba_inventario_tasas.csv")
    labelsT = pd.read_csv(tablesDir / "prueba_cumplimiento_5pct.csv")
    crits = ["C1_ingenuo", "C1", "C2", "C3"]
    fig, (axS, axE) = plt.subplots(1, 2, figsize=(width, 4.2), layout="constrained")
    step = 0.2
    for j, crit in enumerate(crits):
        sub = rates[rates["criterio"] == criterionName[crit]].sort_values("m")
        color = estilo.criterionColors[crit]
        for ax, rn, offset in ((axS, "tasaFaltante", j - 1.5), (axE, "tasaExcedente", j - 2)):
            if ax is axE and crit == "C1_ingenuo":
                continue
            x = np.arange(len(shelfLives)) + offset * step
            yv = sub[rn].to_numpy() * 100
            lo, hi = sub[f"{rn}_ic95Inf"].to_numpy() * 100, sub[f"{rn}_ic95Sup"].to_numpy() * 100
            ax.errorbar(x, yv, yerr=[yv - lo, hi - yv], fmt="o", color=color, ms=6, capsize=2.5, lw=1.3,
                        alpha=0.6 if crit == "C1_ingenuo" else 1, label=criterionName[crit])
            if ax is axS and crit != "C1_ingenuo":
                for xi, (_, row) in zip(x, labelsT[labelsT["criterio"] == criterionName[crit]].sort_values("m").iterrows()):
                    axS.annotate("✓" if row["etiqueta5pct"] == "cumple con margen" else "?", (xi, row["ic95Sup"] * 100), xytext=(0, 3),
                                 textcoords="offset points", ha="center", va="bottom", fontsize=12, fontweight="bold", color=color)
    axS.axhline(shortageLimit * 100, color=estilo.conceptColors["objetivo"], ls=":", lw=1)
    axS.text(-0.48, shortageLimit * 100 + 0.5, "5\u00a0%", color=estilo.conceptColors["objetivo"], ha="left")
    for ax, ttl in ((axS, "Faltante, % (IC 95 %)"), (axE, "Excedente, % (IC 95 %)")):
        ax.set_xticks(range(len(shelfLives)), [f"m = {m}" for m in shelfLives])
        ax.set_title(ttl, loc="left")
        ax.set_ylim(0, None)
        ax.grid(axis="y", color="#eeeeee", lw=0.6)
    handles, labs = axS.get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="$✓$", ms=10, color="#444444"), Line2D([], [], ls="", marker="$?$", ms=10, color="#444444")]
    labs += ["cumple el 5 % con margen (IC bajo el 5 %)", "indeterminado (el IC contiene el 5 %)"]
    fig.legend(handles, labs, loc="outside lower center", ncol=2)
    naiveT = labelsT[labelsT["criterio"] == criterionName["C1_ingenuo"]]
    precT = labelsT[labelsT["criterio"] == criterionName["C1"]]
    title(fig, f"En la prueba ciega, el margen elegido con validación baja el faltante de {100 * naiveT['faltante'].min():.1f}–"
          f"{100 * naiveT['faltante'].max():.1f}\u00a0% a {100 * precT['faltante'].min():.1f}–{100 * precT['faltante'].max():.2f}\u00a0%; "
          "por cuantil es el más holgado")
    save(fig, "fig08_criterios_prueba_ciega.png")

    # --- Figura 9: historial original frente a corregido (validación) ---
    if (interimDir / "prueba_secundaria_predicciones.parquet").exists():   # el paso del historial corregido terminó
        requireFiles(*[tablesDir / f"{name}.csv" for name in ("historial_curvas_k", "historial_necesario_al_5pct_diferencias", "historial_selecciones_validacion",
                                                              "prueba_secundaria_descriptivo_k_diferencias")])
        curves = pd.read_csv(tablesDir / "historial_curvas_k.csv")
        needDiff = pd.read_csv(tablesDir / "historial_necesario_al_5pct_diferencias.csv")
        sel7 = pd.read_csv(tablesDir / "historial_selecciones_validacion.csv")
        descDiff = pd.read_csv(tablesDir / "prueba_secundaria_descriptivo_k_diferencias.csv")
        fig, ax = plt.subplots(figsize=(width, 5.2), layout="constrained")
        for model, lw in (("lgbm_l2", 1.1), ("lgbm_l1", 2.4)):
            for hist, style in (("original", "-"), ("corregido", "--")):
                g = curves[(curves["m"] == mStar) & (curves["modelo"] == model) & (curves["historial"] == hist)].sort_values("k")
                ax.plot(g["tasaExcedente"] * 100, g["tasaFaltante"] * 100, ls=style, lw=lw, zorder=4 if model == "lgbm_l1" else 2,
                        color=estilo.modelColors[model] if model == "lgbm_l1" else "#a9cdb9",
                        label=f"{estilo.modelLabels[model]}, historial {hist}")
        points = sel7[sel7["m"] == mStar].set_index(["historial", "criterio"])
        same = points.loc[("corregido", "por precisión"), "configuracion"] == points.loc[("corregido", "por decisión"), "configuracion"]
        markers = [(("original", "por precisión"), "o", "C1", True, "Por precisión, original"),
                   (("original", "por decisión"), "*", "C3", True, "Por decisión, original"),
                   (("corregido", "por precisión"), "o", "C1", False,
                    "Por precisión y por decisión, corregido" if same else "Por precisión, corregido")]
        if not same:
            markers.append((("corregido", "por decisión"), "*", "C3", False, "Por decisión, corregido"))
        for key, marker, crit, filled, label in markers:
            row = points.loc[key]
            color = estilo.criterionColors[crit]
            ax.plot(row["tasaExcedente"] * 100, row["tasaFaltante"] * 100, marker, ms=14 if marker == "*" else 9, color=color,
                    markerfacecolor=color if filled else "white", markeredgewidth=1.8, ls="none", zorder=6,
                    label=f"{label} ({shortConfig(row['configuracion'])})")
        ax.axhline(shortageLimit * 100, color=estilo.conceptColors["objetivo"], ls=":", lw=1)
        ax.text(0.99, shortageLimit * 100 + 0.5, "objetivo: 5 %", transform=ax.get_yaxis_transform(), ha="right",
                color=estilo.conceptColors["objetivo"])
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 22)
        ax.set_xlabel("Excedente (caducidad + inventario final), % de la demanda")
        ax.set_ylabel("Faltante, % de la demanda")
        ax.legend(loc="upper right", fontsize=9.5)
        kRule = sel7[sel7["criterio"] == "LGBM-L1 (regla)"].pivot_table(index="m", columns="historial", values="k")
        exc = needDiff[(needDiff["comparacion"] == "corregido − original") & (needDiff["magnitud"] == "excedente al 5 %")]
        nTest = int((descDiff[descDiff["magnitud"] == "excedente al 5 %"]["lectura"] == "no distinguible de cero").sum())
        kc = kRule["corregido"]
        maxChange = float(exc["diferencia"].abs().max())
        better = exc[exc["diferencia"] < 0]
        names = {"lgbm_l1": "L1", "lgbm_l2": "L2"}
        exceptText = (", salvo " + " y ".join(f"{names[r.modelo]} con m = {r.m}" for r in better.itertuples()) + ",") if len(better) else ""
        testText = ("en la prueba ciega la diferencia de excedente no se distingue de cero" if nTest == 3
                    else f"en la prueba ciega la diferencia de excedente se distingue de cero en {3 - nTest} de 3 vidas útiles")
        title(fig, f"Corregir el historial baja el margen elegido (k de {kRule['original'].iloc[0]:.2f} a {kc.min():.2f}–{kc.max():.2f}), "
              "pero no mejora la frontera")
        subtitle(ax, f"Validación, vida útil {mStar} días. La frontera cambia poco (≤ {100 * maxChange:.1f} puntos de excedente al 5 %) "
                 f"y{exceptText} a peor; {testText} ({congelado.etiquetaSecundaria}).")
        save(fig, "fig09_historial_original_vs_corregido.png")

    # --- Figura complementaria: atípicos ---
    fig, axes = plt.subplots(3, 1, figsize=(width, 6.6), sharex=True, layout="constrained")
    for i, ax in enumerate(axes):
        s, st, act, high = edaData["outlierSales"][i], edaData["outlierStock"][i], edaData["outlierActivity"][i], edaData["outlierHigh"][i]
        for t in np.flatnonzero(st > 0):
            ax.axvspan(t - 0.5, t + 0.5, color=estilo.conceptColors["faltanteSombreado"], lw=0)
        ax.plot(dayPos, s, color=estilo.conceptColors["venta"], lw=1.1)
        ax.axhline(edaData["outlierThreshold"][i], color="#8a8a8a", ls="--", lw=0.9)
        actDays = np.flatnonzero(act == 1)
        ax.plot(actDays, np.full(len(actDays), -0.06 * s.max()), "|", color=estilo.conceptColors["actividad"], ms=6)
        out = np.flatnonzero(high)
        ax.scatter(out, s[out], s=36, facecolors="none", edgecolors=estilo.conceptColors["atipico"], lw=1.3, zorder=3)
        weekendOut = int((edaDates[out].dayofweek >= 5).sum())
        ax.set_title(f"Tienda {edaData['outlierStore'][i]}, producto {edaData['outlierProduct'][i]}: {len(out)} "
                     f"{'atípico' if len(out) == 1 else 'atípicos'} ({int((act[out] == 1).sum())} con promoción, {weekendOut} en fin de semana)",
                     loc="left", fontweight="normal", fontsize=10)
        ax.set_ylabel("Venta")
    axes[-1].set_xticks(ticks, [edaDates[t].strftime("%m-%d") for t in ticks])
    handles = [Line2D([], [], color=estilo.conceptColors["venta"], lw=1.1, label="Venta diaria"),
               Line2D([], [], color="#8a8a8a", ls="--", label="Umbral (z robusto = 3.5)"),
               Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=estilo.conceptColors["atipico"], label="Atípico"),
               Line2D([], [], marker="|", ls="", color=estilo.conceptColors["actividad"], ms=8, label="Promoción"),
               Patch(color=estilo.conceptColors["faltanteSombreado"], label="Día con faltante")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    outliers = pd.read_csv(tablesDir / "eda_atipicos_resumen.csv", index_col=0).iloc[:, 0]
    title(fig, f"Los días atípicos ({pct(float(outliers['pctAtipicosAltos']), 2)}) son picos de venta, más frecuentes con promoción y en "
          "fin de semana: los conservamos")
    save(fig, "figS1_atipicos_ejemplos.png")
    print("  Figuras guardadas en reports/figures/: " + ", ".join(saved))


# ----------------------------------------------------------------------------------------------------
# Resumen final
# ----------------------------------------------------------------------------------------------------
def imprimirResumen():
    """Imprime las cifras centrales leyendo las tablas producidas."""
    if not (interimDir / "seleccion_ok.json").exists():
        return
    metrics = pd.read_csv(tablesDir / "modelos_metricas_puntuales.csv")
    main = metrics[(metrics["analisis"] == "principal") & metrics["variante"].isin(["con_actividad", "no_aplica"])]

    def wape(conjunto, corte, m):
        return float(main[(main["conjunto"] == conjunto) & (main["corte"] == corte) & (main["modelo"] == m)]["WAPE"].iloc[0])
    labels = pd.read_csv(tablesDir / "prueba_cumplimiento_5pct.csv")
    rates = pd.read_csv(tablesDir / "prueba_inventario_tasas.csv")
    summary = pd.read_csv(tablesDir / "eda_dias_con_faltante_resumen.csv").iloc[0]
    print("\n" + "=" * 100)
    print("Resumen de resultados (pronóstico y aplicación al pedido)")
    print(f"- Días tienda–producto con algún faltante en train: {pct(summary['propDiasConFaltante'], 2)} (ventas observadas censuradas).")
    print(f"- WAPE (análisis principal): referencia t−7 {wape('validacion', 'total', 'estacional_t-7'):.3f} en validación y "
          f"{wape('prueba', 'prueba ciega', 'estacional_t-7'):.3f} en prueba ciega; mejor modelo, LightGBM (L1): "
          f"{wape('validacion', 'total', 'lgbm_l1'):.3f} y {wape('prueba', 'prueba ciega', 'lgbm_l1'):.3f}.")
    naive = labels[labels["criterio"] == criterionName["C1_ingenuo"]]
    print(f"- Pedir lo que dice el mejor modelo (k = 1) en la prueba ciega: faltante {pct(naive['faltante'].min())}–{pct(naive['faltante'].max())} (m = 1 a 3).")
    for crit in ("C1", "C2", "C3"):
        lab = labels[labels["criterio"] == criterionName[crit]].sort_values("m")
        exc = rates[rates["criterio"] == criterionName[crit]].sort_values("m")
        print(f"- {criterionName[crit]} ({lab['configuracion'].iloc[0]}): faltante " + ", ".join(
            f"m={r.m} {pct(r.faltante, 2)} ({r.etiqueta5pct})" for r in lab.itertuples())
              + " | excedente " + ", ".join(pct(x) for x in exc["tasaExcedente"]))
    if (interimDir / "prueba_secundaria_predicciones.parquet").exists():
        need = pd.read_csv(tablesDir / "historial_necesario_al_5pct.csv").query("modelo == 'lgbm_l1'").set_index(["m", "historial"])
        desc = pd.read_csv(tablesDir / "prueba_secundaria_descriptivo_k.csv").set_index(["m", "historial"])
        print("- Historial corregido (LightGBM L1): k necesario para 5 % de faltante en validación " + ", ".join(
            f"m={m} {need.loc[(m, 'original'), 'kAl5']:.2f} → {need.loc[(m, 'corregido'), 'kAl5']:.2f}" for m in shelfLives)
              + "; excedente al 5 % " + ", ".join(
            f"{pct(need.loc[(m, 'original'), 'excedenteAl5'])} → {pct(need.loc[(m, 'corregido'), 'excedenteAl5'])}" for m in shelfLives) + ".")
        print(f"  Prueba ciega ({congelado.etiquetaSecundaria}; descriptivo): k necesario " + ", ".join(
            f"m={m} {desc.loc[(m, 'original'), 'kAl5']:.2f} → {desc.loc[(m, 'corregido'), 'kAl5']:.2f}" for m in shelfLives) + ".")
    print("=" * 100)


# ----------------------------------------------------------------------------------------------------
# Ejecución
# ----------------------------------------------------------------------------------------------------
steps = {
    "datos": descargarDatos,
    "piloto": construirPiloto,
    "eda": explorarDatos,
    "variables": construirVariables,
    "modelos": entrenarYEvaluarModelos,
    "inventario": simularInventario,
    "seleccion": seleccionarYProbar,
    "historial": historialCorregido,
    "figuras": generarFiguras,
}


def main():
    parser = argparse.ArgumentParser(description="Del pronóstico de demanda a la decisión de pedido (FreshRetailNet-50K).")
    parser.add_argument("--paso", choices=list(steps), help="ejecuta solo este paso (usa la caché de los anteriores)")
    parser.add_argument("--desde", choices=list(steps), help="ejecuta desde este paso hasta el final")
    parser.add_argument("--recalcular", action="store_true", help="ignora la caché de data/interim/ en los pasos que se ejecuten")
    args = parser.parse_args()
    names = list(steps)
    if args.paso:
        selected = [args.paso]
    elif args.desde:
        selected = names[names.index(args.desde):]
    else:
        selected = names
    if "datos" not in selected and {"piloto", "eda", "historial"} & set(selected):
        selected = ["datos"] + selected  # los pasos que leen los parquet comprueban antes los datos
    for folder in (rawDir, interimDir, tablesDir, figuresDir):
        folder.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    totalStart = time.time()
    for i, name in enumerate(selected, start=1):
        start = time.time()
        print(f"\n[{i}/{len(selected)}] {steps[name].__name__}")
        steps[name](forzar=args.recalcular)
        print(f"  ({time.time() - start:.1f} s)")
    imprimirResumen()
    print(f"Tiempo total: {(time.time() - totalStart) / 60:.1f} min")


if __name__ == "__main__":
    main()
