"""Criterios de selección y regla operativa sobre resultados simulados (etapa 5).

Reutiliza el simulador de `simulacion.py` sin cambiar su comportamiento. Trabaja con
configuraciones candidatas (pronóstico guardado + factor multiplicativo k) y con sumas
por serie de los días de evaluación de las ventanas de cada vida útil:
  demanda (ventas observadas), noAtendido, caducidad e inventario final vigente.

Terminología: "caducidad" = unidades vencidas en los días evaluados; "inventario final
vigente" = existencias no vencidas al cierre de la ventana; "excedente conservador" =
caducidad + inventario final vigente. Todas las tasas se dividen entre la demanda.
"""

import numpy as np
import pandas as pd

import simulacion as sim

# Orden de sencillez fijado de antemano (menor = más sencillo / menos supuestos)
modelOrder = {"estacional_t-7": 0, "ridge": 1, "lgbm_l2": 2, "lgbm_l1": 3,
              "lgbm_q0.75": 4, "lgbm_q0.90": 4, "lgbm_q0.95": 4}
variantOrder = {"no_aplica": 0, "sin_actividad": 0, "con_actividad": 1}
sumNames = ["demanda", "noAtendido", "caducidad", "inventarioFinal", "diasEvaluacion"]
roundDigits = 12  # dos tasas que coinciden hasta 1e-12 se consideran empatadas


def candidateTable(pointKeys, quantileKeys, kGrid, quantileLevel):
    """Tabla de configuraciones candidatas con su orden de sencillez.

    Pronósticos puntuales x factor k de kGrid; pronósticos cuantílicos con k = 1.
    sencillez: rango entero según (variante sin actividad antes que con actividad; referencia <
    Ridge < L2 < L1 < cuantiles; cuantil menor antes; k más cercano a 1; k menor).
    """
    rows = []
    for modelo, variante in pointKeys:
        for k in kGrid:
            rows.append({"modelo": modelo, "variante": variante, "tipo": "puntual", "cuantil": np.nan, "k": float(k)})
    for modelo, variante in quantileKeys:
        rows.append({"modelo": modelo, "variante": variante, "tipo": "cuantil",
                     "cuantil": float(quantileLevel[modelo]), "k": 1.0})
    cand = pd.DataFrame(rows)
    order = np.lexsort((cand["k"].to_numpy(), np.abs(cand["k"].to_numpy() - 1.0).round(10),
                        cand["cuantil"].fillna(0).to_numpy(), cand["modelo"].map(modelOrder).to_numpy(),
                        cand["variante"].map(variantOrder).to_numpy()))
    rank = np.empty(len(cand), dtype=int)
    rank[order] = np.arange(len(cand))
    cand["sencillez"] = rank
    cand.insert(0, "candidatoId", np.arange(len(cand), dtype=int))
    return cand


def simulateCandidates(sales, forecasts, windows, shelfLife, candidates, nSeries):
    """Simula todas las candidatas en las mismas ventanas y devuelve sumas por serie.

    windows: DataFrame con serieIdx, inicio (índice de día) y longitud de las ventanas usadas.
    Devuelve (sums, check): sums es un arreglo (nCandidatas, nSeries, len(sumNames)); las series
    sin ventanas quedan en cero. check resume las comprobaciones de comparabilidad.
    """
    rows = windows["serieIdx"].to_numpy()
    starts = windows["inicio"].to_numpy()
    lengths = windows["longitud"].to_numpy()
    demandW, active = sim.windowMatrix(sales, rows, starts, lengths)
    offsets = np.arange(demandW.shape[1])[None, :]
    evalMask = active & (offsets >= shelfLife - 1)
    sums = np.zeros((len(candidates), nSeries, len(sumNames)))
    refDemand, maxGap = None, 0.0
    cache = {}
    for c in candidates.itertuples():
        key = (c.modelo, c.variante)
        if key not in cache:
            cache = {key: sim.windowMatrix(forecasts[key], rows, starts, lengths)[0]}
        out = sim.simulateWindows(demandW, c.k * cache[key], active, shelfLife)
        maxGap = max(maxGap, float(np.abs(sim.balanceGap(out)).max()))
        # Estado inicial común: inventario cero antes del primer pedido de cada ventana
        assert np.all(out["inventarioInicial"][:, 0] == 0.0), "El inventario inicial no es cero"
        ws = sim.windowSums(out, demandW, evalMask)
        assert np.allclose(ws["merma"], ws["mermaTotal"]), "Hubo caducidad durante el calentamiento"
        if refDemand is None:
            refDemand = ws["demanda"].copy()
        # Misma demanda (ventas observadas) en cada ventana para todas las candidatas
        assert np.array_equal(ws["demanda"], refDemand), "La demanda evaluada difiere entre candidatas"
        values = [ws["demanda"], ws["noAtendido"], ws["merma"], ws["inventarioFinalVentana"], ws["diasEvaluacion"]]
        for j, v in enumerate(values):
            sums[c.candidatoId, :, j] = np.bincount(rows, weights=v, minlength=nSeries)
    assert maxGap < 1e-9, "El balance de inventario no cuadra"
    check = {"ventanas": len(windows), "series": int(len(np.unique(rows))), "diasEvaluacion": int(evalMask.sum()),
             "demandaEvaluada": float(refDemand.sum()), "brechaBalanceMax": maxGap}
    return sums, check


def ratesFromSums(sums):
    """Tasas agregadas (cocientes de sumas) sobre el último eje de sumas en el orden de sumNames."""
    d = sums[..., 0]
    return {
        "tasaFaltante": sim.safeRatio(sums[..., 1], d),
        "tasaCaducidad": sim.safeRatio(sums[..., 2], d),
        "tasaInventarioFinal": sim.safeRatio(sums[..., 3], d),
        "tasaExcedente": sim.safeRatio(sums[..., 2] + sums[..., 3], d),
    }


def selectOperational(shortage, objective, caducity, simplicity, limit=0.05):
    """Regla operativa: mínimo objetivo sujeto a faltante <= limit.

    Desempates: menor faltante, menor caducidad, opción más sencilla. Si ninguna candidata
    cumple, elige la de menor faltante (desempates: menor caducidad, más sencilla) y la marca.
    Devuelve (posición elegida, cumple).
    """
    shortage = np.round(np.asarray(shortage, dtype="float64"), roundDigits)
    objective = np.round(np.asarray(objective, dtype="float64"), roundDigits)
    caducity = np.round(np.asarray(caducity, dtype="float64"), roundDigits)
    simplicity = np.asarray(simplicity)
    feasible = shortage <= limit
    if feasible.any():
        idx = np.nonzero(feasible)[0]
        order = np.lexsort((simplicity[idx], caducity[idx], shortage[idx], objective[idx]))
        return int(idx[order[0]]), True
    order = np.lexsort((simplicity, caducity, shortage))
    return int(order[0]), False


def selectMinimum(values, simplicity):
    """Posición con el menor valor (empates: opción más sencilla)."""
    values = np.round(np.asarray(values, dtype="float64"), roundDigits)
    return int(np.lexsort((np.asarray(simplicity), values))[0])


def perSeriesRates(seriesSums):
    """Tasas por serie (series con demanda evaluada > 0) a partir de sumas (nSeries, len(sumNames))."""
    keep = seriesSums[:, 0] > 0
    rates = ratesFromSums(seriesSums[keep])
    frame = pd.DataFrame(rates)
    frame["demanda"] = seriesSums[keep, 0]
    frame["serieIdx"] = np.nonzero(keep)[0]
    return frame


def weekWindows(stockFree, weekStart, weekLength, minLength):
    """Rachas sin faltante registrado completamente dentro de una semana [weekStart, weekStart + weekLength).

    Devuelve un DataFrame con serieIdx, inicio (índice de día absoluto) y longitud (>= minLength).
    """
    runs = sim.findWindows(stockFree[:, weekStart:weekStart + weekLength], minLength=minLength)
    return pd.DataFrame({"serieIdx": runs["fila"].to_numpy(), "inicio": runs["inicio"].to_numpy() + weekStart,
                         "longitud": runs["longitud"].to_numpy()})
