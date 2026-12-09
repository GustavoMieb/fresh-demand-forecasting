"""Simulador de reabastecimiento diario de un producto perecedero (etapa 4).

Trabaja con ventanas de días consecutivos (una fila por ventana, días alineados al
inicio de la ventana y rellenados al final). Todas las ventanas se simulan a la vez
con operaciones vectorizadas; el único bucle recorre los días (a lo sumo 28) y las
edades del inventario (a lo sumo la vida útil).

Orden de eventos de cada día t (supuesto operativo del escenario inicial):
1. Al cierre de t-1 se decide el pedido q_t = max(0, S_t - inventario utilizable),
   donde S_t es el nivel objetivo (pronóstico de la política para t) y el inventario
   utilizable es el que quedó al cierre de t-1 tras retirar lo caducado (todo él
   puede venderse en t).
2. El pedido llega antes de las ventas de t (tiempo de entrega cero) con vida útil
   completa de m días: puede venderse en t, t+1, ..., t+m-1.
3. Las ventas de t se atienden del inventario más antiguo primero (FIFO); la
   demanda no atendida se pierde (sin pedidos pendientes).
4. Al cierre de t caducan las unidades que cumplieron su vida útil (merma).

La demanda que recibe el simulador son ventas observadas en días sin faltante
registrado; la vida útil, el tiempo de entrega cero y la regla de pedido son
parámetros simulados (supuestos), no datos.
"""

import numpy as np
import pandas as pd


def findWindows(stockFree, minLength=1):
    """Rachas de días consecutivos con stockFree == True en cada fila (serie).

    Devuelve un DataFrame con fila (índice de serie), inicio (índice de día) y longitud.
    Una racha se corta en el primer día con faltante; nunca se unen días no consecutivos.
    """
    mask = np.asarray(stockFree, dtype=bool)
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    change = np.diff(padded, axis=1)
    startRow, startCol = np.nonzero(change == 1)
    endRow, endCol = np.nonzero(change == -1)
    if not (startRow == endRow).all():
        raise ValueError("Inicios y finales de racha no emparejados")
    runs = pd.DataFrame({"fila": startRow, "inicio": startCol, "longitud": endCol - startCol})
    return runs[runs["longitud"] >= minLength].reset_index(drop=True)


def windowMatrix(values, rows, starts, lengths, fill=0.0):
    """Extrae, para cada ventana, los valores de su serie desde su inicio (forma nVentanas x maxLongitud).

    Los días posteriores al final de la ventana se rellenan con `fill`.
    """
    maxLength = int(lengths.max())
    offsets = np.arange(maxLength)
    cols = starts[:, None] + offsets[None, :]
    active = offsets[None, :] < lengths[:, None]
    colsSafe = np.where(active, cols, 0)
    out = values[rows[:, None], colsSafe].astype("float64")
    out[~active] = fill
    return out, active


def simulateWindows(demand, target, active, shelfLife):
    """Simula la política de nivel objetivo con revisión diaria en todas las ventanas a la vez.

    demand, target: matrices (nVentanas, nDías) con la demanda (ventas observadas) y el
    nivel objetivo S_t de cada día; active: días que pertenecen a la ventana (los días
    activos de cada fila deben ser un prefijo). shelfLife: vida útil m >= 1 (días).
    El inventario inicial es cero.

    Devuelve un dict de matrices (nVentanas, nDías), con ceros en los días inactivos:
      pedido (= recibido), vendido, noAtendido, merma, inventarioFinalDia (al cierre, tras la merma),
      inventarioInicial (utilizable al inicio, antes de recibir);
    y el vector inventarioFinalVentana (inventario al cierre del último día de cada ventana).
    """
    if shelfLife < 1:
        raise ValueError("La vida útil debe ser al menos 1 día")
    demand = np.asarray(demand, dtype="float64")
    target = np.asarray(target, dtype="float64")
    if np.isnan(target[active]).any() or np.isnan(demand[active]).any():
        raise ValueError("Hay días activos sin pronóstico o sin demanda")
    nWindows, nDays = demand.shape
    # inventory[:, r] = unidades a las que les quedan r + 1 días de venta (r = 0 caduca hoy al cierre).
    inventory = np.zeros((nWindows, shelfLife), dtype="float64")
    names = ["pedido", "vendido", "noAtendido", "merma", "inventarioFinalDia", "inventarioInicial"]
    out = {k: np.zeros((nWindows, nDays), dtype="float64") for k in names}
    finalInventory = np.zeros(nWindows, dtype="float64")
    for t in range(nDays):
        isActive = active[:, t]
        onHand = inventory.sum(axis=1)
        order = np.where(isActive, np.maximum(target[:, t] - onHand, 0.0), 0.0)
        inventory[:, shelfLife - 1] += order
        remaining = np.where(isActive, demand[:, t], 0.0)
        sold = np.zeros(nWindows)
        for r in range(shelfLife):  # FIFO: primero lo más antiguo (menos vida restante)
            take = np.minimum(inventory[:, r], remaining)
            inventory[:, r] -= take
            remaining -= take
            sold += take
        expired = inventory[:, 0].copy()
        inventory[:, :-1] = inventory[:, 1:]
        inventory[:, -1] = 0.0
        endOfDay = inventory.sum(axis=1)
        out["pedido"][:, t] = order
        out["vendido"][:, t] = sold
        out["noAtendido"][:, t] = np.where(isActive, remaining, 0.0)
        out["merma"][:, t] = np.where(isActive, expired, 0.0)
        out["inventarioFinalDia"][:, t] = np.where(isActive, endOfDay, 0.0)
        out["inventarioInicial"][:, t] = np.where(isActive, onHand, 0.0)
        isLast = isActive & ((t == nDays - 1) | ~active[:, min(t + 1, nDays - 1)])
        finalInventory[isLast] = endOfDay[isLast]
    out["inventarioFinalVentana"] = finalInventory
    return out


def balanceGap(sim):
    """Brecha del balance de cada ventana: recibido - (vendido + merma + inventario final). Debe ser ~0."""
    return sim["pedido"].sum(axis=1) - (sim["vendido"].sum(axis=1) + sim["merma"].sum(axis=1)
                                        + sim["inventarioFinalVentana"])


def windowSums(sim, demand, evalMask, tol=1e-9):
    """Sumas por ventana sobre los días de evaluación (evalMask) y sobre toda la ventana."""
    def onEval(x):
        return np.where(evalMask, x, 0.0).sum(axis=1)
    return {
        "diasEvaluacion": evalMask.sum(axis=1),
        "demanda": onEval(demand),
        "vendido": onEval(sim["vendido"]),
        "noAtendido": onEval(sim["noAtendido"]),
        "merma": onEval(sim["merma"]),
        "recibido": onEval(sim["pedido"]),
        "inventarioFinalDia": onEval(sim["inventarioFinalDia"]),
        "diasConFaltante": (evalMask & (sim["noAtendido"] > tol)).sum(axis=1),
        "inventarioFinalVentana": sim["inventarioFinalVentana"],
        "recibidoTotal": sim["pedido"].sum(axis=1),
        "vendidoTotal": sim["vendido"].sum(axis=1),
        "mermaTotal": sim["merma"].sum(axis=1),
    }


def safeRatio(num, den):
    """num / den, con NaN cuando den == 0."""
    num = np.asarray(num, dtype="float64")
    den = np.asarray(den, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def rateMetrics(sums, finalAsWaste=False):
    """Métricas agregadas (micro) a partir de sumas (escalares o arreglos de sumas).

    tasaFaltante = sum noAtendido / sum demanda; tasaMerma = sum merma / sum demanda
    (con finalAsWaste, la merma incluye el inventario final de la ventana);
    mermaSobreRecibido = sum merma / sum recibidoTotal (todo lo recibido en la ventana, incluido el
    calentamiento, porque la merma de los días evaluados puede venir de pedidos del calentamiento);
    propDiasFaltante = días con demanda
    no atendida / días de evaluación; fillRate = 1 - tasaFaltante;
    inventarioRelativo = inventario medio al cierre / demanda media = sum inventarioFinalDia / sum demanda.
    """
    waste = sums["merma"] + (sums["inventarioFinalVentana"] if finalAsWaste else 0.0)
    shortage = safeRatio(sums["noAtendido"], sums["demanda"])
    return {
        "tasaFaltante": shortage,
        "tasaMerma": safeRatio(waste, sums["demanda"]),
        "mermaSobreRecibido": safeRatio(waste, sums["recibidoTotal"]),
        "propDiasFaltante": safeRatio(sums["diasConFaltante"], sums["diasEvaluacion"]),
        "fillRate": 1.0 - shortage,
        "inventarioRelativo": safeRatio(sums["inventarioFinalDia"], sums["demanda"]),
    }


def bootstrapCounts(nSeries, nReplicates, seed):
    """Matriz (nReplicates, nSeries) con cuántas veces entra cada serie en cada réplica (remuestreo con reposición)."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((nReplicates, nSeries), dtype="float32")
    for b in range(nReplicates):
        counts[b] = np.bincount(rng.integers(0, nSeries, nSeries), minlength=nSeries)
    return counts
