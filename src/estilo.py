"""Colores y nombres comunes para todas las figuras del proyecto (etapas 6 en adelante).

Un mismo modelo o criterio tiene siempre el mismo color y el mismo nombre en notebooks,
script, informe, presentación y demostración. Los colores de Ridge, LightGBM-L2, LightGBM-L1 y
la referencia son los de la etapa 3; los de los criterios, los de la etapa 5.
"""

import matplotlib.pyplot as plt

# Modelos (clave interna -> color)
modelColors = {
    "estacional_t-7": "#8a8a8a",   # referencia: gris, siempre atenuada
    "ols": "#7fb3e6",              # lineal sin penalización: azul claro (familia lineal)
    "ridge": "#2a78d6",            # lineal con penalización: azul
    "rf": "#8c6bb1",               # Random Forest: violeta
    "lgbm_l2": "#1a9e5f",          # LightGBM pérdida cuadrática: verde
    "lgbm_l1": "#eb6834",          # LightGBM pérdida absoluta: naranja (el "mejor por precisión")
    "lgbm_q0.75": "#f2b134",
    "lgbm_q0.90": "#b8860b",
    "lgbm_q0.95": "#7a5a00",
}
modelLabels = {
    "estacional_t-7": "Referencia (t−7)",
    "ols": "Regresión lineal (OLS)",
    "ridge": "Ridge",
    "rf": "Random Forest",
    "lgbm_l2": "LightGBM (L2)",
    "lgbm_l1": "LightGBM (L1)",
    "lgbm_q0.75": "LightGBM q0.75",
    "lgbm_q0.90": "LightGBM q0.90",
    "lgbm_q0.95": "LightGBM q0.95",
}

# Criterios de selección (nombres humanos; C1/C2/C3 solo como clave interna del laboratorio)
criterionColors = {"C1": "#111111", "C1_ingenuo": "#8a8a8a", "C2": "#7b3fb0", "C3": "#c0392b"}
criterionLabels = {
    "C1": "Por precisión",
    "C1_ingenuo": "Mejor modelo tal cual (k = 1)",
    "C2": "Por cuantil",
    "C3": "Por decisión",
}

# Conceptos de inventario
conceptColors = {
    "faltante": "#c0392b",        # demanda no atendida
    "excedente": "#2a78d6",       # caducidad + inventario final
    "caducidad": "#1f4e79",
    "inventarioFinal": "#9cc3e6",
    "objetivo": "#555555",        # línea del 5 %
    "faltanteSombreado": "#f3d9cc",  # horas o días con faltante registrado
    "venta": "#333333",           # venta observada
    "actividad": "#d4a017",       # actividad promocional (activity_flag)
    "finDeSemana": "#6a9fb5",
    "usada": "#2f6f4f",           # variable usada en los modelos
    "noUsada": "#b0b0b0",         # variable no usada
    "atipico": "#138d75",
}


def applyStyle():
    """Estilo base de matplotlib para todas las figuras."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "legend.frameon": False, "font.size": 9.5,
    })
