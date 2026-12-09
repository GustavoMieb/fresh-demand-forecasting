"""Selecciones congeladas antes de abrir la prueba ciega (contenido vinculante, escrito en el código).

Las tres formas de elegir (por precisión, por cuantil y por decisión) se fijaron solo con los cuatro
cortes de validación y se guardaron en `reports/selecciones_congeladas.json` antes de abrir la semana
de prueba ciega (2024-06-26 a 2024-07-02). El protocolo de esa evaluación única está en
`reports/protocolo_prueba_final.md`. Ambos archivos son copias byte a byte de los originales; sus
SHA256 están abajo y `proyecto_final.py` los comprueba.

Aquí copiamos la parte vinculante del JSON: qué configuración eligió cada criterio, para cada vida
útil m y cada objetivo, y sus tasas en validación. El script reproduce las selecciones desde cero y
comprueba que coinciden con estas (y con el JSON, si está presente). Las claves C1, C1_ingenuo, C2 y
C3 son las del archivo congelado: C1 = por precisión, C1_ingenuo = mejor modelo tal cual (k = 1,
solo descriptivo), C2 = por cuantil, C3 = por decisión (nombres en `estilo.criterionLabels`).
"""

sha256Congelados = {
    "reports/protocolo_prueba_final.md": "9da191a38860e94e5fbfff4bd83f9305ba0189b622222472ae71c87523f03cb4",
    "reports/selecciones_congeladas.json": "84f1c2f0df93271723f77f53e214abf81675cbd857124db50eb843aca4c8cf24",
}

# Paso de pronóstico en validación (análisis principal, 82,084 celdas)
ganadorWape = ("lgbm_l1", "con_actividad")
ganadoresPinball = [("lgbm_q0.75", "con_actividad"), ("lgbm_q0.90", "con_actividad"), ("lgbm_q0.95", "con_actividad")]

# candidatoId -> (configuración, modelo, variante, k)
configuraciones = {
    218: ("LGBM-L1 (con act.) ×1.40", "lgbm_l1", "con_actividad", 1.40),
    198: ("LGBM-L1 (con act.) ×1.00", "lgbm_l1", "con_actividad", 1.00),
    227: ("LGBM-q0.90 (con act.)", "lgbm_q0.90", "con_actividad", 1.00),
    151: ("LGBM-L2 (con act.) ×1.34", "lgbm_l2", "con_actividad", 1.34),
}

# (m, objetivo) -> criterio -> candidatoId. Objetivo principal: excedente (caducidad + inventario final);
# sensibilidad: caducidad sola.
selecciones = {
    (1, "excedente"): {"C1": 218, "C1_ingenuo": 198, "C2": 227, "C3": 151},
    (1, "caducidad"): {"C1": 218, "C1_ingenuo": 198, "C2": 227, "C3": 151},
    (2, "excedente"): {"C1": 218, "C1_ingenuo": 198, "C2": 227, "C3": 151},
    (2, "caducidad"): {"C1": 218, "C1_ingenuo": 198, "C2": 227, "C3": 218},
    (3, "excedente"): {"C1": 218, "C1_ingenuo": 198, "C2": 227, "C3": 151},
    (3, "caducidad"): {"C1": 218, "C1_ingenuo": 198, "C2": 227, "C3": 218},
}
estado = {"C1": "cumple", "C1_ingenuo": "no cumple", "C2": "cumple", "C3": "cumple"}

# (m, candidatoId) -> tasas en validación: (faltante, caducidad, inventario final, excedente) / demanda
tasasValidacion = {
    (1, 218): (0.04950652448731168, 0.4218733327883266, 0.0, 0.4218733327883266),
    (1, 198): (0.16426547041208703, 0.14452747634138446, 0.0, 0.14452747634138446),
    (1, 227): (0.029877898264546336, 0.5154650774242943, 0.0, 0.5154650774242943),
    (1, 151): (0.0497376807934342, 0.4007094416947271, 0.0, 0.4007094416947271),
    (2, 218): (0.04934605219163831, 0.03827297323808737, 0.059826712320336914, 0.09809968555842427),
    (2, 198): (0.1644611026556364, 0.010323086695098772, 0.019782936710139993, 0.03010602340523877),
    (2, 227): (0.02948731015806075, 0.07197735810072942, 0.06768118735548888, 0.1396585454562183),
    (2, 151): (0.04919819744757956, 0.040508677794188354, 0.055857702884980286, 0.09636638067916864),
    (3, 218): (0.04998675698764576, 0.007240674828194297, 0.06295675209721102, 0.07019742692540532),
    (3, 198): (0.16417751706276104, 0.002225848889391087, 0.02087092654628943, 0.023096775435680516),
    (3, 227): (0.028847205691631843, 0.019752587429769517, 0.07427972270535864, 0.09403231013512815),
    (3, 151): (0.049164151733146394, 0.00950570131490028, 0.058966800938307355, 0.06847250225320764),
}
nombresTasas = ("tasaFaltante", "tasaCaducidad", "tasaInventarioFinal", "tasaExcedente")

# Mínimo y máximo semanal del faltante de cada selección en las 4 semanas de validación (solo descriptivo;
# campo sustitutoSemanaEval del JSON)
rangoSemanalFaltante = {
    (1, "C1"): (0.04332186996746407, 0.05339251561149593),
    (1, "C2"): (0.022795123095496507, 0.03541114787755505),
    (1, "C3"): (0.040839247085704626, 0.05460546799563568),
    (2, "C1"): (0.043098487608055625, 0.053285955354898676),
    (2, "C2"): (0.02248224059318316, 0.036119196296585665),
    (2, "C3"): (0.041131457116937005, 0.05495440278292445),
    (3, "C1"): (0.04299991568260012, 0.05508305939622139),
    (3, "C2"): (0.02134718272828243, 0.0372512760031144),
    (3, "C3"): (0.03989928107251771, 0.05609879968206557),
}

# Reglas de suficiencia de la prueba ciega, fijadas antes de abrirla
reglasAdecuacion = {"minSeriesConVentana": 200, "minDiasEvaluacion": 600, "maxSemiAnchoIC95Faltante": 0.015,
                    "replicasBootstrap": 1000, "semillaBootstrap": 42}


def seleccion(m, objetivo, criterio):
    """Diccionario con la selección congelada (como en el JSON) para una vida útil, objetivo y criterio."""
    cid = selecciones[(m, objetivo)][criterio]
    etiqueta, modelo, variante, k = configuraciones[cid]
    return {"candidatoId": cid, "configuracion": etiqueta, "modelo": modelo, "variante": variante, "k": k,
            "estado": estado[criterio], "validacion": dict(zip(nombresTasas, tasasValidacion[(m, cid)]))}


# ----------------------------------------------------------------------------------------------------
# Historial corregido por faltantes: configuraciones elegidas solo con validación y protocolo del análisis
# secundario posterior en la prueba ciega (que ya se había usado para la evaluación principal).
# ----------------------------------------------------------------------------------------------------
sha256CongeladosHistorial = {
    "reports/protocolo_prueba_secundaria.md": "eb21298178d080ad6f580aab91559f6b81f301ff8e7406844d4baf6cfcfb3cce",
    "reports/configuraciones_historial_corregido.json": "66c4127da91f4ab43bcf473e37af425209ccc8e3098de65e13a3d2c58ca9fd5b",
}
etiquetaSecundaria = "análisis secundario posterior: la prueba ciega ya se había usado"

# (m, forma de elegir) -> (configuración con historial corregido, modelo, k, faltante y excedente en validación)
configuracionesCorregidas = {
    (1, "por precisión"): ("LGBM-L1 (con act.) ×1.28", "lgbm_l1", 1.28, 0.0496148126423979, 0.4136905584808995),
    (1, "por cuantil"): ("LGBM-q0.90 (con act.)", "lgbm_q0.90", 1.0, 0.02073019976404105, 0.6749163410367308),
    (1, "por decisión"): ("LGBM-L1 (con act.) ×1.28", "lgbm_l1", 1.28, 0.0496148126423979, 0.4136905584808995),
    (2, "por precisión"): ("LGBM-L1 (con act.) ×1.32", "lgbm_l1", 1.32, 0.04732523880083861, 0.10519202090015199),
    (2, "por cuantil"): ("LGBM-q0.90 (con act.)", "lgbm_q0.90", 1.0, 0.02193302452636775, 0.2045673451408796),
    (2, "por decisión"): ("LGBM-L1 (con act.) ×1.32", "lgbm_l1", 1.32, 0.04732523880083861, 0.10519202090015199),
    (3, "por precisión"): ("LGBM-L1 (con act.) ×1.32", "lgbm_l1", 1.32, 0.049535797802170205, 0.07162935758274365),
    (3, "por cuantil"): ("LGBM-q0.90 (con act.)", "lgbm_q0.90", 1.0, 0.022593000467235, 0.13072326201197002),
    (3, "por decisión"): ("LGBM-L1 (con act.) ×1.32", "lgbm_l1", 1.32, 0.049535797802170205, 0.07162935758274365),
}
