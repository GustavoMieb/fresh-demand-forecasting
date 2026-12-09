# Mini protocolo: análisis secundario del historial corregido en `eval` (etapa 7)

**Etiqueta obligatoria: análisis secundario posterior: `eval` ya se había usado en la etapa 5.**

Proyecto: selección de modelos de demanda y decisiones de reabastecimiento (FreshRetailNet-50K, piloto de 4,998 series).
Generado por `notebooks/07_historial_corregido.ipynb`. Configuraciones en `data/interim/07_configuraciones_corregidas.json`
(SHA256 al final). Este protocolo no reemplaza ni modifica `reports/protocolo_eval.md` (etapa 5), que sigue congelado.

**Estado de `eval`:** no se abrió en la etapa 7. Todas las configuraciones se eligieron solo con el periodo de validación
(2024-05-29 a 2024-06-25, cuatro cortes semanales). `eval` (2024-06-26 a 2024-07-02) ya se usó una vez en la etapa 5; este
análisis es **secundario y posterior**: sirve para describir si lo observado en validación se repite en esa semana, **no para
elegir nada**. No se reselecciona ningún modelo, *k* ni umbral con sus resultados.

## 1. Qué se compara

El historial corregido por faltantes (método de la propuesta, sección 3.1, inspirado en Wang et al., 2025; no es aporte
nuestro) frente al historial original, con las mismas tres formas de elegir de la etapa 5 restringidas a LightGBM-L1, L2 y
q0.90 con `activity_flag`. Configuraciones elegidas en validación (objetivo: mínimo excedente con faltante ≤ 5 %; tasas
agregadas en ventanas sin faltante registrado; IC 95 % bootstrap de las 4,998 series):

| *m* | Forma de elegir | Historial | Configuración | Faltante [IC 95 %] | Caducidad | Inventario final | Excedente [IC 95 %] | Estado |
|---|---|---|---|---|---|---|---|---|
| 1 | por precisión | corregido | LGBM-L1 (con act.) ×1.28 | 4.96 % [4.67 %, 5.28 %] | 41.37 % | 0.00 % | 41.37 % [40.41 %, 42.31 %] | cumple |
| 1 | por precisión | original | LGBM-L1 (con act.) ×1.40 | 4.95 % [4.66 %, 5.27 %] | 42.19 % | 0.00 % | 42.19 % [41.39 %, 42.97 %] | cumple |
| 1 | por cuantil | corregido | LGBM-q0.90 (con act.) | 2.07 % [1.95 %, 2.21 %] | 67.49 % | 0.00 % | 67.49 % [65.14 %, 69.86 %] | cumple |
| 1 | por cuantil | original | LGBM-q0.90 (con act.) | 2.99 % [2.86 %, 3.13 %] | 51.55 % | 0.00 % | 51.55 % [49.67 %, 53.41 %] | cumple |
| 1 | por decisión | corregido | LGBM-L1 (con act.) ×1.28 | 4.96 % [4.67 %, 5.28 %] | 41.37 % | 0.00 % | 41.37 % [40.41 %, 42.31 %] | cumple |
| 1 | por decisión | original | LGBM-L2 (con act.) ×1.34 | 4.97 % [4.72 %, 5.24 %] | 40.07 % | 0.00 % | 40.07 % [39.09 %, 41.06 %] | cumple |
| 2 | por precisión | corregido | LGBM-L1 (con act.) ×1.32 | 4.73 % [4.42 %, 5.05 %] | 4.47 % | 6.05 % | 10.52 % [10.05 %, 10.99 %] | cumple |
| 2 | por precisión | original | LGBM-L1 (con act.) ×1.40 | 4.93 % [4.61 %, 5.26 %] | 3.83 % | 5.98 % | 9.81 % [9.41 %, 10.22 %] | cumple |
| 2 | por cuantil | corregido | LGBM-q0.90 (con act.) | 2.19 % [2.05 %, 2.34 %] | 11.64 % | 8.82 % | 20.46 % [19.40 %, 21.55 %] | cumple |
| 2 | por cuantil | original | LGBM-q0.90 (con act.) | 2.95 % [2.81 %, 3.10 %] | 7.20 % | 6.77 % | 13.97 % [13.17 %, 14.77 %] | cumple |
| 2 | por decisión | corregido | LGBM-L1 (con act.) ×1.32 | 4.73 % [4.42 %, 5.05 %] | 4.47 % | 6.05 % | 10.52 % [10.05 %, 10.99 %] | cumple |
| 2 | por decisión | original | LGBM-L2 (con act.) ×1.34 | 4.92 % [4.64 %, 5.20 %] | 4.05 % | 5.59 % | 9.64 % [9.17 %, 10.09 %] | cumple |
| 3 | por precisión | corregido | LGBM-L1 (con act.) ×1.32 | 4.95 % [4.58 %, 5.32 %] | 0.91 % | 6.25 % | 7.16 % [6.80 %, 7.55 %] | cumple |
| 3 | por precisión | original | LGBM-L1 (con act.) ×1.40 | 5.00 % [4.65 %, 5.37 %] | 0.72 % | 6.30 % | 7.02 % [6.71 %, 7.35 %] | cumple |
| 3 | por cuantil | corregido | LGBM-q0.90 (con act.) | 2.26 % [2.09 %, 2.44 %] | 3.39 % | 9.68 % | 13.07 % [12.30 %, 13.80 %] | cumple |
| 3 | por cuantil | original | LGBM-q0.90 (con act.) | 2.88 % [2.71 %, 3.07 %] | 1.98 % | 7.43 % | 9.40 % [8.86 %, 9.97 %] | cumple |
| 3 | por decisión | corregido | LGBM-L1 (con act.) ×1.32 | 4.95 % [4.58 %, 5.32 %] | 0.91 % | 6.25 % | 7.16 % [6.80 %, 7.55 %] | cumple |
| 3 | por decisión | original | LGBM-L2 (con act.) ×1.34 | 4.92 % [4.62 %, 5.22 %] | 0.95 % | 5.90 % | 6.85 % [6.50 %, 7.20 %] | cumple |

Las configuraciones originales son exactamente las selecciones congeladas C1, C2 y C3 de la etapa 5 (por precisión, por
cuantil y por decisión) y ya se evaluaron en `eval` en la fase 5b; sus predicciones de `eval` están en
`data/interim/05b_predicciones_eval.parquet` y no se recalculan.

**Referencia "original" en `eval`:** las predicciones congeladas de la fase 5b, es decir, modelos reentrenados con la
validación interna de la etapa 3 (todos los días de la semana interna) y q0.90 reordenado junto con q0.75 y q0.95. El
**control** de la etapa 7 (historial original con la validación interna sin faltante) **no se reentrena** en `eval`, porque en
validación es prácticamente igual al original (ΔWAPE -0.0002 en L1 y -0.0017 en L2;
|Δ*k* al 5 %| ≤ 0.0025). LightGBM-L2 corregido no fue elegido en validación y **no se reentrena ni se evalúa** en `eval`.

## 2. Corrección del historial (reglas fijadas en la etapa 7, sin cambios)

- Perfil horario de la ventana 6–22 por serie, con los días sin faltante registrado y con venta en la ventana **de todo
  `train`** (2024-03-28 a 2024-06-25); perfil de `first_category_id` si la serie tiene menos de 7 días útiles.
- Día con faltante parcial: venta de las horas disponibles / proporción del perfil que representan + venta fuera de la
  ventana; si esa proporción es menor que 20%, respaldo.
- Respaldo (faltante en las 16 horas o proporción < 20%): media de los días sin faltante del mismo día de la semana
  en las 4 semanas previas; si no hay, de los días sin faltante de los 28 días previos; si no, escalamiento con multiplicador
  tope 5. Solo fechas ≤ *t* − 1.
- Nunca menor que la venta observada. Los días de `eval` se corrigen con sus propios datos horarios completos (conocidos al
  cierre de cada día) y con el perfil de `train`, **solo para formar los rezagos y medias de los días siguientes**.

## 3. Procedimiento en `eval` (una sola vez)

1. Comprobar el SHA256 de este documento (registrado en `PROJECT.md`) y de `07_configuraciones_corregidas.json` antes de
   abrir `eval`; comprobar también los SHA256 de los archivos congelados de la etapa 5.
2. Leer `train` y `eval` del piloto (variables diarias y listas horarias) y formar la rejilla contigua del 2024-03-28 al
   2024-07-02, como en la fase 5b. Regla de cobertura de la fase 5b (se espera cubrir las 4,998 series).
3. **Reentrenar una vez** con el historial corregido LGBM-L1, LGBM-q0.90 con
   actividad: filas = días objetivo del 2024-04-25 al 2024-06-25 (objetivo = demanda corregida); rejilla y parada temprana de
   `modelos.fitLgbm` evaluadas solo en los días **sin faltante** del 2024-06-19 al 2024-06-25 (venta observada), con los días
   con faltante de esa semana fuera del ajuste interno; reajuste con todas las filas (`correccion.fitLgbmCleanValidation`);
   LightGBM 4.6.0, semilla 42, `deterministic=True`, 4 hilos. q0.90 se entrena solo y no se reordena. No se reentrena
   ningún otro modelo (ni L2 corregido ni el control).
4. Predecir los 7 días de `eval` con el modelo fijo; variables hasta *t* − 1 sobre el historial corregido; recorte en 0.
   `activity_flag` de *t* se toma de `eval` (supuesto de conocimiento anticipado, como en la etapa 5). La venta observada y el
   faltante de *t* y posteriores solo se usan para métricas y ventanas.
5. **Calidad de pronóstico, solo con ventas observadas:** análisis principal (`stock_hour6_22_cnt == 0`) y complementario;
   MAE, RMSE, R², WAPE y sesgo de **L1 corregido**; pinball, cobertura y sesgo de **q0.90 corregido**; diferencias
   corregido − original frente a L1 y q0.90 originales (predicciones congeladas de la fase 5b), con IC 95 % bootstrap por
   series **pareado** (una misma matriz de réplicas para corregido y original; 1,000 réplicas, semilla 42, series con alguna
   celda en el análisis).
6. **Inventario:** las mismas ventanas de la fase 5b (rachas sin faltante registrado dentro de los 7 días de `eval`, longitud
   ≥ *m* + 2, inventario inicial cero, calentamiento *m* − 1), el simulador congelado y la demanda = ventas observadas. Se
   simulan las configuraciones corregidas de cada *m* (con su *k* de validación) y, para comparar, las originales con las
   predicciones congeladas de la fase 5b. **Antes de comparar**, se comprueba que la re-simulación de las originales reproduce
   `reports/tables/05b_inventario_tasas.csv` (diferencia < 1e-12); si no la reproduce, se detiene el análisis. Tasas de
   faltante, caducidad, inventario final y excedente, agregadas y por serie, con IC 95 % bootstrap (1,000 réplicas, semilla
   42, series con alguna ventana de *m*; una matriz de réplicas por *m* compartida por todas las configuraciones, es decir,
   réplicas **pareadas**), y diferencias corregido − original con la misma forma de elegir.
7. **Etiqueta del 5 %** (la misma de la fase 5b): "cumple con margen" si el límite superior del IC 95 % del faltante es ≤ 5 %;
   "incumple claramente" si el límite inferior es > 5 %; "indeterminado" si el intervalo contiene el 5 %. Es el único veredicto
   sobre la restricción.
8. **Adecuación** (reglas de la fase 5b): al menos 200 series con ventana, al menos 600 días de evaluación y semiancho
   del IC 95 % del faltante ≤ 1.5 % para cada configuración; si falla, el resultado de ese *m* es
   "insuficiente / no concluyente". Una diferencia se describe como "distinguible bajo el bootstrap por series" solo si su
   IC 95 % excluye el cero, y no se generaliza (el bootstrap ignora la variación entre fechas).

## 4. Paso descriptivo sobre el margen y qué se concluirá

**Paso descriptivo (descriptivo, no se usa para elegir nada).** En las mismas ventanas de `eval` de la fase 5b y para cada
*m*: curva *k* de L1 corregido y de L1 original (predicción base congelada de 5b) con la rejilla fina de la etapa 4
(0.80 y 0.90 a 1.50 cada 0.02); *k* necesario para 5 % de faltante por interpolación lineal en cada curva, **sin extrapolar** (si el 5 % cae
fuera de la curva, se informa como no disponible); Δ*k* = corregido − original con IC 95 % bootstrap **pareado** por series
(mismas réplicas del paso 6). También se informa, del mismo modo, el excedente necesario para 5 % en cada curva. Ninguna
configuración ni ningún *k* se cambia con este paso.

- **Sí:** si, en la semana de `eval` y en ventanas sin faltante registrado, las configuraciones corregidas elegidas en
  validación cumplen el 5 % y cómo se comparan con las originales en faltante y excedente (con IC). La conclusión sobre el
  **margen** (si en `eval` la corrección también baja el *k* necesario para 5 % y si cambia el excedente necesario) se apoya
  **solo** en el paso descriptivo anterior.
- **No:** no se elige ni se ajusta nada con `eval`; no se compara directamente con las cifras del artículo (otro subconjunto,
  horizonte y evaluación); no se generaliza más allá del piloto, de las ventanas sin faltante ni de los parámetros simulados;
  no hay conclusiones causales ni monetarias. La demanda corregida nunca se usa como verdad de referencia.

## 5. Integridad

- SHA256 de `data/interim/07_configuraciones_corregidas.json`: `66c4127da91f4ab43bcf473e37af425209ccc8e3098de65e13a3d2c58ca9fd5b`
- Los SHA256 de los archivos de entrada (incluido `src/correccion.py` y las predicciones de validación de la etapa 7) están en
  ese JSON.
- El SHA256 de este documento se imprime en `notebooks/07_historial_corregido.ipynb` (no puede incluirse en sí mismo).
