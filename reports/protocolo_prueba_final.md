# Protocolo congelado para la evaluación final en `eval` (fase 5b)

Proyecto: selección de modelos de demanda y decisiones de reabastecimiento (FreshRetailNet-50K, piloto de 4,998 series).
Generado por `notebooks/05a_protocolo_seleccion.ipynb` el 2026-11-01T22:26:53Z (UTC). Selecciones congeladas en
`data/interim/05_selecciones_congeladas.json` (su SHA256 está al final de este documento).

**Estado de `eval`:** cerrado. Nada de este protocolo se calculó con datos de `eval` (2024-06-26 a 2024-07-02). Todas las
selecciones usan solo el periodo de validación (2024-05-29 a 2024-06-25, cuatro cortes semanales) y las predicciones y
ventanas guardadas en las etapas 3 y 4.

## 1. Criterio operativo

- **Objetivo experimental supuesto** (no es un requisito observado del negocio): minimizar el **excedente conservador**
  = (caducidad + inventario final vigente) / demanda, **sujeto a** faltante = demanda no atendida / demanda ≤ 5 %.
- **Caducidad**: unidades vencidas en los días evaluados. **Inventario final vigente**: existencias no vencidas al cerrar la
  ventana. **Excedente conservador**: su suma. Las tres se reportan por separado; la suma no es "merma por caducidad".
- **Demanda** de la simulación = **ventas observadas** en días sin faltante registrado (no demanda estimada).
- **Vida útil** *m* ∈ {1, 2, 3} días (parámetro simulado): un escenario y una selección por valor de *m*.
- **Tasas agregadas** (cocientes de sumas sobre todos los días de evaluación de todas las ventanas de cada *m*), fijadas de
  antemano para seleccionar. Ponderan cada serie por su volumen de ventas normalizado; las tasas por serie se reportan aparte.

## 2. Candidatas (230)

- Pronósticos puntuales: referencia t−7 (sin variantes), Ridge, LightGBM-L2 y LightGBM-L1, cada modelo sin y con
  `activity_flag` (7 pronósticos), multiplicados por un factor *k* de la rejilla fina de la etapa 4: 0.80 y 0.90 a 1.50 cada
  0.02 (32 valores). Nivel objetivo *S<sub>t</sub>* = *k* · ŷ<sub>t</sub>.
- Pronósticos cuantílicos: LightGBM q0.75, q0.90 y q0.95, sin y con `activity_flag`, con *k* = 1 (6 candidatas).
- Pronósticos: `prediccionFinal` de la etapa 3 (recortada en 0; cuantiles reordenados en cada celda).

## 3. Criterios de selección (por *m*, solo con validación)

- **C1 (WAPE).** Entre los 7 pronósticos puntuales, el de menor WAPE agregado en el análisis principal de validación (82,084
  celdas sin faltante registrado, 4 cortes). Para ese modelo, *k* se elige con la regla operativa en la simulación de validación.
  También se informa, como uso ingenuo descriptivo, el mismo modelo con *k* = 1 (no es una selección).
  WAPE: Referencia t−7 0.4139, Ridge (sin act.) 0.3137, Ridge (con act.) 0.3122, LGBM-L2 (sin act.) 0.3139, LGBM-L2 (con act.) 0.3098, LGBM-L1 (sin act.) 0.3081, LGBM-L1 (con act.) 0.3046. **Ganador: LGBM-L1 (con act.).**
- **C2 (pinball).** Las pérdidas pinball de niveles distintos estiman objetivos distintos y no se comparan entre sí. Para cada
  nivel τ se elige la variante con menor pinball en τ (análisis principal); entre los tres ganadores se elige el nivel con la regla
  operativa en la simulación de validación (*k* = 1). Pinball: LGBM-q0.75 (sin act.) 0.1408, LGBM-q0.75 (con act.) 0.1388, LGBM-q0.90 (sin act.) 0.0862, LGBM-q0.90 (con act.) 0.0842, LGBM-q0.95 (sin act.) 0.0546, LGBM-q0.95 (con act.) 0.0531. **Ganadores: LGBM-q0.75 (con act.), LGBM-q0.90 (con act.), LGBM-q0.95 (con act.).**
- **C3 (resultado simulado).** Entre las 230 candidatas, la de menor objetivo sujeto a faltante ≤ 5 % en la simulación de validación.

**Desempates (fijados de antemano):** menor faltante; después menor caducidad; después la opción más sencilla (sin actividad
antes que con actividad; referencia < Ridge < L2 < L1 < cuantílicos; cuantil menor; *k* más cercano a 1; *k* menor). Dos tasas
iguales hasta 12 decimales se consideran empatadas.

**Sin candidata factible:** si ninguna candidata de un criterio cumple el 5 %, se elige la de menor faltante (desempates: menor
caducidad, más sencilla) y se marca como "no cumple".

**Sensibilidad al tratamiento terminal:** las tres selecciones se repiten con la caducidad sola como objetivo (misma restricción).

## 4. Simulación (igual que la etapa 4)

Ventanas = rachas de días consecutivos con `stock_hour6_22_cnt == 0`; pedido recibido antes de las ventas (tiempo de entrega
cero); FIFO; la demanda no atendida se pierde; caducidad al cierre del último día de vida útil; regla
*q<sub>t</sub>* = max(0, *S<sub>t</sub>* − inventario utilizable); inventario inicial cero; calentamiento de *m* − 1 días fuera de
las métricas; longitud mínima *m* + 2 días; el inventario que queda al cierre de la ventana es el inventario final vigente. Dentro
de cada *m* todas las candidatas usan las mismas ventanas, la misma demanda y el mismo estado inicial (comprobado).
Validación: 10,922 / 7,602 / 5,392 ventanas, 4,643 /
4,204 / 3,566 series y 61,722 / 44,160 /
32,138 días de evaluación para *m* = 1 / 2 / 3.

## 5. Selecciones congeladas (validación)

Objetivo principal (excedente conservador):

| *m* | Criterio | Configuración | Faltante | Caducidad | Inventario final vigente | Excedente conservador | Estado |
|---|---|---|---|---|---|---|---|
| 1 | C1 | LGBM-L1 (con act.) ×1.40 | 4.95 % | 42.19 % | 0.00 % | 42.19 % | cumple |
| 1 | C1 con k = 1 (descriptivo) | LGBM-L1 (con act.) ×1.00 | 16.43 % | 14.45 % | 0.00 % | 14.45 % | no cumple |
| 1 | C2 | LGBM-q0.90 (con act.) | 2.99 % | 51.55 % | 0.00 % | 51.55 % | cumple |
| 1 | C3 | LGBM-L2 (con act.) ×1.34 | 4.97 % | 40.07 % | 0.00 % | 40.07 % | cumple |
| 2 | C1 | LGBM-L1 (con act.) ×1.40 | 4.93 % | 3.83 % | 5.98 % | 9.81 % | cumple |
| 2 | C1 con k = 1 (descriptivo) | LGBM-L1 (con act.) ×1.00 | 16.45 % | 1.03 % | 1.98 % | 3.01 % | no cumple |
| 2 | C2 | LGBM-q0.90 (con act.) | 2.95 % | 7.20 % | 6.77 % | 13.97 % | cumple |
| 2 | C3 | LGBM-L2 (con act.) ×1.34 | 4.92 % | 4.05 % | 5.59 % | 9.64 % | cumple |
| 3 | C1 | LGBM-L1 (con act.) ×1.40 | 5.00 % | 0.72 % | 6.30 % | 7.02 % | cumple |
| 3 | C1 con k = 1 (descriptivo) | LGBM-L1 (con act.) ×1.00 | 16.42 % | 0.22 % | 2.09 % | 2.31 % | no cumple |
| 3 | C2 | LGBM-q0.90 (con act.) | 2.88 % | 1.98 % | 7.43 % | 9.40 % | cumple |
| 3 | C3 | LGBM-L2 (con act.) ×1.34 | 4.92 % | 0.95 % | 5.90 % | 6.85 % | cumple |

Sensibilidad (caducidad sola como objetivo):

| *m* | Criterio | Configuración | Faltante | Caducidad | Inventario final vigente | Excedente conservador | Estado |
|---|---|---|---|---|---|---|---|
| 1 | C1 | LGBM-L1 (con act.) ×1.40 | 4.95 % | 42.19 % | 0.00 % | 42.19 % | cumple |
| 1 | C1 con k = 1 (descriptivo) | LGBM-L1 (con act.) ×1.00 | 16.43 % | 14.45 % | 0.00 % | 14.45 % | no cumple |
| 1 | C2 | LGBM-q0.90 (con act.) | 2.99 % | 51.55 % | 0.00 % | 51.55 % | cumple |
| 1 | C3 | LGBM-L2 (con act.) ×1.34 | 4.97 % | 40.07 % | 0.00 % | 40.07 % | cumple |
| 2 | C1 | LGBM-L1 (con act.) ×1.40 | 4.93 % | 3.83 % | 5.98 % | 9.81 % | cumple |
| 2 | C1 con k = 1 (descriptivo) | LGBM-L1 (con act.) ×1.00 | 16.45 % | 1.03 % | 1.98 % | 3.01 % | no cumple |
| 2 | C2 | LGBM-q0.90 (con act.) | 2.95 % | 7.20 % | 6.77 % | 13.97 % | cumple |
| 2 | C3 | LGBM-L1 (con act.) ×1.40 | 4.93 % | 3.83 % | 5.98 % | 9.81 % | cumple |
| 3 | C1 | LGBM-L1 (con act.) ×1.40 | 5.00 % | 0.72 % | 6.30 % | 7.02 % | cumple |
| 3 | C1 con k = 1 (descriptivo) | LGBM-L1 (con act.) ×1.00 | 16.42 % | 0.22 % | 2.09 % | 2.31 % | no cumple |
| 3 | C2 | LGBM-q0.90 (con act.) | 2.88 % | 1.98 % | 7.43 % | 9.40 % | cumple |
| 3 | C3 | LGBM-L1 (con act.) ×1.40 | 5.00 % | 0.72 % | 6.30 % | 7.02 % | cumple |

¿Cambian las selecciones con la caducidad sola?

- *m* = 1, C1: con excedente, LGBM-L1 (con act.) ×1.40; con caducidad sola, LGBM-L1 (con act.) ×1.40 (no cambia).
- *m* = 1, C2: con excedente, LGBM-q0.90 (con act.); con caducidad sola, LGBM-q0.90 (con act.) (no cambia).
- *m* = 1, C3: con excedente, LGBM-L2 (con act.) ×1.34; con caducidad sola, LGBM-L2 (con act.) ×1.34 (no cambia).
- *m* = 2, C1: con excedente, LGBM-L1 (con act.) ×1.40; con caducidad sola, LGBM-L1 (con act.) ×1.40 (no cambia).
- *m* = 2, C2: con excedente, LGBM-q0.90 (con act.); con caducidad sola, LGBM-q0.90 (con act.) (no cambia).
- *m* = 2, C3: con excedente, LGBM-L2 (con act.) ×1.34; con caducidad sola, LGBM-L1 (con act.) ×1.40 (cambia).
- *m* = 3, C1: con excedente, LGBM-L1 (con act.) ×1.40; con caducidad sola, LGBM-L1 (con act.) ×1.40 (no cambia).
- *m* = 3, C2: con excedente, LGBM-q0.90 (con act.); con caducidad sola, LGBM-q0.90 (con act.) (no cambia).
- *m* = 3, C3: con excedente, LGBM-L2 (con act.) ×1.34; con caducidad sola, LGBM-L1 (con act.) ×1.40 (cambia).

Cuando la selección cambia, la conclusión sobre C3 frente a C1 depende del tratamiento terminal (inventario final vigente
contado o no como excedente). En validación, la ventaja de C3 sobre los otros criterios es optimista por construcción: C3 elige
entre un conjunto que contiene las candidatas de C1 y C2, con los mismos datos con los que se mide.

## 6. Procedimiento en `eval` (fase 5b, una sola vez)

1. Comprobar los SHA256 de este documento y del JSON antes de abrir `eval`. No modificar ninguna selección.
2. Leer `train` y `eval` del piloto (mismas columnas que la etapa 3) y formar matrices contiguas del 2024-03-28 al 2024-07-02.
   Las variables del día *t* usan datos hasta *t* − 1, de modo que en `eval` pueden usar ventas y faltantes observados de días
   anteriores de `eval`, igual que en los cortes de validación. `activity_flag` del día *t* de `eval` se toma del propio archivo
   de `eval` (supuesto de conocimiento anticipado de la actividad planificada, igual que en validación). La venta observada y
   `stock_hour6_22_cnt` del día *t* y posteriores se usan solo para calcular métricas y definir ventanas, nunca como variables
   del pronóstico de *t*. Regla de cobertura: una serie sin filas en `eval` o con alguna variable indefinida en un día de `eval`
   se excluye por igual para todos los métodos y se cuenta en el informe (no esperamos ninguna: la auditoría de la etapa 1
   registró que `eval` contiene las mismas series sin huecos, y la historia previa supera los 28 días que exigen las variables).
3. **Reentrenar una vez** los modelos necesarios (LGBM-L1 (con act.), LGBM-L2 (con act.), LGBM-q0.75 (con act.), LGBM-q0.90 (con act.), LGBM-q0.95 (con act.)) con todos los días objetivo de `train` que tienen 28 días de
   historia (2024-04-25 a 2024-06-25): hiperparámetros elegidos con los últimos 7 días (2024-06-19 a 2024-06-25) como validación
   interna (la misma rejilla de la etapa 3: 6 configuraciones de LightGBM con parada temprana de 50 rondas, máximo 2,000), reajuste con
   todos los días y el mejor número de árboles; semilla 42, `deterministic=True`, lightgbm 4.6.0. Se reentrenan los tres
   cuantiles de la variante porque se reordenan en cada celda; cada cuantil se ajusta por separado, con su propia validación
   interna con pérdida pinball, como en la etapa 3. La referencia t−7 no se entrena.
4. Predecir los 7 días de `eval` con el modelo fijo; recortar en 0; reordenar los cuantiles.
5. **Calidad de pronóstico** (solo configuraciones congeladas y la referencia): análisis principal (`stock_hour6_22_cnt == 0`) y
   complementario (todas las celdas de `eval`); WAPE, MAE y sesgo de los pronósticos puntuales (del pronóstico base ŷ; el factor
   *k* solo afecta al inventario); pinball y cobertura de los cuantiles congelados. IC 95 % percentil con 1,000 réplicas bootstrap (semilla 42), cuya unidad de
   remuestreo son las series del piloto con al menos una celda en el análisis correspondiente (principal o complementario).
6. **Inventario**, por *m*: ventanas = rachas de días consecutivos sin faltante registrado **dentro de los 7 días de `eval`**,
   con longitud ≥ *m* + 2, inventario inicial cero y calentamiento de *m* − 1 días (cada ventana aporta como máximo
   7 − (*m* − 1) días de evaluación). Se simulan C1, C2, C3 (y C1 con *k* = 1 como referencia descriptiva) con las mismas
   reglas. Se reportan caducidad, inventario final vigente y excedente conservador por separado, tasas agregadas y por serie,
   e IC 95 % bootstrap por series (1,000 réplicas, semilla 42, remuestreando las
   series con al menos una ventana de *m*) de las tasas y de las diferencias C3 − C1 y C3 − C2.
   **Sensibilidad al tratamiento terminal:** la comparación C3 − C1 se informa también con la caducidad sola como medida. Con
   *m* = 2, 3 la selección C3 con caducidad sola es la misma configuración que C1 y con
   *m* = 1 coincide con la C3 principal, así que no se simula ninguna configuración adicional;
   donde C3 con caducidad sola coincide con C1, su diferencia es cero por definición, y se informan por separado las diferencias
   de caducidad y de inventario final vigente entre la C3 principal y C1.
7. Los resultados de inventario corresponden solo a ventanas sin faltante registrado de la semana de `eval`.

## 7. Reglas de adecuación (fijadas antes de abrir `eval`)

Para cada *m*, la comparación operativa en `eval` se considera **adecuada** solo si se cumplen las tres condiciones:

1. al menos 200 series con alguna ventana evaluable;
2. al menos 600 días de evaluación;
3. semiancho del IC 95 % bootstrap de la tasa de faltante ≤ 1.5 puntos porcentuales
   para cada configuración congelada (C1, C2 y C3).

Si alguna falla, la comparación de inventario de ese *m* se reporta como **insuficiente / no concluyente**: se muestran las
cifras, pero no se extrae ninguna conclusión sobre los criterios. Una diferencia entre criterios se describe como **distinguible bajo el
bootstrap por series** solo si su IC 95 % excluye el cero; en otro caso se informa como no distinguible de cero. Ese bootstrap
ignora la variación entre fechas, que en validación fue mayor que el semiancho del IC de una semana (tabla siguiente); por eso
una diferencia distinguible en `eval` describe solo esa semana y esas series y no se generaliza.

**Cumplimiento del 5 % en `eval`**, con su IC 95 %: "cumple con margen" si el límite superior es ≤ 5 %; "incumple
claramente" si el límite inferior es > 5 %; "indeterminado" si el intervalo contiene el 5 % (se informa la estimación puntual). **Esta etiqueta es el único
veredicto sobre la restricción del 5 %.**

**Las selecciones no se reajustan con los resultados de `eval` bajo ningún resultado.**

### Número esperado de ventanas (sustituto sin datos de `eval`)

Con las cuatro semanas de validación (miércoles a martes, como `eval`) y solo rachas completamente dentro de cada semana:

| *m* | Ventanas | Series | Días de evaluación | Semiancho máx. del IC 95 % del faltante |
|---|---|---|---|---|
| 1 | 2,865–3,418 | 2,777–3,333 | 12,682–15,962 | 0.50 % |
| 2 | 1,713–2,371 | 1,713–2,371 | 7,513–10,450 | 0.58 % |
| 3 | 1,096–1,604 | 1,096–1,604 | 4,566–6,545 | 0.74 % |

Variación del faltante semanal de las selecciones congeladas en esas cuatro semanas:

| *m* | Criterio | Configuración | Faltante en validación (28 días) | Mínimo – máximo semanal | Semanas con faltante > 5 % |
|---|---|---|---|---|---|
| 1 | C1 | LGBM-L1 (con act.) ×1.40 | 4.95 % | 4.33 % – 5.34 % | 1 de 4 |
| 1 | C2 | LGBM-q0.90 (con act.) | 2.99 % | 2.28 % – 3.54 % | 0 de 4 |
| 1 | C3 | LGBM-L2 (con act.) ×1.34 | 4.97 % | 4.08 % – 5.46 % | 2 de 4 |
| 2 | C1 | LGBM-L1 (con act.) ×1.40 | 4.93 % | 4.31 % – 5.33 % | 2 de 4 |
| 2 | C2 | LGBM-q0.90 (con act.) | 2.95 % | 2.25 % – 3.61 % | 0 de 4 |
| 2 | C3 | LGBM-L2 (con act.) ×1.34 | 4.92 % | 4.11 % – 5.50 % | 1 de 4 |
| 3 | C1 | LGBM-L1 (con act.) ×1.40 | 5.00 % | 4.30 % – 5.51 % | 2 de 4 |
| 3 | C2 | LGBM-q0.90 (con act.) | 2.88 % | 2.13 % – 3.73 % | 0 de 4 |
| 3 | C3 | LGBM-L2 (con act.) ×1.34 | 4.92 % | 3.99 % – 5.61 % | 2 de 4 |

El faltante semanal varía entre semanas más que lo que indica el IC bootstrap por series de una sola semana (amplitud entre la
semana más baja y la más alta de 1.0 a 1.6 puntos para C1 y C3, frente a semianchos de
0.32 a 0.74 puntos), porque el bootstrap no recoge la variación entre fechas. De forma solo descriptiva, se indicará si el faltante puntual
de `eval` de cada configuración cae dentro de su rango semanal de validación [mínimo, máximo] de esta tabla (*m* = 1, C1: [4.33 %, 5.34 %]; *m* = 1, C2: [2.28 %, 3.54 %]; *m* = 1, C3: [4.08 %, 5.46 %]; *m* = 2, C1: [4.31 %, 5.33 %]; *m* = 2, C2: [2.25 %, 3.61 %]; *m* = 2, C3: [4.11 %, 5.50 %]; *m* = 3, C1: [4.30 %, 5.51 %]; *m* = 3, C2: [2.13 %, 3.73 %]; *m* = 3, C3: [3.99 %, 5.61 %]);
esa indicación no cambia la etiqueta de cumplimiento.

## 8. Qué se concluirá y qué no

- **Sí:** si, en la semana de `eval` y en ventanas sin faltante registrado, las configuraciones elegidas por cada criterio cumplen
  el 5 % y cómo se comparan en caducidad, inventario final vigente y excedente conservador (con IC); si la ventaja de C3
  observada en validación se mantiene, se invierte o no se distingue de cero; la calidad de pronóstico de los modelos congelados.
- **No:** no se elegirá otra configuración a partir de `eval`; no se generalizará más allá del piloto, de las ventanas sin
  faltante registrado ni de los parámetros simulados; no se harán afirmaciones causales ni monetarias (no hay costos); una
  semana no basta para afirmar que un criterio sea mejor en general.

## 9. Integridad

- Semillas: piloto 42; LightGBM 42; bootstrap 42.
- SHA256 de `data/interim/05_selecciones_congeladas.json`: `84f1c2f0df93271723f77f53e214abf81675cbd857124db50eb843aca4c8cf24`
- SHA256 del contenido del JSON sin la fecha de congelamiento: `e7d44defd0804ae58932e856f3662f45ed148ebf91f00f24fb7a99ed721f8fc9`
- El SHA256 de este documento se imprime en el notebook `05a_protocolo_seleccion.ipynb` (no puede incluirse en sí mismo).
