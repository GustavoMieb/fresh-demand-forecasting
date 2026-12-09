"""Genera la demostración interactiva reports/demo/index.html (un solo archivo, sin internet ni servidor).

La página solo muestra resultados ya calculados por proyecto_final.py:
  * Panel «El margen» (exploración, VALIDACIÓN 2024-05-29 a 06-25): control deslizante del margen k sobre la
    frontera faltante–excedente de los cinco modelos con actividad y la referencia
    (inventario_frontera_rejilla_fina.csv), con las tres selecciones congeladas (seleccion_selecciones.csv).
  * Panel «Prueba ciega» (2024-06-26 a 07-02): los tres criterios con su IC 95 % y su etiqueta del 5 %
    (prueba_cumplimiento_5pct.csv, prueba_inventario_tasas.csv). Sin controles: la prueba ciega no se explora.

Los datos se incrustan como JSON; colores y nombres vienen de src/estilo.py. Antes de escribir la página se
comprueba que la rejilla coincide con las selecciones congeladas de validación.

Uso, desde la raíz de la entrega:
    python reports/demo/generar_demo.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.estilo import conceptColors, criterionColors, criterionLabels, modelColors, modelLabels  # noqa: E402

TABLES = ROOT / "reports" / "tables"
OUT = Path(__file__).resolve().parent / "index.html"

MODELS = ["lgbm_l1", "lgbm_l2", "rf", "ridge", "ols", "estacional_t-7"]   # orden de los botones
CRITERIA = ["Mejor modelo tal cual (k = 1)", "Por precisión", "Por cuantil", "Por decisión"]
# Clave corta de cada criterio en la página (las claves internas del laboratorio no se muestran ni se incrustan)
PAGE_KEYS = {"C1_ingenuo": "talCual", "C1": "precision", "C2": "cuantil", "C3": "decision"}
CRITERION_KEYS = {label: PAGE_KEYS[key] for key, label in criterionLabels.items()}
CRITERION_COLORS = {PAGE_KEYS[key]: color for key, color in criterionColors.items()}


def configurationName(modelo, k):
    """Nombre legible de una configuración (mismos nombres que src/estilo.py)."""
    label = modelLabels[modelo] + ("" if modelo == "estacional_t-7" else ", con actividad")
    return label if modelo.startswith("lgbm_q") else f"{label} × {k:.2f}"


def loadGrid():
    grid = pd.read_csv(TABLES / "inventario_frontera_rejilla_fina.csv")
    grid = grid[grid.variante.isin(["con_actividad", "no_aplica"]) & grid.modelo.isin(MODELS)]
    # tasaMerma = caducidad; tasaMermaConservadora = excedente (caducidad + inventario final vigente)
    grid = grid.assign(caducidad=grid.tasaMerma, excedente=grid.tasaMermaConservadora,
                       inventarioFinal=grid.tasaMermaConservadora - grid.tasaMerma)
    kValues = sorted(grid.k.unique())
    curves = {}
    for m in (1, 2, 3):
        curves[m] = {}
        for modelo in MODELS:
            rows = grid[(grid.m == m) & (grid.modelo == modelo)].sort_values("k")
            assert list(rows.k) == kValues, (m, modelo)
            curves[m][modelo] = {col: [round(float(v), 6) for v in rows[col]]
                                 for col in ["tasaFaltante", "caducidad", "inventarioFinal", "excedente"]}
    return kValues, curves, grid


def loadValidationSelections(grid):
    sel = pd.read_csv(TABLES / "seleccion_selecciones.csv")
    sel = sel[sel.objetivo == "excedente"]
    out = {}
    for m in (1, 2, 3):
        out[m] = []
        for criterio in CRITERIA:
            row = sel[(sel.m == m) & (sel.criterio == criterio)].iloc[0]
            # Comprobación: las selecciones puntuales están en la rejilla con las mismas tasas
            if not row.modelo.startswith("lgbm_q"):
                g = grid[(grid.m == m) & (grid.modelo == row.modelo) & np.isclose(grid.k, row.k)].iloc[0]
                assert np.isclose(g.tasaFaltante, row.tasaFaltante) and np.isclose(g.excedente, row.tasaExcedente)
                assert np.isclose(g.caducidad, row.tasaCaducidad)
            out[m].append({"criterio": criterio, "clave": CRITERION_KEYS[criterio], "modelo": row.modelo,
                           "k": float(row.k), "configuracion": configurationName(row.modelo, row.k),
                           "faltante": float(row.tasaFaltante), "caducidad": float(row.tasaCaducidad),
                           "inventarioFinal": float(row.tasaInventarioFinal),
                           "excedente": float(row.tasaExcedente)})
    return out


def loadTest():
    cumple = pd.read_csv(TABLES / "prueba_cumplimiento_5pct.csv").set_index(["m", "criterio"])
    tasas = pd.read_csv(TABLES / "prueba_inventario_tasas.csv").set_index(["m", "criterio"])
    sel = pd.read_csv(TABLES / "seleccion_selecciones.csv")
    sel = sel[sel.objetivo == "excedente"].set_index(["m", "criterio"])
    ventanas = pd.read_csv(TABLES / "prueba_ventanas.csv").set_index("m")
    out = {}
    for m in (1, 2, 3):
        out[m] = {"ventanas": int(ventanas.loc[m, "ventanas"]), "series": int(ventanas.loc[m, "series"]),
                  "filas": []}
        for criterio in CRITERIA:
            c, t, s = cumple.loc[(m, criterio)], tasas.loc[(m, criterio)], sel.loc[(m, criterio)]
            assert np.isclose(c.faltante, t.tasaFaltante)
            out[m]["filas"].append({
                "criterio": criterio, "clave": CRITERION_KEYS[criterio],
                "configuracion": configurationName(s.modelo, s.k),
                "faltante": float(c.faltante), "faltanteInf": float(c.ic95Inf), "faltanteSup": float(c.ic95Sup),
                "etiqueta": c.etiqueta5pct,
                "caducidad": float(t.tasaCaducidad), "inventarioFinal": float(t.tasaInventarioFinal),
                "excedente": float(t.tasaExcedente), "excedenteInf": float(t.tasaExcedente_ic95Inf),
                "excedenteSup": float(t.tasaExcedente_ic95Sup),
                "faltanteValidacion": float(t.tasaFaltante_validacion),
                "excedenteValidacion": float(t.tasaExcedente_validacion)})
    return out


def loadValidationWindows():
    cov = pd.read_csv(TABLES / "inventario_cobertura_ventanas.csv")
    cov = cov[cov.longitudMinima == "días evaluados >= 3"].set_index("m")
    return {m: {"ventanas": int(cov.loc[m, "ventanas"]), "series": int(cov.loc[m, "series"])} for m in (1, 2, 3)}


def main():
    kValues, curves, grid = loadGrid()
    data = {
        "k": kValues,
        "curvas": curves,
        "seleccionesValidacion": loadValidationSelections(grid),
        "ventanasValidacion": loadValidationWindows(),
        "prueba": loadTest(),
        "modelos": MODELS,
        "nombres": {m: modelLabels[m] for m in MODELS},
        "colores": {m: modelColors[m] for m in MODELS} | {"lgbm_q0.90": modelColors["lgbm_q0.90"]},
        "coloresCriterio": CRITERION_COLORS,
        "conceptos": conceptColors,
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    OUT.write_text(html, encoding="utf-8")
    print(f"Guardado: {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Del pronóstico a la decisión · demostración</title>
<style>
  :root { --ink:#111; --muted:#5f5f5f; --light:#8a8a8a; --rule:#e2e2e2; --soft:#f5f5f5; --accent:#eb6834;
          --faltante:#c0392b; --excedente:#2a78d6; --caducidad:#1f4e79; --inventario:#9cc3e6; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Arial, "Helvetica Neue", Helvetica, sans-serif; color: var(--ink); background: #fff; }
  header { padding: 18px 32px 10px; border-bottom: 1px solid var(--rule); }
  header h1 { margin: 0; font-size: 22px; }
  header p { margin: 4px 0 0; color: var(--muted); font-size: 15px; }
  nav { display: flex; gap: 8px; padding: 12px 32px 0; }
  nav button { font: inherit; font-size: 15px; padding: 9px 16px; border: 1px solid var(--rule); border-bottom: none;
               background: var(--soft); color: var(--muted); border-radius: 6px 6px 0 0; cursor: pointer; }
  nav button.active { background: #fff; color: var(--ink); font-weight: bold; box-shadow: inset 0 3px 0 var(--accent); }
  main { padding: 0 32px 28px; border-top: 1px solid var(--rule); }
  .banner { margin: 14px 0 12px; padding: 9px 14px; border-left: 5px solid; font-size: 14px; background: var(--soft); }
  .banner b { letter-spacing: .04em; }
  .banner.val { border-color: #2a78d6; }
  .banner.test { border-color: #111; }
  .row { display: flex; gap: 28px; align-items: flex-start; flex-wrap: wrap; }
  .controls { display: flex; gap: 22px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }
  .group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .group > span { font-size: 13px; color: var(--muted); margin-right: 2px; }
  .seg button { font: inherit; font-size: 13px; padding: 6px 10px; border: 1px solid #ccc; background: #fff; cursor: pointer;
                border-radius: 4px; display: inline-flex; align-items: center; gap: 6px; }
  .seg button.active { border-color: var(--ink); font-weight: bold; background: var(--soft); }
  .chip { width: 12px; height: 12px; border-radius: 2px; display: inline-block; }
  .slider { display: flex; align-items: center; gap: 14px; margin: 6px 0 4px; }
  .slider input { width: 430px; accent-color: var(--accent); }
  #kLabel { font-size: 20px; font-weight: bold; min-width: 90px; }
  #kText { color: var(--muted); font-size: 14px; }
  .actions { display: flex; gap: 10px; margin: 8px 0 4px; flex-wrap: wrap; }
  .actions button { font: inherit; font-size: 15px; padding: 10px 14px; border-radius: 6px; cursor: pointer; border: 2px solid; background: #fff; }
  #btnBest { border-color: #8a8a8a; }
  #btnChosen { border-color: #111; }
  svg text { font-family: Arial, Helvetica, sans-serif; }
  .kpis { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; width: 360px; }
  .kpi { background: var(--soft); padding: 12px 14px; border-top: 5px solid; }
  .kpi .v { font-size: 34px; font-weight: bold; }
  .kpi .l { font-size: 13px; color: var(--muted); }
  .status { grid-column: 1 / span 2; padding: 12px 14px; font-size: 16px; border: 2px solid; }
  .note { color: var(--muted); font-size: 12.5px; line-height: 1.45; max-width: 1120px; }
  table { border-collapse: collapse; font-size: 14px; margin-top: 10px; }
  th, td { padding: 7px 10px; border-bottom: 1px solid var(--rule); text-align: center; }
  th { background: var(--soft); }
  td:first-child, th:first-child, td:nth-child(2), th:nth-child(2) { text-align: left; }
  .hidden { display: none; }
  label.toggle { font-size: 13px; color: var(--muted); display: inline-flex; gap: 6px; align-items: center; }
  kbd { border: 1px solid #ccc; border-radius: 3px; padding: 0 4px; font-size: 11px; }
</style>
</head>
<body>
<header>
  <h1>Del pronóstico a la decisión: ¿cuánto pedir de un perecedero?</h1>
  <p>El modelo más preciso no basta: lo que decide cuánto falta o cuánto se tira es cuánto se pide por encima del pronóstico.</p>
</header>
<nav>
  <button id="tabVal" class="active">1 · El margen (validación)</button>
  <button id="tabTest">2 · Prueba ciega (resultados fijos)</button>
</nav>
<main>
<section id="panelVal">
  <div class="banner val"><b>EXPLORACIÓN · VALIDACIÓN</b> (2024-05-29 a 06-25). Aquí se mueve el margen k sobre resultados
    de validación. La prueba ciega no se explora: sus resultados están en la otra pestaña, sin controles.</div>
  <div class="controls">
    <div class="group seg" id="lifeButtons"><span>Vida útil (parámetro simulado):</span></div>
    <div class="group seg" id="modelButtons"><span>Pronóstico:</span></div>
  </div>
  <div class="slider">
    <span id="kLabel"></span>
    <input id="kSlider" type="range" min="0" step="1" aria-label="Margen k">
    <span id="kText"></span>
  </div>
  <div class="actions">
    <button id="btnBest">Pedir lo que dice el mejor modelo (k = 1)</button>
    <button id="btnChosen">Margen elegido (k = 1.40)</button>
    <label class="toggle"><input type="checkbox" id="showSel"> Mostrar las tres selecciones de validación</label>
  </div>
  <div class="row">
    <svg id="chart" width="760" height="470" role="img" aria-label="Frontera faltante–excedente"></svg>
    <div class="kpis">
      <div class="kpi" style="border-color:var(--faltante)"><div class="v" id="vFaltante"></div><div class="l">Faltante: demanda no atendida</div></div>
      <div class="kpi" style="border-color:var(--excedente)"><div class="v" id="vExcedente"></div><div class="l">Excedente = caducidad + inventario final</div></div>
      <div class="kpi" style="border-color:var(--caducidad)"><div class="v" id="vCaducidad"></div><div class="l">Caducidad: unidades vencidas</div></div>
      <div class="kpi" style="border-color:var(--inventario)"><div class="v" id="vInventario"></div><div class="l">Inventario final vigente</div></div>
      <div class="status" id="status"></div>
    </div>
  </div>
  <p class="note" id="noteVal"></p>
</section>

<section id="panelTest" class="hidden">
  <div class="banner test"><b>PRUEBA CIEGA</b> (2024-06-26 a 07-02). Las tres formas de elegir se fijaron con validación
    antes de abrir esta semana y cada selección se evaluó en ella una sola vez. Aquí no hay controles: solo se consultan
    los resultados.</div>
  <svg id="testChart" width="1060" height="350" role="img" aria-label="Faltante en la prueba ciega"></svg>
  <div id="testTable"></div>
  <p class="note" id="noteTest"></p>
</section>
<p class="note">Teclas: <kbd>1</kbd>/<kbd>2</kbd> pestañas · <kbd>←</kbd>/<kbd>→</kbd> margen · <kbd>B</kbd> mejor modelo tal cual ·
  <kbd>M</kbd> margen elegido. Todas las cifras salen de <code>reports/tables/</code> (generado por
  <code>reports/demo/generar_demo.py</code>); tasas como porcentaje de la demanda (ventas observadas) en ventanas de días
  consecutivos sin faltante registrado.</p>
</main>

<script>
const D = __DATA__;
const SVGNS = "http://www.w3.org/2000/svg";
const state = { panel: "validacion", m: 2, modelo: "lgbm_l1", kIndex: D.k.indexOf(1.0), showSel: false };
const fmt = (x, d = 1) => (100 * x).toFixed(d) + " %";

function el(tag, attrs = {}, parent = null, text = null) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== null) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

// ---------------- Panel de validación ----------------
function buildControls() {
  const life = document.getElementById("lifeButtons");
  for (const m of [1, 2, 3]) {
    const b = document.createElement("button");
    b.textContent = `m = ${m} día${m > 1 ? "s" : ""}`;
    b.dataset.m = m;
    b.onclick = () => { state.m = m; render(); };
    life.appendChild(b);
  }
  const models = document.getElementById("modelButtons");
  for (const key of D.modelos) {
    const b = document.createElement("button");
    b.innerHTML = `<span class="chip" style="background:${D.colores[key]}"></span>${D.nombres[key]}`;
    b.dataset.modelo = key;
    b.onclick = () => { state.modelo = key; render(); };
    models.appendChild(b);
  }
  const slider = document.getElementById("kSlider");
  slider.max = D.k.length - 1;
  slider.oninput = () => { state.kIndex = +slider.value; render(); };
  document.getElementById("btnBest").onclick = () => setPoint("lgbm_l1", 1.0);
  document.getElementById("btnChosen").onclick = () => setPoint("lgbm_l1", 1.4);
  document.getElementById("showSel").onchange = (e) => { state.showSel = e.target.checked; render(); };
  document.getElementById("tabVal").onclick = () => { state.panel = "validacion"; render(); };
  document.getElementById("tabTest").onclick = () => { state.panel = "prueba"; render(); };
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type === "range" && (e.key === "ArrowLeft" || e.key === "ArrowRight")) return;
    if (e.key === "1") { state.panel = "validacion"; render(); }
    else if (e.key === "2") { state.panel = "prueba"; render(); }
    else if (e.key === "ArrowRight") { state.kIndex = Math.min(D.k.length - 1, state.kIndex + 1); render(); }
    else if (e.key === "ArrowLeft") { state.kIndex = Math.max(0, state.kIndex - 1); render(); }
    else if (e.key.toLowerCase() === "b") setPoint("lgbm_l1", 1.0);
    else if (e.key.toLowerCase() === "m") setPoint("lgbm_l1", 1.4);
  });
}

function setPoint(modelo, k) {
  state.panel = "validacion";
  state.modelo = modelo;
  state.kIndex = D.k.findIndex((v) => Math.abs(v - k) < 1e-9);
  render();
}

function niceMax(value) {
  const steps = [10, 15, 20, 25, 30, 40, 50, 60];
  return steps.find((s) => s >= value * 100) / 100;
}

function renderChart() {
  const svg = document.getElementById("chart");
  svg.innerHTML = "";
  const W = +svg.getAttribute("width"), H = +svg.getAttribute("height");
  const pad = { l: 66, r: 20, t: 18, b: 56 };
  const curves = D.curvas[state.m];
  const allExc = Object.values(curves).flatMap((c) => c.excedente);
  const xMax = niceMax(Math.max(...allExc)), yMax = 0.32;
  const x = (v) => pad.l + (v / xMax) * (W - pad.l - pad.r);
  const y = (v) => H - pad.b - (v / yMax) * (H - pad.t - pad.b);
  // Ejes y rejilla
  const xStep = xMax > 0.3 ? 0.1 : 0.05;
  for (let v = 0; v <= xMax + 1e-9; v += xStep) {
    el("line", { x1: x(v), x2: x(v), y1: y(0), y2: y(yMax), stroke: "#eee" }, svg);
    el("text", { x: x(v), y: y(0) + 20, "text-anchor": "middle", "font-size": 14, fill: "#5f5f5f" }, svg, Math.round(v * 100));
  }
  for (let v = 0; v <= yMax + 1e-9; v += 0.05) {
    el("line", { x1: x(0), x2: x(xMax), y1: y(v), y2: y(v), stroke: "#eee" }, svg);
    el("text", { x: x(0) - 8, y: y(v) + 4, "text-anchor": "end", "font-size": 14, fill: "#5f5f5f" }, svg, Math.round(v * 100));
  }
  el("line", { x1: x(0), x2: x(xMax), y1: y(0), y2: y(0), stroke: "#333" }, svg);
  el("line", { x1: x(0), x2: x(0), y1: y(0), y2: y(yMax), stroke: "#333" }, svg);
  el("text", { x: (x(0) + x(xMax)) / 2, y: H - 10, "text-anchor": "middle", "font-size": 14 }, svg,
     "Excedente (caducidad + inventario final), % de la demanda");
  el("text", { x: 16, y: (y(0) + y(yMax)) / 2, "text-anchor": "middle", "font-size": 14,
               transform: `rotate(-90 16 ${(y(0) + y(yMax)) / 2})` }, svg, "Faltante, % de la demanda");
  // Objetivo del 5 %
  el("line", { x1: x(0), x2: x(xMax), y1: y(0.05), y2: y(0.05), stroke: D.conceptos.objetivo, "stroke-dasharray": "2 4", "stroke-width": 1.5 }, svg);
  el("text", { x: x(xMax) - 4, y: y(0.05) - 6, "text-anchor": "end", "font-size": 14, fill: D.conceptos.objetivo }, svg, "objetivo: 5 %");
  // Curvas: la elegida resaltada, las demás atenuadas
  const order = D.modelos.filter((m) => m !== state.modelo).concat([state.modelo]);
  for (const key of order) {
    const c = curves[key], selected = key === state.modelo;
    const pts = c.excedente.map((e, i) => `${x(e)},${y(c.tasaFaltante[i])}`).join(" ");
    el("polyline", { points: pts, fill: "none",
                     stroke: selected ? D.colores[key] : (key === "estacional_t-7" ? "#b5b5b5" : "#c9c9c9"),
                     "stroke-width": selected ? 4 : 1.6,
                     "stroke-dasharray": key === "estacional_t-7" ? "6 4" : "none" }, svg);
  }
  // Selecciones congeladas de validación (opcional)
  if (state.showSel) {
    for (const s of D.seleccionesValidacion[state.m]) {
      if (s.clave === "talCual") continue;
      const cx = x(s.excedente), cy = y(s.faltante);
      el("rect", { x: cx - 6, y: cy - 6, width: 12, height: 12, fill: "#fff", stroke: D.coloresCriterio[s.clave], "stroke-width": 2.5,
                   transform: `rotate(45 ${cx} ${cy})` }, svg);
      const left = s.clave === "decision";       // por decisión queda casi encima de por precisión: etiqueta a la izquierda
      // Debajo del punto actual (radio 10) para no quedar tapadas por él
      el("text", { x: left ? cx - 16 : cx + 16, y: cy + 32, "text-anchor": left ? "end" : "start", "font-size": 14,
                   fill: D.coloresCriterio[s.clave] }, svg, s.criterio.replace("Por ", "por "));
    }
  }
  // Punto k = 1 del modelo elegido (referencia visual) y punto actual
  const c = curves[state.modelo], i1 = D.k.indexOf(1.0), i = state.kIndex;
  el("circle", { cx: x(c.excedente[i1]), cy: y(c.tasaFaltante[i1]), r: 5, fill: "#fff", stroke: "#8a8a8a", "stroke-width": 2 }, svg);
  const px = x(c.excedente[i]), py = y(c.tasaFaltante[i]);
  el("circle", { cx: px, cy: py, r: 10, fill: D.colores[state.modelo], stroke: "#111", "stroke-width": 2 }, svg);
  const right = px < W - 230;
  el("text", { x: right ? px + 16 : px - 16, y: py - 12, "text-anchor": right ? "start" : "end", "font-size": 15,
               "font-weight": "bold" }, svg, `k = ${D.k[i].toFixed(2)}: ${fmt(c.tasaFaltante[i], 2)} de faltante`);
}

function renderValidation() {
  const c = D.curvas[state.m][state.modelo], i = state.kIndex, k = D.k[i];
  document.querySelectorAll("#lifeButtons button").forEach((b) => b.classList.toggle("active", +b.dataset.m === state.m));
  document.querySelectorAll("#modelButtons button").forEach((b) => b.classList.toggle("active", b.dataset.modelo === state.modelo));
  document.getElementById("kSlider").value = i;
  document.getElementById("kLabel").textContent = `k = ${k.toFixed(2)}`;
  const extra = Math.round((k - 1) * 100);
  document.getElementById("kText").textContent = extra === 0 ? "pedir exactamente el pronóstico"
    : (extra > 0 ? `pedir ${extra} % más que el pronóstico` : `pedir ${-extra} % menos que el pronóstico`);
  document.getElementById("vFaltante").textContent = fmt(c.tasaFaltante[i], 2);
  document.getElementById("vExcedente").textContent = fmt(c.excedente[i]);
  document.getElementById("vCaducidad").textContent = fmt(c.caducidad[i]);
  document.getElementById("vInventario").textContent = fmt(c.inventarioFinal[i]);
  const ok = c.tasaFaltante[i] <= 0.05, status = document.getElementById("status");
  // Junto al umbral, la cifra con tres decimales para que el redondeo no confunda (p. ej., 4.999 % se ve como 5.00 %)
  const near = Math.abs(c.tasaFaltante[i] - 0.05) < 0.0005 ? ` (${fmt(c.tasaFaltante[i], 3)})` : "";
  status.textContent = (ok ? "✓ Faltante ≤ 5 %" : "✗ Faltante por encima del 5 %") + near + " en validación";
  status.style.borderColor = ok ? "#111" : D.conceptos.faltante;
  status.style.color = ok ? "#111" : D.conceptos.faltante;
  renderChart();
  const w = D.ventanasValidacion[state.m];
  const k1 = D.modelos.filter((m) => m !== "estacional_t-7").map((m) => D.curvas[state.m][m].tasaFaltante[D.k.indexOf(1.0)]);
  document.getElementById("noteVal").textContent =
    `Validación, vida útil m = ${state.m}: ${w.ventanas.toLocaleString("en-US")} ventanas sin faltante registrado de ` +
    `${w.series.toLocaleString("en-US")} series. A k = 1, los cinco modelos dejan de ${fmt(Math.min(...k1))} a ` +
    `${fmt(Math.max(...k1))} de faltante. Curvas grises: los demás pronósticos (con actividad); discontinua: referencia (t−7). ` +
    "Círculo blanco: k = 1 del pronóstico elegido. Parámetros simulados: pedido recibido antes de las ventas, salida FIFO, " +
    "ventas perdidas, regla S = k·ŷ. Fuente: inventario_frontera_rejilla_fina.csv, seleccion_selecciones.csv, " +
    "inventario_cobertura_ventanas.csv.";
}

// ---------------- Panel de la prueba ciega (sin controles) ----------------
function renderTest() {
  const svg = document.getElementById("testChart");
  svg.innerHTML = "";
  const W = +svg.getAttribute("width"), H = +svg.getAttribute("height");
  const pad = { l: 60, r: 20, t: 48, b: 46 }, yMax = 0.18;
  const groupW = (W - pad.l - pad.r) / 3;
  const y = (v) => H - pad.b - (v / yMax) * (H - pad.t - pad.b);
  for (let v = 0; v <= yMax + 1e-9; v += 0.025) {
    el("line", { x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v), stroke: "#eee" }, svg);
    el("text", { x: pad.l - 8, y: y(v) + 4, "text-anchor": "end", "font-size": 14, fill: "#5f5f5f" }, svg, (v * 100).toFixed(1));
  }
  el("text", { x: 16, y: (y(0) + y(yMax)) / 2, "text-anchor": "middle", "font-size": 14,
               transform: `rotate(-90 16 ${(y(0) + y(yMax)) / 2})` }, svg, "Faltante, % (IC 95 %)");
  el("line", { x1: pad.l, x2: W - pad.r, y1: y(0.05), y2: y(0.05), stroke: D.conceptos.objetivo, "stroke-dasharray": "2 4", "stroke-width": 1.5 }, svg);
  el("text", { x: pad.l + 6, y: y(0.05) + 16, "font-size": 14, fill: D.conceptos.objetivo }, svg, "objetivo: 5 %");
  [1, 2, 3].forEach((m, g) => {
    const x0 = pad.l + g * groupW;
    el("text", { x: x0 + groupW / 2, y: H - 14, "text-anchor": "middle", "font-size": 14, "font-weight": "bold" }, svg,
       `m = ${m} (${D.prueba[m].ventanas.toLocaleString("en-US")} ventanas)`);
    D.prueba[m].filas.forEach((r, j) => {
      const cx = x0 + groupW * (0.2 + 0.2 * j), color = D.coloresCriterio[r.clave];
      el("line", { x1: cx, x2: cx, y1: y(r.faltanteInf), y2: y(r.faltanteSup), stroke: color, "stroke-width": 2.5 }, svg);
      el("circle", { cx, cy: y(r.faltante), r: 7, fill: color, opacity: r.clave === "talCual" ? 0.7 : 1 }, svg);
      const mark = r.etiqueta === "cumple con margen" ? "✓" : (r.etiqueta === "indeterminado" ? "?" : "");
      el("text", { x: cx, y: y(r.faltanteSup) - 8, "text-anchor": "middle", "font-size": 14, "font-weight": "bold", fill: color }, svg,
         (100 * r.faltante).toFixed(2) + (mark ? " " + mark : ""));
    });
  });
  // Leyenda
  D.prueba[1].filas.forEach((r, j) => {
    const lx = pad.l + 10 + j * 240;
    el("circle", { cx: lx, cy: 12, r: 6, fill: D.coloresCriterio[r.clave] }, svg);
    el("text", { x: lx + 12, y: 16, "font-size": 14 }, svg, r.criterio);
  });
  // Tabla
  let html = "<table><tr><th>Vida útil</th><th>Criterio y configuración</th><th>Faltante [IC 95 %]</th><th>Etiqueta (5 %)</th>" +
             "<th>Caducidad</th><th>Inventario final</th><th>Excedente [IC 95 %]</th><th>Faltante en validación</th></tr>";
  for (const m of [1, 2, 3]) {
    for (const r of D.prueba[m].filas) {
      html += `<tr><td>m = ${m}</td><td><span class="chip" style="background:${D.coloresCriterio[r.clave]}"></span> ` +
              `<b>${r.criterio}</b><br><small>${r.configuracion}</small></td>` +
              `<td>${fmt(r.faltante, 2)} [${fmt(r.faltanteInf, 2)}, ${fmt(r.faltanteSup, 2)}]</td><td>${r.etiqueta}</td>` +
              `<td>${fmt(r.caducidad)}</td><td>${fmt(r.inventarioFinal)}</td>` +
              `<td>${fmt(r.excedente)} [${fmt(r.excedenteInf)}, ${fmt(r.excedenteSup)}]</td><td>${fmt(r.faltanteValidacion, 2)}</td></tr>`;
    }
  }
  document.getElementById("testTable").innerHTML = html + "</table>";
  document.getElementById("noteTest").textContent =
    "✓ cumple con margen: el límite superior del IC 95 % (bootstrap por series, 1,000 réplicas, semilla 42) queda bajo el 5 %; " +
    "? indeterminado: el intervalo contiene el 5 %. «Mejor modelo tal cual» (k = 1) es descriptivo. Con m = 1 no queda " +
    "inventario final (todo lo que no se vende ese día caduca). Fuente: prueba_cumplimiento_5pct.csv, prueba_inventario_tasas.csv, " +
    "prueba_ventanas.csv.";
}

// ---------------- Estado en la dirección (#...) para abrir la página en un punto concreto ----------------
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.get("panel") === "prueba") state.panel = "prueba";
  if (["1", "2", "3"].includes(p.get("m"))) state.m = +p.get("m");
  if (D.modelos.includes(p.get("modelo"))) state.modelo = p.get("modelo");
  if (p.has("k")) { const i = D.k.findIndex((v) => Math.abs(v - +p.get("k")) < 1e-9); if (i >= 0) state.kIndex = i; }
  if (p.get("selecciones") === "1") { state.showSel = true; document.getElementById("showSel").checked = true; }
}

function writeHash() {
  const h = state.panel === "prueba" ? "panel=prueba"
    : `m=${state.m}&modelo=${state.modelo}&k=${D.k[state.kIndex].toFixed(2)}` + (state.showSel ? "&selecciones=1" : "");
  history.replaceState(null, "", "#" + h);
}

function render() {
  const test = state.panel === "prueba";
  document.getElementById("panelVal").classList.toggle("hidden", test);
  document.getElementById("panelTest").classList.toggle("hidden", !test);
  document.getElementById("tabVal").classList.toggle("active", !test);
  document.getElementById("tabTest").classList.toggle("active", test);
  if (test) renderTest(); else renderValidation();
  writeHash();
}

buildControls();
readHash();
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
