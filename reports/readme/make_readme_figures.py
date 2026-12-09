"""Figuras en inglés para el README, leídas de las tablas que produce proyecto_final.py.

No recalcula nada: solo lee reports/tables/ y la selección congelada de src/congelado.py, así que las cifras son las
mismas que las de las figuras en español. Uso, desde la raíz del repositorio:

    python reports/readme/make_readme_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

rootDir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(rootDir / "src"))
import congelado  # noqa: E402

tablesDir = rootDir / "reports" / "tables"
outDir = Path(__file__).resolve().parent

ink, muted, grid, context = "#1f2328", "#59636e", "#e6e8eb", "#b8bec5"
highlight = "#eb6834"                      # LightGBM (L1), the model chosen by accuracy
criterionStyle = {                         # palette checked for colour-vision deficiency (all pairs pass)
    "Mejor modelo tal cual (k = 1)": ("Order exactly the forecast (k = 1)", "#9aa1a9"),
    "Por precisión": ("Most accurate model + margin (LightGBM L1, k = 1.40)", highlight),
    "Por cuantil": ("Quantile forecast (LightGBM q0.90)", "#7b3fb0"),
    "Por decisión": ("Chosen by simulated outcome (LightGBM L2, k = 1.34)", "#0098a6"),
}
modelNames = {"estacional_t-7": "Seasonal baseline (t-7)", "ols": "Linear regression", "ridge": "Ridge",
              "rf": "Random Forest", "lgbm_l2": "LightGBM (L2 loss)", "lgbm_l1": "LightGBM (L1 loss)"}
shortageLimit = 5.0
mStar = 2                                  # shelf life shown in the single-scenario figure


def applyStyle():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.edgecolor": context, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "text.color": ink, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


def heading(fig, axes, title, subtitle, extra=0):
    """Title and subtitle just above the axes, placed in points so the gap does not depend on figure height."""
    fig.tight_layout()
    top = max(ax.get_position().y1 for ax in axes)
    fig.text(0.01, top, subtitle, transform=offset_copy(fig.transFigure, fig=fig, y=12 + extra, units="points"),
             fontsize=11, ha="left", va="bottom", color=muted)
    fig.text(0.01, top, title, transform=offset_copy(fig.transFigure, fig=fig, y=32 + extra, units="points"),
             fontsize=15, fontweight="bold", ha="left", va="bottom", color=ink)


def frontierFigure():
    """Stockout vs. surplus across safety factors k (validation, shelf life 2 days)."""
    fine = pd.read_csv(tablesDir / "inventario_frontera_rejilla_fina.csv")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    curves = [("estacional_t-7", "no_aplica")] + [(m, "con_actividad") for m in ["ols", "ridge", "rf", "lgbm_l2", "lgbm_l1"]]
    for model, variant in curves:
        g = fine[(fine["m"] == mStar) & (fine["modelo"] == model) & (fine["variante"] == variant)].sort_values("k")
        isBest = model == "lgbm_l1"
        ax.plot(g["tasaMermaConservadora"] * 100, g["tasaFaltante"] * 100, color=highlight if isBest else context,
                lw=2.8 if isBest else 1.4, ls="--" if model == "estacional_t-7" else "-", zorder=4 if isBest else 2)
    l1 = fine[(fine["m"] == mStar) & (fine["modelo"] == "lgbm_l1") & (fine["variante"] == "con_actividad")].set_index("k")
    chosenK = congelado.seleccion(mStar, "excedente", "C1")["k"]

    def at(k):
        return l1.iloc[int(np.argmin(np.abs(l1.index - k)))]

    naive, chosen = at(1.0), at(chosenK)
    ax.axhline(shortageLimit, color=muted, ls=":", lw=1.2)
    ax.text(0.995, shortageLimit + 0.6, "service target: 5% stockouts", transform=ax.get_yaxis_transform(), ha="right",
            color=muted, fontsize=10)
    for point, text, textPos in (
            (naive, f"Order exactly the forecast (k = 1)\n{naive['tasaFaltante']:.1%} of demand unmet", (4.2, 19.5)),
            (chosen, f"Order {chosenK - 1:.0%} above the forecast (k = {chosenK:.2f})\n"
                     f"{chosen['tasaFaltante']:.1%} unmet, {chosen['tasaMermaConservadora']:.1%} surplus", (2.6, 1.0))):
        x, y = point["tasaMermaConservadora"] * 100, point["tasaFaltante"] * 100
        ax.plot(x, y, "o", ms=10, color=ink if point is chosen else "#9aa1a9", markeredgecolor="white", markeredgewidth=2, zorder=6)
        ax.annotate(text, (x, y), xytext=textPos, textcoords="data", fontsize=10.5, fontweight="bold", color=ink,
                    arrowprops={"arrowstyle": "-", "color": muted, "lw": 0.9, "shrinkB": 6})
    handles = [Line2D([], [], color=highlight, lw=2.8, label="LightGBM (L1 loss), most accurate"),
               Line2D([], [], color=context, lw=1.4, label="Linear regression, Ridge, Random Forest, LightGBM (L2)"),
               Line2D([], [], color=context, lw=1.4, ls="--", label="Seasonal baseline (t-7)")]
    ax.legend(handles=handles, loc="upper right", fontsize=10)
    ax.set_xlabel("Surplus: expired + leftover stock (% of demand)")
    ax.set_ylabel("Stockouts: unmet demand (% of demand)")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.grid(color=grid, lw=0.8)
    ax.set_axisbelow(True)
    heading(fig, [ax], "The margin, not the model, gets stockouts below 5%",
            "Each curve sweeps the safety factor k (order = k x forecast). Validation, 4 weeks, shelf life 2 days.")
    fig.savefig(outDir / "frontier.png")
    plt.close(fig)


def modelErrorFigure():
    """WAPE on the blind test week, one bar per model."""
    metrics = pd.read_csv(tablesDir / "modelos_metricas_puntuales.csv")
    test = metrics[(metrics["analisis"] == "principal") & (metrics["conjunto"] == "prueba") &
                   metrics["variante"].isin(["con_actividad", "no_aplica"])].set_index("modelo")
    order = test["WAPE"].sort_values(ascending=False).index.tolist()
    baseline = test.loc["estacional_t-7", "WAPE"]
    best = test["WAPE"].min()
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, model in enumerate(order):
        value = test.loc[model, "WAPE"]
        color = "#c9ced4" if model == "estacional_t-7" else (highlight if value == best else "#6e7781")
        ax.barh(i, value, height=0.62, color=color)
        ax.text(value + 0.004, i, f"{value:.3f}", va="center", fontsize=10.5, color=ink,
                fontweight="bold" if value == best else "normal")
    ax.set_yticks(range(len(order)), [modelNames[m] for m in order], fontsize=11, color=ink)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, baseline * 1.12)
    ax.set_xlabel("WAPE on the blind test week (lower is better)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    heading(fig, [ax], f"Machine learning cuts forecast error by {1 - best / baseline:.0%}",
            "Next-day sales forecasts, 4,998 store-product series, held-out week of 2024-06-26 to 07-02.")
    fig.savefig(outDir / "model_error.png")
    plt.close(fig)


def blindTestFigure():
    """Stockouts and surplus of each selection rule on the blind test week, with 95 % bootstrap intervals."""
    rates = pd.read_csv(tablesDir / "prueba_inventario_tasas.csv")
    labels = pd.read_csv(tablesDir / "prueba_cumplimiento_5pct.csv")
    fig, (axS, axE) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"wspace": 0.25})
    lives = [1, 2, 3]
    step = 0.17
    for j, (criterion, (name, color)) in enumerate(criterionStyle.items()):
        sub = rates[rates["criterio"] == criterion].sort_values("m")
        for ax, rate, offset in ((axS, "tasaFaltante", j - 1.5), (axE, "tasaExcedente", j - 1.5)):
            x = np.arange(len(lives)) + offset * step
            y = sub[rate].to_numpy() * 100
            lo, hi = sub[f"{rate}_ic95Inf"].to_numpy() * 100, sub[f"{rate}_ic95Sup"].to_numpy() * 100
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=7, color=color, capsize=0, elinewidth=2,
                        markeredgewidth=0, label=name)
        if criterion != "Mejor modelo tal cual (k = 1)":
            lab = labels[labels["criterio"] == criterion].sort_values("m")
            for xi, (_, row) in zip(np.arange(len(lives)) + (j - 1.5) * step, lab.iterrows()):
                if row["etiqueta5pct"] == "cumple con margen":
                    axS.text(xi, row["ic95Sup"] * 100 + 0.5, "✓", ha="center", va="bottom", fontsize=11, color=color,
                             fontweight="bold")
    axS.axhline(shortageLimit, color=muted, ls=":", lw=1.2)
    for ax, title in ((axS, "Stockouts (% of demand)"), (axE, "Surplus: expired + leftover (% of demand)")):
        ax.set_xticks(range(len(lives)), [f"{m} day" + ("s" if m > 1 else "") for m in lives])
        ax.set_xlabel("Shelf life (simulated)")
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=ink)
        ax.set_ylim(0, None)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
    handles, names = axS.get_legend_handles_labels()
    handles += [Line2D([], [], color=muted, ls=":", lw=1.2), Line2D([], [], ls="", marker="$✓$", ms=10, color=muted)]
    names += ["5% stockout target", "whole 95% interval below the target"]
    naive = labels[labels["criterio"] == "Mejor modelo tal cual (k = 1)"]["faltante"]
    accurate = labels[labels["criterio"] == "Por precisión"]["faltante"]
    heading(fig, [axS, axE], f"Blind test: stockouts fall from {100 * naive.min():.1f}–{100 * naive.max():.1f}% to "
            f"{100 * accurate.min():.1f}–{100 * accurate.max():.2f}%",
            "Selection rules were frozen before the test week was opened. Bars: 95% bootstrap intervals over series.", extra=14)
    fig.legend(handles, names, loc="upper center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(outDir / "blind_test.png")
    plt.close(fig)


def metricsTable():
    """Prints the blind-test metrics table in Markdown, with the best value of each column in bold."""
    metrics = pd.read_csv(tablesDir / "modelos_metricas_puntuales.csv")
    test = metrics[(metrics["analisis"] == "principal") & (metrics["conjunto"] == "prueba") &
                   metrics["variante"].isin(["con_actividad", "no_aplica"])].set_index("modelo")
    order = ["estacional_t-7", "ols", "ridge", "rf", "lgbm_l2", "lgbm_l1"]
    best = {"MAE": test["MAE"].min(), "RMSE": test["RMSE"].min(), "R2": test["R2"].max(), "WAPE": test["WAPE"].min()}
    rows = ["| Model | MAE | RMSE | R² | WAPE | Bias |", "|---|---:|---:|---:|---:|---:|"]
    for model in order:
        r = test.loc[model]
        cells = [f"**{r[c]:.3f}**" if np.isclose(r[c], best[c]) else f"{r[c]:.3f}" for c in ["MAE", "RMSE", "R2", "WAPE"]]
        rows.append(f"| {modelNames[model]} | " + " | ".join(cells) + f" | {r['sesgo']:+.1%} |")
    print("\n".join(rows))


if __name__ == "__main__":
    applyStyle()
    frontierFigure()
    modelErrorFigure()
    blindTestFigure()
    metricsTable()
