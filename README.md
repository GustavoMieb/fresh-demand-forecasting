# Fresh demand forecasting: from model accuracy to ordering decisions

[![Live demo](https://img.shields.io/badge/live_demo-open-eb6834)](https://gustavomieb.github.io/fresh-demand-forecasting/) ![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2-f7931e?logo=scikitlearn&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2f6f4f) ![License: MIT](https://img.shields.io/badge/license-MIT-59636e)

**Gustavo Mier Basilio**

Every night a grocery store has to decide how much fresh produce to order for tomorrow. Order too little and customers
leave empty-handed; order too much and it rots. I built an end-to-end pipeline that forecasts next-day sales for
**50,000 store-product series** (FreshRetailNet-50K, 898 stores in 18 cities) and then runs every forecast through an
inventory simulator to see what it actually does on the shelf.

![Stockouts vs. surplus for every model and safety factor](reports/readme/frontier.png)

## Results

- **26 % lower forecast error** than a seasonal baseline on a held-out blind test week (WAPE 0.39 to 0.29).
- **A better forecast is not enough.** Ordering exactly what the best model predicts still leaves about 16 % of demand
  unmet, and all five models land between 15 % and 17 %.
- **Stockouts below 5 % on the blind test** (4.3 to 4.65 %, down from about 16 %), by ordering above the forecast with
  a safety factor chosen only on validation data.
- **Accuracy and stockouts rank models differently.** The WAPE ranking matches the ranking by expired product
  (Spearman 0.82 to 0.96) but not the ranking by stockouts (0.04 to 0.11), so picking a model by accuracy alone says
  little about how often the shelf will be empty.

![Forecast error by model on the blind test week](reports/readme/model_error.png)

| Model | MAE | RMSE | R² | WAPE | Bias |
|---|---:|---:|---:|---:|---:|
| Seasonal baseline (t-7) | 0.478 | 0.797 | 0.854 | 0.387 | -0.5% |
| Linear regression | 0.364 | 0.617 | 0.912 | 0.294 | -4.5% |
| Ridge | 0.361 | **0.602** | **0.917** | 0.292 | -2.8% |
| Random Forest | 0.359 | 0.638 | 0.906 | 0.290 | -3.2% |
| LightGBM (L2 loss) | 0.359 | 0.631 | 0.909 | 0.290 | -3.9% |
| LightGBM (L1 loss) | **0.354** | 0.645 | 0.904 | **0.286** | -6.0% |

*Blind test week (2024-06-26 to 07-02), days without a recorded stockout. Each loss wins on its own metric: L1 on
absolute error, Ridge on squared error.*

![Stockouts and surplus of each selection rule on the blind test](reports/readme/blind_test.png)

Sales are in normalized units (the dataset does not publish the scale), and inventory results come from a simulation
with assumed shelf life (1 to 3 days), zero lead time and a fixed order rule.

## Interactive demo

[![Interactive demo: move the safety factor and watch stockouts and surplus change](reports/readme/demo.png)](https://gustavomieb.github.io/fresh-demand-forecasting/)

Move the safety factor, switch models and shelf life, and see stockouts and surplus update. Runs in the browser, no
install needed (interface in Spanish).

## Why this problem is harder than it looks

When a product sells out, sales stop. Recorded sales are therefore a censored version of demand, and in this dataset
44 % of store-days had a stockout at some hour. A model trained on raw sales learns the censored numbers, not the
demand behind them. I kept that distinction explicit throughout: observed sales for evaluation, estimated demand only
for training experiments, and simulated parameters clearly labeled as assumptions.

## Pipeline

```mermaid
flowchart LR
    A["Data<br/>SHA256 check, audit,<br/>stratified sample"] --> B["Features<br/>up to day t-1"]
    B --> C["5 models<br/>+ seasonal baseline"]
    C --> D["Inventory<br/>simulator"]
    D --> E["Selection rules<br/>frozen before test"]
    E --> F["Blind test week<br/>evaluated once"]
```

**Data and EDA.** I audited nulls, outliers (robust z-score; the spikes turned out to be real promotion demand and were
kept), Spearman correlations and multicollinearity, and dropped variables that were unreliable (a discount field with
two incompatible encodings of zero, a holiday flag that contradicts the official calendar) or unknowable at ordering
time (same-day weather).

**Sampling.** A stratified sample of 4,998 series (10 % per product category, seed 42), statistically similar to the
full set on the variables measured (Kolmogorov-Smirnov 0.007 to 0.014).

**Features without leakage.** Lags of 1, 2, 3, 7 and 14 days, rolling means and deviations over 7 to 28 days,
same-weekday averages and past stockout rates, all computed with data up to the day before the forecast.

**Models.** Seasonal naive (t-7), multiple linear regression, Ridge, Random Forest and LightGBM with L2, L1 and quantile
(pinball) losses. Temporal split with four rolling validation cutoffs; hyperparameters are tuned on the week before
each cutoff, never on the cutoff itself. No k-fold, since it would leak future days into training.

**Inventory simulator.** FIFO stock, expiry and lost sales. Each forecast becomes a daily order, and the simulator
reports stockouts and surplus (expired plus leftover stock) across a grid of safety factors.

**Pre-registered blind test.** Three model-selection rules (by accuracy, by quantile, by simulated decision) were frozen
and hashed before the test week was opened. The pipeline re-derives them from validation data and stops if they do
not match the frozen version, so the test week could not influence any choice.

**Follow-up experiment.** Retraining on a stockout-corrected history (hourly-profile demand recovery, a simplified form
of the approach in Wang et al., 2025) lowers the safety factor needed from 1.40 to 1.28-1.32 but does not improve the
stockout-surplus trade-off.

## Run it

Python 3.11 is required (the pinned scikit-learn 1.2.2 does not install on 3.12 or newer). About 3 GB of free RAM and
an internet connection for the first run (~115 MB of data).

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python proyecto_final.py             # download, sample, EDA, features, models, simulation, selection, figures
```

A clean run takes about 32 minutes on an 11-core Apple Silicon laptop, almost all of it model fitting. Each step
caches its output in `data/interim/`; use `--paso <step>` to run one step or `--desde <step>` to resume. The README
figures are drawn from the output tables with `python reports/readme/make_readme_figures.py`.

```
proyecto_final.py        pipeline entry point, one documented function per step
src/                     data loading, EDA, features, models, evaluation, simulator, selection, demand correction
notebooks/               guided walkthrough of the results
reports/figures/         full set of figures (Spanish)
reports/readme/          figures used in this README
reports/tables/          every table the pipeline produces
reports/demo/            interactive demo (static HTML, deployed with GitHub Pages)
reports/*.md, *.json     frozen blind-test protocols and selections, verified by SHA256
```

Code and comments are in Spanish.

## Limitations

- One blind test week and a 4,998-series sample: test numbers describe that week, not every period.
- There is no cost data, so the target is a service level (at most 5 % stockouts) with bootstrap confidence intervals;
  a few results sit right at the limit.
- The simulation only uses days without a recorded stockout, where observed sales are a fair proxy for demand.
- Pooled R² looks high (0.88 to 0.92) but mostly reflects differences between series; median per-series R² is negative.

## Data and references

- Dingdong-Inc. (2025). *FreshRetailNet-50K*. Hugging Face, CC BY 4.0.
  <https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K>
- Wang, Y. et al. (2025). FreshRetailNet-50K: A stockout-annotated censored demand dataset for latent demand recovery
  and forecasting in fresh retail. arXiv:2505.16319.
- Zhou, H., Arik, S. Ö. and Wang, J. (2023). Business metric-aware forecasting for inventory management. arXiv:2308.13118.
- Huber, J. and Stuckenschmidt, H. (2021). Intraday shelf replenishment decision support for perishable goods.
  *International Journal of Production Economics, 231*, 107828.

Code released under the MIT license. The dataset keeps its own CC BY 4.0 license.

## Resumen en español

Cada noche una tienda tiene que decidir cuánto producto fresco pedir para el día siguiente. Construí un pipeline que
pronostica la venta del día siguiente de 50,000 series tienda-producto y pasa cada pronóstico por un simulador de
inventario para medir cuánto falta y cuánto caduca.

- Los modelos de aprendizaje automático (regresión lineal, Ridge, Random Forest y LightGBM) reducen 26 % el error de
  la referencia estacional en una semana de prueba ciega (WAPE de 0.39 a 0.29).
- Aun así, pedir exactamente lo pronosticado deja cerca de 16 % de la demanda sin atender.
- Con un factor de margen elegido solo con validación, el faltante simulado en la prueba ciega bajó a menos de 5 %.
- Partición temporal sin fuga de información y reglas de selección congeladas con SHA256 antes de abrir la prueba.

Para ejecutarlo: Python 3.11, `pip install -r requirements.txt` y `python proyecto_final.py`.
