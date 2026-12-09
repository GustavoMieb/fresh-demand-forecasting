# Datos

Esta carpeta va vacía en el repositorio. `proyecto_final.py` descarga aquí los datos y guarda sus resultados intermedios:

- `raw/train.parquet` y `raw/eval.parquet`: FreshRetailNet-50K (Dingdong-Inc., licencia CC-BY-4.0), descargados de
  <https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K> y comprobados por SHA256. No se modifican.
- `interim/`: caché del script (piloto, variables, predicciones, ventanas de simulación). Se puede borrar; el script la
  vuelve a calcular (`python proyecto_final.py --recalcular`).
