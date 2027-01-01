#!/usr/bin/env bash
# resumen-en: Numbers the scans of one drawn group of people and measures the registration on them, resumable.
#
# mide_personas.sh GRUPO [OPCIONES] — numera los escaneos de un grupo y mide en ellos el registro.
#
#     uv run python scripts/fetch_cbct_ios.py diseno
#     scripts/mide_personas.sh diseno
#
# Los dientes los numera el modelo abierto, en la CPU. Después mide `registro_en_personas.py`, al que
# le llegan las opciones. Se salta lo que ya está, así que si se corta se vuelve a lanzar igual. Qué se
# mide y con qué criterios: `docs/research/registro-en-personas.md`.
#
# Son unos dos minutos por persona con seis núcleos, y 6 GB de memoria.
set -euo pipefail
cd "$(dirname "$0")/.."
grupo=$1
datos=data/raw/cbct-ios-289
salida=data/processed/registro-en-personas
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
# Sin esto, glibc devuelve al sistema cada matriz grande y la vuelve a pedir, y se va la mitad del tiempo.
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296
for persona in $(uv run --no-sync python -c "import json; print(*json.load(open(
    'docs/research/registro-en-personas-sorteo.json'))['$grupo'])"); do
  d=$salida/fdi/$persona
  mkdir -p "$d"
  for arcada in Upper Lower; do
    if [ ! -f "$d/etiquetas_${arcada,,}.npy" ]; then
      CUDA_VISIBLE_DEVICES="" ~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py \
        --checkpoint data/processed/a3-checkpoints/fdi-abierto-1.pt --arcada "${arcada,,}" \
        --escaneo "$datos/$persona/${persona}_${arcada}JawScan.stl" --salida "$d" \
        > "$d/${arcada,,}.log" 2>&1 || echo "$persona ${arcada,,}: no se ha podido numerar" &
    fi
  done
  wait
  rm -rf "$d/_store"  # copias de las mallas, que ya no hacen falta
  echo "$(date '+%H:%M') $persona numerada"
done
uv run --no-sync python scripts/registro_en_personas.py mide "$grupo" --procesos 2 \
  --salida "$salida/$grupo" "${@:2}"
