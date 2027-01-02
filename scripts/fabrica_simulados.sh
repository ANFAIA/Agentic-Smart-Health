#!/usr/bin/env bash
# resumen-en: Builds the simulated patients of one group: anatomy, CBCT and FDI labels, resumable.
#
# fabrica_simulados.sh GRUPO [HASTA] — fabrica los pacientes simulados de un grupo, listos para medir.
#
#     scripts/fabrica_simulados.sh diseno
#     scripts/fabrica_simulados.sh apartados-1
#
# Para cada paciente: la anatomía y los dos escaneos, el CBCT y las etiquetas FDI de cada escaneo
# con el mismo comando que en un caso real. Se salta lo que ya está, así que si se corta se vuelve a
# lanzar igual. Unos 7 minutos por paciente con cuatro núcleos y sin tarjeta gráfica.
#
# Con SALTO=2 delante, los mismos pacientes se mueven 2 mm de golpe a media toma, y van a
# GRUPO-movidos.
#
# Cada paso va en su entorno: el del proyecto, el de RTK (lo crea `uv` con la cabecera de
# `cbct_simulado.py`) y el de torch (`~/.venvs/dental-gpu`), que aquí se usa en CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
grupo=$1
salto=${SALTO:-0}
salida=data/processed/registro-simulado/$grupo
[ "$salto" = 0 ] || salida=$salida-movidos
total=$(uv run --no-sync python -c \
  "import sys; sys.path.insert(0, 'scripts'); from paciente_simulado import GRUPOS; print(GRUPOS['$grupo'])")
hasta=${2:-$total}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONWARNINGS=ignore
# Sin esto, glibc devuelve al sistema cada matriz grande y la vuelve a pedir: es la mitad del tiempo.
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296
con_tope=(env)
command -v systemd-run >/dev/null && con_tope=(
  systemd-run --user --scope -q --slice-inherit
  -p MemoryMax=3G -p MemorySwapMax=0 -p CPUQuota=400%)
for k in $(seq 0 $((hasta - 1))); do
  d=$salida/$k
  if [ ! -f "$d/verdad.npz" ]; then
    "${con_tope[@]}" uv run --no-sync python scripts/paciente_simulado.py \
      --grupo "$grupo" --caso "$k" --salida "$d"
  fi
  if [ ! -f "$d/cbct.json" ]; then
    "${con_tope[@]}" uv run -q --script scripts/cbct_simulado.py "$d" --salto "$salto"
    rm -f "$d/paciente.npz"  # 190 MB que se vuelven a fabricar iguales
  fi
  # Las etiquetas de las dos arcadas, a la vez y con un hilo cada una: con más no van más deprisa.
  for arcada in superior:upper inferior:lower; do
    f=$d/fdi-${arcada%:*}
    if [ ! -f "$f/etiquetas_${arcada#*:}.npy" ]; then
      CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "${con_tope[@]}" ~/.venvs/dental-gpu/bin/python \
        scripts/segmentar_fdi.py --escaneo "$d/escaneo-${arcada%:*}.stl" \
        --checkpoint data/processed/a3-checkpoints/fdi-8k-rot15-s0-gastadas.pt \
        --arcada "${arcada#*:}" --referencias-entrenamiento 18 --salida "$f" > "$f.log" 2>&1 &
    fi
  done
  wait
  ls "$d"/fdi-superior/etiquetas_upper.npy "$d"/fdi-inferior/etiquetas_lower.npy > /dev/null
  echo "$(date '+%H:%M') $grupo/$k listo"
done
