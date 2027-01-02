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
# Con `reserva` es el segundo intento (`registro_dos_metodos.py`, `docs/research/registro-en-personas-2.md`).
# Bajar a esas personas son dos horas y media, así que no espera a tenerlas a todas: las numera según
# llegan, y mide a la vez. Se puede lanzar al mismo tiempo que la descarga.
#
# Son unos dos minutos por persona con seis núcleos, y 8 GB de memoria.
set -euo pipefail
cd "$(dirname "$0")/.."
grupo=$1
datos=data/raw/cbct-ios-289
salida=data/processed/registro-en-personas
export PYTHONWARNINGS=ignore
# Sin esto, glibc devuelve al sistema cada matriz grande y la vuelve a pedir, y se va la mitad del tiempo.
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296

numera() {  # PERSONA upper|lower
  local d=$salida/fdi/$1 escaneo="" e aparte
  [ -f "$d/etiquetas_$2.npy" ] || [ -f "$d/sin_numerar_$2" ] && return
  while [ -z "$escaneo" ]; do  # casi todos vienen en STL, y alguno en PLY
    for e in stl ply; do
      [ -f "$datos/$1/$1_${2^}JawScan.$e" ] && escaneo=$datos/$1/$1_${2^}JawScan.$e
    done
    [ -n "$escaneo" ] && break
    if [ "$grupo" != reserva ] || [ $SECONDS -gt $((horas * 3600)) ]; then
      echo "falta el escaneo de $1, $2"
      return 1
    fi
    sleep 20
  done
  aparte=$(mktemp -d -p "$d")
  until CUDA_VISIBLE_DEVICES="" ~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py \
      --checkpoint data/processed/a3-checkpoints/fdi-abierto-1.pt --arcada "$2" \
      --escaneo "$escaneo" --salida "$aparte" > "$d/$2.log" 2>&1; do
    if [ $? -lt 128 ]; then
      echo "$1 $2: no se ha podido numerar"
      touch "$d/sin_numerar_$2"
      rm -rf "$aparte"
      return
    fi
    sleep 60  # lo ha cortado la máquina, por falta de memoria, y eso no cuenta: otra vez
  done
  rm -rf "$aparte/_store"  # copias de la malla, que ya no hacen falta
  mv "$aparte"/* "$d"  # ya enteros: quien mide los lee según aparecen
  rmdir "$aparte"
}

horas=9  # lo que se espera como mucho a quien no ha llegado
if [ "$grupo" = reserva ]; then
  hilos=6 a_la_vez=1  # cuatro procesos entre todos: tres miden y uno numera
  (for _ in {1..20}; do  # si la máquina corta algo, por falta de memoria, sigue donde iba
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-sync python scripts/registro_dos_metodos.py \
      mide "$grupo" --procesos 3 --espera $horas --salida "$salida/$grupo" "${@:2}" && exit 0
    echo "$(date '+%H:%M') se ha cortado la medida; sigue en un minuto"
    sleep 60
  done; exit 1) &
  mide=$!
else
  hilos=3 a_la_vez=2
fi
numeran=()
for persona in $(uv run --no-sync python -c "import json; print(*json.load(open(
    'docs/research/registro-en-personas-sorteo.json'))['$grupo'])"); do
  mkdir -p "$salida/fdi/$persona"
  for arcada in upper lower; do
    OMP_NUM_THREADS=$hilos OPENBLAS_NUM_THREADS=$hilos numera "$persona" $arcada &
    numeran+=($!)
    if [ ${#numeran[@]} -eq $a_la_vez ]; then
      wait "${numeran[@]}"
      numeran=()
    fi
  done
  echo "$(date '+%H:%M') $persona numerada"
done
if [ "$grupo" = reserva ]; then
  wait $mide
else
  OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 uv run --no-sync python scripts/registro_en_personas.py \
    mide "$grupo" --procesos 2 --salida "$salida/$grupo" "${@:2}"
fi
