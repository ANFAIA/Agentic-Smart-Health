#!/usr/bin/env python
"""Banco del control del CBCT: ¿encuentra los fallos y se calla cuando no los hay?

    uv run python -I scripts/benchmark_control_cbct.py sinteticas
    uv run python -I scripts/benchmark_control_cbct.py publicas --parte diseno
    uv run python -I scripts/benchmark_control_cbct.py dientes

**Qué responde.** Si `uos.serie.revisa` encuentra cada fallo sembrado, en su sitio y con su cuenta;
si se calla con series buenas; si acierta al decir que una serie sirve o no; si es verdad lo que
dice que deja de funcionar, comprobado con el `cbct-agent` de verdad; y si `uos.cobertura` acierta
qué dientes caben en el campo. Los criterios y el resultado, en `docs/research/control-cbct.md`.

**Los datos.**

- `sinteticas`: una boca con ruido, escrita a la manera de once equipos distintos. Los rasgos
  (signo, origen, numeración, redondeo de la altura, relleno) son los de cabeceras reales.
- `publicas`: series reales con licencia abierta (`scripts/fetch_cbct_scidb.py`). `diseno` sirvió
  para ajustar los umbrales; `medida` se abre **una sola vez**, desde el commit de los criterios.
- `dientes`: una arcada con las medidas conocidas, y al azar los campos de alrededor y las zonas
  donde faltan cortes.

Los fallos se siembran siempre en copias: los cortes que no se tocan son enlaces al original, y los
originales no se escriben nunca.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = ("Scores the CBCT series check: faults seeded in copies, false alarms on good series "
              "and tooth coverage.")
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

import pydicom  # noqa: E402
from core_schemas import ModalityStatus  # noqa: E402
from ingestion_agents import ArtifactStore, CBCTAgent, synthetic  # noqa: E402
from ingestion_agents.cbct_agent import _read_series, cortes_de  # noqa: E402
from ingestion_agents.ontology import describe  # noqa: E402
from pydicom.uid import RLELossless, generate_uid  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from uos.cobertura import INCLINACION, LARGO_MM, cobertura  # noqa: E402
from uos.serie import Campo, Problema, revisa  # noqa: E402

PUBLICAS = RAIZ / "data/raw/cbct-scidb"
SALIDA = RAIZ / "data/processed/control-cbct"

# ── Criterios, fijados antes de ejecutar cada medida (docs/research/control-cbct.md §5 y §8) ──
MAXIMO_SIN_ENCONTRAR = 0       # C1: fallos sembrados que no salen, o salen en otro sitio
MAXIMO_AVISOS_FALSOS = 0       # C2: problemas de más, en series buenas y al lado de cada fallo
MAXIMO_CONSECUENCIAS_FALSAS = 0  # C3: «no funcionará» que sí funciona, o al revés
MAXIMO_ERROR_BORDE_MM = 0.5    # C4: tamaño del campo, distancia al borde y corona sin cortes
MAXIMO_SEGUNDOS = 60.0         # C5: por serie, con un núcleo
MAXIMO_VEREDICTOS_FALSOS = 0   # C6: «Sí, sirve» con un fallo que estropea algo, o al revés
# Un fallo está en su sitio si la altura cuadra con la sembrada a menos de un corte.
MARGEN_CORTES = 1.0


# ── La serie sintética ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Equipo:
    """Cómo escribe los cortes un equipo."""

    nombre: str
    pixel: float = 0.5
    paso: float = 0.25
    primero: int = 1
    arriba_primero: bool = False
    decimales: int = 6
    origen: tuple[float, float] = (0.0, 0.0)
    corte_mas_bajo: float = 0.0
    intercepto: float | None = -1000.0
    con_signo: bool = False
    relleno: bool = True
    metal: float = 0.0
    """Volumen de metal, en cm³, clavado en el máximo del equipo."""
    comprimida: bool = False
    accesorios: bool = False
    dice_cuantas: bool = False
    """Si escribe cuántas imágenes tenía la serie al hacerla."""


# Los tres primeros copian los rasgos de cabeceras reales.
EQUIPOS = (
    Equipo("equipo-a", paso=0.25, arriba_primero=True, decimales=3, origen=(-320.0, -320.0),
           corte_mas_bajo=-11.75, intercepto=0.0, con_signo=True, dice_cuantas=True),
    Equipo("equipo-b", pixel=0.6, paso=0.3, primero=0, origen=(-76.8, -76.8), corte_mas_bajo=-76.5),
    Equipo("equipo-c", paso=0.2515, primero=0, arriba_primero=True, decimales=4,
           corte_mas_bajo=-80.4714, intercepto=None, con_signo=True),
    Equipo("redondea-a-dos-decimales", paso=0.125, decimales=2),
    Equipo("sin-relleno", relleno=False),
    Equipo("voxel-alargado", pixel=0.4, paso=0.45, primero=0, dice_cuantas=True),
    Equipo("con-metal", metal=1.0),
    Equipo("comprimida", comprimida=True),
    Equipo("con-otros-ficheros", accesorios=True),
    Equipo("corte-fino", paso=0.15, corte_mas_bajo=812.35),
    Equipo("corte-grueso", paso=0.8, decimales=1),
)
LADO, CORTES = 180, 90


def cabeza(e: Equipo, rng: np.random.Generator) -> np.ndarray:
    """Un volumen `[z, y, x]` en grises: aire, cabeza con ruido, hueso y una arcada de dientes."""
    alto = CORTES * e.paso
    x = (np.arange(LADO) - (LADO - 1) / 2) * e.pixel
    z = np.arange(CORTES) * e.paso
    r = np.hypot(*np.meshgrid(x, x)) / (LADO * e.pixel / 2)
    plano = np.where(r < 0.85, 0.0, -1000.0)
    plano[(r > 0.7) & (r < 0.8)] = 1300.0
    v = np.broadcast_to(plano, (CORTES, LADO, LADO)).astype(np.float32).copy()
    for centro, radios, diente in synthetic._arch_parts(synthetic.upper_arch_codes()):
        c = np.array([centro[2] + 5 + alto / 2, centro[1] - 11, centro[0]])
        s = np.array(radios[::-1], dtype=float)
        ejes = [np.flatnonzero(np.abs(eje - k) <= m) for eje, k, m in zip((z, x, x), c, s,
                                                                          strict=True)]
        if all(len(i) for i in ejes) and diente:
            malla = np.meshgrid(*[eje[i] for eje, i in zip((z, x, x), ejes, strict=True)],
                                indexing="ij")
            dentro = sum(((g - k) / m) ** 2 for g, k, m in zip(malla, c, s, strict=True)) <= 1
            v[np.ix_(*ejes)] = np.where(dentro, 2200.0, v[np.ix_(*ejes)])
    v += rng.normal(0, 60, v.shape).astype(np.float32)
    if e.metal:
        lado = round((e.metal * 1000 / (e.pixel ** 2 * e.paso)) ** (1 / 3))
        v[20:20 + lado, 60:60 + lado, 60:60 + lado] = 3095.0
    v = np.clip(v, -1000, 3095)
    if e.relleno:
        v[:, r > 1] = -1000.0
    return v


def escribe(destino: Path, e: Equipo, semilla: int) -> Path:
    """La serie sintética de un equipo, un fichero por corte."""
    v = cabeza(e, np.random.default_rng(semilla))
    synthetic.write_dicom_series(destino, v, (e.pixel, e.pixel, e.paso))
    for k, ruta in enumerate(sorted(destino.glob("*.dcm"))):
        ds = pydicom.dcmread(ruta)
        ds.PatientName = "Anonymized"
        ds.InstanceNumber = e.primero + (CORTES - 1 - k if e.arriba_primero else k)
        if e.dice_cuantas:
            ds.ImagesInAcquisition = CORTES
        ds.ImagePositionPatient = [*e.origen, round(e.corte_mas_bajo + k * e.paso, e.decimales)]
        ds.PixelRepresentation = int(e.con_signo)
        if e.intercepto is None:
            del ds.RescaleIntercept, ds.RescaleSlope
        else:
            ds.RescaleIntercept = e.intercepto
        a = np.rint(v[k] - (e.intercepto or 0.0))
        ds.PixelData = a.astype(np.int16 if e.con_signo else np.uint16).tobytes()
        if e.comprimida:
            ds.compress(RLELossless, generate_instance_uid=False)
        ds.save_as(ruta)
    if e.accesorios:
        (destino / "DICOMDIR").write_bytes(b"\0" * 200)
        (destino / "leeme.txt").write_text("visor incluido")
    return destino


# ── Los fallos ────────────────────────────────────────────────────────────────────────────

def descomprime(ds: Any) -> None:
    if ds.file_meta.TransferSyntaxUID.is_compressed:
        ds.decompress(generate_instance_uid=False)


class Copia:
    """Una serie copiada con enlaces. `z` y `rutas` van del corte más bajo al más alto."""

    def __init__(self, origen: Path, destino: Path) -> None:
        destino.mkdir(parents=True)
        self.carpeta = destino
        cortes = [(float(pydicom.dcmread(p, stop_before_pixels=True).ImagePositionPatient[2]), p)
                  for p in cortes_de(origen)[0]]
        cortes.sort()
        self.z = np.array([z for z, _ in cortes])
        self.rutas = [destino / p.name for _, p in cortes]
        for (_, p), ruta in zip(cortes, self.rutas, strict=True):
            ruta.symlink_to(p.resolve())
        ds = self.lee(0)
        self.paso = float(np.median(np.diff(self.z)))
        self.pixel = float(ds.PixelSpacing[0])
        self.verdad = dict(zip(self.rutas, self.z.tolist(), strict=True))
        """La altura de verdad de cada fichero, para saber si el proyecto mediría bien."""

    def __len__(self) -> int:
        return len(self.rutas)

    def altura(self, i: int) -> float:
        return float(self.z[i] - self.z[0])

    def lee(self, i: int) -> Any:
        return pydicom.dcmread(self.rutas[i])

    def cambia(self, f: Callable[[Any], None], cuales: Any = None) -> None:
        for i in range(len(self)) if cuales is None else cuales:
            ds = self.lee(i)
            f(ds)
            self.guarda(ds, self.rutas[i])

    def grises(self, f: Callable[[np.ndarray], np.ndarray], cuales: Any = None) -> None:
        """Cambia los grises, en la escala que declara el fichero."""
        def aplica(ds: Any) -> None:
            pendiente = float(ds.get("RescaleSlope", 1))
            corte = float(ds.get("RescaleIntercept", 0))
            a = ds.pixel_array
            nuevo = np.rint((f(a * pendiente + corte) - corte) / pendiente)
            descomprime(ds)
            ds.PixelData = nuevo.astype(a.dtype).tobytes()
        self.cambia(aplica, cuales)

    def tonos(self) -> tuple[np.ndarray, np.ndarray]:
        """Los grises posibles, de menor a mayor, y cuántos vóxeles de la serie tiene cada uno."""
        n = np.zeros(3 * 32768, dtype=np.int64)
        for i in range(len(self)):
            ds = self.lee(i)
            n += np.bincount(ds.pixel_array.ravel().astype(np.int64) + 32768, minlength=len(n))
        return ((np.arange(len(n)) - 32768) * float(ds.get("RescaleSlope", 1))
                + float(ds.get("RescaleIntercept", 0)), n)

    def guarda(self, ds: Any, ruta: Path) -> None:
        ruta.unlink(missing_ok=True)
        ds.save_as(ruta)

    def quita(self, cuales: Any) -> None:
        for i in cuales:
            self.rutas[i].unlink()
            del self.verdad[self.rutas[i]]


@dataclass(frozen=True)
class Esperado:
    """Lo que el control tiene que decir de un fallo sembrado."""

    code: str
    count: int | None = None
    margen: int = 0
    alturas: tuple[tuple[float, float], ...] = ()
    acompana: tuple[str, ...] = ()
    """Problemas que el mismo fallo causa de verdad y que no cuentan como aviso falso."""
    inocuo: bool = False
    """Si con esto la serie se ve y se mide igual de bien. Con los demás, «Sí» es mentira."""


FALLOS: dict[str, Callable[[Copia, np.random.Generator], Esperado]] = {}


def fallo(nombre: str) -> Callable[[Any], Any]:
    def apunta(f: Any) -> Any:
        FALLOS[nombre] = f
        return f
    return apunta


def _dentro(c: Copia, rng: np.random.Generator, n: int = 1) -> int:
    """Un corte del medio, con sitio para `n` seguidos."""
    return int(rng.integers(len(c) // 5, 4 * len(c) // 5 - n))


def _hueco(c: Copia, i: int, n: int) -> tuple[float, float]:
    return c.altura(i - 1), c.altura(i + n)


@fallo("falta un corte")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng)
    c.quita([i])
    return Esperado("missing_slices", 1, alturas=(_hueco(c, i, 1),))


@fallo("faltan tres cortes seguidos")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng, 3)
    c.quita(range(i, i + 3))
    return Esperado("missing_slices", 3, alturas=(_hueco(c, i, 3),))


@fallo("faltan cortes y se han vuelto a numerar")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng, 2)
    c.quita([i, i + 1])
    quedan = [k for k in range(len(c)) if k not in (i, i + 1)]
    for n, k in enumerate(quedan, 1):
        c.cambia(lambda ds, n=n: setattr(ds, "InstanceNumber", n), [k])
    return Esperado("missing_slices", 2, alturas=(_hueco(c, i, 2),))


@fallo("faltan cortes sueltos por toda la serie")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    fuera = 2 * np.sort(rng.choice(np.arange(1, len(c) // 2 - 1), len(c) // 10, replace=False))
    c.quita(fuera.tolist())
    return Esperado("missing_slices", len(fuera),
                    alturas=tuple(_hueco(c, int(i), 1) for i in fuera))


@fallo("solo se exportó uno de cada dos cortes")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    fuera = list(range(1, len(c) - 1, 2))
    c.quita(fuera)
    if len(c) % 2 == 0:
        c.quita([len(c) - 1])
    # Si el corte que cae en un extremo es de los que faltan, también se dice.
    return Esperado("missing_slices", len(fuera), acompana=(
        "numbering_starts_late", "numbering_ends_early"))


@fallo("solo se exportó uno de cada tres, vueltos a numerar")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    quedan = list(range(0, len(c), 3))
    c.quita([k for k in range(len(c)) if k not in set(quedan)])
    for n, k in enumerate(quedan, 1):
        c.cambia(lambda ds, n=n: setattr(ds, "InstanceNumber", n), [k])
    return Esperado("missing_slices", 2 * (len(quedan) - 1))


@fallo("faltan los primeros cortes")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    numeros = [int(c.lee(i).InstanceNumber) for i in (0, len(c) - 1)]
    c.quita(range(12) if numeros[0] < numeros[1] else range(len(c) - 12, len(c)))
    # Hay equipos que empiezan en 0 y otros en 1: desde fuera no se distinguen.
    return Esperado("numbering_starts_late", 12, margen=1)


@fallo("faltan los últimos cortes")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    # Solo se puede saber si la serie dice cuántas imágenes tenía.
    c.cambia(lambda ds: setattr(ds, "ImagesInAcquisition", len(c)))
    numeros = [int(c.lee(i).InstanceNumber) for i in (0, len(c) - 1)]
    c.quita(range(len(c) - 12, len(c)) if numeros[0] < numeros[1] else range(12))
    return Esperado("numbering_ends_early", 12)


@fallo("un fichero repetido")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng)
    otra = c.carpeta / "copia-de-un-corte"
    otra.symlink_to(c.rutas[i].resolve())
    c.verdad[otra] = c.verdad[c.rutas[i]]
    return Esperado("repeated_slices", 1, alturas=((c.altura(i),) * 2,))


@fallo("dos imágenes distintas a la misma altura")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng)
    ds = c.lee(i + 9)
    ds.ImagePositionPatient, ds.SOPInstanceUID = c.lee(i).ImagePositionPatient, generate_uid()
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.InstanceNumber = 9999
    # Otra imagen, no la misma que ya está nueve cortes más arriba.
    descomprime(ds)
    ds.PixelData = ds.pixel_array[::-1].tobytes()
    otra = c.carpeta / "otra-imagen"
    c.guarda(ds, otra)
    c.verdad[otra] = c.verdad[c.rutas[i]]
    return Esperado("repeated_slices", 1, alturas=((c.altura(i),) * 2,))


@fallo("la imagen de un corte está puesta en otro")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng, 12)
    pixeles = c.lee(i).pixel_array.tobytes()

    def pega(ds: Any) -> None:
        descomprime(ds)
        ds.PixelData = pixeles
    c.cambia(pega, [i + 11])
    return Esperado("copied_slices", 2, alturas=((c.altura(i),) * 2, (c.altura(i + 11),) * 2))


@fallo("un corte fuera de su sitio")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng)
    mueve = 0.7 * c.paso

    def aplica(ds: Any) -> None:
        x, y, z = (float(v) for v in ds.ImagePositionPatient)
        ds.ImagePositionPatient = [x, y, round(z + mueve, 4)]
    c.cambia(aplica, [i])
    return Esperado("irregular_spacing", 2, alturas=((c.altura(i - 1), c.altura(i + 1)),))


@fallo("la separación entre cortes va cambiando")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    baila = c.paso * rng.choice([-0.3, 0.0, 0.3], len(c))
    for i in range(1, len(c) - 1):
        x, y, z = (float(v) for v in c.lee(i).ImagePositionPatient)
        nueva = [x, y, round(z + float(baila[i]), 4)]
        c.cambia(lambda ds, nueva=nueva: setattr(ds, "ImagePositionPatient", nueva), [i])
    return Esperado("irregular_spacing")


@fallo("todos los cortes dicen estar a la misma altura")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    una = c.lee(0).ImagePositionPatient
    c.cambia(lambda ds: setattr(ds, "ImagePositionPatient", una))
    return Esperado("same_height", len(c))


@fallo("dos series en la misma carpeta")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    uid = generate_uid()
    c.cambia(lambda ds: setattr(ds, "SeriesInstanceUID", uid), range(len(c) // 3))
    return Esperado("mixed_series", 2)


@fallo("dos sistemas de coordenadas en la misma serie")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    uid = generate_uid()
    c.cambia(lambda ds: setattr(ds, "FrameOfReferenceUID", uid), range(len(c) // 2))
    return Esperado("mixed_series", 2)


@fallo("serie sagital")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "ImageOrientationPatient", [0, 1, 0, 0, 0, -1]))
    return Esperado("unsupported_orientation", len(c))


@fallo("cortes girados en su plano")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "ImageOrientationPatient", [-1, 0, 0, 0, -1, 0]))
    return Esperado("unsupported_orientation", len(c))


@fallo("una imagen de localización entre los cortes")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    ds = c.lee(0)
    descomprime(ds)
    a = ds.pixel_array[:64, :]
    ds.PixelData, ds.Rows = a.tobytes(), 64
    ds.ImageOrientationPatient, ds.SOPInstanceUID = [1, 0, 0, 0, 0, -1], generate_uid()
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    c.guarda(ds, c.carpeta / "localizador")
    return Esperado("mixed_geometry", 1, acompana=("unsupported_orientation",))


@fallo("cortes inclinados, cada uno un poco desplazado")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    for i in range(len(c)):
        x, y, z = (float(v) for v in c.lee(i).ImagePositionPatient)
        nueva = [x, round(y + 0.05 * i, 3), z]
        c.cambia(lambda ds, nueva=nueva: setattr(ds, "ImagePositionPatient", nueva), [i])
    return Esperado("shifted_slices", len(c))


@fallo("grises recortados por arriba")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    # Tanto como para que lo más denso, entre 3 y 12 cm³, salga todo en el mismo blanco.
    v, n = c.tonos()
    encima = np.cumsum(n[::-1])[::-1] * c.pixel ** 2 * c.paso / 1000
    tope = v[np.flatnonzero(encima >= rng.uniform(3, 12))[-1]]
    c.grises(lambda g: np.minimum(g, tope))
    return Esperado("clipped_high")


@fallo("grises recortados por abajo")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    # Dentro de los tejidos blandos: alrededor del gris que más se repite entre el aire y el hueso.
    v, n = c.tonos()
    cuantos, borde = np.histogram(v, bins=np.arange(-500, 501, 50), weights=n)
    suelo = borde[np.argmax(cuantos)] + 25 + rng.uniform(-100, 200)
    c.grises(lambda g: np.maximum(g, suelo))
    return Esperado("clipped_low")


@fallo("guardada en 256 tonos")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.grises(lambda g: np.rint((np.clip(g, -1000, 3000) + 1000) / 4000 * 255) * 16 - 1000)
    return Esperado("few_grey_levels")


@fallo("imagen de un solo tono")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.grises(lambda g: np.full_like(g, -1000))
    return Esperado("empty_image", len(c))


@fallo("solo aire y ruido")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.grises(lambda g: np.clip(rng.normal(-900, 60, g.shape), -1000, 200))
    return Esperado("empty_image", len(c))


@fallo("cortes en blanco en medio del volumen")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    i = _dentro(c, rng, 5)
    c.grises(lambda g: np.full_like(g, -1000), range(i, i + 5))
    return Esperado("blank_slices", 5, alturas=((c.altura(i), c.altura(i + 4)),))


@fallo("un extremo del volumen en blanco")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    n = len(c) // 4      # unos pocos son normales: hay equipos que los escriben así
    i = int(rng.choice([0, len(c) - n]))
    c.grises(lambda g: np.full_like(g, -1000), range(i, i + n))
    return Esperado("blank_ends", n, alturas=((c.altura(i), c.altura(i + n - 1)),))


@fallo("un corte a medio copiar")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    ruta = c.rutas[_dentro(c, rng)]
    crudo = ruta.read_bytes()
    ruta.unlink()
    ruta.write_bytes(crudo[:int(len(crudo) * 0.6)])
    return Esperado("unreadable_files", 1, acompana=("missing_slices",))


@fallo("un fichero que no es un corte")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    (c.carpeta / "IM_0001").write_bytes(rng.bytes(5000))
    return Esperado("unreadable_files", 1)


@fallo("los cortes no dicen a qué altura están")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: delattr(ds, "ImagePositionPatient"))
    return Esperado("no_position", len(c))


@fallo("no consta el tamaño del píxel")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: delattr(ds, "PixelSpacing"))
    return Esperado("no_pixel_size", len(c))


@fallo("un corte no dice cuánto mide un píxel")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: delattr(ds, "PixelSpacing"), [_dentro(c, rng)])
    return Esperado("no_pixel_size", 1)


@fallo("el tamaño del píxel cambia a mitad de serie")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "PixelSpacing", [2 * c.pixel] * 2), range(len(c) // 2))
    return Esperado("mixed_geometry", len(c))


@fallo("no consta la orientación")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: delattr(ds, "ImageOrientationPatient"))
    return Esperado("no_orientation", len(c))


@fallo("la orientación viene en blanco")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "ImageOrientationPatient", None))
    return Esperado("blank_header", len(c))


@fallo("la escala de grises viene en blanco")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "RescaleSlope", None))
    return Esperado("blank_header", len(c))


@fallo("es una resonancia")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "Modality", "MR"))
    return Esperado("not_ct")


@fallo("un corte dice que no es de un CBCT")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "Modality", "OT"), [_dentro(c, rng)])
    return Esperado("not_ct", 1)


@fallo("todo el volumen en un solo fichero")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    ds = c.lee(0)
    descomprime(ds)
    a = np.stack([c.lee(i).pixel_array for i in range(20)])
    ds.PixelData, ds.NumberOfFrames = a.tobytes(), len(a)
    c.quita(range(len(c)))
    c.guarda(ds, c.carpeta / "volumen")
    return Esperado("single_file", 20)


@fallo("capturas de pantalla en color")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    def colorea(ds: Any) -> None:
        a = (np.clip(ds.pixel_array / 16, 0, 255)).astype(np.uint8)
        descomprime(ds)
        ds.PixelData, ds.SamplesPerPixel = np.repeat(a[..., None], 3, axis=2).tobytes(), 3
        ds.PhotometricInterpretation, ds.PlanarConfiguration = "RGB", 0
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    c.cambia(colorea)
    return Esperado("not_grey", len(c))


@fallo("no consta el sistema de coordenadas")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: delattr(ds, "FrameOfReferenceUID"))
    return Esperado("no_frame", inocuo=True)


@fallo("con el nombre del paciente")
def _(c: Copia, rng: np.random.Generator) -> Esperado:
    c.cambia(lambda ds: setattr(ds, "PatientName", "Prueba^Sintetica"), [len(c) // 2])
    return Esperado("patient_data", 1, inocuo=True)


# ── Puntuar ───────────────────────────────────────────────────────────────────────────────

@dataclass
class Fila:
    serie: str
    fallo: str
    encontrado: bool
    de_mas: list[str] = field(default_factory=list)
    veredicto: bool = True
    """Si acierta al decir que la serie sirve."""
    consecuencia: bool | None = None
    segundos: float = 0.0
    dicho: list[str] = field(default_factory=list)
    campo: tuple[str, float, float, float] | None = None


def _acierta(e: Esperado, p: Problema, paso: float) -> bool:
    cuenta = e.count is None or abs(p.count - e.count) <= e.margen
    sitio = len(e.alturas) == 0 or (len(e.alturas) == len(p.ranges_mm) and np.allclose(
        np.array(e.alturas), np.array(p.ranges_mm), atol=MARGEN_CORTES * paso))
    return p.code == e.code and cuenta and bool(sitio)


def consecuencia_cierta(c: Copia, problemas: tuple[Problema, ...]) -> bool:
    """Si es verdad lo que se dice de cargar y de medir. Lo contesta el `cbct-agent`, no el control.

    Cargar falla si la ingesta falla. Medir falla si la ingesta pone los cortes a otra altura, o
    los píxeles a otro tamaño, que los de verdad.
    """
    dice = {x for p in problemas for x in p.stops}
    with tempfile.TemporaryDirectory(dir=c.carpeta.parent) as tmp:
        falla = CBCTAgent(ArtifactStore(Path(tmp))).ingest(c.carpeta).ingestion.status is (
            ModalityStatus.FAILED)
    if falla or "load" in dice:
        return falla == ("load" in dice)
    leida = _read_series(c.carpeta)
    alturas = np.sort(list(c.verdad.values()))
    mal = bool(np.abs(np.sort(leida.z) - alturas).max() > c.paso
               or abs(leida.spacing[0] - c.pixel) > 1e-6
               or len({float(pydicom.dcmread(p, stop_before_pixels=True).PixelSpacing[0])
                       for p in c.verdad if "PixelSpacing" in pydicom.dcmread(
                           p, stop_before_pixels=True)}) > 1)
    return mal == ("measures" in dice)


def puntua(origen: Path, nombre: str, siembra: str | None, semilla: int, trabajo: Path,
           con_agente: bool) -> Fila:
    """Siembra un fallo en una copia de `origen`, o ninguno, y mira qué dice el control."""
    with tempfile.TemporaryDirectory(dir=trabajo) as tmp:
        c = Copia(origen, Path(tmp) / "serie")
        rng = np.random.default_rng([semilla, *siembra.encode()] if siembra else semilla)
        e = FALLOS[siembra](c, rng) if siembra else None
        t0 = time.perf_counter()
        r = revisa(c.carpeta)
        segundos = time.perf_counter() - t0
        aciertan = [p for p in r.problemas if e and _acierta(e, p, c.paso)]
        permitidos = {e.code, *e.acompana} if e else set()
        return Fila(nombre, siembra or "ninguno", bool(aciertan) if e else True,
                    [p.code for p in r.problemas if p.code not in permitidos],
                    (r.sirve == "yes") == (e is None or e.inocuo),
                    consecuencia_cierta(c, r.problemas) if con_agente else None,
                    round(segundos, 2), [f"{p.code} ×{p.count}" for p in r.problemas],
                    r.campo and (r.campo.forma, r.campo.ancho_mm, r.campo.fondo_mm,
                                 r.campo.alto_mm))


def tabla(filas: list[Fila]) -> dict[str, Any]:
    """Los criterios C1, C2, C3, C5 y C6, contados."""
    con = [f for f in filas if f.fallo != "ninguno"]
    sin = [f for f in filas if f.fallo == "ninguno"]
    probadas = [f for f in filas if f.consecuencia is not None]
    return {
        "faults": len(con), "faults_missed": sum(not f.encontrado for f in con),
        "extra_warnings_next_to_a_fault": sum(bool(f.de_mas) for f in con),
        "good_series": len(sin), "good_series_with_a_warning": sum(bool(f.de_mas) for f in sin),
        "false_verdicts": sum(not f.veredicto for f in filas),
        "consequences_checked": len(probadas),
        "false_consequences": sum(not f.consecuencia for f in probadas),
        "max_seconds": max((f.segundos for f in filas), default=0.0),
        "rows": [f.__dict__ for f in filas],
    }


def error_del_campo(e: Equipo, fila: Fila) -> float:
    """C4: cuánto se aparta el campo del que se escribió. Infinito si ni la forma acierta."""
    if fila.campo is None or fila.campo[0] != ("cylinder" if e.relleno else "box"):
        return float("inf")
    lado = LADO * e.pixel
    return float(np.abs(np.subtract(fila.campo[1:], (lado, lado, CORTES * e.paso))).max())


# ── Los dientes ───────────────────────────────────────────────────────────────────────────

def arcada(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Un escaneo con sus números y, por diente, dónde está su ápice.

    El largo y la inclinación de cada raíz se sortean dentro de lo que admite `uos.cobertura`: esto
    prueba la geometría, no si esa anatomía es la buena. La arcada sale girada hasta 20 grados y
    movida al azar, como queda un escaneo encajado en un CBCT.
    """
    puntos, codigos, apices = [], [], {}
    partes = [p for p in synthetic._arch_parts(synthetic.upper_arch_codes()) if p[2]]
    for (centro, radios, _), codigo in zip(partes, synthetic.upper_arch_codes(), strict=True):
        pos, _ = synthetic._ellipsoid(centro, radios)
        corona = pos[pos[:, 2] <= centro[2]]       # la arcada superior muerde hacia abajo
        encia = corona + [0.0, 0.0, 9.0]
        puntos += [corona, encia]
        codigos += [np.full(len(corona), int(codigo)), np.zeros(len(encia), dtype=int)]
        aparta, giro = rng.uniform(0, INCLINACION), rng.uniform(0, 2 * np.pi)
        haz = np.array([np.sin(aparta) * np.cos(giro), np.sin(aparta) * np.sin(giro),
                        np.cos(aparta)])
        punta = np.array([*corona[:, :2].mean(axis=0), corona[:, 2].min()])
        apices[int(codigo)] = punta + rng.uniform(*LARGO_MM[describe(codigo).tooth_type]) * haz
    eje = rng.normal(size=3)
    giro_total = Rotation.from_rotvec(np.radians(rng.uniform(0, 20)) * eje / np.linalg.norm(eje))
    mueve = rng.uniform(-40, 40, 3)
    return (giro_total.apply(np.vstack(puntos)) + mueve, np.concatenate(codigos),
            {k: giro_total.apply(a) + mueve for k, a in apices.items()})


def campo_al_azar(centro: np.ndarray, rng: np.random.Generator) -> Campo:
    lado, alto = rng.uniform(40, 160), rng.uniform(30, 120)
    c = centro + rng.uniform(-30, 30, 3)
    return Campo("cylinder" if rng.random() < 0.5 else "box",
                 (c[0] - lado / 2, c[0] + lado / 2), (c[1] - lado / 2, c[1] + lado / 2),
                 (c[2] - alto / 2, c[2] + alto / 2))


def huecos_al_azar(campo: Campo, rng: np.random.Generator) -> list[tuple[float, float]]:
    """De cero a tres zonas sin cortes, de 0,1 a 20 mm, a cualquier altura y sin pisarse."""
    huecos = []
    for lo, hi in pairwise(np.linspace(*campo.z_mm, int(rng.integers(1, 5)))):
        ancho = min(10 ** rng.uniform(-1, np.log10(20)), hi - lo)
        a = rng.uniform(lo, hi - ancho)
        huecos.append((float(a), float(a + ancho)))
    return huecos


def dentro(campo: Campo, q: np.ndarray) -> np.ndarray:
    """Si cada punto está en el campo, por definición y sin calcular distancias."""
    ejes = [(q[..., k] > lo) & (q[..., k] < hi)
            for k, (lo, hi) in enumerate((campo.x_mm, campo.y_mm, campo.z_mm))]
    if campo.forma == "box":
        return ejes[0] & ejes[1] & ejes[2]
    x, y = q[..., 0] - sum(campo.x_mm) / 2, q[..., 1] - sum(campo.y_mm) / 2
    return (x ** 2 + y ** 2 < (campo.ancho_mm / 2) ** 2) & ejes[2]


def hasta_el_borde(campo: Campo, p: np.ndarray, rng: np.random.Generator) -> float:
    """Cuánto hay que andar desde `p`, que está dentro, para salir. Se anda; no usa la fórmula."""
    d = np.vstack([np.eye(3), -np.eye(3), rng.normal(size=(2000, 3))])
    radial = np.array([p[0] - sum(campo.x_mm) / 2, p[1] - sum(campo.y_mm) / 2, 0.0])
    d[6] = radial if radial.any() else [1.0, 0.0, 0.0]
    d /= np.linalg.norm(d, axis=1)[:, None]
    pasos = np.arange(0.0, 100.0, 0.1)
    for tramo in np.array_split(pasos, 20):
        fuera = ~dentro(campo, p + tramo[:, None, None] * d).all(axis=1)
        if fuera.any():
            return float(tramo[np.argmax(fuera)])
    raise AssertionError("el campo mide menos que esto")


def puntua_dientes(n: int, semilla: int) -> dict[str, Any]:
    """C4: qué coronas caben, a qué distancia del borde, y que un ápice que se dice, sea verdad."""
    rng = np.random.default_rng(semilla)
    total = coronas_mal = dichos = apices_mal = en_hueco = 0
    peor = peor_sin = 0.0
    for _ in range(n):
        v, etq, apices = arcada(rng)
        campo = campo_al_azar(v[etq > 0].mean(axis=0), rng)
        huecos = huecos_al_azar(campo, rng)
        for p in cobertura(campo, huecos, v, etq):
            corona = v[etq == p.fdi]
            caben = dentro(campo, corona)
            total += 1
            coronas_mal += p.corona != (
                "inside" if caben.all() else "partly" if caben.any() else "outside")
            if caben.all():
                cerca = corona[int(np.argmin(campo.borde_mm(corona)))]
                peor = max(peor, abs(hasta_el_borde(campo, cerca, rng) - p.borde_mm))
            alturas = np.arange(corona[:, 2].min(), corona[:, 2].max(), 0.01)
            sin = 0.01 * sum(int(((alturas > a) & (alturas < b)).sum()) for a, b in huecos)
            peor_sin = max(peor_sin, abs(sin - p.sin_cortes_mm))
            # Un ápice se ve si está en el campo y a su altura hay cortes.
            apice = apices[p.fdi]
            cabe = bool(dentro(campo, apice))
            sin_cortes = any(a < apice[2] < b for a, b in huecos)
            en_hueco += cabe and sin_cortes
            if p.apice != "unknown":
                dichos += 1
                apices_mal += cabe if p.apice == "outside" else not cabe or sin_cortes
    return {"cases": n, "teeth": total, "wrong_crowns": coronas_mal,
            "max_border_error_mm": round(peor, 3),
            "max_missing_height_error_mm": round(peor_sin, 3), "apices_in_a_gap": en_hueco,
            "apices_stated": dichos, "wrong_apices": apices_mal}


# ── Órdenes ───────────────────────────────────────────────────────────────────────────────

def _estado_del_codigo() -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=RAIZ, capture_output=True, text=True,
                              check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("que", choices=["sinteticas", "publicas", "dientes"])
    ap.add_argument("--parte", choices=["diseno", "medida"], default="diseno")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--procesos", type=int, default=3)
    ap.add_argument("--casos", type=int, default=60, help="Campos al azar, para `dientes`.")
    args = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    trabajo = Path(tempfile.mkdtemp(dir=SALIDA, prefix="trabajo-"))
    try:
        if args.que == "dientes":
            resultado = puntua_dientes(args.casos, args.semilla)
        else:
            if args.que == "sinteticas":
                series = {e.nombre: escribe(trabajo / "series" / e.nombre, e, args.semilla + k)
                          for k, e in enumerate(EQUIPOS)}
            else:
                raiz = PUBLICAS / args.parte
                series = {n: raiz / n for n in json.loads(
                    (raiz / "series.json").read_text())["series"]}
            tareas = [(n, f) for n in series for f in (None, *FALLOS)]
            with ProcessPoolExecutor(args.procesos) as ex:
                filas = list(ex.map(
                    puntua, [series[n] for n, _ in tareas], [n for n, _ in tareas],
                    [f for _, f in tareas], [args.semilla] * len(tareas),
                    [trabajo] * len(tareas), [args.que == "sinteticas"] * len(tareas)))
            resultado = tabla(filas)
            if args.que == "sinteticas":
                buenas = {f.serie: f for f in filas if f.fallo == "ninguno"}
                resultado["max_field_error_mm"] = round(max(
                    error_del_campo(e, buenas[e.nombre]) for e in EQUIPOS), 3)
            for f in filas:
                if not (f.encontrado and f.veredicto) or f.de_mas or f.consecuencia is False:
                    print(f"  ✗ {f.serie} · {f.fallo}: encontrado={f.encontrado} de más={f.de_mas} "
                          f"veredicto={f.veredicto} consecuencia={f.consecuencia} · dijo {f.dicho}")
    finally:
        shutil.rmtree(trabajo)
    resultado = {"code": _estado_del_codigo(), "seed": args.semilla, **resultado}
    nombre = f"{args.que}-{args.parte}" if args.que == "publicas" else args.que
    ruta = SALIDA / f"{nombre}-s{args.semilla}.json"
    ruta.write_text(json.dumps(resultado, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in resultado.items() if k != "rows"}, indent=1))
    print(f"→ {ruta.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
