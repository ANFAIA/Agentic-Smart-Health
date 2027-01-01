"""Si unas etiquetas del escáner son las que escribió el modelo y, si no, quién las cambió.

El modelo pone el número de cada diente, y una persona puede corregir después dónde acaba alguno.
Sin esto las dos cosas salían a nombre del modelo. Hacen falta dos piezas:

- **Una huella.** `segmentar_fdi.py` guarda sus etiquetas con la de lo que escribe (`guarda`), y
  antes de usarlas se comprueba que sigan siendo esas (`comprueba`). Así un cambio se nota aunque
  nadie lo cuente.
- **Una declaración.** Quien corrige dice quién es, cuándo lo hizo y de dónde sale. La escribe
  `scripts/declara_correccion.py`, que cuenta él solo qué dientes cambiaron y cuánto (`declara`).

Aquí no hay modelo ni geometría: solo se comparan códigos, vértice a vértice.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Lo que se añade al `fdi_<arcada>.json`.
ESCRITAS = "labels_sha256"  # la huella de lo que escribió el modelo
CORRECCIONES = "corrections"  # diente → quién, cuándo, de dónde y cuántos vértices
CORREGIDAS = "corrected_labels_sha256"  # la huella de las etiquetas de las que habla lo anterior

# Lo que se sabe de unas etiquetas, con las palabras que viajan en el contenedor.
IGUALES, CAMBIADAS, SIN_COMPROBAR = "unchanged", "changed", "unverifiable"

_MOTIVO = "etiquetas del escáner: "

Correcciones = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class Origen:
    """De dónde salen unas etiquetas."""

    estado: str
    correcciones: Correcciones = field(default_factory=dict)
    modelo: np.ndarray | None = None  # las que escribió el modelo, si hay corrección
    motivos: list[str] = field(default_factory=list)  # lo que tiene que mirar una persona


def huella(etiquetas: np.ndarray) -> str:
    """SHA-256 de los códigos, en `int16` y en el orden de los vértices.

    De los códigos y no del fichero: los mismos guardados con otro tipo de número darían otra.
    """
    codigos = np.asarray(etiquetas).astype("<i2")
    if not np.array_equal(codigos, etiquetas):
        raise ValueError("hay etiquetas que no son el código de un diente")
    return hashlib.sha256(codigos.tobytes()).hexdigest()


def _al_lado(etiquetas: Path, nombre: str) -> Path:
    """`etiquetas_upper.npy` → el fichero de la misma carpeta que empieza por `nombre`."""
    return etiquetas.with_name(etiquetas.name.replace("etiquetas_", nombre, 1))


def registro_de(etiquetas: Path) -> dict[str, Any]:
    """El `fdi_<arcada>.json` que va junto a unas etiquetas, o vacío si no está."""
    ruta = _al_lado(etiquetas, "fdi_").with_suffix(".json")
    if "etiquetas_" not in etiquetas.name or not ruta.is_file():
        return {}
    registro: dict[str, Any] = json.loads(ruta.read_text(encoding="utf-8"))
    return registro


def _escribe_registro(etiquetas: Path, registro: dict[str, Any]) -> Path:
    destino = _al_lado(etiquetas, "fdi_").with_suffix(".json")
    destino.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
    return destino


def guarda(carpeta: Path, arcada: str, etiquetas: np.ndarray, registro: dict[str, Any]) -> Path:
    """Escribe las etiquetas del modelo y su JSON, con la huella. Devuelve la ruta del JSON."""
    ruta = carpeta / f"etiquetas_{arcada}.npy"
    np.save(ruta, etiquetas)
    return _escribe_registro(ruta, {**registro, ESCRITAS: huella(etiquetas)})


def cambiados(modelo: np.ndarray, corregidas: np.ndarray,
              finales: np.ndarray | None = None) -> dict[int, int]:
    """Diente → vértices que una persona le puso o le quitó. El que pasa de uno a otro, en los dos.

    Con `finales`, solo los que siguen como los dejó: la limpieza de `caso_completo.py` va detrás
    de la corrección y puede deshacer alguno.
    """
    suyos = modelo != corregidas
    if finales is not None:
        suyos &= finales == corregidas
    codigos, cuantos = np.unique(np.concatenate([modelo[suyos], corregidas[suyos]]),
                                 return_counts=True)
    return {int(c): int(n) for c, n in zip(codigos, cuantos, strict=True) if c > 0}


def comprueba(ruta: Path, etiquetas: np.ndarray) -> Origen:
    """Si esas etiquetas son las que escribió el modelo y, si no, si consta quién las corrigió.

    ⚠️ Las de antes de que existiera la huella no se pueden comprobar. Se dice eso, y no que alguien
    las cambiara.
    """
    registro = registro_de(ruta)
    escritas, declaradas = registro.get(ESCRITAS), registro.get(CORRECCIONES) or {}
    estado = (SIN_COMPROBAR if not escritas else
              IGUALES if huella(etiquetas) == escritas else CAMBIADAS)
    motivos = []
    if estado == SIN_COMPROBAR:
        que = "hay más cambios que los declarados" if declaradas else "alguien las ha cambiado"
        motivos.append(_MOTIVO + "no llevan al lado la huella de las que escribió el modelo, así "
                       f"que no se puede comprobar si {que}. El contenedor lo dice")
    if declaradas and estado != IGUALES:
        copia = _al_lado(ruta, "etiquetas_modelo_")
        modelo = np.load(copia) if copia.is_file() else None
        if (modelo is not None and len(modelo) == len(etiquetas)
                and registro.get(CORREGIDAS) == huella(etiquetas)
                and escritas in (None, huella(modelo))
                and {str(c) for c in cambiados(modelo, etiquetas)} == set(declaradas)):
            return Origen(estado, declaradas, modelo, motivos)
        motivos.append(_MOTIVO + "la corrección que llevan declarada no es de estas, o falta al "
                       "lado la copia de las del modelo. No se guarda. Hay que volver a declararla "
                       "con `scripts/declara_correccion.py`")
    elif estado == CAMBIADAS:
        motivos.append(_MOTIVO + "no son las que escribió el modelo, y nadie ha declarado qué "
                       "dientes corrigió ni quién es. El contenedor lo dice. Se declara con "
                       "`scripts/declara_correccion.py`")
    return Origen(estado, motivos=motivos)


def las_que_llegan(origen: Origen, etiquetas: np.ndarray,
                   finales: np.ndarray) -> tuple[Correcciones, list[str]]:
    """Las correcciones, contando solo los vértices que en `finales` siguen como los dejó quien
    corrigió. Y, si la limpieza ha deshecho alguno, el motivo para la revisión.
    """
    if origen.modelo is None:
        return {}, []
    hechos = cambiados(origen.modelo, etiquetas)
    quedan = cambiados(origen.modelo, etiquetas, finales)
    llegan = {c: {**dato, "vertices_changed": quedan[int(c)]}
              for c, dato in origen.correcciones.items()
              if int(c) in quedan and int(c) in finales}
    deshechos = [f"{n - quedan.get(c, 0)} de {n} vértices en la {c}"
                 for c, n in sorted(hechos.items()) if n > quedan.get(c, 0)]
    return llegan, [_MOTIVO + "la limpieza ha deshecho parte de lo que corrigió una persona: "
                    + "; ".join(deshechos)] if deshechos else []


def declara(partida: Path, corregidas: Path, quien: dict[str, Any]) -> Correcciones:
    """Escribe junto a las etiquetas corregidas quién las corrigió, y una copia de las del modelo.

    `partida` son las que había antes: las del modelo, o unas que ya había corregido otra persona.
    En ese caso, el diente que ahora no se toca sigue a nombre de quien lo corrigió.
    """
    registro, antes, nuevas = registro_de(partida), np.load(partida), np.load(corregidas)
    if not registro:
        raise ValueError(f"junto a {partida.name} no está el JSON que escribe segmentar_fdi.py")
    if corregidas.name != partida.name:
        raise ValueError(f"las corregidas tienen que llamarse {partida.name}, en otra carpeta")
    if registro_de(corregidas).get(CORRECCIONES):
        raise ValueError("esas etiquetas ya llevan una declaración al lado. Otra corrección va en "
                         "otra carpeta, y parte de estas")
    if len(antes) != len(nuevas):
        raise ValueError(f"hay {len(antes):,} etiquetas de partida y {len(nuevas):,} corregidas: "
                         "no son del mismo escaneo")
    origen = comprueba(partida, antes)
    if not origen.correcciones and (origen.estado == CAMBIADAS or (
            origen.estado == SIN_COMPROBAR and registro.get(CORRECCIONES))):
        raise ValueError("las de partida ya están cambiadas y no consta quién lo hizo. Hay que "
                         "partir de las que escribió segmentar_fdi.py")
    modelo = antes if origen.modelo is None else origen.modelo
    ahora = cambiados(antes, nuevas)
    if not ahora:
        raise ValueError("las etiquetas corregidas son iguales que las de partida")
    # Un diente que ya no está no ha cambiado de borde, y el contenedor no admite su corrección.
    if faltan := [str(c) for c in np.setdiff1d(modelo, nuevas) if c > 0]:
        raise ValueError(f"en las corregidas ya no está el {', '.join(faltan)}. Esto es para el "
                         "borde de un diente. Para quitarlo o cambiarle el número hay que volver a "
                         "numerar con la lista de piezas (segmentar_fdi.py --denticion)")
    declaradas = {
        str(c): {**(quien if c in ahora else origen.correcciones[str(c)]), "vertices_changed": n}
        for c, n in cambiados(modelo, nuevas).items()}
    registro |= {CORRECCIONES: declaradas, CORREGIDAS: huella(nuevas)}
    np.save(_al_lado(corregidas, "etiquetas_modelo_"), modelo)
    _escribe_registro(corregidas, registro)
    return declaradas
