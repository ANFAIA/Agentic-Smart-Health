"""La capa de apariencia con los píxeles de las fotos: gaussianas pegadas al escaneo.

`apariencia` pinta la malla con un tono por diente, la fotografía con Blender y entrena gaussianas
con esas fotos. Aquí no se entrena nada ni hace falta tarjeta para pintar: cada gaussiana es un
punto de la superficie escaneada, plana y del tamaño de lo que la separa de las demás, y lleva el
color que tiene ese punto en la foto del paciente (`foto_real`). Lo que se entrena emborrona lo que
mide menos que una gaussiana; esto enseña un empaste o una mancha de dos décimas.

Necesita la red que lee las fotos (`dientes_foto`). Sin ella, o si no vale ninguna foto, quien llama
hace lo de `apariencia` y lo dice.
"""

from __future__ import annotations

import json
import platform
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .apariencia import (
    PERFIL,
    _eje_oclusal,
    _normales_de_malla,
    _oclusion_ambiental,
    _relieve_sh1,
    escribe_inria,
)
from .camara_foto import Malla, prepara_boca
from .dientes_foto import Lector
from .foto_real import (
    DE_AL_LADO,
    DE_FOTO,
    PASO_DIENTE_MM,
    Foto,
    Pintura,
    Situada,
    _lab,
    abre_foto,
    pinta,
    situa_foto,
)
from .tono_foto import (
    BRILLO_PCT,
    MINIMO_POR_TERCIO,
    TonoPieza,
    _sha256,
    ajuste_de_iluminacion,
    sondas_de_mucosa,
)

#: Cuánto mide una gaussiana a lo ancho, frente a lo que la separa de las de al lado. Con menos se
#: ve entre ellas lo de detrás, y con más se emborrona.
ANCHO = 0.70
#: Lo gruesa que es, frente a lo ancha.
GRUESO = 0.3
OPACIDAD = 0.97
#: A esta distancia de un píxel de la foto, el sombreado de los huecos ya va entero.
SOMBRA_MM = 1.5


@dataclass(frozen=True)
class ColorDeFotos:
    """Lo que se ha podido sacar de las fotos."""

    fotos: int
    """Las que se han leído."""
    situadas: int
    """Las que dan color."""
    n_gaussianas: int = 0
    de_foto: float = 0.0
    """Qué parte de la superficie de los dientes lleva su propio píxel."""
    tonos: list[TonoPieza] = field(default_factory=list)
    motivos: list[str] = field(default_factory=list)
    """Lo que tiene que saber quien revise el caso."""
    perfil: str = PERFIL


def proyecta_apariencia(
    posiciones: np.ndarray, caras: np.ndarray, etiquetas: np.ndarray, rutas: Sequence[Path],
    lector: Lector, *, otra: Malla | None = None, destino: Path | None = None,
) -> tuple[dict[str, np.ndarray] | None, ColorDeFotos]:
    """Las gaussianas de una arcada con el color de sus fotos, o `None` si no vale ninguna.

    `otra` es la arcada de enfrente, en mordida, con sus números: con las dos se sitúan más fotos.
    Con `destino` escribe `apariencia.ply`.
    """
    pos = np.asarray(posiciones, dtype=np.float64)
    tri = np.asarray(caras, dtype=np.int64)
    etq = np.asarray(etiquetas, dtype=np.int64).reshape(-1)
    nombre = "arriba" if np.median(etq[etq > 0]) < 30 else "abajo"
    if otra is not None and not (np.asarray(otra[2]) > 0).any():
        otra = None
    suya, sin_cuello = para_el_contorno((pos, tri, etq))
    enfrente, sin_el_otro = (None, set()) if otra is None else para_el_contorno(otra)
    arriba, abajo = (suya, enfrente) if nombre == "arriba" else (enfrente, suya)
    boca = prepara_boca(arriba, abajo, sin_cuello | sin_el_otro)
    fotos, situadas, huellas, motivos = [], [], [], []
    for ruta in rutas:
        # El nombre del fichero no viaja: puede llevar datos del paciente.
        huella = _sha256(ruta)
        try:
            rgb = abre_foto(ruta)
        except Exception as e:  # noqa: BLE001 - una foto rota no deja al caso sin las demás
            motivos.append(f"foto sha256:{huella[:16]}: no da color: no se puede abrir "
                           f"({type(e).__name__})")
            continue
        foto = Foto(rgb, [] if _en_gris(rgb) else lector.lee(rgb))
        situada = situa_foto(boca, foto.dientes, foto.tam)
        fotos.append(foto)
        situadas.append(situada)
        huellas.append(huella)
        if not situada.vale:
            motivos.append(f"foto sha256:{huella[:16]}: no da color: {situada.motivo}")
    pintura = pinta(*suya, boca, nombre, fotos, situadas)
    if pintura is None:
        return None, ColorDeFotos(len(rutas), 0, motivos=[
            *motivos, f"ninguna de las {len(rutas)} foto(s) encaja en el escaneo"])
    params = gaussianas(pintura)
    params |= _relieve(pintura, pos, tri, etq) | {"region_id": numeros(params["means"], pos, etq)}
    tonos, de_los_tonos = tonos_por_pieza(pintura, huellas, pos, etq)
    params |= _de_donde_sale(pintura, len(rutas), len(tonos), lector)
    en_diente = pintura.muestras.pieza > 0
    color = ColorDeFotos(
        fotos=len(rutas), situadas=len(pintura.miradas), n_gaussianas=len(pintura.rgb),
        de_foto=float((pintura.de[en_diente] == DE_FOTO).mean()), tonos=tonos,
        motivos=[*motivos, *_que_falta(pintura, fotos, situadas, nombre), *de_los_tonos])
    if destino is not None:
        escribe_inria(destino / "apariencia.ply", params)
    return params, color


def _en_gris(rgb: np.ndarray) -> bool:
    """Si es una radiografía o una foto en blanco y negro: ahí no hay color que coger."""
    return bool(np.percentile(np.ptp(rgb.astype(np.int16), axis=-1), 99.9) < 12)


def para_el_contorno(malla: Malla) -> tuple[Malla, set[int]]:
    """Un escaneo listo para leer por dónde va el borde de cada diente, y en cuáles no se sabe.

    El modelo que pone los números parte algún diente en dos, llama diente a parte de la encía y
    deja motas sueltas. La frontera entre dos dientes se lleva a su surco, el cuello también donde
    se ve, y las motas se quitan. Donde no se ve el surco del cuello, el del modelo es una
    suposición, y se dice. Solo para esto: las etiquetas del caso no cambian.
    """
    from analysis_agents.frontera import (
        COBERTURA_PLIEGUE_EXPERTO,
        FUERZA_PLIEGUE_EXPERTO,
        ancla_al_pliegue,
    )
    from analysis_agents.identidad import componente_principal
    from analysis_agents.separacion import separa_piezas

    pos, caras = np.asarray(malla[0], dtype=np.float64), np.asarray(malla[1], dtype=np.int64)
    etq, _ = separa_piezas(pos, caras, np.asarray(malla[2], dtype=np.int64).reshape(-1))
    etq, cuellos = ancla_al_pliegue(pos, caras, etq, fuerza_minima=FUERZA_PLIEGUE_EXPERTO,
                                    cobertura_minima=COBERTURA_PLIEGUE_EXPERTO)
    limpias = np.zeros_like(etq)
    for pieza in np.unique(etq[etq > 0]):
        limpias[componente_principal(pos, np.flatnonzero(etq == pieza))] = pieza
    return (pos, caras, limpias), {pieza for pieza, c in cuellos.items() if c["declined"]}


def gaussianas(pintura: Pintura) -> dict[str, np.ndarray]:
    """Una gaussiana plana por punto, tumbada en la superficie y del ancho de su separación."""
    from scipy.spatial import cKDTree

    m = pintura.muestras
    cerca, _ = cKDTree(m.puntos).query(m.puntos, k=min(5, len(m)))
    ancho = np.clip(ANCHO * cerca[:, 1:].mean(1), 0.05, 0.6)
    n = m.normales
    # El giro más corto que lleva el eje z a la normal, como `(w, x, y, z)`.
    giro = np.column_stack([1.0 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(m))])
    giro[giro[:, 0] < 1e-6] = [0.0, 1.0, 0.0, 0.0]
    giro /= np.linalg.norm(giro, axis=1, keepdims=True)
    return {
        "means": m.puntos.astype(np.float32), "quats": giro.astype(np.float32),
        "scales": np.log(np.column_stack([ancho, ancho, GRUESO * ancho])).astype(np.float32),
        "opacities": np.full(len(m), np.log(OPACIDAD / (1 - OPACIDAD)), dtype=np.float32),
        "colors": np.clip(pintura.rgb, 0.0, 1.0).astype(np.float32),
        # Ya está en milímetros y en las coordenadas del escaneo.
        "scan_scale": np.asarray(1.0), "scan_offset": np.zeros(3),
    }


def numeros(centros: np.ndarray, vertices: np.ndarray, etiquetas: np.ndarray) -> np.ndarray:
    """El diente de cada gaussiana: el que tiene ahí el escaneo, porque no se han movido de él."""
    from scipy.spatial import cKDTree

    _, cual = cKDTree(np.asarray(vertices, dtype=np.float64)).query(centros)
    return np.asarray(etiquetas).reshape(-1)[cual].astype(np.int16)


def _relieve(pintura: Pintura, pos: np.ndarray, caras: np.ndarray,
             etq: np.ndarray) -> dict[str, np.ndarray]:
    """El relieve y la sombra de los huecos."""
    from scipy.spatial import cKDTree

    m = pintura.muestras
    _, vertice = cKDTree(pos).query(m.puntos)
    # En un píxel de la foto el fondo de un surco ya sale oscuro: no se oscurece otra vez.
    sombra = _oclusion_ambiental(pos, _normales_de_malla(pos, caras))[vertice]
    lejos, _ = cKDTree(m.puntos[pintura.de == DE_FOTO]).query(m.puntos)
    salida = {"ao": 1.0 - (1.0 - sombra) * np.clip(lejos / SOMBRA_MM, 0.0, 1.0)}
    normales, sh1 = _relieve_sh1(m.puntos, m.puntos, m.normales, np.clip(pintura.rgb, 0.0, 1.0),
                                 eje_rasante=_eje_oclusal(pos, etq))
    if normales is not None and sh1 is not None:
        salida |= {"normales": normales, "sh1": sh1}
    return salida


def _de_donde_sale(pintura: Pintura, fotos: int, tonos: int,
                   lector: Lector) -> dict[str, np.ndarray]:
    """Lo que dice de sí misma la capa: viaja con ella y de ahí salen su cabecera y su ficha."""
    de = pintura.de
    diente = pintura.muestras.pieza > 0
    programas = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        programas["torch"] = version("torch")
    except PackageNotFoundError:
        programas["torch"] = "unknown"
    proceso = {
        "operation": "photo-projection", "agent": "gaussian-engine.apariencia_foto",
        "reproducibility": "deterministic", "weights_sha256": lector.sha256,
        "software": programas,
        # Con tarjeta y sin ella la red no dibuja exactamente lo mismo.
        "parameters": {"photographs": fotos, "photographs_used": len(pintura.miradas),
                       "gaussians": len(de), "device": lector.dispositivo},
    }
    return {
        "fotos_proyectadas": np.asarray(len(pintura.miradas), dtype=np.int64),
        "fotos_leidas": np.asarray(fotos, dtype=np.int64),
        "n_de_foto": np.asarray(int((de == DE_FOTO).sum()), dtype=np.int64),
        "n_diente": np.asarray(int(diente.sum()), dtype=np.int64),
        "n_diente_de_foto": np.asarray(int((diente & (de == DE_FOTO)).sum()), dtype=np.int64),
        "n_de_al_lado": np.asarray(int((de == DE_AL_LADO).sum()), dtype=np.int64),
        "n_vistas": np.asarray(0, dtype=np.int32), "iteraciones": np.asarray(0, dtype=np.int32),
        # De qué diente es cada tono se ha comprobado contra el escaneo.
        "tonos_contra_escaneo": np.asarray(1, dtype=np.int64),
        "n_piezas_con_tono": np.asarray(tonos, dtype=np.int64),
        "uses_inferred_labels": np.asarray(True),
        "processing_json": np.frombuffer(json.dumps(proceso).encode(), dtype=np.uint8),
    }


# ── El tono de cada diente ──────────────────────────────────────────────────────────────

def tonos_por_pieza(pintura: Pintura, huellas: Sequence[str], pos: np.ndarray,
                    etq: np.ndarray) -> tuple[list[TonoPieza], list[str]]:
    """El color de cada diente por tercios, de la foto de frente o de lado que mejor lo ve.

    Es el dato que se guarda, y se mide como siempre: la mediana de los píxeles de cada tercio, y
    la caída del flash descontada con la encía que tiene al lado (`tono_foto`).
    """
    m = pintura.muestras
    eje = _eje_oclusal(pos, etq)
    lecturas: list[tuple[int, int, np.ndarray, int, np.ndarray | None]] = []
    for k, mirada in pintura.miradas.items():
        camara = pintura.encajes[k].camara
        # La cara de masticar no tiene tercios.
        if abs((camara.giro @ eje)[2]) > 0.6:
            continue
        for pieza in np.unique(m.pieza[mirada.clase == 1]):
            suyos = np.flatnonzero((m.pieza == pieza) & (mirada.clase == 1))
            sonda = np.flatnonzero((m.vecino == pieza) & (mirada.clase == 2))
            lecturas.append((
                int(pieza), k, suyos, int(len(suyos) * (PASO_DIENTE_MM * camara.escala) ** 2),
                np.median(mirada.color[sonda], axis=0) if len(sonda) >= 30 else None))
    dientes, encias, cuales = [], [], []
    for pieza, k, suyos, _, encia in lecturas:
        if encia is not None:
            dientes.append(np.median(pintura.miradas[k].color[suyos], axis=0))
            encias.append(encia)
            cuales.append((pieza, k))
    sirven = sondas_de_mucosa(dientes, encias)
    ajuste = ajuste_de_iluminacion([d for d, s in zip(dientes, sirven, strict=True) if s],
                                   [e for e, s in zip(encias, sirven, strict=True) if s])
    factores = {}
    if ajuste is not None:
        referencia, pendiente = ajuste
        factores = {c: (referencia / e) ** pendiente
                    for c, e, s in zip(cuales, encias, sirven, strict=True) if s}
    mejor: dict[int, TonoPieza] = {}
    for pieza, k, suyos, pixeles, _ in lecturas:
        factor = factores.get((pieza, k))
        altura = m.al_cuello[suyos]
        lab = _lab(pintura.miradas[k].color[suyos] * (1.0 if factor is None else factor))
        sin_brillo = lab[:, 0] <= np.percentile(lab[:, 0], BRILLO_PCT)
        cortes = np.quantile(altura, [1 / 3, 2 / 3])
        tercios = [sin_brillo & x for x in (altura < cortes[0],
                                            (altura >= cortes[0]) & (altura < cortes[1]),
                                            altura >= cortes[1])]
        if min(t.sum() for t in tercios) < MINIMO_POR_TERCIO:
            continue
        if pieza not in mejor or pixeles > mejor[pieza].n_pixeles:
            mejor[pieza] = TonoPieza(
                pieza, np.stack([np.median(lab[t], axis=0) for t in tercios]), pixeles,
                huellas[k], None if factor is None or ajuste is None else
                (float(ajuste[1][0]), float(ajuste[1][1]), float(ajuste[1][2])))
    motivos = []
    if mejor and ajuste is None:
        motivos.append("tono sin corregir de iluminacion: pocos dientes tienen al lado encia que "
                       "sirva de referencia. Los colores guardados llevan dentro lo lejos que le "
                       "llego el flash a cada pieza y NO son comparables entre si")
    return [mejor[p] for p in sorted(mejor)], motivos


def _que_falta(pintura: Pintura, fotos: Sequence[Foto], situadas: Sequence[Situada],
               nombre: str) -> list[str]:
    """Lo que no se pinta con una foto, y dónde la foto y el escaneo no dicen lo mismo."""
    m, motivos = pintura.muestras, []
    con = {int(p) for p in np.unique(m.pieza[(m.pieza > 0) & (pintura.de == DE_FOTO)])}
    sin = sorted({int(p) for p in np.unique(m.pieza[m.pieza > 0])} - con)
    if sin:
        motivos.append("sin color en ninguna foto: FDI " + ", ".join(map(str, sin))
                       + ". Van pintadas con la mediana de las demas, que NO es su color")
    distintos: Counter[tuple[int, int]] = Counter()
    for foto, situada in zip(fotos, situadas, strict=True):
        encaje = getattr(situada, nombre)
        if encaje is not None:
            distintos.update((foto.dientes[i].fdi, c.pieza) for i, c in encaje.caidas.items()
                             if c.pieza != foto.dientes[i].fdi and c.mm < 0.5 and c.dentro > 0.75)
    if distintos:
        motivos.append(
            "el numero no es el mismo en la foto y en el escaneo: "
            + "; ".join(f"en {n} foto(s) se lee el {a} donde el escaneo dice {b}"
                        for (a, b), n in sorted(distintos.items()))
            + ". Una de las dos numeraciones esta mal. Esas piezas no se pintan con la foto")
    return motivos

