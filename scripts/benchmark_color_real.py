#!/usr/bin/env python
"""benchmark_color_real.py — ¿Cae cada foto en su diente, y se parece lo pintado a la foto?

    ~/.venvs/dental-gpu/bin/python scripts/benchmark_color_real.py lee diseno
    uv run python scripts/benchmark_color_real.py mide diseno --procesos 4
    uv run python scripts/benchmark_color_real.py resume diseno
    uv run python scripts/benchmark_color_real.py dibuja diseno F4786

Con pacientes de Bite2Text: su escaneo, numerado por el modelo; sus fotos, como las entregó la
clínica; y lo que marcó en ellas un ortodoncista (IOP-Compass), que aquí solo sirve para corregir.
Qué se mide y qué tiene que cumplirse está en `docs/research/fotos-sobre-el-escaneo.md`, escrito
antes de medir. El examen se mide una sola vez y desde un commit limpio.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = "Checks that photo pixels land on the right scanned tooth, against expert outlines."
RAIZ = Path(__file__).resolve().parents[1]
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from gaussian_engine import foto_real as fr  # noqa: E402
from gaussian_engine.apariencia_foto import (  # noqa: E402
    gaussianas,
    para_el_contorno,
)
from gaussian_engine.camara_foto import (  # noqa: E402
    Boca,
    Camara,
    Malla,
    Postura,
    aparta,
    prepara_boca,
    situa,
)
from gaussian_engine.dientes_foto import DienteFoto, en_espejo  # noqa: E402


def _carga(nombre: str):  # type: ignore[no-untyped-def]
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


iop = _carga("fotos_iop")
PESOS = iop.SALIDA / "red/dientes-foto-1.pt"
#: Con qué pesos se mide el examen.
PESOS_SHA256 = "c4ada4eb372d60d1bd13b56593c07310f42e2fa804a090a512a244f31e3b02b9"
ESCANEOS = RAIZ / "data/processed/benchmark-mordida"
PARTES = ("diseno", "examen")
UNA_VEZ = ("examen",)
ARCADAS = {"arriba": "upper", "abajo": "lower"}

# ── Lo que tiene que cumplirse ──────────────────────────────────────────────────────────
#: 1. Ninguna foto entera mal puesta, y como mucho esta parte de las piezas pintadas.
PIEZAS_MAL_MAXIMO = 1 / 200
#: Si el borde de un diente del escaneo no se aparta más de esto del que dibujó el experto, es el
#: mismo diente, aunque cada uno le dé un número.
MISMO_DIENTE_MM = 0.5
#: 3. Fotos que dan color y pacientes que se quedan sin ninguna.
FOTOS_MINIMO, SIN_NADA_MAXIMO = 0.80, 0.10
#: 4. Lo que se aparta el borde de cada pieza del que dibujó el experto: la mitad, y 99 de cada 100.
CONTORNO_MEDIANA_MM, CONTORNO_PEOR_MM = 0.15, 0.60
#: 5. Comparaciones en que se parece más a la foto que con tres tonos, y cuánto baja el error.
GANA_MINIMO, RAZON_MAXIMA = 0.80, 0.90

#: Para decir que los autores se equivocaron de lado con una foto. Con los contornos del experto,
#: como la dejaron encaja estas veces peor que al darle la vuelta.
MARCA_DEL_REVES = 1.5

#: A cuántos píxeles por milímetro se compara lo pintado con la foto.
PX_MM = 7.0
#: Cuánto se mete uno en el contorno del experto para comparar colores.
DENTRO_MM = 0.25
#: Píxeles comparables que tiene que haber en una foto.
MINIMO_COMPARABLE = 1_000


# ── Los datos ───────────────────────────────────────────────────────────────────────────

def escaneo(caso: str, arcada: str) -> tuple[Malla, set[int]]:
    """Una arcada con los números del modelo, y en qué dientes no se sabe por dónde va el cuello."""
    for parte in ("diseno", "medida"):
        ruta = ESCANEOS / parte / caso / f"segmentacion_{ARCADAS[arcada]}.npz"
        if ruta.is_file():
            with np.load(ruta) as z:
                return para_el_contorno((z["V"], z["F"], z["limpias"]))
    raise FileNotFoundError(f"{caso}: sin escaneo numerado")


def boca_de(caso: str) -> tuple[Boca, dict[str, Malla]]:
    (arriba, una), (abajo, otra) = (escaneo(caso, nombre) for nombre in ARCADAS)
    return prepara_boca(arriba, abajo, una | otra), {"arriba": arriba, "abajo": abajo}


def _area(c: np.ndarray) -> float:
    x, y = c.T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2


def verdad(caso: str, vista: str, tam: tuple[int, int]) -> dict[str, Any] | None:
    """Lo que marcó el experto, en una foto de ese tamaño, y si la clínica la entregó del revés."""
    from PIL import Image, ImageOps

    suyas, aqui = iop.marcas(caso, vista), iop.marcas_en_la_foto(caso, vista)
    if not suyas or not aqui:
        return None
    with Image.open(iop.foto_de_la_clinica(caso, vista)) as im:
        ancho = ImageOps.exif_transpose(im).size[0]
    k = tam[0] / ancho
    # Entre la foto corregida y la entregada solo cambia la postura: se mira con el diente mayor.
    f = max(suyas, key=lambda x: max(abs(_area(c)) for c in suyas[x]))
    i = int(np.argmax([abs(_area(c)) for c in suyas[f]]))
    a, b = suyas[f][i], aqui[f][i]
    espejo = _area(a) * _area(b) < 0
    va, vb = (x[len(x) // 2] - x[0] for x in (a * [-1, 1] if espejo else a, b))
    giro = np.degrees(np.arctan2(va[0] * vb[1] - va[1] * vb[0], va @ vb))
    return {"contornos": {n: [c * k for c in cs] for n, cs in aqui.items()}, "espejo": espejo,
            "giro": int(round(giro / 90.0)) % 4}


def _a_lista(dientes: Sequence[DienteFoto]) -> list[dict[str, Any]]:
    return [{"fdi": d.fdi, "confianza": round(d.confianza, 4),
             "contorno": np.round(d.contorno, 1).tolist()} for d in dientes]


def _de_lista(lista: list[dict[str, Any]]) -> list[DienteFoto]:
    return [DienteFoto(d["fdi"], d["confianza"], np.array(d["contorno"])) for d in lista]


def carpeta(parte: str, que: str) -> Path:
    return iop.SALIDA / que / parte


def _carpeta_nueva(parte: str, que: str) -> Path:
    """Dónde se escribe, y con qué código. El examen, una sola vez y sin nada a medias."""
    from caso_completo import entorno_de_software, revision_de_codigo

    codigo, salida = revision_de_codigo(), carpeta(parte, que)
    hecho = salida / "codigo.json"
    if parte in UNA_VEZ:
        if not codigo["git_head"] or codigo["git_dirty"] is not False:
            raise SystemExit("⚠ el examen se mide desde un commit limpio, y este no lo es o git no "
                             "lo dice")
        if hecho.is_file() and json.loads(hecho.read_text()) != codigo:
            raise SystemExit("⚠ el examen ya se empezó a medir con otro código")
    salida.mkdir(parents=True, exist_ok=True)
    _escribe(hecho, codigo)
    _escribe(salida / "entorno.json", entorno_de_software())
    return salida


def _escribe(ruta: Path, datos: Any) -> None:
    """Entero o nada: lo que se corta a medias no se da por hecho."""
    a_medias = ruta.with_suffix(".a-medias")
    a_medias.write_text(json.dumps(datos))
    a_medias.replace(ruta)


def _por_que(e: Exception, la_maquina: type[Exception] = MemoryError) -> str:
    """Por qué no se ha podido con una foto o con un paciente, para contarlo.

    Si lo que falla es la máquina, no se apunta nada y se para: al volver a lanzarlo puede salir.
    """
    if isinstance(e, MemoryError | la_maquina):
        raise e
    return f"{type(e).__name__}: {e}"


def lee(parte: str, pesos: Path) -> None:
    """Lee las fotos con la red, tal cual y del revés, y guarda lo que ha leído."""
    from gaussian_engine.dientes_foto import carga

    lector = carga(pesos)
    if parte in UNA_VEZ and lector.sha256 != PESOS_SHA256:
        raise SystemExit("⚠ el examen se mide con los pesos que dice `PESOS_SHA256`")
    destino = _carpeta_nueva(parte, "lecturas")
    t = time.perf_counter()
    casos = iop.reparto()[parte]
    for n, caso in enumerate(casos):
        ruta = destino / f"{caso}.json"
        if ruta.is_file() and json.loads(ruta.read_text())["weights_sha256"] == lector.sha256:
            continue
        fotos = {}
        for vista in iop.VISTAS:
            foto = iop.foto_de_la_clinica(caso, vista)
            if foto is None:
                continue
            try:
                rgb = fr.abre_foto(foto)
                fotos[vista] = {"tam": [rgb.shape[1], rgb.shape[0]],
                                "tal_cual": _a_lista(lector.lee(rgb)),
                                "del_reves": _a_lista(lector.lee(np.rot90(rgb, 2).copy()))}
            except Exception as e:  # noqa: BLE001 - una foto que falla no para a las demás
                fotos[vista] = {"error": _por_que(e, RuntimeError)}
        _escribe(ruta, {"weights_sha256": lector.sha256, "fotos": fotos})
        if n % 20 == 19:
            print(f"{n + 1} de {len(casos)}  {time.perf_counter() - t:.0f} s", flush=True)


def lectura_del_experto(caso: str) -> dict[str, Any]:
    """Lo que leería una red perfecta: las marcas, con los números que se ven en la foto."""
    fotos = {}
    for vista in iop.VISTAS:
        foto = iop.foto_de_la_clinica(caso, vista)
        if foto is None:
            continue
        alto, ancho = fr.abre_foto(foto).shape[:2]
        v = verdad(caso, vista, (ancho, alto))
        if v is None:
            continue
        dientes = [DienteFoto(n, 1.0, max(cs, key=lambda c: abs(_area(c))))
                   for n, cs in sorted(v["contornos"].items())]
        if v["espejo"]:
            dientes = [replace(d, fdi=e.fdi) for d, e in zip(dientes, en_espejo(dientes, 0),
                                                             strict=True)]
        vuelta = [replace(d, contorno=np.array([ancho, alto]) - d.contorno) for d in dientes]
        fotos[vista] = {"tam": [ancho, alto], "tal_cual": _a_lista(dientes),
                        "del_reves": _a_lista(vuelta)}
    return {"weights_sha256": None, "fotos": fotos}


# ── Cada paciente ───────────────────────────────────────────────────────────────────────

def _sin_posibilidad(p: Postura) -> bool:
    """Si ninguna cámara encaja ni de lejos: entonces no hace falta mirarla en espejo."""
    return all(not x or x[0].nota > 1.3 * t for x, t in (
        (p.juntas, fr.NOTA_MAXIMA), (p.arriba, fr.NOTA_MAXIMA_DE_UNA),
        (p.abajo, fr.NOTA_MAXIMA_DE_UNA)))


def _errores(derecha: Postura, espejo: Postura | None = None) -> dict[str, list[float]]:
    """Lo que se aparta cada arcada, y las dos juntas, en mm, y su nota."""
    return {lado + n: [round(x, 3) for e in getattr(p, n)[:1] for x in (e.error, e.nota)]
            for p, lado in ((derecha, ""), (espejo, "mirrored_")) if p is not None
            for n in ("arriba", "abajo", "juntas")}


#: Con qué se sitúa la foto: las dos arcadas, o una sola, que es lo normal en un caso.
CON = ("las dos", "arriba", "abajo")


def _decide(boca: Boca, dientes: list[DienteFoto], tam: tuple[int, int], derecha: Postura,
            espejo: Postura) -> dict[str, fr.Situada]:
    """Si la foto vale teniendo las dos arcadas, y si se tuviera solo una."""
    salida = {"las dos": fr.decide(boca, dientes, tam, derecha, espejo)}
    nada: dict[str, Any] = {"arriba": [], "abajo": [], "juntas": []}
    for nombre in ARCADAS:
        una = Boca(**{**dict.fromkeys(nada), nombre: getattr(boca, nombre)})
        salida[nombre] = fr.decide(una, dientes, tam, *(
            Postura(**{**nada, nombre: getattr(p, nombre)}) for p in (derecha, espejo)))
    return salida


def _no_debe(boca: Boca, dientes: list[DienteFoto],
             tam: tuple[int, int]) -> tuple[dict[str, str], dict[str, list[float]]]:
    """Por qué se rechaza una foto que no tiene que dar color, y cuánto se aparta.

    El porqué va vacío si se ha colado.
    """
    derecha = situa(boca, dientes, tam)
    if _sin_posibilidad(derecha):
        return dict.fromkeys(CON, fr.NO_ENCAJA), _errores(derecha)
    espejo = situa(boca, en_espejo(dientes, tam[0]), tam)
    return ({k: s.motivo for k, s in _decide(boca, dientes, tam, derecha, espejo).items()},
            _errores(derecha, espejo))


def mide_caso(trabajo: tuple[str, str, str, bool]) -> dict[str, Any]:
    """Todo lo que hace falta de un paciente. `otro` es de quien se le prestan las fotos.

    Si algo falla, ninguna de sus fotos da color, y se dice por qué.
    """
    parte, caso, otro, experto = trabajo
    t0 = time.perf_counter()

    def lecturas(de: str) -> dict[str, Any]:
        if experto:
            return lectura_del_experto(de)["fotos"]
        return json.loads((carpeta(parte, "lecturas") / f"{de}.json").read_text())["fotos"]

    try:
        fila = _mide(caso, lecturas(caso), lecturas(otro))
    except Exception as e:  # noqa: BLE001 - un paciente que falla no para a los demás
        por_que = _por_que(e)
        fila = {"case": caso, "error": por_que, "jaws": {}, "somebody_else": {}, "photos": {
            v: {"error": por_que} for v in iop.VISTAS if iop.foto_de_la_clinica(caso, v)}}
    fila["seconds"] = round(time.perf_counter() - t0, 1)
    return fila


def _mide(caso: str, suyas: dict[str, Any], de_otro: dict[str, Any]) -> dict[str, Any]:
    boca, mallas = boca_de(caso)
    fila: dict[str, Any] = {"case": caso, "photos": {}, "jaws": {}, "somebody_else": {},
                            "somebody_else_misfit": {}}
    vistas, fotos, situadas, verdades = [], [], [], []
    for vista, leida in suyas.items():
        if "error" not in leida:
            try:
                fila["photos"][vista], foto, s, v = _mide_foto(boca, caso, vista, leida)
            except Exception as e:  # noqa: BLE001 - una foto que falla no para a las demás
                leida = {"error": _por_que(e)}
        if "error" in leida:
            fila["photos"][vista] = {"error": leida["error"]}
            continue
        vistas.append(vista)
        fotos.append(foto)
        situadas.append(s)
        verdades.append(v)
    for vista, x in de_otro.items():
        if "error" not in x:
            fila["somebody_else"][vista], fila["somebody_else_misfit"][vista] = _no_debe(
                boca, _de_lista(x["tal_cual"]), tuple(x["tam"]))
    for nombre, malla in mallas.items():
        m = fr.muestrea(*malla)
        miradas, encajes = fr.mira_fotos(m, getattr(boca, nombre), nombre, fotos, situadas)
        pintura = fr.colorea(m, miradas, encajes)
        diente = m.pieza > 0
        fila["jaws"][nombre] = {
            "teeth": [int(x) for x in np.unique(m.pieza[diente])],
            "own_pixel": 0.0 if pintura is None else round(
                float((pintura.de[diente] == fr.DE_FOTO).mean()), 3),
            "painted": {vistas[k]: _donde_cae(boca, nombre, m, x, encajes[k].camara, fotos[k],
                                              verdades[k])
                        for k, x in miradas.items()},
            "compared": {vistas[k]: _comparada(m, miradas, encajes, k, fotos[k], verdades[k])
                         for k in miradas if len(miradas) > 1}}
    return fila


def _mide_foto(boca: Boca, caso: str, vista: str, leida: dict[str, Any]
               ) -> tuple[dict[str, Any], fr.Foto, fr.Situada, dict[str, Any] | None]:
    """Si una foto da color, y si lo da cuando no tiene que darlo."""
    tam = tuple(leida["tam"])
    dientes, reves = (_de_lista(leida[k]) for k in ("tal_cual", "del_reves"))
    v = verdad(caso, vista, tam)
    derecha, espejo = situa(boca, dientes, tam), situa(boca, en_espejo(dientes, tam[0]), tam)
    decidido = _decide(boca, dientes, tam, derecha, espejo)
    s = decidido["las dos"]
    volteada = _decide(boca, en_espejo(dientes, tam[0]), tam, espejo, derecha)
    del_reves, lo_mal = _no_debe(boca, reves, tam)
    fila = {
        "teeth_read": len(dientes), "rejected": {k: x.motivo for k, x in decidido.items()},
        "mirrored_by_clinic": None if v is None else v["espejo"],
        "quarter_turns_by_clinic": None if v is None else v["giro"],
        "mirrored_rejected": {k: x.motivo for k, x in volteada.items()},
        "upside_down_rejected": del_reves,
        "misfit": _errores(derecha, espejo), "upside_down_misfit": lo_mal,
        "confirmed": {k: _confirmados(x, dientes, v) for k, x in decidido.items()},
        "marks_flipped": _marcas_del_otro_lado(boca, caso, vista, v,
                                               any(x.vale for x in volteada.values())),
        "numbers": _numeros(s, dientes, v)}
    return fila, fr.Foto(fr.abre_foto(iop.foto_de_la_clinica(caso, vista)), dientes), s, v


def _confirmados(s: fr.Situada, dientes: list[DienteFoto],
                 v: dict[str, Any] | None) -> list[int] | None:
    """Cuántos dientes se pueden pintar, y en cuántos de ellos el experto puso otro número."""
    if v is None:
        return None
    return [len(s.firmes), sum(p != _de_quien(v, dientes[i].contorno) for p, i in s.firmes.items())]


def _marcas_del_otro_lado(boca: Boca, caso: str, vista: str, v: dict[str, Any] | None,
                          volteada_vale: bool) -> bool:
    """Si los autores se equivocaron de lado con esta foto: sus números son los del otro.

    O voltearon una que estaba bien, o dejaron en espejo una que lo estaba. Lo dicen el escaneo y
    los contornos del experto, sin que intervenga lo que ha leído la red: como la dejaron no encaja,
    y al otro lado, sí. Se mira en las que voltearon, que son pocas, y en las que el programa da por
    buenas al voltearlas. Con las dos arcadas a la vez, o con la que sale.
    """
    if v is None or not (v["espejo"] or volteada_vale):
        return False
    leida = lectura_del_experto(caso)["fotos"][vista]
    dientes, tam = _de_lista(leida["tal_cual"]), tuple(leida["tam"])
    tal_cual, volteada = situa(boca, dientes, tam), situa(boca, en_espejo(dientes, tam[0]), tam)
    como_ellos, al_otro = (volteada, tal_cual) if v["espejo"] else (tal_cual, volteada)
    for cual in ("juntas", "arriba", "abajo"):
        uno, otro = getattr(al_otro, cual), getattr(como_ellos, cual)
        if uno and otro:
            tope = fr.NOTA_MAXIMA if cual == "juntas" else fr.NOTA_MAXIMA_DE_UNA
            return bool(uno[0].nota <= tope and otro[0].nota >= MARCA_DEL_REVES * uno[0].nota)
    return False


def _numeros(s: fr.Situada, dientes: list[DienteFoto], v: dict[str, Any] | None) -> list[Any]:
    """De cada diente situado: su número en el escaneo, el que lee la red y el del experto."""
    if v is None:
        return []
    salida = []
    for encaje in (s.arriba, s.abajo):
        for i, c in (encaje.caidas if encaje else {}).items():
            salida.append([c.pieza, dientes[i].fdi, _de_quien(v, dientes[i].contorno)])
    return salida


def _de_quien(v: dict[str, Any], contorno: np.ndarray) -> int:
    """El número que dio el experto a lo que hay dentro de ese contorno; 0, si no es de uno solo."""
    from PIL import Image, ImageDraw

    esquina = np.floor(contorno.min(0))
    tam = tuple(int(x) for x in np.ceil(contorno.max(0)) - esquina + 1)
    dibujo = Image.new("L", tam)
    ImageDraw.Draw(dibujo).polygon([tuple(x) for x in (contorno - esquina).tolist()], fill=1)
    y, x = np.nonzero(np.asarray(dibujo))
    cuantos = np.bincount(_mapa(v, np.column_stack([x, y]) + esquina + 0.5), minlength=1)
    return int(cuantos.argmax()) if cuantos.max() > len(x) / 2 else 0


def _mapa(v: dict[str, Any], donde: Any) -> np.ndarray:
    """El número que dio el experto a cada píxel; 0, ninguno."""
    from PIL import Image, ImageDraw

    p = np.asarray(donde, dtype=np.float64)
    if "mapa" not in v:
        todos = np.concatenate([c for cs in v["contornos"].values() for c in cs])
        im = Image.new("L", tuple(int(x) for x in np.ceil(todos.max(0)) + 2))
        for n, cs in v["contornos"].items():
            for c in cs:
                ImageDraw.Draw(im).polygon([tuple(x) for x in c.tolist()], fill=n)
        v["mapa"] = np.asarray(im)
    mapa = v["mapa"]
    i = np.floor(p).astype(int)
    dentro = ((i >= 0) & (i < [mapa.shape[1], mapa.shape[0]])).all(1)
    salida = np.zeros(len(p), dtype=int)
    salida[dentro] = mapa[i[dentro, 1], i[dentro, 0]]
    return salida


def _donde_cae(boca: Boca, nombre: str, m: fr.Muestras, mirada: Any, camara: Camara,
               foto: fr.Foto, v: dict[str, Any] | None) -> dict[str, Any] | None:
    """Por cada pieza pintada con esta foto: de qué diente son sus píxeles, según el experto.

    Y cuánto se aparta su borde del que dibujó el experto en ese diente.
    """
    if v is None:
        return None
    suyos = np.flatnonzero(mirada.clase == 1)
    de_quien = _mapa(v, camara.lleva(m.puntos[suyos])[0])
    salida: dict[int, dict[str, Any]] = {}
    # `vecino` es el diente para el que se ha cogido el píxel, aunque el punto esté en un agujero.
    for pieza in np.unique(m.vecino[suyos]):
        suyo = de_quien[m.vecino[suyos] == pieza]
        de = int(np.bincount(suyo).argmax())
        salida[int(pieza)] = {
            "points": len(suyo), "whose": de or None,
            "share": round(float((suyo == de).mean()), 3) if de else 0.0,
            "other": round(float(((suyo != de) & (suyo > 0)).mean()), 3), "contour_mm": None}
    del_experto = [DienteFoto(n, 1.0, max(cs, key=lambda c: abs(_area(c))))
                   for n, cs in v["contornos"].items()]
    suyos_, otros_ = ([d for d in del_experto if (d.fdi < 30) == de_arriba]
                      for de_arriba in (nombre == "arriba", nombre != "arriba"))
    donde = {d.fdi: i for i, d in enumerate(suyos_)}
    parejas: dict[int, int] = {}
    # Un diente del experto es de uno solo del escaneo: del que lleva su número, si hay dos.
    for p, x in sorted(salida.items(), key=lambda px: (px[1]["whose"] != px[0], -px[1]["share"])):
        if x["whose"] in donde:
            parejas.setdefault(donde[x["whose"]], p)
    for i, mm in aparta(getattr(boca, nombre), camara, suyos_, foto.tam, otros_, parejas).items():
        salida[parejas[i]]["contour_mm"] = round(mm, 3)
    return salida


# ── Lo pintado frente a una foto que no se ha usado ─────────────────────────────────────

def _comparada(m: fr.Muestras, miradas: dict[int, Any], encajes: dict[int, Any], k: int,
               foto: fr.Foto, v: dict[str, Any] | None) -> dict[str, Any] | None:
    """Pinta con las demás fotos y mira el resultado desde la cámara de esta.

    Con los mismos píxeles y la misma cámara se compara lo de ahora, tres tonos por diente, sacados
    de las mismas fotos que lo otro.
    """
    pintura = fr.colorea(m, {i: x for i, x in miradas.items() if i != k},
                         {i: x for i, x in encajes.items() if i != k})
    if v is None or pintura is None:
        return None
    params = gaussianas(pintura)
    camara = encajes[k].camara
    escala = PX_MM / camara.escala
    tonos = tres_tonos(pintura)
    salida = mira_gaussianas(params, camara, escala, foto.tam, [pintura.rgb, tonos])
    if salida is None:
        return None
    (pintado, de_ahora), alfa, cual, origen = salida
    alto, ancho = alfa.shape
    yy, xx = np.mgrid[:alto, :ancho]
    donde = (np.stack([xx, yy], -1).reshape(-1, 2) + origen + 0.5) / escala
    de_quien = _mapa(v, donde).reshape(alto, ancho)
    lineal, brilla = _la_foto(foto, escala, camara.escala, origen, (alto, ancho))
    pieza = np.where(cual >= 0, m.pieza[cual], 0)
    todo = (alfa > 0.6) & (pieza > 0) & (pieza == de_quien) & ~brilla & _por_dentro(
        de_quien, DENTRO_MM * PX_MM)
    suyo = todo & (pintura.de[cual] == fr.DE_FOTO)
    if suyo.sum() < MINIMO_COMPARABLE:
        return None
    de_frente = camara.de_frente(m.puntos, m.normales)

    def compara(vale: np.ndarray) -> dict[str, Any]:
        sitio = np.stack([xx[vale], yy[vale]], 1) / max(alto, ancho) * 2 - 1
        return {"pixels": int(vale.sum()), "teeth": len(np.unique(pieza[vale])),
                **{nombre: _se_parece(im[vale], lineal[vale], sitio, de_frente[cual[vale]],
                                      pieza[vale])
                   for nombre, im in (("photos", pintado), ("three_tones", de_ahora))}}

    # Lo que ninguna otra foto ve está rellenado y no dice ser su color: se da aparte.
    return compara(suyo) | {"everything_seen": compara(todo)}


def tres_tonos(pintura: fr.Pintura) -> np.ndarray:
    """Lo mismo con tres tonos por diente, como hasta hoy: junto al cuello, en medio y al borde."""
    m, rgb = pintura.muestras, pintura.rgb.copy()
    for pieza in np.unique(m.pieza[m.pieza > 0]):
        suyos = np.flatnonzero(m.pieza == pieza)
        altura = m.al_cuello[suyos] / max(np.percentile(m.al_cuello[suyos], 98), 1e-6)
        con = pintura.de[suyos] == fr.DE_FOTO
        if con.sum() >= 60:
            rgb[suyos] = fr._a_la_altura(fr._por_tercios(altura[con], rgb[suyos][con]), altura)
    return rgb


def _por_dentro(mapa: np.ndarray, px: float) -> np.ndarray:
    """Los píxeles que están a más de `px` de otro diente o del borde del suyo."""
    from scipy import ndimage

    borde = np.zeros(mapa.shape, dtype=bool)
    for eje in (0, 1):
        salta = np.diff(mapa, axis=eje) != 0
        corte = [slice(None), slice(None)]
        for s in (slice(None, -1), slice(1, None)):
            corte[eje] = s
            borde[tuple(corte)] |= salta
    return ndimage.distance_transform_edt(~borde) > px


def _la_foto(foto: fr.Foto, escala: float, px_mm: float, origen: np.ndarray,
             forma: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """El mismo trozo de la foto a la misma escala, en luz lineal, y dónde la quema el flash."""
    from PIL import Image

    alto, ancho = forma
    caja = tuple(float(x) for x in (*(origen / escala), *((origen + [ancho, alto]) / escala)))
    # Fuera de la foto no hay nada: se amplía con negro.
    borde = max(int(np.ceil(max(-min(caja), caja[2] - foto.tam[0], caja[3] - foto.tam[1], 0))), 0)
    brilla = fr._brillos(foto.rgb, fr._lineal(foto.rgb) @ fr.LUMINANCIA, px_mm)
    salida = []
    for x in (foto.rgb, (brilla * 255).astype(np.uint8)):
        x = np.pad(x, ((borde, borde), (borde, borde)) + ((0, 0),) * (x.ndim - 2))
        salida.append(np.asarray(Image.fromarray(x).resize(
            (ancho, alto), Image.Resampling.BOX, box=tuple(c + borde for c in caja))))
    return fr._lineal(salida[0]), salida[1] > 20


def _se_parece(pintado: np.ndarray, foto: np.ndarray, sitio: np.ndarray, coseno: np.ndarray,
               pieza: np.ndarray) -> dict[str, float]:
    """Cuánto se aparta del color de la foto, después de darle la misma luz a las dos.

    La luz cambia poco a poco a lo ancho de la foto y con lo de canto que se ve la superficie: no
    puede arreglar el color de un diente ni una mancha.
    """
    a, b = np.log(np.maximum(fr._lineal(pintado * 255), 1e-3)), np.log(np.maximum(foto, 1e-3))
    x = np.column_stack([fr._forma(sitio), np.log(np.clip(coseno, 0.2, 1.0))])
    peso = np.ones(len(a))
    for _ in range(8):
        sol = np.linalg.lstsq(x * peso[:, None] ** 0.5, (b - a) * peso[:, None] ** 0.5,
                              rcond=None)[0]
        peso = 1 / (1 + (np.linalg.norm(b - a - x @ sol, axis=1) / 0.25) ** 2)
    lab, suya = fr._lab(np.exp(a + x @ sol)), fr._lab(foto)
    delta = np.linalg.norm(lab - suya, axis=1)
    # Del dibujo de cada diente, sin contar su tono ni la luz: qué parte sale.
    _, cual = np.unique(pieza, return_inverse=True)
    cuantos = np.bincount(cual)
    claridad = (b - x @ sol) @ fr.LUMINANCIA
    resto, todo = (y - (np.bincount(cual, y) / cuantos)[cual]
                   for y in (claridad - a @ fr.LUMINANCIA, claridad))
    return {"delta_e": round(float(np.median(delta)), 2),
            "delta_e_p90": round(float(np.percentile(delta, 90)), 2),
            "detail": round(1 - float((resto**2).sum() / max((todo**2).sum(), 1e-9)), 3)}


def mira_gaussianas(
    params: dict[str, np.ndarray], camara: Camara, escala: float, tam: tuple[int, int],
    colores: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray] | None:
    """Las gaussianas desde una cámara, mezcladas de delante a atrás como las mezcla un visor.

    `escala` es lo que se encoge la foto. Devuelve la imagen con cada juego de colores, la opacidad,
    qué gaussiana manda en cada píxel y el píxel de la esquina del trozo que se ha dibujado.
    """
    centro = params["means"].astype(np.float64)
    q = params["quats"].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    a, b, c, d = q.T
    giro = np.stack([1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c),
                     2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b),
                     2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)],
                    1).reshape(-1, 3, 3)
    # Las que dan la espalda están tapadas. Las demás, de delante a atrás.
    px, y, w = camara.lleva(centro)
    px = px * escala
    suyas = np.flatnonzero((camara.de_frente(centro, giro[:, :, 2]) > -0.3) & (
        (px > -20) & (px < np.array(tam) * escala + 20)).all(1))
    suyas = suyas[np.argsort(y[suyas, 2], kind="stable")]
    if not len(suyas):
        return None
    px, w = px[suyas], w[suyas]
    eje = np.einsum("ij,njk->nik", camara.giro, giro[suyas]) * np.exp(
        params["scales"][suyas])[:, None, :]
    # La derivada de la cámara: cuánto mueve en la foto un paso en cada eje.
    lleva = np.zeros((len(px), 2, 3))
    lleva[:, 0, 0] = lleva[:, 1, 1] = camara.escala * escala / w
    lleva[:, :, 2] = -(px - camara.eje * escala) * (camara.cerca / w)[:, None]
    m = lleva @ eje
    cov = m @ m.transpose(0, 2, 1)
    lado = np.minimum(np.ceil(3 * np.sqrt(np.maximum(cov[:, 0, 0], cov[:, 1, 1]))), 60).astype(int)
    origen = np.floor(px.min(0) - 3)
    ancho, alto = (np.ceil(px.max(0) + 3) - origen).astype(int)
    alfa0 = 1 / (1 + np.exp(-params["opacities"][suyas].astype(np.float64)))
    det = np.linalg.det(cov)
    fragmentos = []
    for r in np.unique(lado):
        i = np.flatnonzero(lado == r)
        base = np.floor(px[i] - origen).astype(int)
        paso = np.stack(np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1)), -1).reshape(-1, 2)
        celda = base[:, None] + paso
        v = celda + 0.5 - (px[i] - origen)[:, None]
        s = cov[i]
        lejos = (s[:, None, 1, 1] * v[..., 0] ** 2 - 2 * s[:, None, 0, 1] * v[..., 0] * v[..., 1]
                 + s[:, None, 0, 0] * v[..., 1] ** 2) / np.maximum(det[i], 1e-12)[:, None]
        alfa = alfa0[i, None] * np.exp(-0.5 * lejos)
        bien = (alfa > 0.004) & ((celda >= 0) & (celda < [ancho, alto])).all(2)
        cual, _ = np.nonzero(bien)
        fragmentos.append((celda[bien] @ [1, ancho], i[cual], alfa[bien]))
    sitio, cual, alfa = (np.concatenate(x) for x in zip(*fragmentos, strict=True))
    orden = np.argsort(sitio * len(px) + cual)
    sitio, cual, alfa = sitio[orden], cual[orden], alfa[orden]
    pasa = np.concatenate([[0.0], np.cumsum(np.log1p(-np.minimum(alfa, 0.9999)))])
    empieza = np.concatenate([[True], np.diff(sitio) != 0])
    primero = np.flatnonzero(empieza)[np.cumsum(empieza) - 1]
    peso = alfa * np.exp(pasa[:-1] - pasa[primero])
    n = ancho * alto
    total, mayor, manda = np.bincount(sitio, peso, n), np.zeros(n), np.full(n, -1)
    np.maximum.at(mayor, sitio, peso)
    i = np.flatnonzero(peso == mayor[sitio])
    manda[sitio[i]] = suyas[cual[i]]
    imagenes = [np.stack([np.bincount(sitio, peso * c, n) for c in x[suyas[cual]].T], -1)
                / np.maximum(total, 1e-9)[:, None] for x in colores]
    return ([x.reshape(alto, ancho, 3) for x in imagenes], total.reshape(alto, ancho),
            manda.reshape(alto, ancho), origen)


# ── El conjunto ─────────────────────────────────────────────────────────────────────────

def mide(args: argparse.Namespace) -> int:
    if args.parte in UNA_VEZ and (args.experto or args.casos or args.cuantos):
        raise SystemExit("⚠ el examen se mide entero y con lo que lee la red")
    casos = iop.reparto()[args.parte]
    if args.parte in UNA_VEZ:
        _leidas_con_los_pesos_dichos(args.parte, casos)
    salida = _carpeta_nueva(args.parte, "medida" + ("-experto" if args.experto else ""))
    de_otro = dict(zip(casos, casos[1:] + casos[:1], strict=True))
    elegidos = args.casos or casos[:args.cuantos or None]
    faltan = [c for c in elegidos if not (salida / f"{c}.json").is_file()]
    print(f"{len(faltan)} de {len(elegidos)} pacientes por medir", flush=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t = time.perf_counter()
    with ProcessPoolExecutor(args.procesos) as varios:
        encargos = [varios.submit(mide_caso, (args.parte, c, de_otro[c], args.experto))
                    for c in faltan]
        for n, encargo in enumerate(as_completed(encargos)):
            fila = encargo.result()
            _escribe(salida / f"{fila['case']}.json", fila)
            print(f"{n + 1:4d}  {fila['case']}  {fila.get('error', 'medido')}  "
                  f"{fila['seconds']:.0f} s  {(time.perf_counter() - t) / 60:.1f} min", flush=True)
    return 0


def _leidas_con_los_pesos_dichos(parte: str, casos: Sequence[str]) -> None:
    for caso in casos:
        ruta = carpeta(parte, "lecturas") / f"{caso}.json"
        if not ruta.is_file() or json.loads(ruta.read_text())["weights_sha256"] != PESOS_SHA256:
            raise SystemExit("⚠ faltan fotos por leer con los pesos que dice `PESOS_SHA256`")


def resume(filas: list[dict[str, Any]], fiarse: bool = False) -> dict[str, Any]:
    """Los criterios y lo que hace falta para entenderlos.

    Una foto que ha fallado no da color. De las fotos en que los autores se equivocaron de lado no
    se cree de quién es cada píxel. Con `fiarse`, también.
    """
    fotos = [((f["case"], v), x, f["jaws"]) for f in filas for v, x in f["photos"].items()
             if "error" not in x]
    fallidas = [(f["case"], v, x["error"]) for f in filas for v, x in f["photos"].items()
                if "error" in x]
    cuantas = len(fotos) + len(fallidas)
    del_reves = {cv for cv, x, _ in fotos if x["marks_flipped"] and not fiarse}
    pintadas = {cv: [j["painted"][cv[1]] for j in bocas.values() if cv[1] in j["painted"]]
                for cv, _, bocas in fotos}
    con_color = [cv for cv, suyas in pintadas.items() if suyas]
    pintadas = {cv: {int(p): y for x in suyas for p, y in (x or {}).items()}
                for cv, suyas in pintadas.items() if cv not in del_reves}
    piezas = [(*cv, p, y) for cv, suyas in pintadas.items() for p, y in suyas.items()]
    enteras = [cv for cv, suyas in pintadas.items()
               if sum(y["whose"] != p for p, y in suyas.items()) > len(suyas) / 2]
    # Con la foto bien puesta, lo que cae justo encima de un diente es ese diente. Si el escaneo lo
    # llama de otra manera, lo que está mal es el número, y se cuenta aparte.
    mal = [(c, v, p, y) for c, v, p, y in piezas if y["share"] < 0.5 or (
        y["whose"] != p and ((c, v) in enteras or y["contour_mm"] is None
                             or y["contour_mm"] > MISMO_DIENTE_MM))]
    con_otro_numero = [(c, v, p, y["whose"]) for c, v, p, y in piezas if y["whose"] != p]
    ternas = [(*cv, *n) for cv, x, _ in fotos if cv not in del_reves for n in x["numbers"] if n[2]]
    # El mismo diente del escaneo sale en varias fotos, y el experto las numeró una a una.
    bien_en = {(c, p, v) for c, v, p, y in piezas if y["whose"] == p} | {
        (c, p, v) for c, v, p, _, suyo in ternas if suyo == p}

    def en_otra(c: str, v: str, p: int) -> bool:
        """Si en otra foto el experto le da a ese diente el número que lleva en el escaneo."""
        return any((c, p, w) in bien_en for w in iop.VISTAS if w != v)

    coladas, de_una = [], {k: [0, 0, 0, 0] for k in ARCADAS}
    intentos = {k: {"attempts": 0, "could_not_anyway": 0, "let_through": 0}
                for k in ("mirrored", "upside down", "somebody else")}

    def no_debe(tipo: str, cual: tuple[str, str], como: str, motivos: dict[str, str],
                no_podian: int = 0) -> None:
        """Apunta una foto que no tiene que dar color, con las dos arcadas y con una sola."""
        suyas = [(*cual, como, con) for con, m in motivos.items() if not m]
        coladas.extend(suyas)
        for k, n in zip(intentos[tipo], (len(motivos), no_podian, len(suyas)), strict=True):
            intentos[tipo][k] += n

    for cv, x, _ in fotos:
        espejo = x["mirrored_by_clinic"]
        if espejo is not None and cv in del_reves:
            espejo = not espejo
        if espejo is False:
            # Si tal cual ya vale, volteada no puede: para valer tiene que encajar mejor que en
            # espejo.
            no_debe("mirrored", cv, "mirrored", x["mirrored_rejected"],
                    sum(not m for m in x["rejected"].values()))
        elif espejo:
            no_debe("mirrored", cv, "as delivered, mirrored", x["rejected"])
        if x["quarter_turns_by_clinic"] not in (None, 2):
            no_debe("upside down", cv, "upside down", x["upside_down_rejected"])
        for con, cuenta in de_una.items():
            if x["confirmed"][con] is not None and cv not in del_reves and (
                    cv[1] != {"arriba": "Down", "abajo": "Upper"}[con]):
                cuenta[0] += 1
                if not x["rejected"][con]:
                    cuenta[1] += 1
                    cuenta[2] += x["confirmed"][con][0]
                    cuenta[3] += x["confirmed"][con][1]
    for f in filas:
        for v, motivos in f["somebody_else"].items():
            no_debe("somebody else", (f["case"], v), "somebody else", motivos)
    sin_nada = [f["case"] for f in filas if not any(c == f["case"] for c, _ in con_color)]
    mm = np.array([y["contour_mm"] for *_, y in piezas if y["contour_mm"] is not None])
    comparadas = [z for f in filas for j in f["jaws"].values() for z in j["compared"].values() if z]
    de, antes = (np.array([z[k]["delta_e"] for z in comparadas]) for k in ("photos", "three_tones"))
    con_relleno = [z["everything_seen"] for z in comparadas]
    todo, todo_antes = (np.array([z[k]["delta_e"] for z in con_relleno])
                        for k in ("photos", "three_tones"))
    numeros = np.array([n for _, _, *n in ternas]).reshape(-1, 3)
    los_dos_mal = {c for c, v, del_escaneo, de_la_red, suyo in ternas
                   if del_escaneo == de_la_red != suyo and not en_otra(c, v, del_escaneo)}
    iguales = numeros[:, 0] == numeros[:, 1]
    bien = numeros[:, 0] == numeros[:, 2]
    puntos = sum(y["points"] for *_, y in piezas)
    de_otro = sum(y["points"] * (1.0 if (c, v, p, y) in mal else y["other"])
                  for c, v, p, y in piezas)
    return {
        "patients": len(filas), "photos": cuantas,
        # Las que marcó el experto y no se han podido casar con ninguna de la clínica.
        "views_without_a_photo": len(iop.VISTAS) * len(filas) - cuantas,
        "failed": {"patients": [(f["case"], f["error"]) for f in filas if "error" in f],
                   "photos": fallidas},
        "criteria": {
            "C1_photos_misplaced": _criterio(len(enteras), sum(map(bool, pintadas.values())),
                                             not enteras),
            "C1_teeth_with_somebody_elses_pixels": _criterio(
                len(mal), len(piezas), len(mal) <= PIEZAS_MAL_MAXIMO * len(piezas)),
            "C2_photos_that_must_not_give_colour": _criterio(
                len(coladas), sum(x["attempts"] for x in intentos.values()), not coladas),
            "C3_photos_with_colour": _criterio(
                len(con_color), cuantas, len(con_color) >= FOTOS_MINIMO * cuantas),
            "C3_patients_without_any": _criterio(
                len(sin_nada), len(filas), len(sin_nada) <= SIN_NADA_MAXIMO * len(filas)),
            "C4_contour_mm_median": _criterio(
                round(float(np.median(mm)), 3), len(mm), np.median(mm) <= CONTORNO_MEDIANA_MM),
            "C4_contour_mm_worst_of_100": _criterio(
                round(float(np.percentile(mm, 99)), 3), len(mm),
                np.percentile(mm, 99) <= CONTORNO_PEOR_MM),
            "C5_photos_better_than_three_tones": _criterio(
                int((de < antes).sum()), len(de), (de < antes).mean() >= GANA_MINIMO),
            "C5_colour_error_ratio": _criterio(
                round(float(np.median(de / antes)), 3), len(de),
                np.median(de / antes) <= RAZON_MAXIMA)},
        # No decide: también con lo que ninguna otra foto ve, que va relleno.
        "colour_on_everything_seen": {
            "better": int((todo < todo_antes).sum()), "of": len(todo),
            "error_ratio": round(float(np.median(todo / todo_antes)), 3),
            "pixels_in_C5": round(sum(z["pixels"] for z in comparadas)
                                  / sum(z["pixels"] for z in con_relleno), 3)},
        "must_not_give_colour": intentos,
        "wrong_teeth": [[c, v, p, y] for c, v, p, y in mal],
        "other_number": {"teeth": len(con_otro_numero), "of": len(piezas),
                         "right_in_another_photo": sum(
                             en_otra(c, v, p) for c, v, p, _ in con_otro_numero),
                         "which": con_otro_numero},
        "misplaced": enteras, "let_through": coladas, "without_any": sin_nada,
        "marks_flipped": [(*cv, "flipped by the authors" if x["mirrored_by_clinic"] else
                           "left mirrored by the authors") for cv, x, _ in fotos
                          if cv in del_reves],
        "rejected": dict(Counter(x["rejected"]["las dos"] for _, x, _ in fotos)),
        "with_one_jaw": {k: dict(zip(("photos", "with_colour", "teeth", "other_number"), x,
                                     strict=True)) for k, x in de_una.items()},
        "by_view": {v: [sum(w == v for _, w in con_color), sum(w == v for (_, w), *_ in fotos)]
                    for v in iop.VISTAS},
        "pixels_of_another_tooth": round(de_otro / max(puntos, 1), 5),
        "own_pixel": round(float(np.median([j["own_pixel"] for f in filas
                                            for j in f["jaws"].values()])), 3),
        "contour_mm": dict(zip(("p50", "p90", "p95", "p99", "max"), np.round(
            np.percentile(mm, [50, 90, 95, 99, 100]), 3).tolist(), strict=True)),
        "delta_e": [round(float(np.median(x)), 2) for x in (de, antes)],
        "detail": [round(float(np.median([z[k]["detail"] for z in comparadas])), 2)
                   for k in ("photos", "three_tones")],
        # Si vale más que los dos números coincidan que fiarse del que trae el escaneo.
        "numbers": {"teeth": len(numeros), "scan_right": int(bien.sum()),
                    "both_agree": int(iguales.sum()),
                    "both_agree_and_right": int((iguales & bien).sum()),
                    "patients_where_both_are_wrong": len(los_dos_mal)},
        "seconds_per_patient": round(float(np.mean([f["seconds"] for f in filas])), 1)}


def _criterio(valor: Any, de: int, cumple: Any) -> dict[str, Any]:
    return {"value": valor, "of": de, "pass": bool(cumple)}


def dibuja(parte: str, casos: Sequence[str]) -> None:
    """Las fotos de un paciente con lo que marcó el experto, para ver de quién es un fallo."""
    from PIL import Image, ImageDraw, ImageFont

    todos, medida = iop.reparto()[parte], carpeta(parte, "medida")
    if parte in UNA_VEZ and any(not (medida / f"{c}.json").is_file() for c in todos):
        raise SystemExit("⚠ las fotos del examen no se miran hasta que se haya medido entero")
    letra = ImageFont.load_default(28)
    destino = carpeta(parte, "dibujos")
    destino.mkdir(parents=True, exist_ok=True)
    for caso in casos:
        fotos = []
        for vista in iop.VISTAS:
            ruta = iop.foto_de_la_clinica(caso, vista)
            if ruta is None:
                continue
            im = Image.fromarray(fr.abre_foto(ruta, 1000))
            d, v = ImageDraw.Draw(im), verdad(caso, vista, im.size)
            for n, cs in (v["contornos"] if v else {}).items():
                for c in cs:
                    d.polygon([tuple(x) for x in c.tolist()], outline=(0, 255, 0), width=2)
                d.text(tuple(max(cs, key=len).mean(0)), str(n), (255, 0, 255), letra, "mm")
            d.text((10, 10), vista + (" (los autores la voltearon)" if v and v["espejo"] else ""),
                   (255, 255, 0), letra)
            fotos.append(im)
        hoja = Image.new("RGB", (max(x.width for x in fotos), sum(x.height for x in fotos)))
        for k, x in enumerate(fotos):
            hoja.paste(x, (0, sum(y.height for y in fotos[:k])))
        hoja.save(destino / f"{caso}.jpg")
        print(destino / f"{caso}.jpg")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    orden = ap.add_subparsers(dest="orden", required=True)
    x = orden.add_parser("lee", help="Lee las fotos con la red.")
    x.add_argument("parte", choices=PARTES)
    x.add_argument("--pesos", type=Path, default=PESOS)
    x = orden.add_parser("mide", help="Sitúa, pinta y compara. Sigue donde iba.")
    x.add_argument("parte", choices=PARTES)
    x.add_argument("--procesos", type=int, default=4)
    x.add_argument("--experto", action="store_true",
                   help="Con las marcas del experto en vez de la red: el techo del método.")
    x.add_argument("--cuantos", type=int, default=0)
    x.add_argument("--casos", nargs="*")
    x = orden.add_parser("resume", help="Los criterios, con lo que ya se ha medido.")
    x.add_argument("parte", choices=PARTES)
    x.add_argument("--experto", action="store_true")
    x = orden.add_parser("dibuja", help="Las fotos de un paciente con las marcas del experto.")
    x.add_argument("parte", choices=PARTES)
    x.add_argument("casos", nargs="+")
    args = ap.parse_args()
    if args.orden == "lee":
        lee(args.parte, args.pesos)
        return 0
    if args.orden == "mide":
        return mide(args)
    if args.orden == "dibuja":
        dibuja(args.parte, args.casos)
        return 0
    origen = carpeta(args.parte, "medida" + ("-experto" if args.experto else ""))
    filas = [json.loads((origen / f"{c}.json").read_text()) for c in iop.reparto()[args.parte]
             if (origen / f"{c}.json").is_file()]
    if not filas:
        raise SystemExit(f"⚠ no hay nada medido en {origen}")
    if args.parte in UNA_VEZ and len(filas) < len(iop.reparto()[args.parte]):
        raise SystemExit("⚠ el examen se resume cuando se ha medido entero")
    r = resume(filas) | {"criteria_trusting_every_mark": resume(filas, fiarse=True)["criteria"]}
    (origen.parent / f"{args.parte}.json").write_text(
        json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for nombre, c in r["criteria"].items():
        todas = r["criteria_trusting_every_mark"][nombre]
        print("CUMPLE   " if c["pass"] else "NO CUMPLE", nombre, c["value"], "de", c["of"],
              "" if todas == c else f"(con todas las marcas, {todas['value']} de {todas['of']})")
    print(json.dumps({k: v for k, v in r.items() if not k.startswith("criteria")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
