#!/usr/bin/env python
"""numero_simulado.py — De qué diente es de verdad cada punto del CBCT que lleva número.

    R=data/processed/registro-simulado
    ~/.venvs/dental-gpu/bin/python scripts/numero_simulado.py mide $R/diseno/4 \\
        --modelo data/processed/cbct-diente/modelo_p025.pt --salida DIR
    uv run python scripts/numero_simulado.py resume DIR

Los dos escaneos de un paciente simulado pasan por la ingesta, el registro y la segmentación de
`caso_completo.py`, sin cambiar nada de ellas. La verdad es el diente entero, corona y raíz, con el
que `scripts/paciente_simulado.py` fabricó al paciente.

Cada escaneo se numera dos veces sobre los mismos puntos: como ahora y como antes, sin mirar la
superficie del escaneo. Qué se mide y con qué criterios: `docs/research/numero-de-cada-punto.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import paciente_simulado as simulador  # noqa: E402
from agent_orchestrator.pipeline import CaseInput, IngestionPipeline  # noqa: E402
from analysis_agents.dental import LONGITUD_MM, SegmentadorDental  # noqa: E402
from caso_completo import (  # noqa: E402
    _fabrica_segmentador,
    escribe_registro,
    registro_ejecucion,
)
from export_agents.malla_compuesta import largo_de  # noqa: E402
from fusion_agents.registration import (  # noqa: E402
    EPSILON_IOS_CBCT_MM,
    apply,
    quaternion_to_matrix,
)
from ingestion_agents import ArtifactStore, cbct_agent  # noqa: E402
from ingestion_agents.ontology import describe  # noqa: E402
from registro_simulado import ARCADAS, error_de, lee_escaneo  # noqa: E402

RESUMEN_EN = "Measures which tooth each numbered CBCT point belongs to, on simulated patients."

# Un punto es el centro de un vóxel de 0,3 mm: a esto o menos de la superficie de un diente es suyo.
HOLGURA_MM = 0.2
# El recorte dental de antes, para saber qué raíces cortaba.
MARGEN_DE_ANTES_MM = 12.0

# Los criterios de la nota, fijados antes de medir. Un grupo apartado son doce pacientes con sus dos
# escaneos.
ESCANEOS = 24
DE_LA_OTRA = 0.03   # N1, en el peor escaneo
SE_PIERDE = 0.005   # N2, en el peor escaneo


def de_quien(grupo: str, caso: int, boca_a_cbct: np.ndarray, puntos: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """`(diente más cercano, distancia con signo, altura de cada punta)`, en milímetros del CBCT."""
    paciente = simulador.fabrica(grupo, caso)
    R, t = boca_a_cbct[:, :3], boca_a_cbct[:, 3]
    q = (puntos - t) @ R
    fdi, distancia = np.zeros(len(q), dtype=np.int16), np.full(len(q), np.inf)
    puntas = {}
    for arcada in paciente["arcadas"]:
        for codigo, p in simulador.piezas(*arcada, paciente["rng"]).items():
            m, b, _ = p.local(q)
            cerca = np.flatnonzero((np.abs(m) < 12) & (np.abs(b) < 12)
                                   & (np.linalg.norm(q - p.c, axis=1) < 32))
            d = p.solido(q[cerca])[0]
            mejor = d < distancia[cerca]
            distancia[cerca[mejor]], fdi[cerca[mejor]] = d[mejor], codigo
            puntas[codigo] = float((R @ (p.c + p.a * (p.cuello + p.largo)) + t)[2])
    return fdi, distancia, puntas


def del_escaneo(reales: np.ndarray, etiquetas: np.ndarray) -> np.ndarray:
    """`tabla[diente] = número que le puso el escaneo`, o 0 si no le puso ninguno.

    Que el escaneo se equivoque de número, donde falta un diente, es otro fallo y tiene su medida.
    """
    tabla = np.zeros(100, dtype=int)
    for q in np.unique(reales[reales > 0]):
        numeros = etiquetas[(reales == q) & (etiquetas > 0)]
        if len(numeros):
            tabla[q] = np.bincount(numeros.astype(int)).argmax()
    return tabla


def cuenta(numero: np.ndarray, esperado: np.ndarray, dentro: np.ndarray, misma: np.ndarray,
           asoma: np.ndarray) -> dict:
    """De los puntos con número, de quién son; y cuántos de los de un diente llevan el suyo."""
    con, suyos = numero > 0, dentro & misma
    total, numerables = max(int(con.sum()), 1), suyos & (esperado > 0)
    bien = numero == esperado
    return {
        "numbered": int(con.sum()),
        "own": float((con & suyos & bien).sum() / total),
        "other_arch": float((con & dentro & ~misma).sum() / total),
        "neighbour": float((con & suyos & ~bien).sum() / total),
        "none": float((con & ~dentro).sum() / total),
        "kept": float(bien[numerables & ~asoma].mean()),
        "kept_all": float(bien[numerables].mean()),
    }


def mide(carpeta: Path, modelo: Path, salida: Path) -> None:
    grupo, caso = carpeta.parent.name, int(carpeta.name)
    with np.load(carpeta / "verdad.npz") as z:
        verdad = {k: z[k] for k in z.files}
    boca = verdad["boca_a_cbct"]
    for nombre in ARCADAS:
        destino = salida / f"{grupo}-{caso}-{nombre}.json"
        if destino.is_file():
            continue
        stl, V, etiquetas = lee_escaneo(carpeta, nombre)
        with TemporaryDirectory(dir=salida) as tmp:
            almacen = ArtifactStore(Path(tmp) / "a")
            entrada = CaseInput(acquisition_id=destino.stem, mesh=stl, cbct=carpeta / "serie")
            opciones = Namespace(modelo=modelo, sin_recorte_apical=False)
            fabrica = _fabrica_segmentador(entrada, opciones, almacen, etiquetas, [])
            pipe = IngestionPipeline(almacen, quarantine_dir=Path(tmp) / "q",
                                     cbct_recorte_dental=True, cbct_max_primitivas=2_000_000,
                                     segmenter_factory=fabrica)
            fus = pipe.fuse(pipe.run(entrada), malla=stl, dos_arcadas=True,
                            etiquetas_origen=etiquetas)
            campo = almacen.load(fus.snapshot.gaussian_field_ref)
            segmentador = fabrica(fus.snapshot)
        centros = np.asarray(campo["centers"], dtype=np.float64)
        puntos = centros + campo["origin"]
        fdi, distancia, puntas = de_quien(grupo, caso, boca, puntos)
        reales, sitio = verdad[f"{nombre}_fdi"], verdad[f"{nombre}_sitio"]
        esperado = del_escaneo(reales, etiquetas)[fdi]
        dentro, misma = distancia < HOLGURA_MM, (fdi // 10 <= 2) == (nombre == "superior")
        ahora = np.asarray(campo["region_id"]).astype(int)
        # Lo de antes, sobre los mismos puntos: sin la superficie, y con la dirección de la raíz del
        # centro de las coronas al de la encía.
        _, vertices, normales = segmentador.superficie
        vieja = vertices[etiquetas == 0].mean(axis=0) - vertices[etiquetas > 0].mean(axis=0)
        anterior = SegmentadorDental(segmentador.probabilidad_en, vertices, etiquetas,
                                     direccion_raiz=vieja, recorta_por_longitud=True)
        codigos = np.array([anterior.codes.get(c, 0) for c in range(max(anterior.codes) + 1)])
        antes = codigos[anterior(centros).argmax(axis=1)]
        pose, corona = fus.snapshot.provenance.transform, reales > 0
        giro = quaternion_to_matrix(pose.rotation)
        movida = apply(giro, np.asarray(pose.translation), V[corona])
        # A veces el diente que fabrica el simulador asoma por fuera del escaneo, donde el escáner
        # midió aire. Eso no es diente. Se mira con el escaneo en su sitio de verdad.
        u, _, vt = np.linalg.svd((V - V.mean(axis=0)).T @ (sitio - sitio.mean(axis=0)))
        de_verdad = (u @ vt).T
        en_su_sitio = sitio - campo["origin"]
        segmentador.superficie = (cKDTree(en_su_sitio), en_su_sitio,
                                  normales @ giro @ de_verdad.T)
        asoma = np.zeros(len(puntos), dtype=bool)
        asoma[dentro] = segmentador.por_fuera(centros[dentro])
        fila = {"patient": f"{grupo}/{caso}", "arch": nombre, "points": len(puntos),
                "stride": np.asarray(campo["paso"]).tolist(),
                "vetoed": (fus.registration_report or {}).get("veto") is not None,
                "registration": error_de(movida, verdad[f"{nombre}_sitio"][corona], boca[:, 2])}
        for clave, numero in (("before", antes), ("now", ahora)):
            fila[clave] = cuenta(numero, esperado, dentro, misma, asoma) | {
                "too_long": demasiado_largos(centros, numero)}
        abajo, arriba = float(puntos[:, 2].min()), float(puntos[:, 2].max())
        mas = cbct_agent.MARGEN_RAIZ_MM - MARGEN_DE_ANTES_MM
        fila["tips_cut_mm"] = cortadas(puntas, abajo, arriba)
        fila["tips_cut_before_mm"] = cortadas(puntas, abajo + mas, arriba - mas)
        destino.write_text(json.dumps(fila, indent=2) + "\n", encoding="utf-8")
        print(destino.stem, {k: round(fila[k]["other_arch"], 4) for k in ("before", "now")})


def demasiado_largos(centros: np.ndarray, numero: np.ndarray) -> list[int]:
    """Los dientes que harían saltar el aviso de raíz más larga de lo que su tipo admite."""
    return [int(q) for q in np.unique(numero[numero > 0])
            if largo_de(centros[numero == q])
            > LONGITUD_MM[describe(str(q)).tooth_type.value]]


def cortadas(puntas: dict[int, float], abajo: float, arriba: float) -> dict[str, float]:
    """Cuántos milímetros de la punta de cada raíz quedan fuera del recorte."""
    fuera = {q: max(abajo - z, z - arriba) for q, z in puntas.items()}
    return {str(q): round(x, 2) for q, x in fuera.items() if x > 0}


def resume(filas: list[dict]) -> dict:
    """Las cifras de la nota y si se cumple cada criterio. `None` si faltan escaneos."""
    antes, ahora = ([f[k] for f in filas] for k in ("before", "now"))
    pierde, con_todo = ([a[k] - b[k] for a, b in zip(antes, ahora, strict=True)]
                        for k in ("kept", "kept_all"))
    peor = max(x["other_arch"] for x in ahora)
    registro = [f["registration"] for f in filas]
    lejos = max(x["max_mm"] for x in registro)
    # Los dos escaneos de un paciente comparten CBCT: las puntas se cuentan una vez.
    puntas = {f["patient"]: f["tips_cut_mm"] for f in filas}
    puntas_antes = {f["patient"]: f["tips_cut_before_mm"] for f in filas}
    estan = len(filas) == ESCANEOS
    return {
        "scans": len(filas), "vetoed": sum(f["vetoed"] for f in filas),
        "criteria": {
            "N1": {"met": peor <= DE_LA_OTRA if estan else None, "worst": peor},
            "N2": {"met": max(pierde) <= SE_PIERDE if estan else None, "worst": max(pierde),
                   "worst_all": max(con_todo)},
            "N3": {"met": not any(puntas.values()) if estan else None,
                   "cut": {p: c for p, c in puntas.items() if c}},
            "N4": {"met": lejos <= EPSILON_IOS_CBCT_MM if estan else None, "worst_mm": lejos,
                   "median_mm": float(np.median([x["median_mm"] for x in registro]))},
        },
        "cut_before": {p: c for p, c in puntas_antes.items() if c},
        "too_long": {n: sum(len(x["too_long"]) for x in lado)
                     for n, lado in (("before", antes), ("now", ahora))},
        "median": {n: {k: float(np.median([x[k] for x in lado]))
                       for k in ("own", "other_arch", "neighbour", "none", "kept", "kept_all")}
                   for n, lado in (("before", antes), ("now", ahora))},
        "strides": sorted({tuple(f["stride"]) for f in filas}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    orden = ap.add_subparsers(dest="orden", required=True)
    m = orden.add_parser("mide", help="numera los dos escaneos de cada paciente")
    m.add_argument("pacientes", type=Path, nargs="+")
    m.add_argument("--modelo", type=Path, required=True, help="el segmentador del CBCT")
    m.add_argument("--salida", type=Path, required=True)
    r = orden.add_parser("resume", help="la tabla y los criterios")
    r.add_argument("salida", type=Path)
    args = ap.parse_args()
    if args.orden == "mide":
        args.salida.mkdir(parents=True, exist_ok=True)
        escribe_registro(registro_ejecucion(sys.argv, 0), args.salida)
        for paciente in args.pacientes:
            mide(paciente, args.modelo, args.salida)
    else:
        filas = [json.loads(f.read_text(encoding="utf-8"))
                 for f in sorted(args.salida.glob("*-*-*.json"))]
        print(json.dumps(resume(filas), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
