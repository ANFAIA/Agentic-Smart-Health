#!/usr/bin/env python
"""caso_completo.py — El pipeline entero sobre un caso clínico real, etapa por etapa.

    uv run python scripts/caso_completo.py --caso ~/anfaia/histora/another_patient

**Qué prueba, y por qué hace falta.** El recorrido ingesta → fusión → segmentación →
export tiene prueba de integración
([`apps/agent-orchestrator/tests/test_e2e.py`](../apps/agent-orchestrator/tests/test_e2e.py)),
pero corre sobre el **caso sintético**: una arcada paramétrica con su serie DICOM y un
informe generado. Eso demuestra que el recorrido existe, no que aguante dato clínico de
verdad — con su metal, su ruido, sus informes de proveedor y sus cuatro modalidades
llegando en formatos que nadie eligió para nosotros.

Este script apunta el orquestador a una carpeta de paciente y **reporta lo que pasa en
cada etapa**, incluido lo que falla. No afirma nada: imprime estado, confianza y motivos
de revisión humana, que es lo que los agentes devuelven.

**Los ficheros se resuelven por patrón.** Los nombres del proveedor traen apellidos del
paciente y número de caso; escribirlos aquí los publicaría. Misma regla que en
`desplazamiento_relativo.py` y `composicion_cbct_ios.py`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import traceback
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

RESUMEN_EN = "Runs the full pipeline over one real clinical case, stage by stage."

RAIZ = Path(__file__).resolve().parent.parent
#: La red que lee los dientes de una foto. Sus pesos no se publican.
RED_FOTOS = RAIZ / "data/processed/color-real/red/dientes-foto-1.pt"
# Todos los paquetes del workspace, descubiertos. Estaba escrito a mano y se olvido
# `gaussian-engine` al anadirlo: el caso corrio los tres primeros minutos y murio en la
# etapa de ajuste con un ModuleNotFoundError. Una lista de paquetes que hay que acordarse
# de actualizar es una lista que se queda vieja.
for src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))

from agent_orchestrator import (  # noqa: E402
    CaseInput,
    IngestionPipeline,
    PipelineResult,
    codigo_de_carpeta,
    comprueba_registro,
)
from analysis_agents.correccion import comprueba, las_que_llegan, registro_de  # noqa: E402
from core_schemas import ContratoEtapa, Medida, revisa_conservacion  # noqa: E402
from export_agents import ExportOutput  # noqa: E402
from fusion_agents import arcada_del_nombre  # noqa: E402
from ingestion_agents import ArtifactStore, lector_local  # noqa: E402

FOTOS = ("*.jpg", "*.jpeg", "*.png")
ESCANEOS = (".stl", ".ply")


# ── Registro de ejecución ────────────────────────────────────────────────────────
#
# ⚠️ **Sin esto, una ejecución no se puede atribuir a un código.** Las seis ejecuciones
# del 7 de octubre se registraron con código ad hoc fuera del repositorio: HEAD más un
# hash de diff que nadie puede recalcular. Fijar la semilla y no registrar qué código
# corrió deja la repetibilidad medida sin su premisa. Un árbol sucio no bloquea —los
# ensayos exploratorios son legítimos— pero se DECLARA, y la comparación entre
# ejecuciones lo exige igual en ambas.
CARPETAS_DE_CODIGO = ("scripts", "packages", "apps")


def _git(*argumentos: str, raiz: Path) -> str | None:
    try:
        hecho = subprocess.run(["git", *argumentos], cwd=raiz, capture_output=True,
                               timeout=30, check=True)
    except Exception:  # noqa: BLE001 - sin git se declara desconocido, no se cae
        return None
    return hecho.stdout.decode("utf-8", errors="replace")


def revision_de_codigo(raiz: Path = RAIZ) -> dict:
    """HEAD y estado del árbol. El diff se resume por hash; su contenido no viaja."""
    import hashlib

    head = _git("rev-parse", "HEAD", raiz=raiz)
    if head is None:
        return {"git_head": None, "git_dirty": None, "git_diff_sha256": None,
                "untracked_code": None}
    diff = _git("diff", "HEAD", "--", *CARPETAS_DE_CODIGO, raiz=raiz)
    sueltos = _git("ls-files", "--others", "--exclude-standard", "--",
                   *CARPETAS_DE_CODIGO, raiz=raiz)
    untracked = sorted(x for x in (sueltos or "").splitlines() if x)
    # Si git no ha contestado a una de las dos, no se sabe si está limpio.
    dirty = bool(diff) or bool(untracked) or (None if None in (diff, sueltos) else False)
    return {
        "git_head": head.strip(),
        "git_dirty": dirty,
        "git_diff_sha256": (hashlib.sha256(diff.encode()).hexdigest() if diff else None),
        "untracked_code": untracked,
    }


def entorno_de_software() -> dict:
    """Versiones que condicionan el resultado numérico. No acredita calibración."""
    import platform

    import numpy as np

    entorno: dict = {"python": platform.python_version(), "platform": platform.platform(),
                     "numpy": np.__version__}
    try:
        import scipy

        entorno["scipy"] = scipy.__version__
    except ImportError:
        entorno["scipy"] = None
    try:
        import torch

        entorno["torch"] = torch.__version__
        entorno["cuda_build"] = torch.version.cuda
        entorno["gpu"] = (torch.cuda.get_device_name(0) if torch.cuda.is_available()
                          else None)
    except ImportError:
        entorno.update(torch=None, cuda_build=None, gpu=None)
    return entorno


def denticion_de_etiquetas(fdi: Path) -> dict | None:
    """Con qué lista de piezas se numeró el escáner y dónde no cuadró, o `None` si sin lista."""
    bloque = registro_de(fdi).get("dentition")
    return bloque if isinstance(bloque, dict) else None


def dudas_de_etiquetas(fdi: Path) -> list[dict]:
    """De qué dientes del escáner dudaba el modelo que los numeró. C3 no lo dice."""
    return list(registro_de(fdi).get("doubts") or [])


def revisa_correcciones(fdi: Path) -> None:
    """Que lo que alguien declaró haber corregido en las etiquetas tenga la forma del formato.

    Se mira al empezar: con un papel que no existe o una fecha mal escrita el contenedor no
    validaría, y se sabría media hora después.
    """
    import json

    from pydantic import TypeAdapter, ValidationError
    from uos.derivados import LabelCorrection
    from uos.ficha import shape_errors

    declaradas = registro_de(fdi).get("corrections") or {}
    try:
        TypeAdapter(dict[str, LabelCorrection]).validate_json(json.dumps(declaradas), strict=True)
    except ValidationError as e:
        raise SystemExit("--fdi: la corrección declarada junto a las etiquetas no vale: "
                         f"{shape_errors(e)}") from None


def aviso_sin_lista(ausentes: list[str], etiquetas: list[int]) -> str | None:
    """Que el informe da piezas por ausentes en esta arcada y se numeró sin decírselo al modelo.

    Solo si hay otra pieza detrás del hueco: es donde el modelo corre los números. Al final de
    la arcada no hay nada que correr.
    """
    puestas = {int(c) for c in etiquetas if c > 0}
    cuadrantes = {c // 10 for c in puestas}
    huecos = sorted(int(a) for a in ausentes
                    if int(a) // 10 in cuadrantes and int(a) % 10 < 8
                    and any(c // 10 == int(a) // 10 and c % 10 >= int(a) % 10 for c in puestas))
    if not huecos:
        return None
    return ("numeración del escáner: el informe da por ausentes las piezas "
            + ", ".join(str(h) for h in huecos) + " y se numeró sin saberlo. Donde falta un "
            "diente el modelo corre los números: comprobar los de detrás del hueco, o volver a "
            "numerar con la lista de piezas (`denticion.py` la saca de los informes y "
            "`segmentar_fdi.py --denticion` la usa)")


def avisos_de_piezas(parejas: list[dict], desiguales: list[tuple[int, int]] | None = None
                     ) -> list[str]:
    """Las fronteras entre dientes que tiene que mirar una persona, en un renglón por motivo.

    `parejas` es lo que devuelve `separa_piezas`, y `desiguales`, lo que devuelve la función de ese
    nombre. Con un renglón por pareja, una arcada difícil llenaría ella sola la revisión.
    """
    juntas, estrechas, raras = [], [], []
    ya = {tuple(sorted(p["pair"])) for p in parejas if p["review"]}
    distintas = ["{} y {}".format(*p) for p in desiguales or [] if tuple(sorted(p)) not in ya]
    for p in parejas:
        nombre = "{} y {}".format(*p["pair"])
        if p["action"] == "joined":
            juntas.append(f"{nombre} (queda el {p['kept_code']})")
        elif p["narrow"]:
            estrechas.append(nombre)
        elif p["review"]:
            raras.append(nombre)
    return [f"FDI {' · '.join(cuales)}: {que}" for cuales, que in (
        (juntas, "el modelo puso dos números donde solo cabe un diente. Comprobar en el escaneo "
                 "que es uno y que ese es su número"),
        (estrechas, "no hay sitio para dos dientes. Uno puede ser un trozo del otro o de la "
                    "encía: comprobarlo en el escaneo"),
        (raras, "la frontera entre los dos es demasiado larga o corre a lo largo de la arcada. "
                "Uno puede llevar un trozo del otro: comprobarlo en el escaneo"),
        (distintas, "una corona sale mucho más ancha que la de al lado para lo que miden esos "
                    "dientes. Puede abarcar dos, llevar un trozo de la otra o tener un número que "
                    "no es el suyo: comprobarlo en el escaneo"),
    ) if cuales]


def piezas_en_duda(etiquetas: list[int], denticion: dict | None, dudas: list[dict] | None = None
                   ) -> set[int]:
    """Las piezas del escáner cuyo número no está comprobado.

    ⚠️ **Sin lista de dientes son todas.** El modelo que numera cuenta posiciones, y cuando se
    equivoca corre un lado entero sin que nada lo note (`docs/research/color-de-las-fotos.md`).

    Con lista se duda de un lado entero si el escáner no trae ahí las piezas que ella dice, si ella
    no las dice todas, si la compuerta ya pide comprobar los números de ese lado o si el modelo
    dudaba de alguno (`dudas`). De dos se duda sin arrastrar a las demás: un diente de leche, que
    lleva el código del que le sucede, y una muela del juicio que no está, porque el modelo pone a
    menudo un 8 en la encía de detrás.

    ⚠️ **Lo de la compuerta es lo único que de verdad compara.** Un escáner numerado con la lista
    dice lo mismo que ella, también si la lista está mal: con un diente sacado que ella aún da por
    presente, los de detrás se corren uno y todo cuadra. Los avisos miran lo que el modelo veía
    antes de seguirla. Y con `--solo-avisa` no la ha seguido nadie.
    """
    from analysis_agents.denticion import avisos

    puestas = {int(c) for c in etiquetas if c > 0}
    if denticion is None:
        return puestas
    de_leche = {int(c) for c in (denticion.get("primary_teeth") or {}).values()}
    estados = {int(c): e for c, e in (denticion.get("states") or {}).items()}
    presentes = {c for c, e in estados.items() if e == "present"}
    faltan = {c for c, e in estados.items() if e == "absent"} - de_leche
    # Una pieza que tenía que estar y no está solo corre números si hay otra detrás.
    chocan = {c for c in puestas & faltan if c % 10 < 8} | {
        c for c in presentes - puestas
        if any(p // 10 == c // 10 and p % 10 > c % 10 for p in puestas)}
    a_medias = {c for q in {p // 10 for p in puestas} for c in range(10 * q + 1, 10 * q + 8)
                if estados.get(c, "not_examined") == "not_examined"}
    lados = {c // 10 for c in chocan | a_medias} | set(avisos(denticion)) | {
        int(d["fdi"]) // 10 for d in dudas or []}
    return {c for c in puestas if c // 10 in lados} | (puestas & (de_leche | faltan))


def colores_con_numero(tonos: list, etiquetas: list[int], denticion: dict | None,
                       dudas: list[dict] | None = None) -> tuple[list, list[str]]:
    """Los colores que se pueden guardar con el número de su diente, y por qué no los demás.

    En el modelo cada color está en su diente aunque el número esté mal, porque la foto se casa con
    la forma del escaneo. Entre los datos de cada pieza solo queda el número: si el 15 del escaneo
    es en realidad el 16, ahí el color acaba en otro diente.
    """
    duda = piezas_en_duda(etiquetas, denticion, dudas)
    valen = [t for t in tonos if denticion is not None and t.fdi not in duda]
    fuera = ", ".join(str(t.fdi) for t in tonos if t not in valen)
    if not fuera:
        return valen, []
    motivo = (f"color de las fotos: el modelo va pintado con el de las piezas {fuera}, pero no se "
              "guarda con su número. ")
    if denticion is None:
        motivo += ("El escaneo no se numeró con la lista de dientes del paciente, y sin ella puede "
                   "haber un lado entero con los números corridos. La lista se hace con "
                   "`scripts/denticion.py` y la usa `segmentar_fdi.py --denticion`")
    else:
        motivo += ("En ese lado la lista de dientes no dice lo mismo que el escaneo, no los dice "
                   "todos o el modelo duda, y no se sabe si los números son esos")
    return valen, [motivo]


def fotos_sobre_el_escaneo(
    red: Path, antagonista: Path | None, malla: tuple, etiquetas: Any, fotos: list[Path],
    destino: Path,
) -> tuple[dict | None, Any, str]:
    """`(gaussianas, lo que se ha sacado de las fotos, por qué no)`.

    Con los píxeles de las fotos puestos sobre los dientes. Sin la red que las lee, sin los números
    del escaneo, si no vale ninguna foto o si algo falla, las gaussianas son `None`.
    """
    import numpy as np

    if etiquetas is None or not (np.asarray(etiquetas) > 0).any():
        return None, None, "el escaneo no trae el número de cada diente (`--fdi`)"
    if not red.is_file():
        return None, None, f"no está la red que lee las fotos ({red.name}, `--red-fotos`)"
    try:
        from gaussian_engine.apariencia_foto import proyecta_apariencia
        from gaussian_engine.dientes_foto import carga

        otra = None
        if antagonista is not None:
            with np.load(antagonista) as z:
                otra = z["V"], z["F"], z["limpias"]
        params, color = proyecta_apariencia(*malla, etiquetas, fotos, carga(red), otra=otra,
                                            destino=destino)
    except Exception as e:  # noqa: BLE001 - se hace lo de antes, y se dice
        return None, None, _fallo(e)
    return params, color, "" if params is not None else "ninguna foto encaja en el escaneo"


def _fallo(e: Exception) -> str:
    """Un fallo, para la compuerta. El texto entero sale solo por pantalla, porque puede llevar una
    ruta con el nombre del paciente."""
    traceback.print_exception(e)
    return f"ha fallado el programa ({type(e).__name__})"


def color_de_las_fotos(
    red: Path, antagonista: Path | None, malla: tuple, etiquetas: Any, fotos: list[Path],
    destino: Path, un_tono: Callable[[], tuple[dict, Any]],
) -> tuple[dict | None, Any, list[str]]:
    """`(gaussianas, lo que se ha sacado de las fotos, lo que hay que decir en la compuerta)`.

    Si las fotos no se pueden poner sobre los dientes, `un_tono` saca de ellas un tono por diente.
    Si eso también falla, el caso va sin su color.
    """
    params, color, por_que_no = fotos_sobre_el_escaneo(
        red, antagonista, malla, etiquetas, fotos, destino)
    if params is not None:
        return params, color, list(color.motivos)
    avisos = list(color.motivos) if color else []
    aviso = f"las fotos no se ponen sobre los dientes: {por_que_no}. "
    try:
        params, suyo = un_tono()
    except Exception as e:  # noqa: BLE001 - el caso sale sin color, y se dice
        return None, None, [*avisos, aviso + "Sacar de ellas un tono por diente tampoco se ha "
                            f"podido: {_fallo(e)}. El caso va sin el color de las fotos"]
    aviso += "Cada diente lleva un tono sacado de ellas"
    if color:
        aviso += ": si no son de este paciente, ese tono tampoco es el suyo"
    return params, suyo, [*avisos, aviso, *suyo.motivos]


def lee_mordida(fichero: Path, malla: Path | None) -> tuple[list[Medida], list[str]]:
    """Las medidas de `scripts/mordida.py` y lo que tiene que mirar una persona.

    Se niega si no salieron del escaneo de este caso: serían la mordida de otro. Y un fichero viejo
    puede traer una medida que hoy está desactivada: esa no entra.
    """
    import hashlib
    import json

    from analysis_agents.mordida import ACTIVAS

    datos = json.loads(fichero.read_text(encoding="utf-8"))
    if malla is None or hashlib.sha256(malla.read_bytes()).hexdigest() not in datos["escaneos"]:
        raise SystemExit(f"--mordida {fichero}: no salió del escaneo de este caso")
    medidas = [Medida.model_validate(m) for m in datos["medidas"]]
    return [m for m in medidas if m.nombre.startswith(ACTIVAS)], datos["motivos"]


def pesos_de_etiquetas(fdi: Path) -> str | None:
    """El sha256 de los pesos que produjeron las etiquetas del escáner, o `None`.

    Se lee del `fdi_<arcada>.json` que `segmentar_fdi.py` escribe junto a
    `etiquetas_<arcada>.npy`. ⚠️ **Sin ese dato se declara `null`, nunca el de otro
    modelo.** Aquí se pasaba `--modelo` —los pesos del segmentador del CBCT— como si
    fueran los de las etiquetas del escáner, y todos los contenedores atribuían
    `derived/seg_teeth` al modelo equivocado sin que nada lo distinguiera desde fuera.
    """
    import re

    sha = (registro_de(fdi).get("checkpoint") or {}).get("sha256")
    return sha if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) else None


def version_de_etiquetas(fdi: Path) -> str | None:
    """Qué versión dice ser el modelo que numeró el escáner. C3 no dice ninguna."""
    version = (registro_de(fdi).get("checkpoint") or {}).get("version")
    return version if isinstance(version, str) else None


def con_pesos_de_etiquetas(params: dict, fdi: Path | None) -> dict:
    """La apariencia copia los códigos FDI del escáner: con ellos van la huella y la versión del
    modelo que los puso.

    Se guardan con la apariencia y no al exportar, porque puede reutilizarse en otra ejecución que
    numere con otro modelo. Sin ese dato no queda ninguno, tampoco el que trajera de antes.
    """
    import numpy as np

    params = {k: v for k, v in params.items()
              if k not in ("labels_weights_sha256", "labels_version")}
    if fdi and (pesos := pesos_de_etiquetas(fdi)):
        suyo = {"labels_weights_sha256": pesos, "labels_version": version_de_etiquetas(fdi)}
        params |= {k: np.frombuffer(v.encode(), dtype=np.uint8) for k, v in suyo.items() if v}
    return params


def contenedor_escrito(resultado: PipelineResult) -> Path | None:
    """El `.uos` de esta vuelta, o nada si no ha salido.

    Se cogía el primero de la carpeta: si la exportación no escribía ninguno, la malla mejorada
    salía del contenedor de la vuelta anterior y se daba por nueva.
    """
    salida = resultado.export("uos-export-agent")
    return salida.path if salida is not None and salida.ok else None


def linea_de_canal(e: ExportOutput) -> str:
    """Qué ha sido de un canal. Si falta, por qué: eso no llega a la compuerta."""
    return (f"  {e.agent.split('@')[0]:<24} {e.status.value:<8} "
            f"{'' if e.max_deviation_mm is None else f'{e.max_deviation_mm:.6f} mm'}"
            f"{'' if e.psnr_db is None else f'PSNR {e.psnr_db:.1f} dB'}"
            f"{e.detail if e.status.value == 'missing' and e.detail else ''}")


def di_malla_mejorada(hecho: subprocess.CompletedProcess[str]) -> str:
    """Lo que cuenta `malla_mejorada.py`, y el error si no la ha escrito."""
    dicho = "\n--- 4b · MALLA MEJORADA (desde el `.uos`) ---\n" + hecho.stdout.rstrip()
    if hecho.returncode and hecho.stderr.strip():
        dicho += ("\n  ✗ la malla mejorada no se ha escrito: "
                  + hecho.stderr.strip().splitlines()[-1])
    return dicho


def registro_ejecucion(argv: list[str], semilla: int, paciente: str | None = None) -> dict:
    """Lo que identifica una ejecución: orden, semilla, código, entorno y versiones.

    La orden se guarda tal cual, salvo `paciente`: el identificador de una persona no se escribe.
    """
    from fusion_agents.geometric import GeometricFusionAgent
    from ingestion_agents.cbct_agent import CBCTAgent
    from ingestion_agents.report_agent import ReportAgent
    from uos import UOSExportAgent
    from uos.manifiesto import UOS_VERSION

    return {
        "schema": "ash-run-record/1.0",
        "argv": [a.replace(paciente, "<oculto>") if paciente else a for a in argv],
        "seed": semilla,
        "code": revision_de_codigo(),
        "environment": entorno_de_software(),
        "agents": {CBCTAgent.name: CBCTAgent.version,
                   ReportAgent.name: ReportAgent.version,
                   GeometricFusionAgent.name: GeometricFusionAgent.version,
                   UOSExportAgent.name: UOSExportAgent.version},
        "uos_format": UOS_VERSION,
        "started_at": datetime.now(UTC).isoformat(),
        "finished_at": None,
        "mesh_regeneration_exit_code": None,
        "scope": "Identifies code and environment of one run; not physical calibration",
    }


def escribe_registro(registro: dict, salida: Path) -> Path:
    import json

    ruta = salida / "run-record.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(registro, indent=2, ensure_ascii=False) + "\n")
    return ruta


def _texto_extraible(pdf: Path) -> int:
    """Caracteres que `pdftotext` saca del PDF, o 0 si no hay binario ni texto."""
    try:
        r = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return 0
    return len(b"".join(r.stdout.split()))


def _informes(raiz: Path) -> list[Path]:
    """**Todos** los PDF, ordenados por cantidad de texto de mas a menos.

    Ordenar importa —el primero es el mas informativo y es el que se lee antes en los
    logs— pero **no se filtra nada**, y ese es el arreglo.

    ⚠️ Antes esta funcion devolvia solo los que tenian texto, asi que un PDF escaneado sin
    capa de texto desaparecia **antes de que ningun agente lo viera**. Y el `report-agent`
    ya sabe declararlo («no contiene texto extraible»): filtrar aqui era quitarle el
    trabajo al agente para hacerlo peor, en silencio. Que haya un PDF ilegible en la
    carpeta de un paciente es justo lo que un clinico tiene que saber.

    ⚠️ Y ordenar por NOMBRE tampoco vale: elegia `BRN3C2AF...` —el escaneado— y dejaba el
    informe de IA con los hallazgos por diente para el final. Una carpeta de clinica trae
    papeleo mezclado con lo clinico, y el nombre no distingue uno de otro.
    """
    conteo = [(p, _texto_extraible(p)) for p in sorted(raiz.glob("*.pdf"))]
    return [p for p, _ in sorted(conteo, key=lambda x: -x[1])]


def _escaneos(raiz: Path) -> list[Path]:
    """Los escaneos de la carpeta, por orden de nombre. Los de la mordida no son de una arcada.

    ⚠️ Antes se apartaban las `*DigitalModelUnsectioned*` por «derivadas del CBCT», y no lo son: es
    el modelo cerrado que el programa del escáner saca de un escaneo. Puede ser el que toca, pero va
    detrás: por orden de nombre se adelantaba al escaneo de quien se llame Zapata.

    Un PLY va detrás de los STL, y si se llama como uno de ellos es el mismo escaneo en otro
    formato y no cuenta: se usa el STL, como siempre.
    """
    # `bite`, `BiteScan1`, `bite_reg`… y no «Bitencourt». Los que empiezan por punto los deja macOS.
    mordida = re.compile(r"bite(scan|reg|[^a-z]|$)|mordida")
    suyos = sorted((p for p in raiz.glob("*") if p.suffix.lower() in ESCANEOS
                    and not p.name.startswith(".") and not mordida.search(p.stem.lower())),
                   key=lambda p: ("unsectioned" in p.name.lower(), p.suffix.lower() != ".stl",
                                  p.name))
    en_stl = {p.stem for p in suyos if p.suffix.lower() == ".stl"}
    return [p for p in suyos if p.suffix.lower() == ".stl" or p.stem not in en_stl]


def otros_escaneos(elegido: Path, raiz: Path) -> list[Path]:
    """Los que también podrían ser el escaneo de este recorrido, que trabaja con una arcada.

    No cuentan los que por su nombre son de la otra arcada: los trae cualquier exportación completa.
    """
    arcada = arcada_del_nombre(elegido)

    def podria(p: Path) -> bool:
        suya = arcada_del_nombre(p)
        return p.name != elegido.name and (arcada is None or suya is None or suya == arcada)

    return [p for p in _escaneos(raiz) if podria(p)]


def descubre(raiz: Path) -> CaseInput:
    """Las cuatro modalidades, localizadas por forma y no por nombre.

    El layout de una carpeta de clínica no es el de `synthetic.write_case`: el CBCT llega
    en un subdirectorio con nombre de caso, la malla es STL o PLY y no OBJ, y los informes
    conviven con papeleo que no es clínico. `CaseInput.from_case_dir` no lo cubre, y
    forzarlo a cubrirlo metería en el contrato el layout de un proveedor concreto.
    """
    cbct = next((d for d in sorted(raiz.glob("*_files")) if d.is_dir()
                 and any(d.glob("*.dcm"))), None)
    mallas = _escaneos(raiz)
    informes = _informes(raiz)
    fotos = sorted(p for pat in FOTOS for p in raiz.glob(pat))

    return CaseInput(
        acquisition_id=codigo_de_carpeta(raiz.name),
        cbct=cbct,
        mesh=mallas[0] if mallas else None,
        reports=informes,
        images=fotos,
    )


# Cuánto hacia arriba y hacia abajo de las coronas tiene que llegar el volumen para
# segmentar: un diente entero mide 20-25 mm y no se sabe aún hacia qué lado va la raíz.
MARGEN_SEGMENTACION_MM = 25.0


def _fabrica_segmentador(caso, args, almacen, etq, motivos):
    """Devuelve la fábrica que el orquestador llamará **después** de registrar.

    El trabajo caro —ingerir el CBCT e inferir el volumen de probabilidad— se hace una vez,
    aquí. Lo que queda dentro de la fábrica es solo mover las coronas con la pose que la
    fusión geométrica acaba de calcular.

    ⚠️ **Y esa pose no se recalcula: se lee de `provenance.transform`.** Antes esta función
    registraba por su cuenta, así que la segmentación podía nombrar dientes con una pose
    distinta de la que el snapshot declara y de la que se exporta en el STL — dos verdades
    sobre el mismo paciente, sin que nada las comparase. La transformación va de escáner a
    twin y se aplica en el sentido en que se midió (ver `ExportAgent._to_twin_frame`).
    """
    import numpy as np
    from analysis_agents import SegmentadorDental
    from export_agents.anatomia import anatomical_frame
    from fusion_agents.registration import apply, quaternion_to_matrix
    from ingestion_agents.cbct_agent import _read_series, recorta_serie, tramo_regular
    from ingestion_agents.mesh_agent import read_mesh

    sys.path.insert(0, str(RAIZ / "scripts"))
    from composicion_cbct_ios import probabilidad_por_modelo

    malla = read_mesh(caso.mesh)
    V = np.asarray(malla["positions"], dtype=np.float64)

    serie = _read_series(caso.cbct)
    z_serie = (float(np.min(serie.z)), float(np.max(serie.z)))
    if serie.huecos:
        # El modelo necesita una rejilla regular y aquí no se interpola. Se usa el tramo
        # más largo de cortes seguidos; si cubre los dientes lo decide la fábrica, que
        # ya tiene la pose. Un corte ausente en la bóveda craneal no debería dejar sin
        # segmentar una dentadura que está entera.
        total = len(serie.z)
        inicio, fin = tramo_regular(serie.z)
        serie = recorta_serie(serie, inicio, fin)
        if serie.huecos or fin - inicio < 2:
            raise ValueError(
                "La inferencia CBCT requiere una rejilla regular y esta serie no tiene un "
                "tramo de cortes seguidos utilizable. Ejecutar sin --modelo o aportar una "
                "reconstrucción regular; no se interpolan datos aquí."
            )
        motivos.append(
            f"segmentación del CBCT sobre un tramo de cortes seguidos: {fin - inicio} de "
            f"{total} cortes, z {serie.z[0]:.2f} a {serie.z[-1]:.2f} mm; el resto de la "
            "serie tiene huecos y no se interpola"
        )
        print(f"  segmentador: serie con huecos → tramo regular de {fin - inicio} de "
              f"{total} cortes (z {serie.z[0]:.2f}…{serie.z[-1]:.2f} mm)")
    prob = probabilidad_por_modelo(serie.volume, args.modelo,
                                   espaciado=np.asarray(serie.spacing))
    sx, sy, _z = serie.spacing
    z_ord = np.sort(serie.z)
    z_min, z_max = float(z_ord[0]), float(z_ord[-1])
    # Entre un corte y el siguiente. Buscar en los cortes mismos leía el de arriba la mitad de las
    # veces: los puntos se guardan con 32 bits, y el redondeo los deja un pelo por encima o por
    # debajo de su corte.
    entre_cortes = (z_ord[1:] + z_ord[:-1]) / 2
    medio_paso = float(serie.spacing[2]) / 2

    def sonda(origen_mm):
        """De mm a vóxel, para el `origin` que el campo del snapshot declare.

        Va parametrizada por el origen y no cerrada sobre uno fijo: el centroide depende
        de qué vóxeles entraron al campo, así que cambia con el recorte dental. Cerrarla
        sobre el de otra ingesta es lo que desplomó el nombrado de 14 dientes a 1.
        """

        def probabilidad_en(puntos):
            p = np.asarray(puntos, dtype=np.float64) + origen_mm
            col = np.clip(np.rint((p[:, 0] - serie.origin_xy[0]) / sx).astype(int),
                          0, prob.shape[2] - 1)
            fil = np.clip(np.rint((p[:, 1] - serie.origin_xy[1]) / sy).astype(int),
                          0, prob.shape[1] - 1)
            cor = np.searchsorted(entre_cortes, p[:, 2])
            # Fuera del volumen no hay medida: probabilidad 0, no la del corte del borde.
            fuera = (p[:, 2] < z_min - medio_paso) | (p[:, 2] > z_max + medio_paso)
            return np.where(fuera, 0.0, prob[cor, fil, col])

        return probabilidad_en

    def fabrica(snapshot):
        # ⚠️ El `origin` se lee DEL CAMPO QUE EL PIPELINE YA SEMBRO, no de una ingesta
        # propia. Aqui se reingeria el CBCT con los ajustes por defecto, y en cuanto el
        # orquestador empezo a recortar a la region dental los dos centroides dejaron de
        # coincidir: las coronas caian en otro sitio y el nombrado se desplomo de 14
        # dientes a 1. Un agente que reconstruye por su cuenta lo que ya esta en el
        # snapshot acaba discrepando de el.
        origen_mm = almacen.load(snapshot.gaussian_field_ref)["origin"]
        t = snapshot.provenance.transform
        if t is None:
            print("  segmentador: el snapshot no trae transformación — sin registro no "
                  "se puede saber DÓNDE está cada corona, así que no se segmenta.")
            return None
        # Al marco CENTRADO, que es en el que el agente pasa los puntos: el registro deja
        # las coronas en coordenadas absolutas del CBCT y `campo["centers"]` no las lleva.
        giro = quaternion_to_matrix(t.rotation)
        coronas = apply(giro, np.asarray(t.translation), V) - origen_mm
        # Hacia dónde va la raíz, medido del propio escaneo: al revés que el eje con el que muerden
        # los dientes. Sin ella el nombrado funde cada diente con el que lo ocluye: piezas de 44 y
        # 47 mm cruzando la encía. Ver `TOLERANCIA_OCLUSAL_MM`.
        #
        # Si ese eje no se puede medir, del centro de las coronas al de la encía, que está del lado
        # del hueso. ⚠️ Solo entonces: la encía escaneada no rodea los dientes por igual (arriba,
        # entra el paladar), y en los pacientes simulados se desviaba entre 22 y 58 grados.
        marco, _ = anatomical_frame(V, etq)
        direccion = (coronas[etq == 0].mean(axis=0) - coronas[etq > 0].mean(axis=0)
                     if marco is None else -(giro @ marco.oclusal))
        # Con el volumen recortado, comprobar que cubre las coronas y la raíz entera. Si
        # no, segmentar daría dientes cortados por el borde del tramo y parecerían raíces
        # cortas.
        z_dientes = coronas[etq > 0, 2] + origen_mm[2]
        z_lo = max(float(z_dientes.min()) - MARGEN_SEGMENTACION_MM, z_serie[0])
        z_hi = min(float(z_dientes.max()) + MARGEN_SEGMENTACION_MM, z_serie[1])
        if z_lo < z_min - medio_paso or z_hi > z_max + medio_paso:
            aviso = (f"segmentación del CBCT no ejecutada: el tramo de cortes seguidos "
                     f"(z {z_min:.2f} a {z_max:.2f} mm) no cubre los dientes y sus raíces "
                     f"(z {z_lo:.2f} a {z_hi:.2f} mm)")
            print(f"  segmentador: {aviso}")
            motivos.append(aviso)
            return None
        print(f"  segmentador: {args.modelo.name} · {len(coronas):,} coronas con la pose "
              f"de la fusión · {len(set(etq[etq > 0].tolist()))} códigos FDI")
        return SegmentadorDental(
            sonda(origen_mm), coronas, etq, direccion_raiz=direccion,
            caras=malla["faces"],
            # ⚠️ El recorte apical convierte el ápice en SUPUESTO. Se pide aquí, en el
            # script que monta el caso, y no por defecto en el agente: quien lo active
            # tiene que saber que a partir de ese momento la longitud de la raíz ya no se
            # puede medir sobre el resultado, porque sería medir lo que se ha supuesto.
            recorta_por_longitud=not args.sin_recorte_apical,
        )

    return fabrica


def linea(o) -> str:
    conf = f"{o.provenance.confidence:.2f}" if getattr(o, "provenance", None) else "—"
    return (f"  {o.agent.split('@')[0]:<24} {o.status.value:<8} conf {conf:<5} "
            f"{(o.detail or '')[:70]}")


def _con_color(snapshot, tonos):
    """El snapshot con el color medido metido en sus observaciones por pieza.

    Si una pieza ya tiene observación del informe, se le AÑADE el color en vez de crear
    otra entrada: son dos afirmaciones sobre el mismo diente y partirlas obligaría a quien
    lee a reunirlas. Si no la tiene, se crea una con lo único que se sabe de ella.
    """
    if snapshot is None or not tonos:
        return snapshot
    from core_schemas import (
        ClinicalAttributes,
        Derivation,
        Modality,
        Provenance,
        RegionalObservation,
    )

    por_fdi = {t.fdi: t for t in tonos}
    salida, vistos = [], set()
    for obs in snapshot.regional:
        tono = por_fdi.get(int(obs.region_id)) if str(obs.region_id).isdigit() else None
        if tono is None:
            salida.append(obs)
            continue
        vistos.add(tono.fdi)
        salida.append(obs.model_copy(update={
            "attributes": obs.attributes.model_copy(update={"color": _color(tono)})
        }))
    for fdi, tono in sorted(por_fdi.items()):
        if fdi in vistos:
            continue
        salida.append(RegionalObservation(
            region_id=str(fdi),
            attributes=ClinicalAttributes(color=_color(tono)),
            timestamp=snapshot.timestamp,
            provenance=Provenance(
                source_file=f"sha256:{tono.foto_sha256}",
                modality=Modality.IMAGE,
                agent="gaussian-engine/tono_foto",
                confidence=1.0,
                derivation=Derivation.DETERMINISTIC,
            ),
        ))
    # ⚠️ `model_copy` y NO `dataclasses.replace`: `TwinSnapshot` es un modelo pydantic.
    # `replace` sobre uno lanza «replace() should be called on dataclass instances», y aquí
    # eso lo recogía el `except` de la apariencia, que lo anunciaba como un fallo de
    # entrenamiento. El contenedor salía entero, con su PSNR y su cabecera, y sin el color de
    # cada pieza: un fallo de contrato disfrazado de aviso.
    return snapshot.model_copy(update={"regional": salida})


def _color(tono):
    from core_schemas import ColorCorona

    return ColorCorona(
        cervical=tuple(float(x) for x in tono.lab[0]),
        medio=tuple(float(x) for x in tono.lab[1]),
        incisal=tuple(float(x) for x in tono.lab[2]),
        foto_sha256=tono.foto_sha256,
        n_pixeles=int(tono.n_pixeles),
        correccion_iluminacion=(
            None if tono.correccion is None
            else tuple(float(b) for b in tono.correccion)
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--caso", type=Path, required=True)
    ap.add_argument("--paciente", metavar="ID",
                    help="Identificador del paciente en la clínica, si el CBCT no lo trae. No "
                    "se escribe en ningún sitio: solo su seudónimo.")
    ap.add_argument("--cbct", type=Path,
                    help="Directorio de una serie CBCT seleccionada explícitamente.")
    ap.add_argument("--escaneo", type=Path, metavar="STL|PLY",
                    help="Qué escaneo es el del caso. Sin esto se usa el primero de la carpeta por "
                         "orden de nombre y, si hay otro que podría serlo, queda dicho en la "
                         "revisión humana.")
    ap.add_argument("--fecha-visita", type=date.fromisoformat, metavar="AAAA-MM-DD",
                    help="Cuándo fue la visita. Sin esto se usa la fecha del estudio del CBCT; si "
                         "no la trae, la de hoy, y queda dicho en la revisión humana.")
    ap.add_argument("--seguir-igual", action="store_true",
                    help="Sigue aunque el control del CBCT diga que la serie no sirve. Si no se "
                         "puede cargar, o no hay CBCT, el caso sale sin él. Queda escrito en la "
                         "revisión humana.")
    ap.add_argument("--semilla", type=int, default=0,
                    help="Semilla de NumPy/PyTorch; no acredita repetibilidad medida.")
    ap.add_argument("--salida", type=Path, default=RAIZ / "data/processed/caso-completo")
    ap.add_argument(
        "--max-primitivas", type=int, default=2_500_000,
        help="Tope de gaussianas del campo. Con 2.500.000 caben enteras las dos arcadas y sus "
             "raíces de un CBCT de 0,3 mm. El defecto del agente (500.000) esta pensado "
             "para un FOV acotado; sobre una cabeza entera deja los dientes con el 7%% de "
             "su volumen.",
    )
    ap.add_argument(
        "--gs-apariencia", type=Path, default=None,
        help="Directorio con el escaner ya entrenado como 3DGS (lo produce "
             "scripts/entrena_gs_escaner.py). Anade dos capas de APARIENCIA al paquete "
             "del visor, llevadas al marco del twin. No sustituye a las capas medidas.",
    )
    ap.add_argument(
        "--entrena-apariencia", action="store_true",
        help="Entrena apariencia 3DGS contra renders coloreados con información de fotos "
             "(gsplat + Blender, necesita GPU). El campo resultante viaja como "
             "`asset.appearance` en el .uos; no acredita color clínico del paciente. "
             "⚠️ REQUIERE `--gs-apariencia` y fotos en image_refs. Con `--red-fotos` no se entrena "
             "nada: cada punto del escaneo lleva el píxel de la foto que lo ve mejor.",
    )
    ap.add_argument(
        "--red-fotos", type=Path, default=RED_FOTOS, metavar="PT",
        help="Los pesos de la red que lee qué dientes hay en cada foto. Con ella las fotos se "
             "ponen sobre los dientes del escaneo; sin ella, o si no vale ninguna, cada diente "
             "lleva un tono, como hasta ahora. No se publican: ver "
             "docs/research/dataset-iop-compass.md. Por defecto: %(default)s, si está.",
    )
    ap.add_argument(
        "--antagonista", type=Path, default=None, metavar="NPZ",
        help="La otra arcada del paciente, escaneada en mordida con esta: el "
             "`segmentacion_<arcada>.npz` que deja `segmentar_fdi.py`. Solo sirve para situar "
             "mejor las fotos: con las dos arcadas se aprovechan más.",
    )
    ap.add_argument(
        "--ajusta-campo", action="store_true",
        help="Ajustar elipsoides anisotropos a la densidad medida. El campo resultante es "
             "DERIVADO: su escala deja de ser el voxel que produjo la gaussiana y pasa a "
             "ser la forma que reconstruye la densidad, asi que NO se puede medir encima.",
    )
    ap.add_argument(
        "--compresion", type=float, default=13.0,
        help="Compresion del FONDO (la region sin nombre: hueso y craneo). Por defecto 13.",
    )
    ap.add_argument(
        "--compresion-dientes", type=float, default=2.0,
        help="Compresion de las piezas con nombre. Por defecto 1: mismo numero de "
             "gaussianas que semillas, pero elipsoides ajustados en vez de esferas del "
             "tamano del voxel. Medido: de 2 a 13 el error es PLANO (45-47 HU), asi que "
             "se elige por resolucion — con 13 el espaciado sube a 0,908 mm y una raiz de "
             "4 mm son cuatro gaussianas; con 2 son diez. Por debajo de 2 es degenerado.",
    )
    ap.add_argument(
        "--sin-recorte-apical", action="store_true",
        help="No recortar la raiz a la longitud anatomica de su tipo. Sin el recorte las "
             "piezas arrastran hueso alveolar (medido: 34,3 mm en un molar de ~20); con "
             "el, el apice pasa a ser SUPUESTO y no se puede medir longitud radicular.",
    )
    ap.add_argument(
        "--sin-recorte-dental", action="store_true",
        help="No acotar el campo a la dentadura. Solo para un CBCT que YA venga acotado: "
             "sobre uno de cabeza entera el compuesto sale en filamentos.",
    )
    ap.add_argument(
        "--modelo", type=Path, default=None,
        help="Checkpoint del segmentador de CBCT. Con el, la etapa de SEGMENTACION corre "
             "de verdad y puebla `region_id`; sin el no hay `Segmenter` y la etapa "
             "sencillamente no se ejecuta, que es lo que ha pasado hasta hoy.",
    )
    ap.add_argument(
        "--solo-gaussianas", action="store_true",
        help="El contenedor lleva SOLO el campo gaussiano y el manifiesto: fuera también "
             "la malla convertida `scene.glb`. Los originales (STL, DICOM, fotos, "
             "informes) no viajan nunca, con esta bandera o sin ella: se declaran por su "
             "dirección de contenido. ⚠️ Sin la malla, `derived/seg_teeth` tampoco viaja "
             "—indexa sus vértices— así que el FDI tiene que ir por gaussiana en el "
             "propio campo.",
    )
    ap.add_argument(
        "--fdi", type=Path, default=None,
        help="`region_id` por vertice del escaneo intraoral. Es la mitad que dice CUAL es "
             "cada diente: el modelo del CBCT es binario y no puede darla.",
    )
    ap.add_argument(
        "--informes-en-prosa", action="store_true",
        help="Leer los informes también con un modelo de lenguaje de esta máquina (Ollama). Lo "
             "que el modelo entiende de una frase va a revisión.",
    )
    ap.add_argument(
        "--modelo-informes", default=lector_local.MODELO, metavar="MODELO",
        help="El modelo de `--informes-en-prosa`. Por defecto: %(default)s.",
    )
    ap.add_argument(
        "--lado-foto", action="append", default=[], metavar="FOTO=FDI",
        help="Qué diente es la primera corona que se ve ENTERA en una foto de lado, empezando por "
             "la izquierda del encuadre: `nombre=FDI`. Repetible. Los dos lados de la boca son un "
             "espejo, así que la foto sola no dice cuál es: lo dice una persona y se comprueba con "
             "el escaneo, y si no cuadran esa foto no aporta color. Una foto hecha con espejo hay "
             "que darle la vuelta antes. `nombre=no` dice que no es una vista de lado de la arcada "
             "de arriba: una oclusal, la otra arcada o un primer plano. Solo se mira cuando las "
             "fotos no se ponen sobre el escaneo (`--red-fotos`): ahí el lado lo dice la forma de "
             "los dientes.",
    )
    ap.add_argument(
        "--margen-gingival", choices=("no", "propone", "aplica", "aplica-experto"),
        default="no",
        help="Anclar el margen corona-encía de las etiquetas del escáner al surco "
             "cervical. `propone` calcula qué movería y lo declara sin cambiar nada; "
             "`aplica` lo cambia. Desde el 2026-11-24 los dos usan `M10`: "
             "`ancla_al_pliegue` con el listón de surco 2,0 y después "
             "`devuelve_anillos` (§6.19-6.20 de la nota de segmentación). Por defecto "
             "`no`: solo está confirmado en Teeth3DS+ y en un caso clínico. "
             "Su acierto sobre un caso concreto solo lo dice una línea trazada sobre ese "
             "caso: ver `scripts/puntua_margen.py`. `aplica-experto` sigue siendo el "
             "método de antes con el surco de un experto (percentil 5), solo en el "
             "maxilar: en la mandíbula dañó coronas y se usan los umbrales de siempre.",
    )
    ap.add_argument(
        "--registro", metavar="{auto,clasico}", default="auto",
        help="Registrador escáner↔CBCT. `auto` (por defecto): `fusion_agents.bordes`, que busca "
             "el borde de cada diente. Necesita `--fdi`; sin él usa el ICP de siempre y lo dice. "
             "`clasico`: el ICP de siempre.",
    )
    ap.add_argument("--mordida", type=Path, metavar="JSON",
                    help="El `mordida.json` de `scripts/mordida.py`: añade al caso el resalte. "
                         "Ver docs/research/mordida.md.")
    ap.add_argument(
        "--ficha", type=Path, default=None,
        help="La ficha del caso, rellena: por qué viene el paciente, su salud y lo que se "
             "pide. La plantilla la escribe `scripts/ficha.py plantilla`. Viaja en "
             "`clinical/record.json`, y lo que falte para su destino sale por la compuerta.",
    )
    ap.add_argument("--reusa-apariencia-uos", type=Path,
                    help="UOS anterior del mismo escaneo; recupera sus tonos sin reentrenar.")
    ap.add_argument("--reusa-apariencia-artefacto", type=Path,
                    help="NPZ archivado que debe coincidir con la apariencia de ese UOS.")
    args = ap.parse_args()
    try:
        comprueba_registro(args.registro)
    except ValueError as exc:
        ap.error(f"--registro: {exc}")
    if args.fecha_visita and args.fecha_visita > date.today():
        ap.error(f"--fecha-visita {args.fecha_visita}: ese día aún no ha llegado")
    # «.» y «..» no tienen nombre propio, y con él se busca lo que ya había de este caso.
    if args.caso.name in ("", ".."):
        args.caso = args.caso.resolve()
    import numpy as np

    np.random.seed(args.semilla)
    try:
        import torch

        torch.manual_seed(args.semilla)
    except ImportError:
        pass
    if bool(args.reusa_apariencia_uos) != bool(args.reusa_apariencia_artefacto):
        ap.error("La reutilización requiere el UOS anterior y su artefacto")
    if args.reusa_apariencia_uos and args.entrena_apariencia:
        ap.error("Reutilizar y entrenar apariencia son operaciones distintas")
    registro = registro_ejecucion(sys.argv, args.semilla, args.paciente)
    if args.informes_en_prosa:
        try:
            registro["report_model"] = lector_local.version(args.modelo_informes)
        except (RuntimeError, ValueError) as exc:
            ap.error(str(exc))
    escribe_registro(registro, args.salida)

    caso = replace(descubre(args.caso), patient_id=args.paciente)
    if args.cbct is not None:
        if not args.cbct.is_dir():
            ap.error("--cbct debe ser un directorio de una sola serie DICOM")
        caso = replace(caso, cbct=args.cbct)
    if args.escaneo is not None:
        if not args.escaneo.is_file() or args.escaneo.suffix.lower() not in ESCANEOS:
            ap.error("--escaneo debe ser el fichero STL o PLY de un escaneo")
        caso = replace(caso, mesh=args.escaneo)
    if args.antagonista is not None:
        try:
            with np.load(args.antagonista) as z:
                esta = {"V", "F", "limpias"} <= set(z.files)
        except (OSError, ValueError, BadZipFile):
            esta = False
        if not esta:
            ap.error("--antagonista debe ser el `segmentacion_<arcada>.npz` de `segmentar_fdi.py`")
    mordida = lee_mordida(args.mordida, caso.mesh) if args.mordida else None
    if args.fdi:
        revisa_correcciones(args.fdi)
    # Antes de nada caro: una ficha que no encaja tiraría la exportación, que es lo último.
    ficha = None
    if args.ficha is not None:
        from uos.ficha import read_record, unknown_files

        try:
            ficha = read_record(args.ficha)
        except (OSError, ValueError) as e:
            ap.error(f"--ficha {args.ficha}:\n{e}")
        if ajenos := unknown_files(ficha, [p.name for p in (*caso.images, *caso.reports,
                                                            caso.mesh) if p is not None]):
            ap.error("--ficha nombra ficheros que no están en el caso, en " + ", ".join(ajenos))
    lado_fotos: dict[Path, int] = {}
    for par in args.lado_foto:
        nombre, _, codigo = par.partition("=")
        elegidas = [f for f in caso.images if nombre in f.name]
        # `no` dice que esa foto no es una vista de lado de la arcada de arriba. Ver
        # `gaussian_engine.tono_foto.NO_ES_TIRA`.
        if codigo.strip().lower() == "no":
            codigo = "0"
        if len(elegidas) != 1 or not codigo.isdigit():
            que = "no cuadra con ninguna foto" if not elegidas else (
                "cuadra con varias fotos" if len(elegidas) > 1 else "el FDI no es un número")
            raise SystemExit(f"--lado-foto {par!r}: {que}")
        lado_fotos[elegidas[0]] = int(codigo)
    # Antes iba siempre la de hoy, y un caso de hace un año salía fechado el día en que se exporta.
    from uos.volumen import fecha_del_estudio

    fecha = args.fecha_visita or (fecha_del_estudio(caso.cbct) if caso.cbct else None)
    motivos_fecha = [] if fecha else [
        "Fecha: nadie ha dicho cuándo fue la visita y el CBCT no lo dice. El contenedor lleva la "
        "del día en que se ha exportado. Se dice con `--fecha-visita`."]
    if fecha:
        caso = replace(caso, timestamp=datetime(fecha.year, fecha.month, fecha.day, tzinfo=UTC))
    print("=" * 78)
    print(f"CASO: {args.caso.name}")
    print("=" * 78)
    print(f"  visita   {fecha or '— sin fecha: irá la de hoy'}"
          + (" (la del estudio del CBCT)" if fecha and not args.fecha_visita else ""))
    print(f"  CBCT     {caso.cbct.name if caso.cbct else '— no encontrado'}"
          + (f"  ({len(list(caso.cbct.glob('*.dcm')))} cortes)" if caso.cbct else ""))
    print(f"  malla    {'sí' if caso.mesh else '— no encontrada'}")
    # Elegir por orden de nombre es elegir al azar. Si el escaneo es de otra boca, o de antes de
    # cambiarle las coronas, el contenedor lleva unas raíces que no son de esos dientes.
    motivos_escaneo: list[str] = []
    if args.escaneo is None and caso.mesh:
        otros = otros_escaneos(caso.mesh, args.caso)
        if fuera := len(_escaneos(args.caso)) - 1 - len(otros):
            print(f"           la otra arcada no entra ({fuera} fichero(s)): el recorrido usa una")
        if otros:
            print(f"⚠ Se usa {caso.mesh.name}, y también podría ser "
                  f"{', '.join(p.name for p in otros)}. Elígelo con `--escaneo`.")
            motivos_escaneo.append(
                f"Escáner: en la carpeta hay {len(otros) + 1} escaneos que podrían ser el del "
                "caso, y se ha usado el primero por orden de nombre. Nadie ha dicho cuál es.")
    print(f"  informes {len(caso.reports)} (los ilegibles NO se filtran: los declara "
          f"el `report-agent`)")
    print(f"  fotos    {len(caso.images)}")
    print(f"  ficha    {'— sin ficha' if ficha is None else f'{len(ficha.entries)} entradas'}")

    # Se pasa una FÁBRICA, no un `Segmenter`: la segmentación necesita las coronas ya
    # movidas al marco del CBCT, y esa pose no existe hasta que `fuse()` registra.
    almacen = ArtifactStore(args.salida / "artifacts")
    # El `.uos` de ESTE caso, y no otro que haya en la carpeta: en la salida por defecto se juntan
    # los de todos.
    from uos.contenedor import ruta_uos
    from uos.derivados import sha256_de_fichero
    from uos.procedencia import de_otro_paciente

    anterior = ruta_uos(args.salida / "export" / args.caso.name)
    # El CBCT se revisa antes de empezar: en un caso real faltaban cortes y no se supo hasta que
    # falló la segmentación, media hora después. Con una serie que no se puede cargar, o que
    # daría medidas falsas, solo se sigue si alguien lo pide, y queda escrito en la compuerta.
    revision, lectura, encajes = None, {}, {}
    motivos_cbct: list[str] = []
    se_carga = True
    if caso.cbct:
        from uos import control
        from uos.serie import revisa

        revision = revisa(caso.cbct)
        print("\n--- 0 · CONTROL DEL CBCT ---\n" + control.texto_serie(revision))
        if args.cbct is None and (otras := [
                d.name for d in sorted(args.caso.glob("*_files"))
                if d != caso.cbct and any(d.glob("*.dcm"))]):
            print(f"⚠ Se usa {caso.cbct.name}, y también hay cortes en {', '.join(otras)}. Si son "
                  "de la misma serie, júntalos. Si querías otra, repite con `--cbct`.\n")
        # Media serie copiada, si sus cortes van seguidos, parece entera. Solo se nota en la altura.
        print(control.texto_campo(revision) + "\n")
        if revision.sirve == "no":
            se_carga = not any("load" in p.stops for p in revision.problemas)
            if not se_carga and not caso.mesh:
                print("✗ Este CBCT no se puede cargar, y sin escaneo no queda caso que sacar.")
                return 1
            if not args.seguir_igual:
                print("✗ Con este CBCT el recorrido no sigue. Para seguir a sabiendas, repite con "
                      "`--seguir-igual`: quedará escrito en la revisión humana.")
                if not se_carga:
                    print("  Como no se puede cargar, el caso saldrá sin él."
                          + ("" if args.paciente else " Di también de qué paciente es, con "
                             "`--paciente ID`: eso se lee del CBCT."))
                return 1
            motivos_cbct.append("CBCT: el control dice que la serie no sirve, y se ha seguido a "
                                "sabiendas con `--seguir-igual`.")
        motivos_cbct += [f"CBCT: {p.message}" for p in revision.problemas if p.level != "note"]
        # Lo que una persona dejó dicho en el `.uos` anterior pasa a la versión nueva.
        no_valen = None
        if anterior.is_file():
            try:
                lectura, no_valen, encajes = control.lo_anterior(anterior, revision)
            except (ValueError, OSError, BadZipFile):
                no_valen = ("El `.uos` anterior de este caso no se puede leer. Si alguien había "
                            "marcado regiones o comprobado el encaje, se pierde.")
        if no_valen:
            print(f"⚠ {no_valen}")
            motivos_cbct.append(f"CBCT: {no_valen}")
    # ⚠️ Las etiquetas se cargan y se rellenan UNA VEZ, y las usan los dos: el segmentador
    # y el canal del visor. Estaban duplicadas —el segmentador con los huecos cerrados y
    # el visor con las crudas— y las dos mitades discrepaban sobre qué vértice es corona.
    etq_ios = None
    margen_gingival: dict | None = None
    motivos_margen: list[str] = []
    motivos_piezas: list[str] = []
    motivos_origen: list[str] = []
    estado_etiquetas: str | None = None
    correcciones: dict = {}
    if args.fdi and caso.mesh:
        import numpy as _np
        from analysis_agents import absorbe_islas as _absorbe
        from analysis_agents import afina_fronteras as _afina
        from analysis_agents import quita_motas as _motas
        from analysis_agents import rellena_etiquetas as _rellena
        from analysis_agents import rellena_huecos_interiores as _huecos
        from analysis_agents.separacion import desiguales as _desiguales
        from analysis_agents.separacion import separa_piezas as _separa
        from ingestion_agents.mesh_agent import read_mesh as _lee

        _malla_ios = _lee(caso.mesh)
        _V = _np.asarray(_malla_ios["positions"], dtype=_np.float64)
        _Fc = _np.asarray(_malla_ios["faces"], dtype=_np.int64)
        _cruda = _np.load(args.fdi).astype(_np.int64)
        # ⚠️ Comprobado ANTES de usarlo, y con el número delante. Pasar las etiquetas de
        # otro paciente no da un resultado raro: da un `IndexError` doscientas líneas más
        # abajo, dentro de un KD-tree, que no dice nada de lo que pasó. Las etiquetas
        # indexan los vértices DEDUPLICADOS de esta malla y de ninguna otra.
        if len(_cruda) != len(_V):
            print(f"  ✗ `--fdi` trae {len(_cruda):,} etiquetas y esta malla tiene "
                  f"{len(_V):,} vértices deduplicados: no son del mismo escaneo.")
            return 1
        # Si son las que escribió el modelo. Antes de limpiarlas, que es cuando se puede comparar.
        _origen_etq = comprueba(args.fdi, _cruda)
        estado_etiquetas = _origen_etq.estado
        etq_ios = _rellena(_V, _cruda)
        cerrados = int((etq_ios > 0).sum()) - int((_cruda > 0).sum())
        if cerrados:
            print(f"  etiquetas del escáner: {int((_cruda > 0).sum()):,} → "
                  f"{int((etq_ios > 0).sum()):,} vértices de corona "
                  f"(+{cerrados:,} huecos cerrados)")
        # ⚠️ Va DESPUÉS de rellenar y ANTES de que nadie las use: estas etiquetas son las
        # SEMILLAS con las que se nombra el CBCT, así que una isla mal etiquetada aquí se
        # convierte allí en una pieza entera que viaja al visor, a las vistas y a la capa
        # clínica. El sitio barato de matarla es éste.
        etq_ios, _islas = _absorbe(_V, etq_ios)
        for _origen, _destino, _n in _islas:
            print(f"  ⚠ FDI {_origen}: {_n:,} vértices metidos dentro del {_destino}, no "
                  f"son una pieza. Absorbidos — el caso pasa a tener "
                  f"{len({int(x) for x in etq_ios if x > 0})} dientes.")
        # El contacto interproximal no tiene borde geométrico, así que la etiqueta sale
        # difuminada y encender una pieza enciende un trozo de la vecina. Ver
        # `afina_fronteras`: NO toca el margen gingival, que sí es una frontera clínica.
        etq_ios, _movidos = _afina(_V, etq_ios)
        if _movidos:
            print(f"  frontera entre piezas contiguas afilada: {_movidos:,} vértices "
                  f"reasignados a su vecino por mayoría")
        # Y el simétrico de `rellena_etiquetas`: un vértice de diente rodeado de encía es
        # encía. Sin esto quedan motas color hueso salpicadas sobre el rosa del visor.
        etq_ios, _motitas = _motas(_V, etq_ios)
        if _motitas:
            print(f"  motas de diente en mitad de la encía: {_motitas:,} quitadas "
                  f"(el margen gingival no se toca)")
        # Y los huecos que el relleno por vecindario no alcanza porque son mayores que el
        # vecindario. El criterio es la CONECTIVIDAD: la encía de una arcada es una sola
        # región conexa, margen incluido, así que cualquier otra componente de encía está
        # rodeada de diente. El primer intento iba por distancia a «encía de verdad» y era
        # circular; ver `rellena_huecos_interiores`.
        etq_ios, _dentro = _huecos(_V, etq_ios)
        if _dentro:
            print(f"  huecos de encía en mitad de una corona: {_dentro:,} rellenados "
                  f"(componentes de encía rodeadas de diente)")
        # La frontera entre dos dientes, al surco que los separa. Va con las coronas ya sin
        # huecos y antes del margen de la encía, que da por buena la pieza de cada vértice.
        etq_ios, _parejas = _separa(_V, _Fc, etq_ios)
        if _movidos := sum(p["moved"] for p in _parejas if p["action"] == "cut"):
            print(f"  frontera entre dientes llevada a su surco: {_movidos:,} vértices "
                  "cambian de diente")
        motivos_piezas = avisos_de_piezas(_parejas, _desiguales(_V, etq_ios))
        for _m in motivos_piezas:
            print(f"  ⚠ {_m}")
        # ⚠️ **El recorte al cuello (`recorta_al_cuello`) NO se aplica, y está medido.**
        # Sobre 40 arcadas de Teeth3DS+ acerca el margen al del experto (2,38 → 1,61 mm) y
        # deja 21 piezas de 520 con menos del 85 % de su corona, cinco veces más que antes;
        # sobre este caso clínico devolvía a la encía 9.942 vértices y se veía la encía
        # bajando sobre las coronas. No sabe declinar: sin surco corta a la altura de tabla.
        #
        # Lo que sí puede aplicarse, y solo si se pide, es `ancla_al_pliegue`: un corte que
        # sigue el surco cervical y deja como está la pieza donde no lo encuentra.
        #
        # ⚠️ **Va EL ÚLTIMO, después de cerrar los huecos, y el orden no es indiferente.**
        # Un hueco de encía dentro de una corona es encía para el corte, que tendría que
        # rodearlo por donde no hay surco: puesto antes de `rellena_huecos_interiores`,
        # sobre este caso declinaba las 14 piezas. Es además el orden en que lo mide el
        # banco de pruebas. Los registros por pieza viajan al gate y al contenedor.
        if args.margen_gingival != "no":
            from analysis_agents.frontera import ANILLOS_DEVUELTOS as _anillos
            from analysis_agents.frontera import FUERZA_PLIEGUE_PRUDENTE as _prudente
            from analysis_agents.frontera import ancla_al_pliegue as _ancla
            from analysis_agents.frontera import devuelve_anillos as _devuelve
            from analysis_agents.frontera import umbrales_de_pliegue as _umbrales

            # `aplica-experto`: el listón del surco baja al del margen de un experto, solo
            # en el maxilar. Ver `umbrales_de_pliegue` y la nota de investigación, §6.9.
            _criterio = "experto" if args.margen_gingival == "aplica-experto" else "metodo"
            _fuerza, _cobertura, _aviso = _umbrales(etq_ios, _criterio)
            # `aplica` y `propone` son `M10` desde el 2026-11-24 (§6.20): el listón de `M8`
            # y la fila del pliegue devuelta. `aplica-experto` sigue como estaba.
            _m10 = _criterio == "metodo"
            if _m10:
                _fuerza = _prudente
            _anclada, _registros = _ancla(_V, _Fc, etq_ios, fuerza_minima=_fuerza,
                                          cobertura_minima=_cobertura)
            _devueltos = 0
            if _m10:
                _cortada = _anclada
                _anclada = _devuelve(_Fc, etq_ios, _cortada, _anillos)
                _devueltos = int(((_cortada == 0) & (_anclada > 0)).sum())
            _movidas = {t: r for t, r in _registros.items() if r["moved"]}
            _declinadas = sorted(t for t, r in _registros.items() if r["declined"])
            _cedidos = int(((etq_ios > 0) & (_anclada == 0)).sum())
            aplica = args.margen_gingival in ("aplica", "aplica-experto")
            margen_gingival = {
                "method": ("analysis_agents.frontera.ancla_al_pliegue + devuelve_anillos (M10)"
                           if _m10 else "analysis_agents.frontera.ancla_al_pliegue"),
                "applied": aplica,
                "criterion": _criterio,
                "thresholds": {"crease_strength": _fuerza, "crease_coverage": _cobertura},
                "rings_returned": _anillos if _m10 else 0,
                "vertices_returned": _devueltos,
                # Los registros por pieza son del corte, ANTES de devolver los anillos.
                "teeth": {str(t): r for t, r in sorted(_registros.items())},
            }
            print(f"  margen gingival ({'aplicado' if aplica else 'solo propuesto'}): "
                  f"{len(_movidas)} piezas al surco cervical, {_cedidos:,} vértices "
                  f"cedidos a la encía; {len(_declinadas)} sin surco claro, intactas")
            motivos_margen.append(
                f"margen gingival {'anclado' if aplica else 'propuesto, NO aplicado'} al "
                f"surco cervical en {len(_movidas)} piezas ({_cedidos:,} vértices): es una "
                "corrección geométrica confirmada sobre Teeth3DS+ y sobre un solo caso "
                "clínico, no validada; su acierto en este caso solo lo dice una línea "
                "trazada sobre él (scripts/puntua_margen.py)")
            if _criterio == "experto" and _aviso is None:
                motivos_margen.append(
                    "margen gingival con el listón del experto (surco ≥ "
                    f"{_fuerza}, cobertura ≥ {_cobertura}): se eligió sobre las líneas de "
                    "dos dentistas en un solo caso maxilar, y en Teeth3DS+ dañó coronas en "
                    "la mandíbula; confirmarlo exige una línea nueva trazada a ciegas")
            if _aviso:
                motivos_margen.append(f"margen gingival: {_aviso}")
            if _declinadas:
                motivos_margen.append(
                    "margen gingival sin surco claro, frontera sin corregir en las piezas "
                    + ", ".join(str(t) for t in _declinadas))
            if aplica:
                etq_ios = _anclada
        correcciones, _deshecho = las_que_llegan(_origen_etq, _cruda, etq_ios)
        if correcciones:
            print(f"  borde corregido por una persona: FDI {', '.join(correcciones)}")
        motivos_origen = [*_origen_etq.motivos, *_deshecho]
        for _m in motivos_origen:
            print(f"  ⚠ {_m}")

    fabrica = None
    if args.modelo and args.fdi and caso.mesh and caso.cbct and se_carga:
        try:
            fabrica = _fabrica_segmentador(caso, args, almacen, etq_ios, motivos_cbct)
        except ValueError as exc:
            print(f"  ✗ No se ejecuta el caso con estos datos de entrada: {exc}")
            return 1

    pipe = IngestionPipeline(almacen,
                            quarantine_dir=args.salida / "quarantine",
                            cbct_recorte_dental=not args.sin_recorte_dental,
                            cbct_max_primitivas=args.max_primitivas,
                            report_backend="local" if args.informes_en_prosa else "rules",
                            report_model=args.modelo_informes if args.informes_en_prosa else None,
                            segmenter_factory=fabrica,
                            admite_sin_cbct=args.seguir_igual)

    print("\n--- 1 · INGESTA ---")
    r = pipe.run(caso)
    for o in r.outcomes:
        print(linea(o))
        for texto in o.para_revisar:
            print(f"      ✎ {texto}")
    print(f"  → latencia {r.latency_s:.1f} s (presupuesto 60) · "
          f"snapshot {'sí' if r.snapshot else 'NO'}")
    if r.snapshot is None:
        print("\n✗ Sin campo gaussiano no hay TwinSnapshot. El recorrido para aquí.")
        for m in r.hitl_reasons:
            print(f"    · {m}")
        if caso.mesh and not args.seguir_igual:
            print("  Para sacar el caso sin CBCT, repite con `--seguir-igual`.")
        return 1
    con_campo = r.snapshot.gaussian_field_ref is not None
    if not r.patient_pseudonym:
        print("\n✗ No se sabe de qué paciente es: " + (
            "el CBCT no trae su identificador, o lo trae borrado." if con_campo else
            "se lee del CBCT, y el caso va sin él.") + " Repetir con `--paciente ID`.")
        return 1
    if motivo := de_otro_paciente(anterior, r.patient_pseudonym):
        print(f"\n✗ En {anterior}: {motivo}.")
        return 1
    print(f"  → {f'{r.snapshot.n_primitives:,} primitivas' if con_campo else 'sin CBCT'} · "
          f"{len(r.snapshot.regional)} observación(es) regional(es) · "
          f"{len(r.snapshot.medidas)} medida(s) no regional(es)")
    for m in r.snapshot.medidas:
        marca = "⚠ FUERA" if m.fuera_de_rango else ""
        print(f"      {m.nombre:<10} {m.valor:>7.2f}{m.unidad:<2} {m.lado or ' ':<2}"
              f"[{m.normal_min:g}, {m.normal_max:g}] {marca}")

    print("\n--- 2 · FUSIÓN (registro malla ↔ campo) ---")
    if caso.mesh is None or r.snapshot.surface_ref is None:
        print("  sin malla: no hay nada que registrar")
        fus = r
    elif not con_campo:
        print("  sin CBCT: no hay nada que registrar")
        fus = r
    else:
        # Las dos nubes las elige el ORQUESTADOR, no este script.
        #
        # ⚠️ Aquí vivían 40 líneas de pegamento: aislar la arcada del lóbulo que toca,
        # quedarse con la cresta, submuestrear. Estaba bien medido y estaba en el sitio
        # equivocado — un caso clínico no se podía pasar por el pipeline sin que una
        # persona reescribiera eso. Ahora es `IngestionPipeline.prepara_registro`, con
        # sus tests, y lo que tuvo que dar por bueno entra en el gate de revisión en vez
        # de quedarse en un `print`. Ver `fusion_agents.preparacion`.
        print(f"  arcada del escaneo: "
              f"{arcada_del_nombre(caso.mesh) or 'INDETERMINADA'}")
        # `dos_arcadas=True` lo declara este script porque lo SABE: un CBCT dental de
        # FOV completo trae maxilar y mandíbula, y el escaneo intraoral es de una sola.
        # El dato no puede deducirlo —en oclusión no hay valle que encontrar—, así que lo
        # dice quien tiene el contexto. Ver `fusion_agents.preparacion`.
        # Con `--fdi`, las etiquetas del escáner dicen qué es corona y hacia dónde mira el
        # paciente, y el registro va por el borde de cada diente. Ver `fusion_agents.bordes`.
        fus = pipe.fuse(r, malla=caso.mesh, dos_arcadas=True, etiquetas_origen=etq_ios,
                        registro=args.registro)
        if fus.registration_report is not None:
            import json

            ruta_reg = args.salida / "registro.json"
            ruta_reg.write_text(
                json.dumps(fus.registration_report, indent=2, ensure_ascii=False,
                           default=str) + "\n"
            )
            registro["registration_report"] = ruta_reg.name
            registro["registration_method"] = fus.registration_report.get("method")
            print(f"  informe del registro → {ruta_reg}")
        for o in fus.fusion:
            print(linea(o))
        for a in fus.analysis:
            print(linea(a))
        seg = next((a for a in fus.analysis if a.agent.startswith("segmentation")), None)
        if seg is not None:
            print(f"  → {seg.n_teeth} diente(s) con `region_id` · "
                  f"{seg.unassigned_fraction:.1%} sin asignar")

    # Referencia al campo ajustado y su informe de ajuste, para que el `.uos` lleve
    # las DOS capas: la semilla medida (en `fus.snapshot`) y la ajustada (aquí).
    campo_ajustado_ref = None
    ajuste_info = None
    descriptor_ajustado = None

    if args.ajusta_campo and con_campo:
        print("\n--- 3 · AJUSTE DEL CAMPO (elipsoides contra la densidad medida) ---")
        # Se ajusta contra la densidad de las propias semillas, sin renderizador de por
        # medio. El residual usa la escala de grises de entrada; no acredita HU.
        #
        # Va DESPUÉS de la segmentación a propósito. Con `region_id` el ajuste se hace
        # región a región, y entonces la etiqueta de cada elipsoide es exacta por
        # construcción en vez de heredada del vecino más cercano — que es lo que el visor
        # necesita para poder seleccionar una pieza sin mentir sobre cuál es.
        #
        # ⚠️ **El snapshot NO se sustituye.** `ajusta_campo` devuelve un snapshot nuevo
        # apuntando al campo ajustado, pero `fus.snapshot` sigue apuntando a la SEMILLA
        # medida — que es la que viaja en el twin y sobre la que se mide la
        # reversibilidad. El campo ajustado es DERIVADO y va aparte en el `.uos`, como
        # `asset.field_fit` con `measured: false`. Si sustituyéramos, el `.uos` llevaría
        # el ajustado SIN la semilla, que es exactamente al revés de lo que el formato
        # defiende. Ver `packages/uos/src/uos/agente.py`.
        from gaussian_engine import ajusta_campo

        antes = pipe.store.load(fus.snapshot.gaussian_field_ref)
        # Sin `region_id` (caso sin segmentación), `ajusta_campo` necesita
        # `n_objetivo` para saber cuántas gaussianas pedir. El objetivo sale del
        # tamaño del campo semilla dividido por la compresión.
        n_obj = None
        if "region_id" not in antes:
            n_obj = max(1, int(len(antes["centers"]) / args.compresion))
        snap_ajustado, aj = ajusta_campo(
            fus.snapshot, pipe.store,
            n_objetivo=n_obj,
            compresion=args.compresion,
            compresion_region=args.compresion_dientes,
        )
        motivos_aj = revisa_conservacion(
            ContratoEtapa(nombre="ajuste-campo"),
            antes, pipe.store.load(snap_ajustado.gaussian_field_ref),
        )
        fus = replace(fus, hitl_reasons=[*fus.hitl_reasons, *motivos_aj])
        campo_ajustado_ref = snap_ajustado.gaussian_field_ref
        ajuste_info = aj
        print(f"  → {len(antes['centers']):,} → {len(aj.centers):,} gaussianas "
              f"(×{aj.compresion:.1f}) · residual {aj.rmse_hu:.1f} unidades de gris de entrada")
        peor = sorted(aj.rmse_hu_por_region.items(), key=lambda kv: -kv[1])[:3]
        if peor:
            print("  → peores regiones: " +
                  " · ".join(f"{'fondo' if c == 0 else c}: {e:.0f} unidades de gris"
                             for c, e in peor))
        print(f"  → perfil `{snap_ajustado.perfil_campo}`: DERIVADO, la escala ya no "
              "es el vóxel · viaja como `asset.field_fit` en el `.uos`")
        # El agente de UOS recibe el descriptor hecho, para no depender de `gaussian_engine`.
        from gaussian_engine import descriptor

        descriptor_ajustado = descriptor(
            aj, semilla=args.semilla, compresion=args.compresion,
            compresion_region=args.compresion_dientes)

    # La lista de dientes con la que se numeró el escáner, si la hubo.
    denticion = denticion_de_etiquetas(args.fdi) if args.fdi else None
    dudas = dudas_de_etiquetas(args.fdi) if args.fdi else []
    puestas = [] if etq_ios is None else sorted({int(c) for c in etq_ios if c > 0})

    # ── Entrenamiento de apariencia (gsplat contra fotos) ───────────────────
    # El `--entrena-apariencia` necesita GPU y bloquea el pipeline. Entrena un campo
    # de gaussianas optimizado contra renders de Blender, sin acreditar color clínico.
    # El resultado viaja como `asset.appearance` en el `.uos` bajo derived/, en capa 3.
    if args.reusa_apariencia_uos:
        from restaura_apariencia import restaura

        # Con etiquetas del escáner en esta ejecución, la apariencia se renumera con ellas:
        # si no, la selección del visor iría con la numeración del modelo que había cuando
        # se entrenó y `derived/seg_teeth` con la de ahora.
        antes_ap = None
        params_ap, tonos_previos, motivos_previos = restaura(
            args.reusa_apariencia_uos, args.reusa_apariencia_artefacto,
            caso.mesh, list(caso.images),
            etiquetas=None if etq_ios is None else (_V, etq_ios),
        )
        tonos_previos, sin_numero = colores_con_numero(tonos_previos, puestas, denticion,
                                                       dudas)
        motivos_previos += sin_numero
        if etq_ios is not None:
            import json as _json

            params_ap = con_pesos_de_etiquetas(params_ap, args.fdi)
            antes_ap = _json.loads(bytes(params_ap["processing_json"]).decode())[
                "parameters"]["fdi_labels_recomputed_changed"]
        ref_ap = pipe.store.put(**params_ap)
        fus = replace(fus, snapshot=_con_color(fus.snapshot, tonos_previos).model_copy(
            update={"apariencia_ref": ref_ap}
        ), hitl_reasons=[*fus.hitl_reasons, *motivos_previos])
        print("\n--- 3b · APARIENCIA ARCHIVADA REUTILIZADA ---")
        print(f"  {len(tonos_previos)} colores guardados con su número; mismo escaneo y fuentes "
              "verificadas")
        for m in motivos_previos:
            print(f"  ⚠ {m}")
        print("  No se ejecutó entrenamiento; se conserva la procedencia de la reutilización")
        if antes_ap is not None:
            print(f"  numeración FDI de la apariencia recalculada con las etiquetas de esta "
                  f"ejecución: {antes_ap:,} de {len(params_ap['region_id']):,} gaussianas cambian")

    if args.entrena_apariencia:
        if args.gs_apariencia is None:
            print("  ⚠ --entrena-apariencia requiere --gs-apariencia")
        elif fus.snapshot.surface_ref is None:
            print("  ⚠ --entrena-apariencia requiere surface_ref (malla del mesh-agent)")
        elif not fus.snapshot.image_refs:
            print("  ⚠ --entrena-apariencia requiere image_refs (fotos intraorales)")
        else:
            print("\n--- 3b · APARIENCIA CON LAS FOTOS ---")
            tonos: list = []
            motivos_color: list = []
            try:
                import numpy as np

                # Cargar la malla del almacén
                mesh_data = pipe.store.load(fus.snapshot.surface_ref)
                posiciones = np.asarray(mesh_data["positions"], dtype=np.float32)
                caras = np.asarray(mesh_data["faces"], dtype=np.int32)

                # Cargar las rutas de fotos (paso el directorio, no los pixeles)
                dir_caso = args.caso.resolve()
                fotos_paths = []
                for ref in fus.snapshot.image_refs:
                    try:
                        foto_data = pipe.store.load(ref)
                        if "path" in foto_data:
                            fotos_paths.append(Path(str(foto_data["path"])))
                    except (KeyError, OSError):
                        pass
                if not fotos_paths:
                    # Fallback: buscar fotos en el directorio del caso
                    for ext in ("*.jpg", "*.jpeg", "*.png", "*.heic"):
                        fotos_paths.extend(sorted(dir_caso.glob(ext)))

                destino_ap = args.salida / "apariencia"

                def un_tono() -> tuple[dict, Any]:
                    import torch
                    from gaussian_engine.apariencia import (
                        ITERACIONES,
                        N_VISTAS,
                        RESOLUCION,
                        entrena_apariencia,
                    )

                    params, metricas = entrena_apariencia(
                        posiciones, caras, fotos_paths,
                        destino=destino_ap,
                        n_vistas=N_VISTAS,
                        resolucion=RESOLUCION,
                        iteraciones=ITERACIONES,
                        # Con esto cada gaussiana sale con su FDI: el visor puede
                        # encender una pieza sin malla delante, que es lo que
                        # necesita un contenedor de solo gaussianas.
                        etiquetas=etq_ios,
                        # Qué diente se ve en cada foto lo dice una persona, y se comprueba
                        # con el escaneo. Ver `--lado-foto` y `gaussian_engine.tira_foto`.
                        lado_fotos=lado_fotos,
                        dispositivo="cuda" if torch.cuda.is_available() else "cpu",
                        traza=True,
                    )
                    print(f"  → apariencia entrenada: PSNR {metricas.psnr_db:.2f} dB, "
                          f"SSIM {metricas.ssim:.3f}")
                    return params, metricas

                if not fotos_paths:
                    print("  ⚠ No se encontraron fotos intraorales para entrenar")
                    params_ap = None
                else:
                    params_ap, metricas, motivos_color = color_de_las_fotos(
                        args.red_fotos, args.antagonista, (posiciones, caras), etq_ios,
                        fotos_paths, destino_ap, un_tono)
                    for m in motivos_color:
                        print(f"  ⚠ {m}")
                if params_ap is not None:
                    if "fotos_proyectadas" in params_ap:
                        print(f"  → {metricas.situadas} de {metricas.fotos} fotos puestas sobre "
                              f"el escaneo: el {100 * metricas.de_foto:.0f} % de la superficie de "
                              "los dientes lleva su propio píxel")
                    if etq_ios is not None:
                        params_ap = con_pesos_de_etiquetas(params_ap, args.fdi)

                    # Guardar el PLY INRIA en el almacén
                    ply_ap = destino_ap / "apariencia.ply"
                    if ply_ap.exists():
                        # ⚠️ **Se guarda TODO lo que el entrenamiento devolvió, no una
                        # lista escogida a mano.** Esa lista se quedó vieja dos veces: la
                        # des-normalización de Blender y el `region_id` por gaussiana se
                        # calcularon, se imprimieron en el log y no llegaron al almacén —
                        # así que el PLY del contenedor, que se reescribe desde ahí, salió
                        # sin ellos. Enumerar claves es acordarse; `**` es no tener que.
                        ref_ap = pipe.store.put(
                            **{k: np.asarray(v) for k, v in params_ap.items()}
                        )
                        # Actualizar el snapshot con la referencia
                        fus = replace(fus, snapshot=fus.snapshot.model_copy(
                            update={"apariencia_ref": ref_ap}
                        ))
                        print(f"  → perfil `{metricas.perfil}`, "
                              f"{metricas.n_gaussianas:,} gaussianas: apariencia INFERIDA "
                              "· viaja como `asset.appearance` en el `.uos`")
                    tonos = list(metricas.tonos)
            except Exception as e:  # noqa: BLE001 - el caso sale sin color, y se dice
                motivos_color = [*motivos_color,
                                 f"el caso va sin el color de las fotos: {_fallo(e)}"]
                print(f"  ⚠ {motivos_color[-1]}")

            # ⚠️ **El color medido entra en el CONTRATO, no solo en los píxeles.**
            # Una `RegionalObservation` por corona con soporte REGIONAL: eso es lo que hace
            # que el `.uos` pueda responder «de qué color es el 26» sin abrir un PLY de 8 MB.
            # Va en `derived/`. `derivation` es `deterministic` porque es la mediana de
            # unos píxeles concretos de una foto concreta: se recalcula exactamente igual.
            #
            # ⚠️ **Y va FUERA del `try`, que es media corrección del fallo.** Aquí dentro,
            # un error de contrato salía por pantalla como «Error entrenando apariencia»
            # —con el entrenamiento ya terminado y su PSNR impreso— y el contenedor se
            # exportaba entero y mudo. Lo que el `except` puede tragarse es que el
            # entrenamiento falle; que el color no llegue al snapshot, no.
            tonos, sin_numero = colores_con_numero(tonos, puestas, denticion, dudas)
            fus = replace(fus, snapshot=_con_color(fus.snapshot, tonos))
            # Y los motivos del color al gate: una foto que no se pudo lateralizar y una
            # pieza que ninguna foto ve son exactamente lo que una persona tiene que mirar.
            fus = replace(fus, hitl_reasons=[*fus.hitl_reasons, *motivos_color, *sin_numero])

    if propios := [*motivos_escaneo, *motivos_fecha, *motivos_origen, *motivos_piezas,
                   *motivos_margen]:
        fus = replace(fus, hitl_reasons=[*fus.hitl_reasons, *propios])
    # La lista de piezas con la que se numeró, y lo que no cuadró con ella. La compuerta lo
    # recibe aquí porque la numeración ocurrió en otra ejecución (`segmentar_fdi.py`).
    motivos_numeracion: list[str] = []
    if denticion is not None:
        from analysis_agents.denticion import motivos as _motivos_denticion

        motivos_numeracion = _motivos_denticion(denticion)
    elif etq_ios is not None and fus.snapshot is not None:
        from core_schemas import Hallazgo

        _aviso_lista = aviso_sin_lista(
            [o.region_id for o in fus.snapshot.regional
             if Hallazgo.AUSENTE in o.attributes.hallazgos], puestas)
        motivos_numeracion = [_aviso_lista] if _aviso_lista else []
    from analysis_agents.denticion import avisos, avisos_de_duda

    motivos_numeracion += avisos_de_duda(dudas, set(avisos(denticion or {}))).values()
    if motivos_numeracion:
        fus = replace(fus, hitl_reasons=[*fus.hitl_reasons, *motivos_numeracion])
    if motivos_cbct:
        fus = replace(fus, hitl_reasons=[*fus.hitl_reasons, *motivos_cbct])
    if mordida and fus.snapshot is not None:
        medidas = [*fus.snapshot.medidas, *mordida[0]]
        fus = replace(fus, snapshot=fus.snapshot.model_copy(update={"medidas": medidas}),
                      hitl_reasons=[*fus.hitl_reasons, *mordida[1]])

    print("\n--- 4 · EXPORTACIÓN ---")
    pesos_escaner = pesos_de_etiquetas(args.fdi) if args.fdi else None
    if args.fdi:
        print("  pesos de las etiquetas del escáner: "
              + (f"sha256 {pesos_escaner[:12]}…" if pesos_escaner
                 else "no constan junto a `--fdi`: `seg_teeth` los declara null"))
    # Las etiquetas del escáner viajan al canal del visor: son las que dan las coronas
    # completas y separadas, que es lo que un clínico reconoce. El compuesto del CBCT
    # cubre el 51 % del volumen de cada pieza y de forma desigual.
    fin = pipe.exportar(
        fus, args.salida / "export",
        nombre=args.caso.name,
        etiquetas_ios=None if etq_ios is None else etq_ios.astype("int16"),
        sin_malla=args.solo_gaussianas,
        gs_apariencia=args.gs_apariencia,
        # UOS referencia los originales por su dirección de contenido; no los incluye.
        malla=caso.mesh,
        escena_gs=(None if args.gs_apariencia is None
                   else args.gs_apariencia / "gs_escaner-coronas.ply"),
        imagenes=list(caso.images),
        # Se referencian todos los PDF, incluidos los que la ingesta no pudo interpretar.
        informes=list(caso.reports),
        # Referencia externa de la serie realmente ingerida: hashes por instancia y
        # sidecar de geometría. El escritor no incluye los bytes DICOM originales.
        cbct=caso.cbct,
        # Para el `meta.json` de `derived/seg_teeth`: qué pesos produjeron las etiquetas
        # DEL ESCÁNER. No `--modelo`, que es el segmentador del CBCT.
        pesos_segmentacion_sha256=pesos_escaner,
        # El segmentador del CBCT va en la suya. El número de cada punto es el de la corona del
        # escaneo que tiene al lado.
        pesos_campo_sha256=sha256_de_fichero(args.modelo) if fabrica else None,
        campo_con_numeros_del_escaner=fabrica is not None,
        version_segmentador=version_de_etiquetas(args.fdi) if args.fdi else None,
        margen_gingival=margen_gingival,
        denticion=denticion,
        estado_etiquetas=estado_etiquetas,
        correcciones=correcciones,
        ficha=ficha,
        # El campo ajustado va APARTE en el `.uos`: el twin lleva la semilla medida
        # (en `fus.snapshot.gaussian_field_ref`) y el ajustado como `asset.field_fit`.
        campo_ajustado=campo_ajustado_ref,
        ajuste=ajuste_info,
        campo_ajustado_descriptor=descriptor_ajustado,
    )
    for e in fin.exports:
        print(linea_de_canal(e))
    print(f"  → reversible: {'sí' if fin.reversible else 'NO'}")

    # ── La malla mejorada: la arcada que entró, con el color que el campo mide ──
    #
    # ⚠️ **Se saca del `.uos` recién escrito y no de las variables que hay aquí.** Es la
    # misma cadena que ejecutaría quien reciba el contenedor dentro de un año sin este
    # repositorio: si el color no se puede leer del fichero entregado, el campo gaussiano
    # no está aportando nada y la reversibilidad no cierra. Leerlo de `vcol`, que está a
    # dos variables de distancia, sería más rápido y no demostraría eso.
    contenedor = contenedor_escrito(fin)
    if contenedor is not None and revision is not None:
        from uos import read_manifest, validate

        avisos = set(validate(contenedor).warnings) if encajes else set()
        try:
            control.adjunta(contenedor, contenedor, revision, lectura, encajes)
            print("  control del CBCT y lista de lectura: dentro del `.uos`")
            if encajes:
                ahora = {control.union_de(g) for g in read_manifest(contenedor).registrations}
                print("  encaje del escaneo, que ya había comprobado una persona: "
                      + ("no ha cambiado" if ahora & encajes.keys()
                         else "ha cambiado, y hay que volver a comprobarlo"))
                # El exportador avisó antes de recuperarlo. Lo que ya no es verdad no llega a la
                # compuerta.
                avisos -= set(validate(contenedor).warnings)
                fin = replace(fin, hitl_reasons=[m for m in fin.hitl_reasons if m not in avisos])
        except ValueError as exc:
            print(f"  ⚠ el control del CBCT no entra en el `.uos`: {exc}")
            if lectura:   # lo que marcó una persona no se tira
                from uos.contenedor import json_de

                aparte = contenedor.with_suffix(".control.json")
                aparte.write_text(json_de(control.informe(revision, lectura)), encoding="utf-8")
                print(f"    Lo que alguien había marcado queda en {aparte.name}. Se retoma con "
                      "`control_cbct.py --json`.")
    if contenedor is not None:
        hecho = subprocess.run(
            [sys.executable, str(RAIZ / "scripts" / "malla_mejorada.py"),
             "--uos", str(contenedor)],
            capture_output=True, text=True,
        )
        print(di_malla_mejorada(hecho))
        registro["mesh_regeneration_exit_code"] = hecho.returncode

    print("\n--- 5 · GATE DE REVISIÓN HUMANA ---")
    if not fin.hitl_reasons:
        print("  sin motivos: el caso pasaría sin revisión")
    for m in fin.hitl_reasons:
        print(f"  · {m}")

    registro["finished_at"] = datetime.now(UTC).isoformat()
    ruta = escribe_registro(registro, args.salida)
    print(f"\n  registro de ejecución: {ruta}")
    if registro["code"]["git_dirty"]:
        print("  ⚠ árbol de trabajo con cambios sin commit: esta ejecución no es "
              "atribuible a un commit (se registra el hash del diff)")
    elif registro["code"]["git_head"] is None:
        print("  ⚠ sin git: la revisión de código queda desconocida")
    return 0


if __name__ == "__main__":
    sys.exit(main())
