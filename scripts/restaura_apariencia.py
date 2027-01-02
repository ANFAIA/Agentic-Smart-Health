"""Reuse an archived appearance only when its originals and carried data match."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RESUMEN_EN = "Restores archived appearance after verifying its source hashes and carried data."


class ColorDeOtraFrontera(ValueError):
    """La apariencia archivada se entrenó con otra frontera diente/encía que la de ahora."""


def reetiqueta(params: dict, vertices: np.ndarray, etiquetas: np.ndarray) -> tuple[int, int]:
    """Vuelve a numerar cada gaussiana de la apariencia con las etiquetas de ESTA ejecución.

    La apariencia archivada trae el `region_id` del modelo que segmentó cuando se entrenó.
    Reutilizarla tal cual con otras etiquetas del escáner deja dos numeraciones en el mismo
    contenedor: `derived/seg_teeth` con la nueva y la selección del visor con la vieja. Se
    recalcula con la MISMA función y la misma cota que usa el entrenamiento
    (`_fdi_por_gaussiana`, voto de `VOTOS_FDI` vértices, `LIMITE_VECINO` mm), en el marco
    normalizado del artefacto. Si son las fotos puestas sobre el escaneo, con la suya.

    Devuelve `(cambian, cruzan)`: cuántas gaussianas cambian de código y cuántas de ellas
    cruzan la frontera diente/encía (de un código FDI a 0, o al revés). Ver `restaura`.
    """
    from gaussian_engine.apariencia import LIMITE_VECINO, _fdi_por_gaussiana
    from gaussian_engine.apariencia_foto import numeros

    escala = float(params["scan_scale"])
    vn = (np.asarray(vertices, dtype=np.float64)
          - np.asarray(params["scan_offset"], dtype=np.float64)) * escala
    if "fotos_proyectadas" in params:
        reg = numeros(params["means"], vn, etiquetas)
    else:
        reg, _lejos, _ = _fdi_por_gaussiana(
            np.asarray(params["means"], dtype=np.float64), vn, np.asarray(etiquetas),
            limite=LIMITE_VECINO * escala,
        )
    antes = np.asarray(params["region_id"]).astype(np.int16)
    params["region_id"] = reg
    cruzan = (np.asarray(reg) > 0) != (antes > 0)
    return int((reg != antes).sum()), int(cruzan.sum())


def tonos_que_valen(params: dict, tonos: list, antes: np.ndarray) -> tuple[list, list[str]]:
    """Los colores por pieza archivados que se pueden seguir dando, y por qué no los demás.

    `antes` es el `region_id` con que se archivó. Un color va con el número de su diente, así que
    si el escaneo se ha vuelto a numerar, el de un número puede ser hoy el de otro diente.
    """
    def cuenta(clave: str) -> int:
        return int(np.asarray(params.get(clave, 0)).reshape(-1)[0])

    otra_vez = "Para tenerlo hay que volver a entrenarla (`--entrena-apariencia`)"
    if not cuenta("tonos_contra_escaneo"):
        return [], ([] if not tonos else [
            "color de las fotos: la apariencia reutilizada es de antes de que se comprobara contra "
            "el escaneo de qué diente es cada color, así que no se declara el color de ninguna "
            f"pieza. {otra_vez}"])
    ahora = np.asarray(params["region_id"]).astype(np.int64)
    antes = np.asarray(antes).astype(np.int64)

    def el_mismo(fdi: int) -> bool:
        aqui, alli = ahora[antes == fdi], antes[ahora == fdi]
        return bool(len(aqui) and len(alli) and (aqui == fdi).mean() > 0.5
                    and (alli == fdi).mean() > 0.5)

    motivos = []
    if (sin_guardar := cuenta("n_piezas_con_tono") - len(tonos)) > 0:
        motivos.append(
            f"color de las fotos: la apariencia reutilizada va pintada con el de {sin_guardar} "
            "dientes que el `.uos` anterior no guardó, porque su número no estaba comprobado. "
            + otra_vez)
    valen = [t for t in tonos if el_mismo(t.fdi)]
    if fuera := sorted({t.fdi for t in tonos} - {t.fdi for t in valen}):
        motivos.append(
            "color de las fotos: no se declara el de las piezas " + ", ".join(str(f) for f in fuera)
            + " de la apariencia reutilizada, porque han cambiado de número desde que se entrenó. "
            + otra_vez)
    return valen, motivos


def restaura(uos: Path, artefacto: Path, malla: Path, fotos: list[Path],
             etiquetas: tuple[np.ndarray, np.ndarray] | None = None):
    """`(arrays, colores por pieza, motivos de revisión)` de una apariencia ya exportada.

    `etiquetas` = `(vértices, códigos)` de esta ejecución; con ellas se renumera.
    """
    from malla_mejorada import lee_apariencia_glb
    from uos import validate
    from uos.clinico import tooth_colours
    from uos.fidelidad import Process
    from uos.manifiesto import UOS_VERSION

    report = validate(uos)
    # Legacy manifests can contain fields retired by the current strict contract.
    # They are read as migration inputs, never re-emitted or declared conformant.
    if any(e.code != "UOS-E-004" for e in report.errors):
        raise ValueError("El UOS anterior tiene errores fuera del contrato legado")
    with zipfile.ZipFile(uos) as z:
        manifest = json.loads(z.read("manifest.json"))
        # La version actual tambien: un `.uos` escrito por este escritor es el caso normal.
        if manifest.get("uos_version") not in {"0.2", "0.3", UOS_VERSION}:
            raise ValueError("Versión de origen no soportada para reutilización")
        for asset in manifest["assets"]:
            if not asset.get("external") and not asset["uri"].endswith("/"):
                raw = z.read(asset["uri"])
                if hashlib.sha256(raw).hexdigest() != asset["sha256"]:
                    raise ValueError("Un payload anterior no coincide con su hash")
        ios = next(a for a in manifest["assets"] if a["id"] == "asset.ios")
        if hashlib.sha256(malla.read_bytes()).hexdigest() != ios["sha256"]:
            raise ValueError("La apariencia anterior pertenece a otro escaneo")
        # Desde el 2026-10-02 la apariencia va en su propio asset. Antes iba dentro de la escena.
        por_id = {a["id"]: a for a in manifest["assets"]}
        scene = por_id.get("asset.appearance") or por_id["asset.scene"]
        # Su descriptor dice por cuánto va dividido el color. Cuando iba en la escena, por nada.
        sidecar = scene.get("sidecar_uri")
        carried = lee_apariencia_glb(z.read(scene["uri"]),
                                     json.loads(z.read(sidecar)) if sidecar else {})
        colours = tooth_colours(z)
    with np.load(artefacto, allow_pickle=False) as data:
        params = {k: np.array(data[k], copy=True) for k in data.files}
    positions = (params["means"].astype(np.float64) / float(params["scan_scale"])
                 + params["scan_offset"]).astype(np.float32)
    expected = np.column_stack([carried[k] for k in ("x", "y", "z")])
    coefficients = ((params["colors"].astype(np.float64) - 0.5)
                    / 0.28209479177387814).astype(np.float32)
    dc = np.column_stack([carried[f"f_dc_{i}"] for i in range(3)])
    if not np.array_equal(positions, expected) or not np.allclose(coefficients, dc, atol=1e-6):
        raise ValueError("El artefacto no coincide con la apariencia del UOS anterior")
    photo_hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in fotos}
    tones = []
    for tooth, color in colours.items():
        photo = color["from_photo"].removeprefix("sha256:")
        if photo not in photo_hashes:
            raise ValueError("Falta una foto fuente del color anterior")
        tones.append(SimpleNamespace(
            fdi=int(tooth), lab=tuple(tuple(color[k]) for k in ("cervical", "middle", "incisal")),
            foto_sha256=photo, n_pixeles=color["n_pixels"],
            correccion=color.get("illumination_slope"),
        ))
    if "region_id" not in params:
        raise ValueError("La apariencia anterior no conserva etiquetas FDI")
    antes = np.array(params["region_id"], copy=True)
    renumeradas = cruzan = None
    if etiquetas is not None:
        renumeradas, cruzan = reetiqueta(params, *etiquetas)
        # ⚠️ **El color de la apariencia está CONDICIONADO por las etiquetas con que se
        # entrenó** (`_colorea_malla` y `pinta_malla`: esmalte donde dice diente, encía donde
        # no). Renumerar cambia la selección, no el color: una gaussiana que pasa de diente a
        # encía conserva el color del diente. En el caso A, con C3, era una franja de encía
        # de unos 2 mm alrededor de cada corona con el color del diente, en la vista
        # frontal. Eso no se arregla renumerando: hay que volver a entrenar.
        if cruzan:
            raise ColorDeOtraFrontera(
                f"{cruzan:,} de {len(params['region_id']):,} gaussianas de la apariencia "
                "archivada cruzan la frontera diente/encía con las etiquetas de esta "
                "ejecución. Su color se entrenó con la frontera vieja y saldría cambiado (encía "
                "con color de diente, o al revés). Entrena la apariencia con estas etiquetas "
                "(`--entrena-apariencia`) en vez de reutilizarla.")
    red_de_fotos = None
    if "fotos_proyectadas" in params:
        red_de_fotos = json.loads(bytes(params["processing_json"]))["weights_sha256"]
    process = Process(
        operation="reuse-archived-appearance", agent="caso_completo.restore",
        reproducibility="unknown", weights_sha256=red_de_fotos, parameters={
            "source_uos_sha256": hashlib.sha256(uos.read_bytes()).hexdigest(),
            "source_asset_sha256": scene["sha256"],
            "source_artifact_sha256": hashlib.sha256(artefacto.read_bytes()).hexdigest(),
            "same_ios_sha256": ios["sha256"],
            "training_executed_this_run": False,
            # `region_id` recalculado con las etiquetas del escáner de esta ejecución, o
            # `None` si se conserva el del entrenamiento archivado.
            "fdi_labels_recomputed_changed": renumeradas,
            # Cuántas cruzan diente/encía: siempre 0 aquí, porque si no la reutilización se
            # rechaza. Viaja para que la procedencia lo diga y no haya que suponerlo.
            "fdi_labels_tooth_gingiva_crossed": cruzan,
            "source_conforms_to_current_contract": report.valid,
        },
    )
    params["processing_json"] = np.frombuffer(process.model_dump_json().encode(), dtype=np.uint8)
    params["uses_inferred_labels"] = np.asarray(True)
    return params, *tonos_que_valen(params, tones, antes)
