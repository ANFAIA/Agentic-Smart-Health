#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["itk-rtk==3.0.0", "numpy", "scipy", "pydicom", "xraydb", "spekpy"]
# [tool.uv]
# exclude-newer = "2026-12-30T00:00:00Z"
# ///
"""cbct_simulado.py — Le hace un CBCT dental al paciente de `scripts/paciente_simulado.py`.

    uv run --script scripts/cbct_simulado.py data/processed/registro-simulado/diseno/0

Va en su propio entorno, que `uv` crea aparte del proyecto con lo que dice la cabecera. Proyecta y
reconstruye con RTK (Apache 2.0), que tiene las dos cosas en CPU; ASTRA y TIGRE solo hacen el haz
cónico con CUDA, y gVirtualXRay necesita OpenGL. Los coeficientes de atenuación son de `xraydb` y
el espectro, de `spekpy` (MIT los dos).

No se desenfoca un volumen: se hacen las radiografías y se reconstruyen, para que el borde del
diente se mueva por lo mismo que en un equipo de verdad. En cada radiografía:

- los rayos de un haz cónico atraviesan al paciente, **con un haz de 120 kV y toda su gama de
  energías**: el esmalte y el metal endurecen el haz, y la corrección de fábrica solo sirve para
  el agua;
- se suma la **dispersión** que queda después de corregirla;
- el foco y el detector **desenfocan**, y el paciente **se mueve** un poco durante la vuelta;
- se añade el **ruido** de los fotones y el de la electrónica.

Después, FDK. La cabeza es más grande que el campo del equipo, así que las radiografías salen
cortadas por los lados, y la boca queda por debajo del plano del foco. La escala de grises es la del
aparato: los dos casos reales tampoco dan unidades Hounsfield.

Lo que no se sabe del aparato está en `APARATO`. Se ajustó a los dos CBCT reales con los pacientes
de diseño (`scripts/parecido_cbct.py`) y se congeló antes de abrir los apartados.

Con `--salto 2`, a media vuelta la cabeza se desplaza de golpe 2 mm hacia un lado cualquiera, y cada
diente sale dos veces. `jump_mm` de `cbct.json` dice a dónde va la segunda copia.

Escribe la serie DICOM en `serie/`. Con la misma semilla sale la misma serie.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESUMEN_EN = "Simulates a dental cone-beam CT of the synthetic patient and writes a DICOM series."

# El foco, el eje y el detector (mm). El campo es el de los dos casos reales, un cilindro de 16 cm
# de diámetro: es lo que ve el detector, y lo que corta la cabeza. De él se reconstruye la ventana
# donde está la boca, que es lo que deja el recorte dental del `cbct-agent`.
FOCO_EJE, FOCO_DETECTOR, PIXEL = 450.0, 650.0, 0.4
CAMPO_MM, VOXEL, ALTO_MM = 160.0, 0.3, 72.0
VENTANA_MM = np.array([[-52.0, 52.0], [-90.0, 14.0]])  # x, y
GIROS = 480

APARATO = {
    "kv": 120.0, "filtro_al_mm": 2.5, "filtro_cu_mm": 0.3, "centelleador_mm": 0.6,
    "dispersion": 0.05,        # la que queda tras corregirla: un 17 % de la señal directa
    "ancho_dispersion": 45.0,  # mm en el detector
    "desenfoque": 0.15,        # sigma en el detector (mm): foco y centelleador
    "movimiento": (0.0, 0.30),  # sigma del vaivén del paciente (mm); cada uno, el suyo
    "fotones": 2.5e5,          # por píxel sin nada delante
    "electronica": 8.0,        # ruido de lectura, en fotones
    "ganancia": 0.85, "base": -50.0,  # gris = ganancia · HU + base
}
METALES = {  # g/cm³ y composición en peso
    "amalgama": (10.6, {"Hg": 0.50, "Ag": 0.26, "Sn": 0.14, "Cu": 0.10}),
    "cromo-cobalto": (8.3, {"Co": 0.64, "Cr": 0.29, "Mo": 0.07}),
    "zirconio": (6.05, {"Zr": 0.74, "O": 0.26}),
}


def atenuaciones(metal: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """`(peso de cada energía, coeficientes másicos en cm²/g)`."""
    import spekpy
    import xraydb

    haz = spekpy.Spek(kvp=APARATO["kv"], th=14, dk=6.0)
    haz.filter("Al", APARATO["filtro_al_mm"]).filter("Cu", APARATO["filtro_cu_mm"])
    kev, n = haz.get_spectrum()
    ev = kev * 1e3
    yoduro = xraydb.material_mu("CsI", ev, density=4.51) / 10  # 1/mm
    peso = n * kev * (1 - np.exp(-yoduro * APARATO["centelleador_mm"]))
    mu = {"agua": xraydb.material_mu("H2O", ev, density=1.0),
          "ha": xraydb.material_mu("Ca5P3O13H", ev, density=1.0)}
    if metal:
        densidad, mezcla = METALES[metal]
        mu["metal"] = densidad * sum(w * xraydb.mu_elam(e, ev) for e, w in mezcla.items())
    vivo = peso > 1e-4 * peso.max()
    return peso[vivo] / peso[vivo].sum(), {k: v[vivo] for k, v in mu.items()}


def al_marco_de_rtk(vol: np.ndarray, origen: np.ndarray, paso: float):  # noqa: ANN201
    """RTK gira alrededor de su eje y: `(x, y, z)` del CBCT pasa a `(x, z, −y)`."""
    import itk

    a = np.ascontiguousarray(vol.astype(np.float32).transpose(1, 0, 2)[::-1])
    im = itk.image_view_from_array(a)
    im.SetSpacing([paso] * 3)
    im.SetOrigin([float(origen[0]), float(origen[2]),
                  -float(origen[1] + (vol.shape[1] - 1) * paso)])
    return im, a  # la imagen mira la memoria de `a`: hay que conservarla viva


def geometria(giros: np.ndarray, vaiven: np.ndarray | None):  # noqa: ANN201
    """La vuelta. Mover al paciente es lo mismo que mover foco y detector al revés."""
    from itk import RTK

    geo = RTK.ThreeDCircularProjectionGeometry.New()
    for g, d in zip(giros, np.zeros((len(giros), 3)) if vaiven is None else vaiven, strict=True):
        a = np.radians(g)
        # `d` en (x, y, z) del CBCT; el eje horizontal del detector es (cos a, 0, −sin a) en RTK.
        u, v = -(d[0] * np.cos(a) + d[1] * np.sin(a)), -d[2]
        geo.AddProjection(FOCO_EJE, FOCO_DETECTOR, float(g), float(u), float(v), 0.0, 0.0,
                          float(u), float(v))
    return geo


def tamano_ventana() -> tuple[int, int]:
    """`(columnas, filas)` de cada corte."""
    return tuple(int(n) for n in np.round(np.ptp(VENTANA_MM, axis=1) / VOXEL))


def primer_voxel() -> tuple[float, float]:
    return tuple(round(float(a) + VOXEL / 2, 4) for a in VENTANA_MM[:, 0])


def suave_al_azar(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    """Un vaivén lento de tres ejes, con esa desviación típica."""
    from scipy.ndimage import gaussian_filter1d

    c = gaussian_filter1d(rng.normal(size=(n, 3)), n / 12, axis=0, mode="nearest")
    c -= c.mean(0)
    return sigma * c / np.maximum(c.std(0), 1e-9)


def grosores(p: dict, giros: np.ndarray, detector: tuple, vaiven: np.ndarray) -> dict:
    """`{material: (giros, filas, columnas)}`: los g/cm² que atraviesa cada rayo."""
    import itk
    from itk import RTK

    imagen = itk.Image[itk.F, 3]
    volumenes = [("agua", "agua", "origen", "paso"), ("ha", "ha", "origen", "paso"),
                 ("agua", "agua_basta", "origen_basta", "paso_basto"),
                 ("ha", "ha_basta", "origen_basta", "paso_basto")]
    if str(p["metal_tipo"]):
        volumenes.append(("metal", "metal", "origen", "paso"))
    filas, columnas, origen = detector
    geo = geometria(giros, vaiven)
    salida: dict[str, np.ndarray] = {}
    for material, volumen, donde, paso in volumenes:
        im, memoria = al_marco_de_rtk(p[volumen], p[donde], float(p[paso]))
        pantalla = itk.image_view_from_array(np.zeros((len(giros), filas, columnas), np.float32))
        pantalla.SetSpacing([PIXEL, PIXEL, 1.0])
        pantalla.SetOrigin([*origen, 0.0])
        f = RTK.JosephForwardProjectionImageFilter[imagen, imagen].New()
        f.SetInput(0, pantalla)
        f.SetInput(1, im)
        f.SetGeometry(geo)
        f.Update()
        salida[material] = salida.get(material, 0.0) + itk.array_from_image(f.GetOutput()) / 10.0
        del memoria
    return salida


def radiografias(grosor: dict, metal: str, rng: np.random.Generator) -> np.ndarray:
    """Lo que entrega el detector: `−ln(señal)` corregida para el agua, en mm de agua."""
    from scipy.ndimage import gaussian_filter, zoom

    peso, mu = atenuaciones(metal)
    # La corrección de fábrica: qué grosor de agua da cada señal con este haz.
    agua_cm = np.linspace(0, 60, 601)
    senal_agua = -np.log(np.exp(-np.outer(agua_cm, mu["agua"])) @ peso)
    salida = np.empty_like(grosor["agua"])
    for i in range(len(salida)):
        senal = np.zeros(salida.shape[1:], np.float32)
        for k, w in enumerate(peso):
            senal += np.float32(w) * np.exp(-sum(np.float32(mu[m][k]) * g[i]
                                                 for m, g in grosor.items()))
        senal = gaussian_filter(senal, APARATO["desenfoque"] / PIXEL, mode="nearest")
        # La dispersión nace donde el haz se atenúa y llega difuminada, así que basta con una
        # versión reducida.
        nace = (senal * -np.log(np.clip(senal, 1e-6, 1.0)))[::8, ::8]
        nube = gaussian_filter(nace, APARATO["ancho_dispersion"] / PIXEL / 8, mode="nearest")
        nube = zoom(nube, [a / b for a, b in zip(senal.shape, nube.shape, strict=True)], order=1)
        q = APARATO["fotones"] * (senal + APARATO["dispersion"] * nube)
        q = q + rng.normal(size=q.shape) * np.sqrt(q + APARATO["electronica"] ** 2)
        medido = np.maximum(q / APARATO["fotones"], 1.0 / APARATO["fotones"])
        salida[i] = np.interp(-np.log(medido), senal_agua, agua_cm) * 10.0
    return salida


def reconstruye(radios: np.ndarray, giros: np.ndarray, origen: tuple, z0: float, cortes: int
                ) -> np.ndarray:
    """FDK con filtro de Hann y los bordes cortados prolongados. `(cortes, filas, columnas)`."""
    import itk
    from itk import RTK

    imagen = itk.Image[itk.F, 3]
    (x0, y0), (columnas, filas) = primer_voxel(), tamano_ventana()
    hueco = np.zeros((filas, cortes, columnas), np.float32)
    vol = itk.image_view_from_array(hueco)
    vol.SetSpacing([VOXEL] * 3)
    vol.SetOrigin([x0, z0, -(y0 + (filas - 1) * VOXEL)])
    im = itk.image_view_from_array(radios)
    im.SetSpacing([PIXEL, PIXEL, 1.0])
    im.SetOrigin([*origen, 0.0])
    f = RTK.FDKConeBeamReconstructionFilter[imagen, imagen, itk.F].New()
    f.SetInput(0, vol)
    f.SetInput(1, im)
    f.SetGeometry(geometria(giros, None))
    f.GetRampFilter().SetTruncationCorrection(0.2)
    f.GetRampFilter().SetHannCutFrequency(1.0)
    f.Update()
    return itk.array_from_image(f.GetOutput())[::-1].transpose(1, 0, 2)


def escribe_serie(carpeta: Path, grises: np.ndarray, z0: float, nombre: str) -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    carpeta.mkdir(parents=True, exist_ok=True)
    for viejo in carpeta.glob("*.dcm"):
        viejo.unlink()
    estudio, serie, marco = (generate_uid(entropy_srcs=[nombre, q]) for q in ("e", "s", "m"))
    x0, y0 = primer_voxel()
    crudo = np.clip(np.round(grises) + 1000, 0, 65535).astype("<u2")
    for k, corte in enumerate(crudo):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid(entropy_srcs=[nombre, str(k)])
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        d.SOPClassUID, d.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        d.StudyInstanceUID, d.SeriesInstanceUID, d.FrameOfReferenceUID = estudio, serie, marco
        d.Modality, d.PatientID, d.InstanceNumber = "CT", f"SIMULADO-{nombre}", k + 1
        d.SeriesDescription = "CBCT simulado: no es un paciente"
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.ImagePositionPatient = [x0, y0, round(z0 + k * VOXEL, 4)]
        d.PixelSpacing, d.SliceThickness = [VOXEL, VOXEL], VOXEL
        d.Rows, d.Columns = corte.shape
        d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
        d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 0
        d.RescaleIntercept, d.RescaleSlope = -1000, 1
        d.PixelData = corte.tobytes()
        d.save_as(carpeta / f"corte_{k:04d}.dcm", enforce_file_format=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", type=Path, help="La que escribió `paciente_simulado.py`.")
    ap.add_argument("--nucleos", type=int, default=4)
    ap.add_argument("--salto", type=float, default=0.0, metavar="MM",
                    help="Cuánto se desplaza la cabeza, de golpe, a media toma.")
    args = ap.parse_args()
    import itk

    itk.MultiThreaderBase.SetGlobalMaximumNumberOfThreads(args.nucleos)
    itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(args.nucleos)
    caso = json.loads((args.carpeta / "caso.json").read_text(encoding="utf-8"))
    semilla = [sum(caso["group"].encode()), caso["case"], 7]
    rng = np.random.default_rng(semilla)
    movimiento = float(rng.uniform(*APARATO["movimiento"]))
    with np.load(args.carpeta / "paciente.npz") as z:
        p = {k: z[k] for k in z.files}
    centro = caso["mouth_centre_mm"][2]
    z0 = round(centro - ALTO_MM / 2 + VOXEL / 2, 3)
    # El detector: ancho para el campo entero y alto para los cortes que se reconstruyen.
    medio = np.tan(np.arcsin(CAMPO_MM / 2 / FOCO_EJE)) * FOCO_DETECTOR
    columnas = int(np.ceil(2 * medio / PIXEL))
    aumento = np.array([FOCO_DETECTOR / (FOCO_EJE - CAMPO_MM / 2),
                        FOCO_DETECTOR / (FOCO_EJE + CAMPO_MM / 2)])
    v = np.outer((centro - ALTO_MM / 2 - 3, centro + ALTO_MM / 2 + 3), aumento)
    filas = int(np.ceil((v.max() - v.min()) / PIXEL))
    origen = (-(columnas - 1) / 2 * PIXEL, float(v.min()))
    giros = np.arange(GIROS) * 360.0 / GIROS
    vaiven = suave_al_azar(rng, GIROS, movimiento)
    hacia = np.random.default_rng([caso["case"], 11]).normal(size=3)
    salto = args.salto * hacia / np.linalg.norm(hacia)
    vaiven[GIROS // 2:] += salto
    radios = np.empty((GIROS, filas, columnas), np.float32)
    for desde in range(0, GIROS, 40):  # por tandas, para no pasar de 3 GB
        s = slice(desde, desde + 40)
        radios[s] = radiografias(grosores(p, giros[s], (filas, columnas, origen), vaiven[s]),
                                 str(p["metal_tipo"]), rng)
    del p
    agua = reconstruye(radios, giros, origen, z0, round(ALTO_MM / VOXEL))  # 1 en el agua
    del radios
    grises = APARATO["ganancia"] * 1000.0 * (agua - 1.0) + APARATO["base"]
    escribe_serie(args.carpeta / "serie", grises, z0 + caso["focus_height_in_series_mm"],
                  f"{caso['group']}-{caso['case']}")
    (args.carpeta / "cbct.json").write_text(json.dumps(
        {"device": {k: list(x) if isinstance(x, tuple) else x for k, x in APARATO.items()},
         "views": GIROS, "voxel_mm": VOXEL, "field_mm": CAMPO_MM, "detector": [filas, columnas],
         "patient_motion_sd_mm": movimiento, "jump_mm": salto.tolist()}, indent=2) + "\n",
        encoding="utf-8")
    print(f"→ {args.carpeta / 'serie'}: {len(grises)} cortes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
