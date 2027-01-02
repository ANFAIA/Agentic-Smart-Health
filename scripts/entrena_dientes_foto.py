#!/usr/bin/env python
"""Entrena la red que dibuja y numera los dientes de una foto intraoral.

    ~/.venvs/dental-gpu/bin/python scripts/entrena_dientes_foto.py prepara
    ~/.venvs/dental-gpu/bin/python scripts/entrena_dientes_foto.py entrena --minutos 25 --reanuda
    ~/.venvs/dental-gpu/bin/python scripts/entrena_dientes_foto.py mide

Aprende de las marcas de IOP-Compass (`docs/research/dataset-iop-compass.md`), solo con los
pacientes de la parte `entrenar` de `fotos_iop.reparto()`. Los del diseño sirven para ver cómo va;
los del examen y la reserva no se abren.

Se puede cortar cuando sea: guarda el estado cada pocos minutos y `--reanuda` sigue donde iba. Con
`--minutos` para solo al pasar ese tiempo y sale con el código 75, que quiere decir «queda trabajo».

⚠️ Los pesos heredan la licencia de los datos, CC BY-NC-SA 4.0. Se quedan en esta máquina.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RESUMEN_EN = "Trains the network that outlines and numbers the teeth of an intraoral photo."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from gaussian_engine.dientes_foto import (  # noqa: E402
    CLASES,
    CODIGOS,
    DESVIACION,
    MEDIA,
    VOLTEADAS,
    red,
)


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
CACHE = iop.SALIDA / "red/fotos"
PESOS = iop.SALIDA / "red/dientes-foto-1.pt"
#: Los pesos de ImageNet con los que empieza, de torchvision (`ResNet50_Weights.IMAGENET1K_V2`).
IMAGENET = Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"
SIN_ACABAR = 75

GUARDADA = 1152           # lado largo de las fotos guardadas: algo más de lo que lee la red
LIENZO = (704, 1024)      # alto y ancho con que se entrena
VUELTAS = 15_000
LOTE = 6
RITMO = 4e-4              # del final de la red; el principio, que ya sabe, cuatro veces más lento
CALIENTA = 400
MEDIA_MOVIL = 0.999
SEMILLA = 0


# ── Las fotos ───────────────────────────────────────────────────────────────────────────

def _guarda_una(par: tuple[str, str]) -> dict | None:
    import cv2
    from PIL import Image

    caso, vista = par
    destino = CACHE / f"{caso}-{vista}"
    if destino.with_suffix(".json").is_file():
        return None
    foto = iop.foto_exacta(caso, vista)
    marcas = iop.marcas(caso, vista)
    if foto is None or not marcas:
        return None
    with Image.open(foto) as im:
        rgb = np.asarray(im.convert("RGB"))
    alto, ancho = rgb.shape[:2]
    escala = min(GUARDADA / max(alto, ancho), 1.0)
    tam = (round(ancho * escala), round(alto * escala))
    chica = cv2.resize(rgb, tam, interpolation=cv2.INTER_AREA)
    clases = np.zeros((tam[1], tam[0]), np.uint8)
    # Cada contorno va a cuartos de píxel: los enteros mueven el borde de un diente pequeño.
    for fdi, contornos in marcas.items():
        if fdi in CODIGOS:
            for c in contornos:
                cv2.fillPoly(clases, [np.round(c * escala * 4).astype(np.int32)],
                             1 + CODIGOS.index(fdi), shift=2)
    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destino.with_suffix(".jpg")), chica[..., ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(destino.with_suffix(".png")), clases)
    ficha = {"caso": caso, "vista": vista, "dientes": sorted(f for f in marcas if f in CODIGOS)}
    destino.with_suffix(".json").write_text(json.dumps(ficha))
    return ficha


def prepara(procesos: int) -> None:
    """Deja las fotos y sus marcas en pequeño, para no abrir las grandes en cada vuelta."""
    partes = iop.reparto()
    pares = [(c, v) for p in ("entrenar", "diseno") for c in partes[p] for v in iop.VISTAS]
    with ProcessPoolExecutor(procesos) as ex:
        nuevas = sum(f is not None for f in ex.map(_guarda_una, pares, chunksize=8))
    print(f"{nuevas} fotos nuevas; {len(list(CACHE.glob('*.json')))} de {len(pares)} listas")


def lista(parte: str) -> list[str]:
    """Las fotos ya preparadas de una parte."""
    casos = iop.reparto()[parte]
    return [f"{c}-{v}" for c in casos for v in iop.VISTAS if (CACHE / f"{c}-{v}.json").is_file()]


class Fotos:
    """Una foto con sus marcas, movida, girada y con otra luz cada vez."""

    def __init__(self, nombres: list[str], vueltas: int, semilla: int) -> None:
        self.nombres, self.vueltas, self.semilla = nombres, vueltas, semilla

    def __len__(self) -> int:
        return self.vueltas

    def __getitem__(self, k: int):  # type: ignore[no-untyped-def]
        import cv2
        import torch

        cv2.setNumThreads(1)
        # Cada vuelta tiene su propio azar: reanudar da lo mismo que no haber parado.
        azar = np.random.default_rng([self.semilla, k])
        orden = np.random.default_rng([self.semilla, k // len(self.nombres), 7]).permutation(
            len(self.nombres))
        nombre = self.nombres[int(orden[k % len(self.nombres)])]
        rgb = cv2.imread(str(CACHE / f"{nombre}.jpg"), cv2.IMREAD_COLOR)[..., ::-1]
        clase = cv2.imread(str(CACHE / f"{nombre}.png"), cv2.IMREAD_GRAYSCALE)
        if azar.random() < 0.5:
            rgb, clase = rgb[:, ::-1], VOLTEADAS[clase[:, ::-1]].astype(np.uint8)
        # Alguna foto llega girada del todo. Sin espejo, los números no cambian.
        cuartos = int(azar.choice(4, p=[0.88, 0.02, 0.08, 0.02]))
        if cuartos:
            rgb, clase = np.rot90(rgb, cuartos), np.rot90(clase, cuartos)
        alto, ancho = clase.shape
        H, W = LIENZO
        escala = min(W / ancho, H / alto) * float(np.exp(azar.uniform(-0.25, 0.4)))
        giro = math.radians(float(np.clip(azar.normal(0, 7), -22, 22)))
        c, s = escala * math.cos(giro), escala * math.sin(giro)
        sobra = np.maximum(np.array([ancho, alto]) * escala - [W, H], 0) / 2 + [0.05 * W, 0.05 * H]
        al_centro = np.array([W / 2, H / 2]) + azar.uniform(-1, 1, 2) * sobra
        m = np.array([[c, -s, 0], [s, c, 0]], np.float64)
        m[:, 2] = al_centro - m[:, :2] @ [ancho / 2, alto / 2]
        fondo = (0.0, 0.0, 0.0)
        if azar.random() < 0.3:
            fondo = tuple(float(v) for v in azar.integers(0, 60, 3))
        rgb = cv2.warpAffine(np.ascontiguousarray(rgb), m, (W, H), flags=cv2.INTER_LINEAR,
                             borderValue=fondo)
        clase = cv2.warpAffine(np.ascontiguousarray(clase), m, (W, H), flags=cv2.INTER_NEAREST)
        x = _otra_luz(rgb.astype(np.float32) / 255.0, clase, azar, cv2)
        x = (x - np.array(MEDIA, np.float32)) / np.array(DESVIACION, np.float32)
        # En la mitad de sitio: las fotos que esperan turno ocupan memoria.
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float16)),
                torch.from_numpy(np.ascontiguousarray(clase)))


def _otra_luz(x: np.ndarray, clase: np.ndarray, azar: np.random.Generator, cv2) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Más clara o más oscura, con otro color, desenfocada, o con algo delante."""
    x = np.clip(x, 0, 1) ** float(np.exp(azar.normal(0, 0.18)))
    tinte = np.exp(azar.normal(0, 0.15)) * np.exp(azar.normal(0, 0.06, 3))
    x = x * tinte.astype(np.float32)
    gris = x.mean(-1, keepdims=True)
    x = gris + (x - gris) * float(np.exp(azar.normal(0, 0.18)))
    x = (x - 0.5) * float(np.exp(azar.normal(0, 0.12))) + 0.5
    if azar.random() < 0.15:
        x = cv2.GaussianBlur(x, (0, 0), float(azar.uniform(0.5, 1.8)))
    if azar.random() < 0.2:
        x = x + azar.normal(0, float(azar.uniform(0.005, 0.03)), x.shape).astype(np.float32)
    if azar.random() < 0.25:
        # Un separador, un labio o un dedo: lo que tapa deja de ser diente.
        H, W = clase.shape
        cx, cy = azar.uniform(0, W), azar.uniform(0, H)
        radio = azar.uniform(0.04, 0.16) * W
        t = np.sort(azar.uniform(0, 2 * np.pi, 7))
        q = np.stack([cx + radio * azar.uniform(0.6, 1.6, 7) * np.cos(t),
                      cy + radio * azar.uniform(0.6, 1.6, 7) * np.sin(t)], 1).astype(np.int32)
        x = np.ascontiguousarray(x, dtype=np.float32)
        cv2.fillPoly(x, [q], tuple(float(v) for v in azar.uniform(0.05, 0.9, 3)))
        cv2.fillPoly(clase, [q], 0)
    return np.clip(x, 0, 1).astype(np.float32)


# ── Entrenar ────────────────────────────────────────────────────────────────────────────

def _perdida(salida, clase):  # type: ignore[no-untyped-def]
    """Acertar la clase de cada píxel, qué es diente y dónde se tocan dos."""
    import torch
    from torch.nn import functional as F

    clase = clase[:, ::2, ::2]
    diente = clase > 0
    arriba = F.max_pool2d(clase[:, None].float(), 5, 1, 2)[:, 0]
    abajo = -F.max_pool2d(-torch.where(diente, clase, 99)[:, None].float(), 5, 1, 2)[:, 0]
    dos = (arriba > 0) & (abajo < 99) & (arriba != abajo)
    fuera = -F.max_pool2d(-clase[:, None].float(), 5, 1, 2)[:, 0]
    peso = 1.0 + 2.0 * ((arriba > 0) & (fuera < arriba)).float()
    logits = salida[:, :CLASES].float()
    ce = (F.cross_entropy(logits, clase, reduction="none") * peso).sum() / peso.sum()
    p = 1.0 - logits.softmax(1)[:, 0]
    d = diente.float()
    dice = 1 - (2 * (p * d).sum((1, 2)) + 1) / (p.sum((1, 2)) + d.sum((1, 2)) + 1)
    borde = F.binary_cross_entropy_with_logits(
        salida[:, CLASES].float(), dos.float(), pos_weight=torch.tensor(4.0, device=salida.device))
    return ce + 0.5 * dice.mean() + borde, ce.detach()


def entrena(args: argparse.Namespace) -> int:
    import torch
    from torch.utils.data import DataLoader, Subset

    empieza = time.perf_counter()
    random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    torch.backends.cudnn.benchmark = True
    donde = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    nombres = lista("entrenar")
    firma = {"fotos": hashlib.sha256("\n".join(nombres).encode()).hexdigest(), "lote": args.lote,
             "vueltas": args.vueltas, "ritmo": RITMO, "lienzo": list(LIENZO)}
    modelo = red().to(donde, memory_format=torch.channels_last)
    principio, resto, sin_peso = [], [], []
    for nombre, p in modelo.named_parameters():
        de_serie = nombre.startswith(("conv1", "bn1", "layer"))
        (sin_peso if p.ndim == 1 else principio if de_serie else resto).append(p)
    opt = torch.optim.AdamW([
        {"params": principio, "lr": RITMO / 4, "weight_decay": 0.05},
        {"params": resto, "lr": RITMO, "weight_decay": 0.05},
        {"params": sin_peso, "lr": RITMO / 2, "weight_decay": 0.0}])
    bases = [g["lr"] for g in opt.param_groups]
    PESOS.parent.mkdir(parents=True, exist_ok=True)
    estado = PESOS.with_suffix(".estado.pt")
    vuelta = 0
    if args.reanuda and estado.is_file():
        d = torch.load(estado, map_location="cpu", weights_only=False, mmap=True)
        if d["firma"] != firma:
            raise SystemExit(f"⚠ el estado es de otro entrenamiento:\n{d['firma']}\n{firma}")
        modelo.load_state_dict(d["modelo"])
        opt.load_state_dict(d["opt"])
        movil, vuelta = {k: v.to(donde) for k, v in d["movil"].items()}, d["vuelta"]
        print(f"sigue en la vuelta {vuelta} de {args.vueltas}", flush=True)
        del d
    else:
        de_serie = torch.load(IMAGENET, map_location="cpu", weights_only=True)
        faltan = modelo.load_state_dict(
            {k: v for k, v in de_serie.items() if not k.startswith("fc")}, strict=False)
        assert not faltan.unexpected_keys
        movil = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
    print(f"{len(nombres)} fotos de {len({n.split('-')[0] for n in nombres})} pacientes; lote "
          f"{args.lote}; {donde}", flush=True)
    if vuelta >= args.vueltas:
        return 0

    def guarda(acabado: bool) -> None:
        tmp = estado.with_suffix(".tmp")
        torch.save({"firma": firma, "modelo": modelo.state_dict(), "movil": movil,
                    "opt": opt.state_dict(), "vuelta": vuelta}, tmp)
        tmp.replace(estado)
        torch.save({"modelo": {k: v.cpu() for k, v in movil.items()}, "firma": firma,
                    "vuelta": vuelta, "acabado": acabado}, PESOS.with_suffix(".tmp"))
        PESOS.with_suffix(".tmp").replace(PESOS)

    datos = Fotos(nombres, args.vueltas * args.lote, SEMILLA)
    carga = DataLoader(Subset(datos, range(vuelta * args.lote, len(datos))), args.lote,
                       num_workers=args.procesos, pin_memory=donde == "cuda", drop_last=True,
                       persistent_workers=False, prefetch_factor=2 if args.procesos else None)
    modelo.train()
    # Lo que aprendió en ImageNet de cada capa se queda: con seis fotos no se mide mejor.
    for nombre, m in modelo.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d) and nombre.startswith(("bn1", "layer")):
            m.eval()
    suma, cuenta, t0, ultimo = 0.0, 0, time.perf_counter(), time.perf_counter()
    for x, clase in carga:
        avance = vuelta / args.vueltas
        factor = min((vuelta + 1) / CALIENTA, 1.0) * (0.01 + 0.99 * 0.5 * (
            1 + math.cos(math.pi * avance)))
        for g, base in zip(opt.param_groups, bases, strict=True):
            g["lr"] = base * factor
        x = x.to(donde, non_blocking=True).float().to(memory_format=torch.channels_last)
        clase = clase.to(donde, non_blocking=True).long()
        with torch.autocast(donde, dtype=torch.bfloat16, enabled=donde == "cuda"):
            salida = modelo(x)
        perdida, ce = _perdida(salida, clase)
        opt.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
        opt.step()
        vuelta += 1
        with torch.no_grad():
            k = min(MEDIA_MOVIL, (1 + vuelta) / (10 + vuelta))
            for nombre, v in modelo.state_dict().items():
                if v.dtype.is_floating_point:
                    movil[nombre].lerp_(v, 1 - k)
                else:
                    movil[nombre].copy_(v)
        if vuelta % 10 == 0:
            valor = float(ce)
            if not math.isfinite(valor):
                raise SystemExit(f"⚠ la pérdida se ha ido a {valor} en la vuelta {vuelta}")
            suma, cuenta = suma + valor, cuenta + 1
        ahora = time.perf_counter()
        if vuelta % 100 == 0:
            memoria = torch.cuda.max_memory_allocated() / 2**30 if donde == "cuda" else 0
            print(f"{vuelta:6d}  {suma / max(cuenta, 1):.4f}  {100 * args.lote / (ahora - t0):.1f} "
                  f"fotos/s  {memoria:.1f} GB  {(ahora - empieza) / 60:.1f} min", flush=True)
            suma, cuenta, t0 = 0.0, 0, ahora
        if ahora - ultimo > 240:
            guarda(False)
            ultimo = ahora
        if vuelta >= args.vueltas or args.minutos and (ahora - empieza) / 60 > args.minutos:
            break
    guarda(vuelta >= args.vueltas)
    print(f"guardado en la vuelta {vuelta}", flush=True)
    return 0 if vuelta >= args.vueltas else SIN_ACABAR


# ── Cómo va ─────────────────────────────────────────────────────────────────────────────

def _solape(a: np.ndarray, b: np.ndarray, forma: tuple[int, int]) -> float:
    import cv2

    ma, mb = (cv2.fillPoly(np.zeros(forma, np.uint8), [np.round(c).astype(np.int32)], 1) > 0
              for c in (a, b))
    return float((ma & mb).sum() / max((ma | mb).sum(), 1))


def mide(args: argparse.Namespace) -> None:
    """Cuántos dientes del diseño dibuja bien, y cuántos con su número."""
    from gaussian_engine.dientes_foto import carga
    from PIL import Image

    lector = carga(args.pesos)
    nombres = lista("diseno")
    if args.cuantas:
        nombres = random.Random(0).sample(nombres, min(args.cuantas, len(nombres)))
    por_vista: dict[str, list[int]] = {}
    for nombre in nombres:
        caso, vista = nombre.split("-")
        rgb = np.asarray(Image.open(CACHE / f"{nombre}.jpg").convert("RGB"))
        with Image.open(iop.foto_exacta(caso, vista)) as im:
            escala = rgb.shape[1] / im.size[0]
        suyos = {f: max(c, key=len) * escala for f, c in iop.marcas(caso, vista).items()}
        leidos = lector.lee(rgb)
        bien = con_numero = 0
        libres = dict(suyos)
        for d in leidos:
            cerca = {f: _solape(d.contorno, c, rgb.shape[:2]) for f, c in libres.items()
                     if np.abs(c.mean(0) - d.contorno.mean(0)).max() < 0.15 * max(rgb.shape)}
            f = max(cerca, key=cerca.get, default=None)
            if f is not None and cerca[f] >= 0.5:
                del libres[f]
                bien += 1
                con_numero += f == d.fdi
        cuenta = por_vista.setdefault(vista, [0, 0, 0, 0])
        for k, v in enumerate((bien, con_numero, len(leidos), len(suyos))):
            cuenta[k] += v
    por_vista["todas"] = [sum(c[k] for c in por_vista.values()) for k in range(4)]
    for vista, (bien, con_numero, leidos_, hay) in por_vista.items():
        print(f"{vista:13s} dibujados {2 * bien / (leidos_ + hay):.3f}  con su número "
              f"{2 * con_numero / (leidos_ + hay):.3f}  ({hay} dientes)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    orden = ap.add_subparsers(dest="orden", required=True)
    p = orden.add_parser("prepara", help="Deja las fotos y las marcas en pequeño.")
    p.add_argument("--procesos", type=int, default=4)
    e = orden.add_parser("entrena", help="Entrena, o sigue entrenando.")
    e.add_argument("--vueltas", type=int, default=VUELTAS)
    e.add_argument("--lote", type=int, default=LOTE)
    e.add_argument("--minutos", type=float, default=0.0)
    e.add_argument("--reanuda", action="store_true")
    e.add_argument("--procesos", type=int, default=4)
    e.add_argument("--cpu", action="store_true")
    m = orden.add_parser("mide", help="Cómo lo hace con las fotos del diseño.")
    m.add_argument("--pesos", type=Path, default=PESOS)
    m.add_argument("--cuantas", type=int, default=0)
    args = ap.parse_args()
    if args.orden == "prepara":
        prepara(args.procesos)
    elif args.orden == "entrena":
        return entrena(args)
    else:
        mide(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
