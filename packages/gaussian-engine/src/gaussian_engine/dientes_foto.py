"""Qué dientes se ven en una foto intraoral: el contorno y el número de cada uno.

Los dibuja una red entrenada con las fotos de IOP-Compass, donde un ortodoncista marcó cada diente
(`scripts/entrena_dientes_foto.py`). Los pesos no se publican con el código: heredan la licencia de
esos datos (CC BY-NC-SA 4.0). Sin ellos no hay lectura, y quien llama lo dice.

⚠️ **El número que da la red es el de una foto sin espejo.** En una foto tomada con espejo el 16
parece un 26, y la red no puede saberlo. Por eso lee la foto también del revés y junta las dos
lecturas: así la misma foto volteada da exactamente la misma lectura volteada, y es el escaneo quien
dice cuál de las dos es la buena (`camara_foto`).

`torch` solo hace falta para leer. Lo demás es `numpy`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

#: Cómo se llama la red en lo que se escribe con ella.
MODELO = "ash-photo-teeth"

#: Los números que conoce la red, en el orden de sus salidas. La 0 es «no es diente».
CODIGOS = tuple(10 * cuadrante + pieza for cuadrante in (1, 2, 3, 4) for pieza in range(1, 9))
CLASES = 1 + len(CODIGOS)
#: El mismo diente del otro lado de la boca.
DEL_OTRO_LADO = {f: f + (10 if f // 10 in (1, 3) else -10) for f in CODIGOS}
#: A qué salida va cada una cuando la foto se voltea.
VOLTEADAS = np.array([0, *(1 + CODIGOS.index(DEL_OTRO_LADO[f]) for f in CODIGOS)])

#: Lado largo de la foto con el que lee la red, en píxeles. Una arcada entera queda a 14 por mm.
LADO = 1024
#: La red mira la foto en cuadros de 32 píxeles.
CUADRO = 32
#: La media y la desviación de ImageNet, con las que se entrenó el principio de la red.
MEDIA = (0.485, 0.456, 0.406)
DESVIACION = (0.229, 0.224, 0.225)

#: Un trozo más pequeño que esto, frente al diente mediano de la foto, no es un diente.
TROZO_MINIMO = 0.08
#: Cuánto borde tiene que haber visto la red entre dos trozos para que sean dos dientes.
BORDE_ENTRE_DIENTES = 0.35


@dataclass(frozen=True)
class DienteFoto:
    """Un diente de una foto."""

    fdi: int
    confianza: float
    """Lo segura que está la red de ese número, de 0 a 1."""
    contorno: np.ndarray
    """`(N, 2)`: por dónde va su borde, en píxeles de la foto. Cerrado, sin repetir el primero."""


def en_espejo(dientes: Sequence[DienteFoto], ancho: float) -> list[DienteFoto]:
    """La misma lectura con la foto volteada: cada diente pasa a ser el del otro lado."""
    return [DienteFoto(DEL_OTRO_LADO[d.fdi], d.confianza,
                       (d.contorno * [-1.0, 1.0] + [ancho, 0.0])[::-1]) for d in dientes]


# ── La red ──────────────────────────────────────────────────────────────────────────────

@cache
def _clase_red() -> Any:
    """La red. Se define aquí dentro para que el paquete se pueda importar sin `torch`."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Cuello(nn.Module):
        """El bloque de una ResNet-50, con los nombres de torchvision, para cargar sus pesos."""

        def __init__(self, entra: int, dentro: int, paso: int) -> None:
            super().__init__()
            sale = 4 * dentro
            self.conv1 = nn.Conv2d(entra, dentro, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(dentro)
            self.conv2 = nn.Conv2d(dentro, dentro, 3, paso, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(dentro)
            self.conv3 = nn.Conv2d(dentro, sale, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(sale)
            self.downsample = None if paso == 1 and entra == sale else nn.Sequential(
                nn.Conv2d(entra, sale, 1, paso, bias=False), nn.BatchNorm2d(sale))

        def forward(self, x):  # type: ignore[no-untyped-def]
            y = F.relu(self.bn1(self.conv1(x)), inplace=True)
            y = F.relu(self.bn2(self.conv2(y)), inplace=True)
            y = self.bn3(self.conv3(y))
            return F.relu(y + (x if self.downsample is None else self.downsample(x)), inplace=True)

    def capa(entra: int, dentro: int, cuantos: int, paso: int) -> Any:
        return nn.Sequential(Cuello(entra, dentro, paso),
                             *(Cuello(4 * dentro, dentro, 1) for _ in range(cuantos - 1)))

    class Sube(nn.Module):
        """Dobla la resolución y junta lo que se veía más abajo en la red."""

        def __init__(self, entra: int, lado: int, sale: int) -> None:
            super().__init__()
            self.lado = nn.Conv2d(lado, sale, 1, bias=False)
            self.junta = nn.Sequential(
                nn.Conv2d(entra + sale, sale, 3, padding=1, bias=False), nn.BatchNorm2d(sale),
                nn.ReLU(inplace=True),
                nn.Conv2d(sale, sale, 3, padding=1, bias=False), nn.BatchNorm2d(sale),
                nn.ReLU(inplace=True))

        def forward(self, x, lado):  # type: ignore[no-untyped-def]
            x = F.interpolate(x, size=lado.shape[-2:], mode="bilinear", align_corners=False)
            return self.junta(torch.cat([x, self.lado(lado)], dim=1))

    class Red(nn.Module):
        """De la foto, a la mitad de su tamaño: qué diente es cada píxel y dónde se tocan dos."""

        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.layer1, self.layer2 = capa(64, 64, 3, 1), capa(256, 128, 4, 2)
            self.layer3, self.layer4 = capa(512, 256, 6, 2), capa(1024, 512, 3, 2)
            self.entra = nn.Conv2d(2048, 256, 1)
            # Para saber qué número es un diente hay que ver los demás: aquí cada trozo de la foto
            # mira a todos los otros.
            self.sitio = nn.Linear(2, 256)
            self.mira = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                256, 8, 768, dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            ), 3, enable_nested_tensor=False)
            self.sube3, self.sube2 = Sube(256, 1024, 256), Sube(256, 512, 192)
            self.sube1, self.sube0 = Sube(192, 256, 128), Sube(128, 64, 96)
            self.sale = nn.Conv2d(96, CLASES + 1, 1)

        def forward(self, x):  # type: ignore[no-untyped-def]
            c0 = F.relu(self.bn1(self.conv1(x)), inplace=True)
            c1 = self.layer1(F.max_pool2d(c0, 3, 2, 1))
            c2 = self.layer2(c1)
            c3 = self.layer3(c2)
            c4 = self.entra(self.layer4(c3))
            n, canales, alto, ancho = c4.shape
            y, z = torch.meshgrid(torch.linspace(-1, 1, alto, device=x.device),
                                  torch.linspace(-1, 1, ancho, device=x.device), indexing="ij")
            sitio = self.sitio(torch.stack([z, y], -1).flatten(0, 1))
            c4 = self.mira(c4.flatten(2).transpose(1, 2) + sitio)
            c4 = c4.transpose(1, 2).reshape(n, canales, alto, ancho)
            return self.sale(self.sube0(self.sube1(self.sube2(self.sube3(c4, c3), c2), c1), c0))

    return Red


def red() -> Any:
    """La red, sin entrenar."""
    return _clase_red()()


@dataclass(frozen=True)
class Lector:
    """La red cargada, lista para leer fotos."""

    modelo: Any
    dispositivo: str
    sha256: str
    """La huella del fichero de los pesos: viaja con lo que se pinte con ellos."""

    def lee(self, rgb: np.ndarray) -> list[DienteFoto]:
        """Los dientes de una foto `(alto, ancho, 3)` en sRGB de 0 a 255."""
        logaritmo, borde, escala = self._mapas(rgb)
        return [DienteFoto(d.fdi, d.confianza, d.contorno / escala)
                for d in separa_dientes(logaritmo, borde)]

    def _mapas(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        import torch
        from PIL import Image
        from torch.nn import functional as F

        alto, ancho = rgb.shape[:2]
        escala = LADO / max(alto, ancho)
        chica = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(
            (max(round(ancho * escala), 1), max(round(alto * escala), 1)), Image.Resampling.BOX
            if escala < 1 else Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        h, w = chica.shape[:2]
        lienzo = np.zeros((-(-h // CUADRO) * CUADRO, -(-w // CUADRO) * CUADRO, 3), np.float32)
        lienzo[:h, :w] = (chica - MEDIA) / DESVIACION
        x = torch.from_numpy(lienzo).permute(2, 0, 1)[None].to(self.dispositivo)
        # La foto volteada tiene que empezar en el mismo borde: se voltea antes de rellenar.
        y = torch.zeros_like(x)
        y[..., :h, :w] = x[..., :h, :w].flip(-1)
        with torch.inference_mode(), torch.autocast(
                self.dispositivo.split(":")[0], dtype=torch.bfloat16,
                enabled=self.dispositivo.startswith("cuda")):
            salida = self.modelo(torch.cat([x, y])).float()
        salida = F.interpolate(salida, scale_factor=2, mode="bilinear",
                               align_corners=False)[..., :h, :w]
        cual = torch.as_tensor(VOLTEADAS, device=salida.device)
        logaritmo = torch.stack([salida[0, :CLASES].log_softmax(0),
                                 salida[1, cual].log_softmax(0).flip(-1)]).mean(0)
        borde = (salida[0, CLASES].sigmoid() + salida[1, CLASES].sigmoid().flip(-1)) / 2
        return logaritmo.cpu().numpy(), borde.cpu().numpy(), escala


def carga(pesos: Path, dispositivo: str | None = None) -> Lector:
    """La red con esos pesos, en la tarjeta si la hay."""
    import hashlib

    import torch

    datos = torch.load(pesos, map_location="cpu", weights_only=True)
    modelo = red()
    modelo.load_state_dict(datos["modelo"])
    donde = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    return Lector(modelo.to(donde).eval(), donde, hashlib.sha256(pesos.read_bytes()).hexdigest())


# ── De los mapas de la red a los dientes ────────────────────────────────────────────────

def separa_dientes(logaritmo: np.ndarray, borde: np.ndarray) -> list[DienteFoto]:
    """Los dientes que hay en lo que ha dicho la red, cada uno con un solo número.

    `logaritmo` es `(CLASES, alto, ancho)`, el logaritmo de la probabilidad de cada clase, y `borde`
    la probabilidad de que en ese píxel se toquen dos dientes.

    Un diente puede salir con dos números a trozos: se juntan si la red no vio un borde entre ellos,
    y se queda con el que más píxeles suyos apoyan. Dos trozos sueltos con el mismo número son dos
    sitios de la foto, y solo uno puede ser ese diente: se queda el mayor.
    """
    from scipy import ndimage

    alto, ancho = borde.shape
    clase = logaritmo.argmax(0)
    trozos = np.zeros((alto, ancho), dtype=np.int32)
    n = 0
    for c in np.unique(clase[clase > 0]):
        suyos, cuantos = ndimage.label(clase == c)
        trozos[suyos > 0] = suyos[suyos > 0] + n
        n += cuantos
    if not n:
        return []
    area = np.bincount(trozos.ravel(), minlength=n + 1)
    area[0] = 0
    grandes = area[area >= 0.002 * alto * ancho]
    if not len(grandes):
        return []
    minimo = TROZO_MINIMO * float(np.median(grandes))
    # Las parejas de trozos que se tocan, y cuánto borde vio la red donde se tocan.
    dueno = np.arange(n + 1)

    def jefe(k: int) -> int:
        while dueno[k] != k:
            dueno[k] = dueno[dueno[k]]
            k = int(dueno[k])
        return k

    a = np.concatenate([trozos[:, :-1].ravel(), trozos[:-1].ravel()])
    b = np.concatenate([trozos[:, 1:].ravel(), trozos[1:].ravel()])
    visto = np.concatenate([np.maximum(borde[:, :-1], borde[:, 1:]).ravel(),
                            np.maximum(borde[:-1], borde[1:]).ravel()])
    tocan = (a != b) & (a > 0) & (b > 0)
    par = np.minimum(a, b)[tocan].astype(np.int64) * (n + 1) + np.maximum(a, b)[tocan]
    cuales, sitio, largo = np.unique(par, return_inverse=True, return_counts=True)
    medio = np.bincount(sitio, visto[tocan]) / largo
    for k in np.argsort(medio):
        i, j = jefe(int(cuales[k] // (n + 1))), jefe(int(cuales[k] % (n + 1)))
        pequeno = min(area[i], area[j])
        if i != j and (medio[k] < BORDE_ENTRE_DIENTES or pequeno < minimo):
            if area[i] < area[j]:
                i, j = j, i
            dueno[j] = i
            area[i] += area[j]
    jefes = np.array([jefe(k) for k in range(n + 1)])
    trozos = jefes[trozos]
    quedan = [k for k in np.unique(trozos) if k and area[k] >= minimo]
    if not quedan:
        return []
    apoyo = np.stack([np.bincount(trozos.ravel(), capa.ravel(), minlength=n + 1)[quedan]
                      for capa in logaritmo[1:]], axis=1) / area[quedan][:, None]
    # `apoyo` es la media del logaritmo por píxel: se vuelve a poner en probabilidades.
    prob = np.exp(apoyo - apoyo.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    salida: dict[int, tuple[int, DienteFoto]] = {}
    for k, p in zip(quedan, prob, strict=True):
        contorno = contorno_de(trozos == k)
        if contorno is None:
            continue
        fdi = CODIGOS[int(p.argmax())]
        if fdi not in salida or area[k] > salida[fdi][0]:
            salida[fdi] = int(area[k]), DienteFoto(fdi, float(p.max()), contorno)
    return [salida[f][1] for f in sorted(salida)]


def contorno_de(mascara: np.ndarray, tolerancia: float = 0.7) -> np.ndarray | None:
    """El borde de fuera del trozo mayor de una máscara, en píxeles. `None` si no hay nada."""
    filas, columnas = np.flatnonzero(mascara.any(1)), np.flatnonzero(mascara.any(0))
    if not len(filas):
        return None
    y0, x0 = int(filas[0]), int(columnas[0])
    m = np.pad(mascara[y0:filas[-1] + 1, x0:columnas[-1] + 1], 1)
    # Cada lado de píxel que separa dentro y fuera, andado con lo de dentro a la derecha.
    siguiente: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for dentro, fuera, desde, hasta in (
            (m[1:, :], m[:-1, :], (1, 0), (1, 1)), (m[:-1, :], m[1:, :], (1, 1), (1, 0)),
            (m[:, 1:], m[:, :-1], (1, 1), (0, 1)), (m[:, :-1], m[:, 1:], (0, 1), (1, 1))):
        for y, x in np.argwhere(dentro & ~fuera).tolist():
            siguiente.setdefault((y + desde[0], x + desde[1]), []).append(
                (y + hasta[0], x + hasta[1]))
    mejor: list[tuple[int, int]] = []
    while siguiente:
        inicio = punto = next(iter(siguiente))
        vuelta = []
        while punto in siguiente:
            vuelta.append(punto)
            otros = siguiente[punto]
            nuevo = otros.pop()
            if not otros:
                del siguiente[punto]
            punto = nuevo
            if punto == inicio:
                break
        if len(vuelta) > len(mejor):
            mejor = vuelta
    puntos = np.array(mejor, dtype=np.float64)[:, ::-1] + [x0 - 1, y0 - 1]
    return simplifica(puntos, tolerancia)


def simplifica(puntos: np.ndarray, tolerancia: float) -> np.ndarray:
    """El mismo contorno con menos puntos, sin apartarse más de `tolerancia` (Douglas-Peucker)."""
    n = len(puntos)
    if n < 4:
        return puntos
    lejos = int(((puntos - puntos[0]) ** 2).sum(1).argmax())
    queda = np.zeros(n + 1, dtype=bool)
    queda[[0, lejos, n]] = True
    cerrado = np.vstack([puntos, puntos[:1]])
    tramos = [(0, lejos), (lejos, n)]
    while tramos:
        i, j = tramos.pop()
        if j - i < 2:
            continue
        d = cerrado[j] - cerrado[i]
        largo = float(np.hypot(*d))
        v = cerrado[i + 1:j] - cerrado[i]
        aparta = np.abs(v[:, 0] * d[1] - v[:, 1] * d[0]) / largo if largo else np.hypot(*v.T)
        k = int(aparta.argmax())
        if aparta[k] > tolerancia:
            queda[i + 1 + k] = True
            tramos += [(i, i + 1 + k), (i + 1 + k, j)]
    return puntos[queda[:n]]
