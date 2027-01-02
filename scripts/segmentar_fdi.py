#!/usr/bin/env python
"""segmentar_fdi.py — etiqueta cada diente de una arcada con su código FDI.

    ~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py \
        --escaneo ARCADA.stl --arcada lower --salida DIR

⚠️ **No se ejecuta con `uv run`.** Necesita torch y `torch_geometric`, que viven en el
entorno dedicado `~/.venvs/dental-gpu` y no en el del proyecto. Esa separación es
deliberada: `packages/tooth-aggregation` está escrito **sin depender de torch** para que
la agregación punto→diente se instale y se testee en el workspace normal, y el *forward*
del modelo sea cosa del llamante. Este script es ese llamante.

Por defecto usa `data/processed/a3-checkpoints/fdi-abierto-2.pt`, **el modelo abierto**, desde el
2027-01-02. Se descarga de https://huggingface.co/lgarbayo/fdi-abierto-2 y se deja ahí. Aprendió
solo de Poseidon3D, que es CC BY 4.0, y los pesos llevan la misma licencia. No necesita arcadas
de referencia: las posturas desde las que mira y el tamaño de los dientes viajan con los
pesos, así que con él `--referencia`, `--referencias-entrenamiento` y `--marco-canonico` no
hacen nada.

Lo decidió el responsable del proyecto después de que cumpliera los dieciocho criterios fijados
antes, medidos una vez en 201 arcadas que no había visto: acierta 2.623 de 2.698 dientes, y 2.683
con la lista de los que tiene el paciente. C3, 2.504 y 2.652. Ver
`docs/research/modelo-fdi-abierto.md`.

⚠️ **Si al paciente le falta algún diente, dale la lista** con `--denticion`. Sin ella, en
ortodoncia se equivoca en más de la mitad de los cuadrantes con hueco y casi nunca avisa. Y su borde
con la encía queda más lejos del experto que el de C3: 0,91 mm frente a 0,65.

Dice cuándo no está seguro: los dientes de los que duda salen en `doubts`, y con eso `--denticion`
cambia menos números que estaban bien.

## Los modelos de antes

Siguen con `--checkpoint`, para repetir cifras. Aprendieron de Teeth3DS+, que es CC BY-NC-ND, así
que sus pesos no se pueden compartir. Necesitan `--referencias-entrenamiento 18`: sin referencias
no se les pone la arcada en su postura y lo que sale no vale. Todos están contados en
`docs/research/segmentacion-fdi-escaner.md`.

- **C3**, `fdi-8k-rot15-s0-gastadas.pt`. El de por defecto del 2026-11-25 al 2027-01-02, por una
  desviación declarada (§6.21-6.22). Su ficha: `docs/research/modelo-fdi-escaner-c3.md`.
- **C2**, `fdi-8k-rot15-s0.pt`. El de antes, desde el 2026-11-22 (§6.10).
- **El de agosto**, `normales-ce-baseline.pt`, contra el que se midió todo hasta §6.10. El otro de
  entonces, `normales-ce-boundary-centroid`, no se usa: en mandíbulas acierta 0,193, porque les pone
  números de arriba.

`fdi-abierto-1.pt` es el primer intento del abierto, y se quedó a un diente del criterio para
publicarlo.

## Los terceros molares pequeños

Cada 18, 28, 38 o 48 que mide menos que la corona de uno de verdad vuelve a la encía antes de
guardar (`identidad.quita_terceros_molares_pequenos`, §6.23). El límite lo trae el modelo: 83 mm² en
el abierto y 69 en C3. `--sin-filtro-terceros` lo desactiva.

## La pose, que es lo que hacía falta y no estaba

Lo que sigue es de los modelos de antes; el abierto se pone la arcada de frente él solo
(`analysis_agents.orientacion.marco_de_frente`).

El modelo se entrenó sobre Teeth3DS+ con `NormalizeScale`, que centra y escala pero
**no rota**. Así que depende de la orientación absoluta con la que cada escáner escribe
su fichero, y dos escáneres no tienen por qué coincidir. Medido: el eje oclusal de
Teeth3DS+ va en **+z** y el de `histora` en **+y**, coseno **0,004** — perpendiculares.
Sin canonizar, el modelo etiquetaba una mandíbula con códigos de maxilar.

Canonizando la pose con `fusion_agents.marco` el orden anatómico sale perfecto
(ρ ±0,99 entre código FDI y posición a lo largo del arco).

⚠️ **La canonización no es gratis y falla cuando el marco es dudoso.** En la
autocomprobación sobre Teeth3DS+, una malla con razón de orientación 0,61 se hundió de
0,808 a 0,197 de acierto; las de razón 0,40-0,43 quedaron intactas. Por eso el script
imprime la razón y avisa por encima de 0,6: no es un adorno.

⚠️ **Desde el 2026-11-24 el sentido oclusal lo da el borde abierto del escaneo**
(`analysis_agents.orientacion.marco_orientado`, el candidato `O` de §6.19), por decisión
del responsable del proyecto tras confirmarse en `reserva-3`. `marco_canonico` decide el
sentido por el ajuste de una parábola, y en 10 de 840 arcadas de Teeth3DS+ lo daba al
revés: el eje oclusal apuntaba a la encía y C2 perdía la arcada casi entera. Un escaneo
intraoral está abierto por la encía, así que si el borde queda por encima del centro se da
la vuelta. Donde el borde ya está abajo sale el mismo marco que antes. `--marco-canonico`
vuelve al comportamiento anterior, para reproducir cifras anteriores a §6.19.

## Decodificación restringida

Se enmascaran los códigos de la arcada contraria antes de agregar. No es hacer trampa:
la arcada no es una hipótesis que el modelo deba resolver —viene en el fichero y en la
anatomía—, y dejarle emitirlos es darle libertad para fallar en algo que no estaba en
duda. Medido sobre `histora`: 23 instancias → 16, y desaparecen los cuadrantes
imposibles.

## Lo que NO valida esto

No hay etiquetas de los pacientes propios, así que la comprobación que se imprime es de
**consistencia, no de acierto**: que los códigos salgan ordenados a lo largo del arco.
Es necesario y no suficiente. El 0,932 de FDI por diente de la ficha del experimento es
sobre el test de Teeth3DS+ y **no se transfiere por decreto** a otro escáner, otro
paciente y otra patología.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import vtk
from torch.nn import Linear as Lin
from torch_geometric.data import Data
from torch_geometric.nn import (
    MLP,
    PointTransformerConv,
    fps,
    knn,
    knn_graph,
    knn_interpolate,
)
from torch_geometric.transforms import NormalizeScale
from torch_geometric.utils import scatter
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

RESUMEN_EN = "Labels each tooth in a dental arch with its FDI code."

RAIZ = Path(__file__).resolve().parent.parent
for _paquete in ("ingestion-agents", "fusion-agents", "core-schemas", "tooth-aggregation",
                 "analysis-agents"):
    sys.path.insert(0, str(RAIZ / f"packages/{_paquete}/src"))

from analysis_agents.colocacion import coloca  # noqa: E402
from analysis_agents.correccion import guarda  # noqa: E402
from analysis_agents.denticion import (  # noqa: E402
    TALLAS_TEETH3DS,
    Limites,
    Seguridad,
    Tallas,
    anula_codigos,
    avisos,
    avisos_de_duda,
    compara,
    dudas,
    motivos,
    registro,
)
from analysis_agents.identidad import (  # noqa: E402
    areas_de_instancia,
    quita_terceros_molares_pequenos,
)
from analysis_agents.margen_metricas import area_por_vertice  # noqa: E402
from analysis_agents.orientacion import (  # noqa: E402
    marco_de_frente,
    marco_orientado,
    vertices_de_borde,
)
from analysis_agents.pose_votada import (  # noqa: E402
    columnas_del_espejo,
    confianza,
    promedia,
    vota,
)
from core_schemas import Denticion  # noqa: E402
from fusion_agents.marco import a_marco_de, marco_arcada, marco_canonico  # noqa: E402
from ingestion_agents import ArtifactStore, MeshAgent  # noqa: E402
from tooth_aggregation import aggregate_teeth  # noqa: E402

vtk.vtkObject.GlobalWarningDisplayOff()

CHUNK, PASADAS = 2048, 3   # trozos del TAMAÑO DE ENTRENAMIENTO: misma distribución
DIM_MODELO = (32, 64, 128, 256, 512)
KNN_INST, MIN_INST, MERGE_MULT = 8, 30, 12.0
RAZON_DUDOSA = 0.6
PESOS = RAIZ / "data/processed/a3-checkpoints"
# El abierto, por decisión del responsable (2027-01-02), tras cumplir sus dieciocho criterios.
CHECKPOINT_POR_DEFECTO = PESOS / "fdi-abierto-2.pt"
# El de antes. Lo nombran los bancos cuyas cifras se midieron con él.
CHECKPOINT_C3 = PESOS / "fdi-8k-rot15-s0-gastadas.pt"
FDI_INFERIOR = list(range(48, 40, -1)) + list(range(31, 39))
FDI_SUPERIOR = list(range(18, 10, -1)) + list(range(21, 29))


# --------------------------------------------------------------------------- #
# El modelo. Copiado del notebook: los pesos exigen exactamente esta estructura.
# --------------------------------------------------------------------------- #
class TransformerBlock(torch.nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.lin_in = Lin(ic, ic)
        self.lin_out = Lin(oc, oc)
        self.pos_nn = MLP([3, 64, oc], norm=None, plain_last=False)
        self.attn_nn = MLP([oc, 64, oc], norm=None, plain_last=False)
        self.transformer = PointTransformerConv(
            ic, oc, pos_nn=self.pos_nn, attn_nn=self.attn_nn
        )

    def forward(self, x, pos, ei):
        x = self.lin_in(x).relu()
        x = self.transformer(x, pos, ei)
        return self.lin_out(x).relu()


class TransitionDown(torch.nn.Module):
    def __init__(self, ic, oc, ratio=0.25, k=16):
        super().__init__()
        self.k, self.ratio = k, ratio
        self.mlp = MLP([ic, oc], plain_last=False)

    def forward(self, x, pos, batch):
        idc = fps(pos, ratio=self.ratio, batch=batch)
        sb = batch[idc] if batch is not None else None
        idk = knn(pos, pos[idc], k=self.k, batch_x=batch, batch_y=sb)
        x = self.mlp(x)
        xo = scatter(x[idk[1]], idk[0], dim=0, dim_size=idc.size(0), reduce="max")
        return xo, pos[idc], sb


class TransitionUp(torch.nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.mlp_sub = MLP([ic, oc], plain_last=False)
        self.mlp = MLP([oc, oc], plain_last=False)

    def forward(self, x, x_sub, pos, pos_sub, batch=None, batch_sub=None):
        x_sub = self.mlp_sub(x_sub)
        xi = knn_interpolate(x_sub, pos_sub, pos, k=3, batch_x=batch_sub, batch_y=batch)
        return self.mlp(x) + xi


class Net(torch.nn.Module):
    def __init__(self, ic, oc, dim_model, k=16):
        super().__init__()
        self.k = k
        ic = max(ic, 1)
        self.mlp_input = MLP([ic, dim_model[0]], plain_last=False)
        self.transformer_input = TransformerBlock(dim_model[0], dim_model[0])
        self.transformers_up = torch.nn.ModuleList()
        self.transformers_down = torch.nn.ModuleList()
        self.transition_up = torch.nn.ModuleList()
        self.transition_down = torch.nn.ModuleList()
        for i in range(len(dim_model) - 1):
            self.transition_down.append(TransitionDown(dim_model[i], dim_model[i + 1], k=k))
            self.transformers_down.append(TransformerBlock(dim_model[i + 1], dim_model[i + 1]))
            self.transition_up.append(TransitionUp(dim_model[i + 1], dim_model[i]))
            self.transformers_up.append(TransformerBlock(dim_model[i], dim_model[i]))
        self.mlp_summit = MLP([dim_model[-1], dim_model[-1]], norm=None, plain_last=False)
        self.transformer_summit = TransformerBlock(dim_model[-1], dim_model[-1])
        self.mlp_output = MLP([dim_model[0], 64, oc], norm=None)

    def forward(self, x, pos, batch=None):
        if x is None:
            x = torch.ones((pos.shape[0], 1), device=pos.device)
        ox, op, ob = [], [], []
        x = self.mlp_input(x)
        ei = knn_graph(pos, k=self.k, batch=batch)
        x = self.transformer_input(x, pos, ei)
        ox.append(x), op.append(pos), ob.append(batch)
        for i in range(len(self.transformers_down)):
            x, pos, batch = self.transition_down[i](x, pos, batch=batch)
            ei = knn_graph(pos, k=self.k, batch=batch)
            x = self.transformers_down[i](x, pos, ei)
            ox.append(x), op.append(pos), ob.append(batch)
        x = self.mlp_summit(x)
        ei = knn_graph(pos, k=self.k, batch=batch)
        x = self.transformer_summit(x, pos, ei)
        for i in range(len(self.transformers_down)):
            x = self.transition_up[-i - 1](
                x=ox[-i - 2], x_sub=x, pos=op[-i - 2], pos_sub=op[-i - 1],
                batch_sub=ob[-i - 1], batch=ob[-i - 2],
            )
            ei = knn_graph(op[-i - 2], k=self.k, batch=ob[-i - 2])
            x = self.transformers_up[-i - 1](x, op[-i - 2], ei)
        return F.log_softmax(self.mlp_output(x), dim=-1)


# --------------------------------------------------------------------------- #
def normales_vtk(V: np.ndarray, caras: np.ndarray) -> np.ndarray:
    """Normales por vértice **como en el entrenamiento**: sin split, con consistencia.

    Que sea el mismo cálculo no es pedantería: la normal es la única entrada del modelo,
    así que otra convención —de signo, o de promediado— es un cambio de dominio gratuito
    encima del que ya trae el escáner.
    """
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(V, dtype=np.float32), deep=1))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    celdas = vtk.vtkCellArray()
    for t in caras:
        celdas.InsertNextCell(3)
        for j in t:
            celdas.InsertCellPoint(int(j))
    poly.SetPolys(celdas)
    nf = vtk.vtkPolyDataNormals()
    nf.SetInputData(poly)
    nf.SetSplitting(0)
    nf.SetConsistency(1)
    nf.SetComputePointNormals(1)
    nf.SetComputeCellNormals(0)
    nf.Update()
    return vtk_to_numpy(nf.GetOutput().GetPointData().GetNormals()).astype(np.float32)


@torch.no_grad()
def logprob_denso(modelo, pos, x, n_clases: int, dev: str,
                  trozo: int = CHUNK) -> np.ndarray:
    """Log-probabilidades por vértice, acumuladas en trozos del tamaño de entrenamiento.

    Un subconjunto aleatorio de `trozo` puntos es exactamente lo que el modelo vio con
    `FixedPoints`, así que no hay desajuste de distribución. Pasar la malla entera de
    golpe sí lo tendría: el grafo kNN saldría de otra densidad. `trozo` lo dicta el
    checkpoint (`num_points`): 2048 para el de agosto.

    Si el modelo son varias redes se reparten las pasadas: dos hacen dos cada una, y una sola hace
    tres.
    """
    redes = list(modelo) if isinstance(modelo, torch.nn.ModuleList) else [modelo]
    modelo.eval()
    n = len(pos)
    acc = torch.zeros(n, n_clases, device=dev)
    cnt = torch.zeros(n, device=dev)
    por_lote = trozo * max(1, 16384 // trozo)
    for k in range(len(redes) * math.ceil(PASADAS / len(redes))):
        red = redes[k % len(redes)]
        perm = torch.randperm(n, device=dev)
        pad = (-n) % trozo  # completa el último trozo: evita grafos diminutos
        if pad:
            perm = torch.cat([perm, perm[torch.randint(n, (pad,), device=dev)]])
        for s in range(0, len(perm), por_lote):
            sub = perm[s : s + por_lote]
            b = torch.arange(len(sub), device=dev) // trozo
            acc.index_add_(0, sub, red(x[sub], pos[sub], b))
            cnt.index_add_(0, sub, torch.ones(len(sub), device=dev))
    return (acc / cnt.clamp_min(1)[:, None]).cpu().numpy()


def restringe_a_arcada(logp: np.ndarray, codigos: list[int], arcada: str) -> np.ndarray:
    """Anula los códigos de la arcada contraria y renormaliza a log-probabilidad."""
    permitidos = set(FDI_INFERIOR if arcada == "lower" else FDI_SUPERIOR)
    mask = np.array([c == 0 or c in permitidos for c in codigos])
    m = logp.copy()
    m[:, ~mask] = -1e9
    return m - np.logaddexp.reduce(m, axis=1, keepdims=True)


def carga_modelo(checkpoint: Path, dev: str):
    """`(modelo, codigos, n_clases, meta)` de un checkpoint.

    `meta` lleva nombre, semilla y `num_points`, el tamaño de trozo con que se entrenó. El
    de agosto no lo guardaba y se entrenó con 2048; un checkpoint de
    `scripts/entrena_fdi_escaner.py` lo declara, y la inferencia tiene que usar el mismo.

    El modelo abierto trae además lo que C3 saca de Teeth3DS+: sus `poses`, entre cuánto divide
    los milímetros (`scale_mm`) y cuánto miden los dientes (`sizes`). Y desde `abierto-2`, cuándo no
    hay que fiarse de él (`limits`).
    """
    # Un fichero de pesos puede traer código: se abre sin ejecutar nada de lo que lleve.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(checkpoint, map_location=dev, weights_only=True)
    codigos = list(ck["codes"])
    n_clases, in_ch = int(ck["K"]), int(ck["in_ch"])
    redes = []
    for estado in ck.get("state_dicts") or [ck["state_dict"]]:
        red = Net(in_ch, n_clases, dim_model=list(ck.get("dim_model", DIM_MODELO)), k=16)
        red.load_state_dict(estado)
        redes.append(red)
    modelo = (redes[0] if len(redes) == 1 else torch.nn.ModuleList(redes)).to(dev)
    tallas, limites = ck.get("tooth_sizes"), ck.get("limits")
    return modelo, codigos, n_clases, {
        "name": ck["name"], "seed": ck["seed"], "version": ck.get("version"),
        "num_points": int(ck.get("num_points", CHUNK)), "scale_mm": ck.get("scale_mm"),
        "poses": {k: np.array(P) for k, P in (ck.get("poses") or {}).items()},
        "sizes": Tallas(**tallas) if tallas else TALLAS_TEETH3DS,
        "limits": Limites(**limites) if limites else None}


def infiere(modelo, codigos, n_clases: int, V: np.ndarray, V_ent: np.ndarray,
            N_ent: np.ndarray, arcada: str, dev: str, *, restringir: bool = True,
            trozo: int = CHUNK, escala_mm: float | None = None):
    """`(logp, instancias)`: inferencia densa, arcada restringida y agregación a dientes.

    `V` son las posiciones en milímetros, que es donde se agrega; `V_ent` y `N_ent`, las
    que ve el modelo, canonizadas o no. Es lo que hacía `main` en línea: se extrae para
    que el banco de pruebas use EXACTAMENTE la misma inferencia y no una copia.
    """
    logp = _logprob(modelo, codigos, n_clases, V_ent, N_ent, arcada, dev, restringir=restringir,
                    trozo=trozo, escala_mm=escala_mm)
    return logp, agrega(V, logp, codigos)


def _logprob(modelo, codigos, n_clases: int, V_ent: np.ndarray, N_ent: np.ndarray, arcada: str,
             dev: str, *, restringir: bool, trozo: int, escala_mm: float | None) -> np.ndarray:
    """Las log-probabilidades por vértice. `escala_mm`: entre cuánto se dividen los milímetros;
    sin ella, la arcada entera se lleva a talla 1, como en Teeth3DS+."""
    # A simple precision: los pesos del checkpoint son float32 y la malla viene en
    # float64. El error que da si no es «mat1 and mat2 must have the same dtype», que
    # salta en mitad del grafo y no dice de dónde viene el doble.
    pos = torch.from_numpy(np.ascontiguousarray(V_ent, dtype=np.float32))
    pos = ((pos - pos.mean(dim=0)) / escala_mm if escala_mm
           else NormalizeScale()(Data(pos=pos)).pos)
    logp = logprob_denso(
        modelo, pos.to(dev),
        torch.from_numpy(np.ascontiguousarray(N_ent, dtype=np.float32)).to(dev),
        n_clases, dev, trozo=trozo,
    )
    return restringe_a_arcada(logp, codigos, arcada) if restringir else logp


def segmenta_en_sus_poses(modelo, codigos, n_clases: int, V: np.ndarray, caras: np.ndarray,
                          N: np.ndarray, arcada: str, dev: str, *, poses: dict[str, np.ndarray],
                          trozo: int, escala_mm: float | None, restringir: bool = True
                          ) -> tuple[np.ndarray, dict]:
    """Un modelo que trae sus poses: el escaneo se pone de frente y se mira desde cada una.

    Devuelve la media de lo que ve y el registro de la pose. No hacen falta arcadas de referencia.
    Una malla cerrada con una base no tiene borde que diga dónde está la encía: se mira también del
    revés y vale el lado en que el modelo está más seguro.
    """
    abierta = len(vertices_de_borde(caras)) > 0
    lados = []
    for del_reves in (False,) if abierta else (False, True):
        logps, razon, volteado = logps_por_pose(
            modelo, codigos, n_clases, V, caras, N, arcada, dev, poses=poses, trozo=trozo,
            escala_mm=escala_mm, restringir=restringir, del_reves=del_reves)
        logp = promedia(list(logps.values()))
        lados.append((confianza(logp, logp.argmax(axis=1)), logp, razon, volteado))
    _, logp, razon, volteado = max(lados, key=lambda lado: lado[0])
    return logp, {"orientation_ratio": razon, "frame": "marco_de_frente",
                  "flipped_by_boundary": volteado, "open_boundary": abierta, "references": [],
                  "poses": list(poses)}


def logps_por_pose(modelo, codigos, n_clases: int, V: np.ndarray, caras: np.ndarray,
                   N: np.ndarray, arcada: str, dev: str, *, poses: dict[str, np.ndarray],
                   trozo: int, escala_mm: float | None, restringir: bool = True,
                   del_reves: bool = False) -> tuple[dict[str, np.ndarray], float, bool]:
    """`(pose → log-probabilidades, razón de orientación, si el borde le dio la vuelta)`.

    Donde la pose es un espejo los números salen del otro lado, y se devuelven ya en el suyo.
    """
    centro, R, razon, volteado = marco_de_frente(V, caras, del_reves)
    logps = {}
    for clave, pose in poses.items():
        a_pose = (pose @ R).T
        torch.manual_seed(0)
        logp = _logprob(modelo, codigos, n_clases, (V - centro) @ a_pose, N @ a_pose, arcada, dev,
                        restringir=restringir, trozo=trozo, escala_mm=escala_mm)
        logps[clave] = (logp[:, columnas_del_espejo(codigos)] if np.linalg.det(pose) < 0
                        else logp)
    return logps, razon, volteado


def agrega(V: np.ndarray, logp: np.ndarray, codigos: list[int]):
    """De clases por vértice a dientes, con los parámetros con los que se midió todo."""
    return aggregate_teeth(
        V, logp, gum_class=0, k=KNN_INST, min_size=MIN_INST, merge_mult=MERGE_MULT,
        codes=dict(enumerate(codigos)),
    )


@dataclass
class Votadas:
    """Las segmentaciones de un escaneo, una por referencia, listas para votar."""

    segmentaciones: dict[str, np.ndarray] = field(default_factory=dict)
    confianzas: dict[str, float] = field(default_factory=dict)
    logps: dict[str, np.ndarray] = field(default_factory=dict)
    instancias: dict[str, list] = field(default_factory=dict)

    def anade(self, clave: str, logp: np.ndarray, instancias: list, n: int) -> None:
        self.segmentaciones[clave] = etiquetas_de(instancias, n).astype(np.int64)
        self.confianzas[clave] = confianza(logp, self.segmentaciones[clave])
        self.logps[clave], self.instancias[clave] = logp, instancias


def segmenta_con_referencias(modelo, codigos, n_clases: int, V: np.ndarray, N: np.ndarray,
                             origen, marcos: dict, arcada: str, dev: str, *, trozo: int,
                             restringir: bool = True, listas: tuple[list[int], ...] = ()
                             ) -> list[Votadas]:
    """Una segmentación por referencia, y otra más por cada lista de códigos prohibidos.

    `marcos` es `referencia → (centro, R)`. La primera `Votadas` es la de siempre. Las demás
    salen de la MISMA inferencia con esos códigos anulados: el modelo se ejecuta una vez por
    referencia, así que lo único que cambia entre ellas es la lista.

    `main` no pasa listas: la numeración con la lista de piezas la hace después, sin volver a
    ejecutar nada, `analysis_agents.colocacion`. Las usa `benchmark_huecos.py`, que mide lo que
    se ejecuta aquí y no una copia, para comparar con solo prohibir.
    """
    salidas = [Votadas() for _ in range(1 + len(listas))]
    for clave, marco_ref in marcos.items():
        V_ent, N_ent = a_marco_de(V, origen, marco_ref, normales=N)
        torch.manual_seed(0)
        logp, instancias = infiere(modelo, codigos, n_clases, V, V_ent, N_ent, arcada, dev,
                                   restringir=restringir, trozo=trozo)
        salidas[0].anade(clave, logp, instancias, len(V))
        for salida, prohibidos in zip(salidas[1:], listas, strict=True):
            sin = anula_codigos(logp, codigos, prohibidos)
            salida.anade(clave, sin, agrega(V, sin, codigos), len(V))
    return salidas


def etiquetas_de(instancias, n: int) -> np.ndarray:
    """Código FDI por vértice (`0` = encía) a partir de las instancias agregadas."""
    etiquetas = np.zeros(n, dtype=np.int16)
    for t in instancias:
        etiquetas[t.vertices] = int(t.fdi)
    return etiquetas


@functools.cache
def marco_de_referencia(ruta: Path) -> tuple[np.ndarray, np.ndarray]:
    """`(centro, R)` de una arcada de referencia, leída de su OBJ."""
    lector = vtk.vtkOBJReader()
    lector.SetFileName(str(ruta))
    lector.Update()
    V_ref = vtk_to_numpy(lector.GetOutput().GetPoints().GetData()).astype(np.float64)
    return marco_canonico(V_ref)[:2]


def referencias_de_entrenamiento(n: int, arcada: str) -> list[Path]:
    """Los OBJ de los `n` primeros pacientes de ENTRENAMIENTO, con la partición del modelo.

    De entrenamiento a propósito: solo prestan su pose, y así ninguna arcada de `dev` ni de
    `eval` hace de referencia de sí misma en el banco de pruebas.
    """
    spec = importlib.util.spec_from_file_location("benchmark_margen",
                                                  RAIZ / "scripts/benchmark_margen.py")
    assert spec and spec.loader
    bm = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, bm)
    spec.loader.exec_module(bm)
    ids = bm.particion(bm.pacientes())["train"][:n]
    return [bm.MALLAS / p / f"{p}_{arcada}.obj" for p in ids]


def numera(args: argparse.Namespace, modelo, codigos, n_clases: int, meta: dict, V: np.ndarray,
           N: np.ndarray, caras: np.ndarray, dev: str):
    """Lo que pone el modelo, sin limpiar: `(logp, instancias, etiquetas, registro de la pose)`."""
    referencias = list(args.referencia or [])
    if meta["poses"]:
        if referencias or args.referencias_entrenamiento or args.marco_canonico:
            print("este modelo trae sus poses: no usa arcadas de referencia ni --marco-canonico")
        logp, registro_pose = segmenta_en_sus_poses(
            modelo, codigos, n_clases, V, caras, N, args.arcada, dev, poses=meta["poses"],
            trozo=meta["num_points"], escala_mm=meta["scale_mm"],
            restringir=not args.sin_restringir)
        razon = registro_pose["orientation_ratio"]
        print(f"arcada puesta de frente y vista desde {len(meta['poses'])} poses · razon de "
              f"orientacion {razon:.2f}" + ("  ⚠ DUDOSA" if razon > RAZON_DUDOSA else ""))
        instancias = agrega(V, logp, codigos)
        return logp, instancias, etiquetas_de(instancias, len(V)), registro_pose
    if args.referencias_entrenamiento:
        referencias += referencias_de_entrenamiento(args.referencias_entrenamiento, args.arcada)
    if args.marco_canonico:
        origen, volteado, marco = marco_canonico(V), False, "marco_canonico"
    else:
        _c, _R, _razon, volteado = marco_orientado(V, caras)
        origen, marco = (_c, _R, _razon), "marco_orientado"
    registro_pose = {"orientation_ratio": float(origen[2]), "frame": marco,
                     "flipped_by_boundary": volteado, "references": []}
    if referencias:
        print(f"pose canonizada contra {len(referencias)} referencia(s) · razon de "
              f"orientacion {origen[2]:.2f}"
              + ("  ⚠ DUDOSA" if origen[2] > RAZON_DUDOSA else ""))
        if volteado:
            print("el borde abierto contradice a la parabola: eje oclusal invertido (§6.19)")
        [votadas] = segmenta_con_referencias(
            modelo, codigos, n_clases, V, N, origen[:2],
            {ruta.stem: marco_de_referencia(ruta) for ruta in referencias}, args.arcada, dev,
            trozo=meta["num_points"], restringir=not args.sin_restringir)
        cruda, voto = vota(votadas.segmentaciones, votadas.confianzas)
        mejor = voto["chosen"][0]
        logp, instancias = votadas.logps[mejor], votadas.instancias[mejor]
        etiquetas = cruda.astype(np.int16)
        registro_pose.update(references=list(votadas.confianzas), vote=voto)
        print("confianza por referencia: " + ", ".join(
            f"{k} {v:.3f}" for k, v in voto["confidence"].items()))
        print(f"votan: {', '.join(voto['chosen'])}")
    else:
        print("⚠ sin --referencia NO se canoniza la pose; si el escaner no escribe sus "
              "ejes como Teeth3DS+, la salida sera de la arcada equivocada.")
        logp, instancias = infiere(
            modelo, codigos, n_clases, V, V, N, args.arcada, dev,
            restringir=not args.sin_restringir, trozo=meta["num_points"],
        )
        etiquetas = etiquetas_de(instancias, len(V))
    return logp, instancias, etiquetas, registro_pose


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--escaneo", type=Path, required=True, metavar="STL|PLY|OBJ")
    ap.add_argument("--arcada", choices=("lower", "upper"), required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT_POR_DEFECTO,
                    help="Por defecto el modelo abierto (fdi-abierto-2.pt). En la misma carpeta, "
                         "data/processed/a3-checkpoints: C3 (fdi-8k-rot15-s0-gastadas.pt), C2 "
                         "(fdi-8k-rot15-s0.pt) y el de agosto (normales-ce-baseline.pt).")
    ap.add_argument("--referencia", type=Path, action="append", default=None,
                    help="Solo para los modelos de antes. OBJ de Teeth3DS+ que define la pose "
                         "esperada por el modelo. Sin él no se canoniza, que es lo que rompe la "
                         "inferencia. "
                         "Repetible: con varias, se vota entre las más confiadas.")
    ap.add_argument("--referencias-entrenamiento", type=int, default=0, metavar="N",
                    help="Solo para los modelos de antes. "
                         "Usa como referencias los N primeros pacientes de entrenamiento de "
                         "Teeth3DS+ (data/raw/teeth3ds). Recomendado: 18.")
    ap.add_argument("--marco-canonico", action="store_true",
                    help="Solo para los modelos de antes. "
                         "Sentido oclusal por `marco_canonico`, como antes del 2026-11-24, "
                         "en vez de por el borde abierto del escaneo (§6.19). Solo para "
                         "reproducir cifras anteriores.")
    ap.add_argument("--sin-filtro-terceros", action="store_true",
                    help="No devolver a la encía los terceros molares demasiado "
                         "pequeños (§6.23). Solo para reproducir cifras anteriores.")
    ap.add_argument("--denticion", type=Path, default=None, metavar="LISTA",
                    help="JSON de `core_schemas.Denticion`: qué piezas tiene el paciente y "
                         "cuáles le faltan. Numera con ella los cuadrantes que no cuadran y "
                         "avisa de cada uno. La saca de los informes `scripts/denticion.py`. "
                         "Ver docs/research/numeracion-con-huecos.md.")
    ap.add_argument("--solo-avisa", action="store_true",
                    help="Con --denticion: avisa y deja la numeración según la lista aparte "
                         "(etiquetas_lista_*.npy), sin usarla.")
    ap.add_argument("--sin-restringir", action="store_true",
                    help="No enmascarar la arcada contraria (para diagnóstico).")
    args = ap.parse_args()
    if args.solo_avisa and not args.denticion:
        ap.error("--solo-avisa necesita --denticion")
    if not args.checkpoint.is_file():
        ap.error(f"no están los pesos, {args.checkpoint}. Los de por defecto se descargan de "
                 "https://huggingface.co/lgarbayo/fdi-abierto-2")
    args.salida.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Antes de cargar el modelo: una lista mal escrita tiene que fallar en el acto.
    lista = (Denticion.model_validate_json(args.denticion.read_text(encoding="utf-8"))
             if args.denticion else None)

    modelo, codigos, n_clases, meta = carga_modelo(args.checkpoint, dev)
    print(f"modelo {meta['name']} · semilla {meta['seed']} · {n_clases} clases · {dev}")

    store = ArtifactStore(args.salida / "_store")
    ingerido = MeshAgent(store).ingest(args.escaneo)
    if not ingerido.ok:
        print(f"✗ el escaneo no se puede leer: {ingerido.detail}")
        return 1
    arte = store.load(ingerido.artifact_ref)
    V = arte["positions"].astype(np.float64)
    N = normales_vtk(arte["positions"].astype(np.float32), arte["faces"]).astype(np.float64)
    print(f"malla: {len(V):,} vertices · {len(arte['faces']):,} caras")

    caras = np.asarray(arte["faces"], dtype=np.int64)
    logp, instancias, etiquetas, registro_pose = numera(args, modelo, codigos, n_clases, meta, V,
                                                        N, caras, dev)
    _, _, P, _ = marco_arcada(V)
    filas = sorted(
        ({"fdi": int(t.fdi), "n": t.size, "x": float(P[t.vertices].mean(0)[0]),
          "confianza": float(t.confidence)} for t in instancias),
        key=lambda f: f["x"],
    )
    print(f"\n{len(instancias)} instancias\n{'x (mm)':>8} {'FDI':>5} {'pts':>7} {'logp':>7}")
    for f in filas:
        print(f"{f['x']:>8.1f} {f['fdi']:>5} {f['n']:>7,} {f['confianza']:>7.3f}")

    # Consistencia: sin etiquetas propias, lo único comprobable es que los códigos
    # salgan ORDENADOS por el arco, que es como está puesta una dentición.
    esperado = FDI_INFERIOR if args.arcada == "lower" else FDI_SUPERIOR
    grandes = [f["fdi"] for f in filas if f["n"] >= 200]
    orden = [esperado.index(c) for c in grandes if c in esperado]
    print(f"\nFDI por el arco: {grandes}")
    rho = float("nan")
    if len(orden) >= 4:
        from scipy.stats import spearmanr

        rho, p = spearmanr(range(len(orden)), orden)
        print(f"monotonia FDI vs posicion: rho {rho:+.2f} (p {p:.5f}) → "
              f"{'CONSISTENTE' if abs(rho) > 0.9 else 'NO consistente, desconfia'}")

    # §6.23: un 18, 28, 38 o 48 más pequeño que la corona de un tercer molar real es encía
    # retromolar. Va antes de guardar, así que también lo ve `caso_completo.py --fdi`.
    terceros_quitados: dict[int, float] = {}
    if not args.sin_filtro_terceros:
        filtradas, terceros_quitados = quita_terceros_molares_pequenos(
            V, caras, etiquetas, meta["sizes"].tercer_molar_mm2)
        etiquetas = filtradas.astype(np.int16)
    for codigo, area in sorted(terceros_quitados.items()):
        print(f"tercer molar {codigo} de {area:.0f} mm² devuelto a la encia (§6.23)")
    # La malla tal como se ingirió y las etiquetas tras la limpieza de `caso_completo.py`,
    # juntas: es lo que miden `mide_segmentacion.py` y `puntua_margen.py` sin un `.uos`.
    spec = importlib.util.spec_from_file_location("benchmark_margen",
                                                  RAIZ / "scripts/benchmark_margen.py")
    assert spec and spec.loader
    bm = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, bm)
    spec.loader.exec_module(bm)
    libres = bm.limpieza_actual(V, etiquetas)
    seguridad, en_duda = None, []
    if meta["limits"]:
        seguridad = Seguridad(np.exp(logp), tuple(codigos), meta["limits"])
        en_duda = [d.como_dict() for d in dudas(libres, area_por_vertice(V, caras), seguridad,
                                                meta["sizes"])]
    denticion: dict | None = None
    if lista is not None:
        # ⚠️ Se compara con la salida SIN la lista: con ella puesta el modelo no puede
        # contradecirla, y si la que está mal es la lista no se enteraría nadie.
        areas = areas_de_instancia(V, caras, libres)
        colocada = coloca(V, caras, libres, lista, args.arcada, tallas=meta["sizes"],
                          seguridad=seguridad)
        denticion = registro(lista, args.arcada, areas,
                             compara(areas, lista, args.arcada, meta["sizes"]),
                             aplicada=not args.solo_avisa,
                             colocacion=colocada.como_dict(libres))
        # Se guardan las dos: la que se usa, con el nombre de siempre, y la otra para comparar.
        segun_lista = colocada.etiquetas.astype(np.int16)
        if args.solo_avisa:
            np.save(args.salida / f"etiquetas_lista_{args.arcada}.npy", segun_lista)
        else:
            np.save(args.salida / f"etiquetas_libres_{args.arcada}.npy", etiquetas)
            etiquetas = segun_lista
        for motivo in motivos(denticion):
            print(f"⚠ {motivo}")
    for aviso in avisos_de_duda(en_duda, set(avisos(denticion or {}))).values():
        print(f"⚠ {aviso}")
    np.savez_compressed(args.salida / f"segmentacion_{args.arcada}.npz", V=V,
                        F=caras,
                        etiquetas=etiquetas.astype(np.int16),
                        limpias=bm.limpieza_actual(V, etiquetas).astype(np.int16))
    np.save(args.salida / f"logprob_{args.arcada}.npy", logp.astype(np.float32))
    # Las etiquetas y su JSON, con la huella de lo que se escribe: así, si alguien las cambia
    # después, `caso_completo.py` lo nota y no se las atribuye a este modelo.
    destino_json = guarda(args.salida, args.arcada, etiquetas, {
        "escaneo": args.escaneo.name, "arcada": args.arcada, "modelo": meta["name"],
        # Qué pesos produjeron estas etiquetas. `caso_completo.py` lo lee para declararlo en
        # `derived/seg_teeth`: sin él tendría que adivinar, y adivinó mal (puso el hash del
        # modelo del CBCT).
        "checkpoint": {"file": args.checkpoint.name, "version": meta["version"],
                       "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()},
        "monotonia_rho": rho, "pose": registro_pose,
        # Las del modelo, sin la lista. Lo que ella cambia está en `dentition`.
        "instancias": filas,
        "third_molars_removed": {str(c): round(a, 1)
                                 for c, a in sorted(terceros_quitados.items())},
        # De qué dientes duda el modelo. Solo si es de los que lo dicen: C3 no.
        **({} if seguridad is None else {"doubts": en_duda}),
        # Solo con --denticion: sin ella el fichero es el de siempre.
        **({} if denticion is None else {"dentition": denticion})})
    print(f"→ {destino_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
