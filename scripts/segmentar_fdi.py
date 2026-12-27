#!/usr/bin/env python
"""segmentar_fdi.py — etiqueta cada diente de una arcada con su código FDI.

    ~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py \
        --escaneo ARCADA.stl --arcada lower --salida DIR

⚠️ **No se ejecuta con `uv run`.** Necesita torch y `torch_geometric`, que viven en el
entorno dedicado `~/.venvs/dental-gpu` y no en el del proyecto. Esa separación es
deliberada: `packages/tooth-aggregation` está escrito **sin depender de torch** para que
la agregación punto→diente se instale y se testee en el workspace normal, y el *forward*
del modelo sea cosa del llamante. Este script es ese llamante.

Por defecto usa `data/processed/a3-checkpoints/fdi-8k-rot15-s0-gastadas.pt` (C3) desde el
2026-11-25. ⚠️ **Es una desviación declarada, no un criterio cumplido** (§6.21-6.22 de
`docs/research/segmentacion-fdi-escaner.md`). C3 es la receta de C2 entrenada además con los
180 pacientes de las reservas gastadas. En `reserva-4` numera bien 1.595 de 1.635 piezas
frente a 1.551, pierde 2 en vez de 28 y desplaza 52 en vez de 77. Pero falló N2: deja 126
fantasmas frente a 103, todos con código de tercer molar sobre la encía retromolar. Un 8 de
más al fondo de la arcada se ve y se descarta; un número desplazado lleva un hallazgo al
diente equivocado sin avisar. En el caso clínico numera las 14 piezas anotadas como la línea
a ciegas, sin perder ninguna.

Desde el mismo día, cada 18, 28, 38 o 48 de menos de 69 mm² vuelve a la encía antes de
guardar (`identidad.quita_terceros_molares_pequenos`, §6.23). En `reserva-5`, el último
conjunto sin ver de Teeth3DS+, eso deja los fantasmas de C3 en 43 frente a 92 sin perder
ningún tercer molar real, y C3 con el filtro cumple frente a C2 los cinco criterios de §6.21.
`--sin-filtro-terceros` lo desactiva.

C2 (`fdi-8k-rot15-s0.pt`) sigue disponible con `--checkpoint`. Fue el de por defecto del
2026-11-22 al 2026-11-25, también por decisión del responsable del proyecto: en la reserva de
120 arcadas numeró
bien 1.531 de 1.657 piezas frente a 1.365 del checkpoint de agosto, pero falló una cláusula
pre-registrada: 10 piezas pasan a conservar menos del 85 % de su corona, con un límite de 8
(§6.10 de `docs/research/segmentacion-fdi-escaner.md`). Esas cifras son con
`--referencias-entrenamiento 18`; sin referencias no se canoniza la pose y no valen.

El checkpoint de agosto, `normales-ce-baseline.pt`, sigue disponible con `--checkpoint`
y es la base contra la que se midieron todos los métodos hasta §6.10. No se usa el otro
checkpoint de A3: está medido que `normales-ce-boundary-centroid` está **degenerado en
mandibular** (0,193 de acierto; mapea sistemáticamente códigos inferiores a superiores).

## La pose, que es lo que hacía falta y no estaba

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
import hashlib
import importlib.util
import json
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

from analysis_agents.denticion import (  # noqa: E402
    anula_codigos,
    codigos_prohibidos,
    compara,
    motivos,
    registro,
)
from analysis_agents.identidad import (  # noqa: E402
    areas_de_instancia,
    quita_terceros_molares_pequenos,
)
from analysis_agents.orientacion import marco_orientado  # noqa: E402
from analysis_agents.pose_votada import confianza, vota  # noqa: E402
from core_schemas import Denticion  # noqa: E402
from fusion_agents.marco import a_marco_de, marco_arcada, marco_canonico  # noqa: E402
from ingestion_agents import ArtifactStore, MeshAgent  # noqa: E402
from tooth_aggregation import aggregate_teeth  # noqa: E402

vtk.vtkObject.GlobalWarningDisplayOff()

CHUNK, PASADAS = 2048, 3   # trozos del TAMAÑO DE ENTRENAMIENTO: misma distribución
DIM_MODELO = (32, 64, 128, 256, 512)
KNN_INST, MIN_INST, MERGE_MULT = 8, 30, 12.0
RAZON_DUDOSA = 0.6
# C2 por decisión del responsable (2026-11-22), pese a fallar K5 en la reserva: §6.10.
CHECKPOINT_POR_DEFECTO = RAIZ / "data/processed/a3-checkpoints/fdi-8k-rot15-s0-gastadas.pt"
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
    """
    modelo.eval()
    n = len(pos)
    acc = torch.zeros(n, n_clases, device=dev)
    cnt = torch.zeros(n, device=dev)
    por_lote = trozo * max(1, 16384 // trozo)
    for _ in range(PASADAS):
        perm = torch.randperm(n, device=dev)
        pad = (-n) % trozo  # completa el último trozo: evita grafos diminutos
        if pad:
            perm = torch.cat([perm, perm[torch.randint(n, (pad,), device=dev)]])
        for s in range(0, len(perm), por_lote):
            sub = perm[s : s + por_lote]
            b = torch.arange(len(sub), device=dev) // trozo
            acc.index_add_(0, sub, modelo(x[sub], pos[sub], b))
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
    """
    ck = torch.load(checkpoint, map_location=dev, weights_only=False)
    codigos = list(ck["codes"])
    n_clases, in_ch = int(ck["K"]), int(ck["in_ch"])
    modelo = Net(in_ch, n_clases, dim_model=list(ck.get("dim_model", DIM_MODELO)),
                 k=16).to(dev)
    modelo.load_state_dict(ck["state_dict"])
    return modelo, codigos, n_clases, {"name": ck["name"], "seed": ck["seed"],
                                       "num_points": int(ck.get("num_points", CHUNK))}


def infiere(modelo, codigos, n_clases: int, V: np.ndarray, V_ent: np.ndarray,
            N_ent: np.ndarray, arcada: str, dev: str, *, restringir: bool = True,
            trozo: int = CHUNK):
    """`(logp, instancias)`: inferencia densa, arcada restringida y agregación a dientes.

    `V` son las posiciones en milímetros, que es donde se agrega; `V_ent` y `N_ent`, las
    que ve el modelo, canonizadas o no. Es lo que hacía `main` en línea: se extrae para
    que el banco de pruebas use EXACTAMENTE la misma inferencia y no una copia.
    """
    # A simple precision: los pesos del checkpoint son float32 y la malla viene en
    # float64. El error que da si no es «mat1 and mat2 must have the same dtype», que
    # salta en mitad del grafo y no dice de dónde viene el doble.
    pos = torch.from_numpy(np.ascontiguousarray(V_ent, dtype=np.float32))
    d = NormalizeScale()(Data(pos=pos))
    logp = logprob_denso(
        modelo, d.pos.to(dev),
        torch.from_numpy(np.ascontiguousarray(N_ent, dtype=np.float32)).to(dev),
        n_clases, dev, trozo=trozo,
    )
    if restringir:
        logp = restringe_a_arcada(logp, codigos, arcada)
    return logp, agrega(V, logp, codigos)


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

    La usa también `benchmark_huecos.py`, para medir lo que se ejecuta y no una copia.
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


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--escaneo", type=Path, required=True)
    ap.add_argument("--arcada", choices=("lower", "upper"), required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT_POR_DEFECTO,
                    help="Por defecto C3 (fdi-8k-rot15-s0-gastadas.pt). C2: "
                         "data/processed/a3-checkpoints/fdi-8k-rot15-s0.pt. El de agosto: "
                         "data/processed/a3-checkpoints/normales-ce-baseline.pt")
    ap.add_argument("--referencia", type=Path, action="append", default=None,
                    help="OBJ de Teeth3DS+ que define la pose esperada por el modelo. "
                         "Sin él no se canoniza, que es lo que rompe la inferencia. "
                         "Repetible: con varias, se vota entre las más confiadas.")
    ap.add_argument("--referencias-entrenamiento", type=int, default=0, metavar="N",
                    help="Usa como referencias los N primeros pacientes de entrenamiento de "
                         "Teeth3DS+ (data/raw/teeth3ds). Recomendado: 18.")
    ap.add_argument("--marco-canonico", action="store_true",
                    help="Sentido oclusal por `marco_canonico`, como antes del 2026-11-24, "
                         "en vez de por el borde abierto del escaneo (§6.19). Solo para "
                         "reproducir cifras anteriores.")
    ap.add_argument("--sin-filtro-terceros", action="store_true",
                    help="No devolver a la encía los terceros molares de menos de 69 mm² "
                         "(§6.23). Solo para reproducir cifras anteriores.")
    ap.add_argument("--denticion", type=Path, default=None, metavar="LISTA",
                    help="JSON de `core_schemas.Denticion`: qué piezas tiene el paciente y "
                         "cuáles le faltan. Avisa donde el modelo no cuadra con ella y deja "
                         "una propuesta numerada sin las que faltan (etiquetas_lista_*.npy). "
                         "Ver docs/research/numeracion-con-huecos.md.")
    ap.add_argument("--aplica-denticion", action="store_true",
                    help="Usa la propuesta de --denticion como etiquetas. No es lo de por "
                         "defecto: está sin medir en arcadas que no se usaron para elegirla.")
    ap.add_argument("--sin-restringir", action="store_true",
                    help="No enmascarar la arcada contraria (para diagnóstico).")
    args = ap.parse_args()
    if args.aplica_denticion and not args.denticion:
        ap.error("--aplica-denticion necesita --denticion")
    args.salida.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Antes de cargar el modelo: una lista mal escrita tiene que fallar en el acto.
    lista = (Denticion.model_validate_json(args.denticion.read_text(encoding="utf-8"))
             if args.denticion else None)
    listas = () if lista is None else (codigos_prohibidos(lista, args.arcada),)

    modelo, codigos, n_clases, meta = carga_modelo(args.checkpoint, dev)
    print(f"modelo {meta['name']} · semilla {meta['seed']} · {n_clases} clases · {dev}")

    store = ArtifactStore(args.salida / "_store")
    arte = store.load(MeshAgent(store).ingest(args.escaneo).artifact_ref)
    V = arte["positions"].astype(np.float64)
    N = normales_vtk(arte["positions"].astype(np.float32), arte["faces"]).astype(np.float64)
    print(f"malla: {len(V):,} vertices · {len(arte['faces']):,} caras")

    referencias = list(args.referencia or [])
    if args.referencias_entrenamiento:
        referencias += referencias_de_entrenamiento(args.referencias_entrenamiento, args.arcada)
    if args.marco_canonico:
        origen, volteado, marco = marco_canonico(V), False, "marco_canonico"
    else:
        _c, _R, _razon, volteado = marco_orientado(V, np.asarray(arte["faces"]))
        origen, marco = (_c, _R, _razon), "marco_orientado"
    registro_pose: dict = {"orientation_ratio": float(origen[2]), "frame": marco,
                           "flipped_by_boundary": volteado, "references": []}
    if referencias:
        print(f"pose canonizada contra {len(referencias)} referencia(s) · razon de "
              f"orientacion {origen[2]:.2f}"
              + ("  ⚠ DUDOSA" if origen[2] > RAZON_DUDOSA else ""))
        if volteado:
            print("el borde abierto contradice a la parabola: eje oclusal invertido (§6.19)")
        votadas = segmenta_con_referencias(
            modelo, codigos, n_clases, V, N, origen[:2],
            {ruta.stem: marco_de_referencia(ruta) for ruta in referencias}, args.arcada, dev,
            trozo=meta["num_points"], restringir=not args.sin_restringir, listas=listas)
        propuestas = [vota(x.segmentaciones, x.confianzas) for x in votadas]
        elegida = 1 if args.aplica_denticion else 0
        voto, usadas = propuestas[elegida][1], votadas[elegida]
        mejor = voto["chosen"][0]
        logp, instancias = usadas.logps[mejor], usadas.instancias[mejor]
        crudas = [e.astype(np.int16) for e, _ in propuestas]
        registro_pose.update(references=list(usadas.confianzas), vote=voto)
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
        crudas = [etiquetas_de(instancias, len(V))]
        for prohibidos in listas:
            logp_lista = anula_codigos(logp, codigos, prohibidos)
            inst_lista = agrega(V, logp_lista, codigos)
            crudas.append(etiquetas_de(inst_lista, len(V)))
            if args.aplica_denticion:
                logp, instancias = logp_lista, inst_lista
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
    caras = np.asarray(arte["faces"], dtype=np.int64)
    quitados: list[dict[int, float]] = [{} for _ in crudas]
    if not args.sin_filtro_terceros:
        for i, cruda in enumerate(crudas):
            filtradas, quitados[i] = quita_terceros_molares_pequenos(V, caras, cruda)
            crudas[i] = filtradas.astype(np.int16)
    usada = 1 if args.aplica_denticion else 0
    etiquetas, terceros_quitados = crudas[usada], quitados[usada]
    for codigo, area in sorted(terceros_quitados.items()):
        print(f"tercer molar {codigo} de {area:.0f} mm² devuelto a la encia (§6.23)")
    np.save(args.salida / f"etiquetas_{args.arcada}.npy", etiquetas)
    # La malla tal como se ingirió y las etiquetas tras la limpieza de `caso_completo.py`,
    # juntas: es lo que miden `mide_segmentacion.py` y `puntua_margen.py` sin un `.uos`.
    spec = importlib.util.spec_from_file_location("benchmark_margen",
                                                  RAIZ / "scripts/benchmark_margen.py")
    assert spec and spec.loader
    bm = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, bm)
    spec.loader.exec_module(bm)
    denticion: dict | None = None
    if lista is not None:
        # ⚠️ Se compara con la salida SIN la lista: con los números prohibidos el modelo no
        # puede contradecirla, y un cuadrante mal numerado se quedaría callado.
        areas = areas_de_instancia(V, caras, bm.limpieza_actual(V, crudas[0]))
        denticion = registro(lista, args.arcada, areas, compara(areas, lista, args.arcada),
                             aplicada=args.aplica_denticion)
        np.save(args.salida / f"etiquetas_lista_{args.arcada}.npy", crudas[1])
        np.save(args.salida / f"etiquetas_libres_{args.arcada}.npy", crudas[0])
        for motivo in motivos(denticion):
            print(f"⚠ {motivo}")
    np.savez_compressed(args.salida / f"segmentacion_{args.arcada}.npz", V=V,
                        F=caras,
                        etiquetas=etiquetas.astype(np.int16),
                        limpias=bm.limpieza_actual(V, etiquetas).astype(np.int16))
    np.save(args.salida / f"logprob_{args.arcada}.npy", logp.astype(np.float32))
    destino_json = args.salida / f"fdi_{args.arcada}.json"
    destino_json.write_text(
        json.dumps({"escaneo": args.escaneo.name, "arcada": args.arcada,
                    "modelo": meta["name"],
                    # Qué pesos produjeron estas etiquetas. `caso_completo.py` lo lee
                    # para declararlo en `derived/seg_teeth`: sin él tendría que
                    # adivinar, y adivinó mal (puso el hash del modelo del CBCT).
                    "checkpoint": {"file": args.checkpoint.name,
                                   "sha256": hashlib.sha256(
                                       args.checkpoint.read_bytes()).hexdigest()},
                    "monotonia_rho": rho, "pose": registro_pose,
                    "instancias": filas,
                    "third_molars_removed": {str(c): round(a, 1)
                                             for c, a in sorted(terceros_quitados.items())},
                    # Solo con --denticion: sin ella el fichero es el de siempre.
                    **({} if denticion is None else {"dentition": denticion})},
                   indent=2),
        encoding="utf-8",
    )
    print(f"→ {destino_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
