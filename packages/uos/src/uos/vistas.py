"""§7 — `views.json`: los estados de presentacion, «lo que el clinico estaba viendo».

Una vista es dato de presentacion (Layer 1): camara, capas y visita. Livianas,
versionables y el mecanismo natural de los deep-links (`caso.uos#view=view.pieza_24`) y de
la comparacion longitudinal — la misma vista aplicada a `v1` y a `v2` lado a lado.

**Los ejes anatomicos se MIDEN, no se suponen**, y se miden en un solo sitio:
`export_agents.anatomia`. Aqui solo se les pone nombre y se los envuelve en la forma que
pide el spec. El paquete del visor usa la misma medida para orientar su orbita, y tener
dos copias de esa geometria seria tener dos definiciones de donde esta lo oclusal.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from export_agents.anatomia import (
    anatomical_frame,
    de_frente,
    distancia_para_encuadrar,
    normaliza,
    ortogonaliza,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

VIEWS = "views.json"

# El del ejemplo del spec (§7). Un campo estrecho aplana la arcada y uno ancho la deforma
# en los bordes; 35 grados es el rango en el que un molar no se ve como un cilindro.
FOV_GRADOS = 35.0

# La arcada no toca el borde del encuadre. No es estetica: el visor dibuja las cotas y el
# panel de pieza pegados al modelo, y sin holgura salen cortados.
_MARGEN = 1.35


class _Parte(BaseModel):
    """De una vista. Una clave que no se conoce se pasa por alto: puede ser de otro emisor o de
    una version posterior, y la vista se entiende sin ella."""

    model_config = ConfigDict(extra="ignore")


class Camera(_Parte):
    position: list[float] = Field(min_length=3, max_length=3)
    target: list[float] = Field(min_length=3, max_length=3)
    up: list[float] = Field(min_length=3, max_length=3)
    fov: float = FOV_GRADOS


class LayerState(_Parte):
    """Estado de una capa en una vista. `derived` no aparece: es UOS-Full."""

    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)


class Plane(_Parte):
    """Un plano: un punto suyo y su perpendicular, en milimetros y en el marco canonico."""

    point: list[float] = Field(min_length=3, max_length=3)
    normal: list[float] = Field(min_length=3, max_length=3)

    @field_validator("normal")
    @classmethod
    def _mira_a_algun_sitio(cls, normal: list[float]) -> list[float]:
        if not any(normal):
            raise ValueError("una normal de ceros no dice hacia donde mira el plano")
        return normal


class Window(_Parte):
    """Los grises que se ensenan, como `WindowCenter` y `WindowWidth` en DICOM. No son HU."""

    center: float
    width: float = Field(gt=0.0)


class Mpr(_Parte):
    """El corte multiplanar de una vista (§7). Sin volumen no significa nada."""

    enabled: bool = False
    plane: Plane | None = None
    window: Window | None = None


class View(_Parte):
    id: str
    label: str
    camera: Camera
    layers: dict[str, LayerState] = Field(default_factory=dict)
    visit: str

    # ⚠️ `mpr` y `clip_planes` solo aparecen cuando el contenedor LLEVA volumen, y por eso
    # son opcionales en vez de tener un valor por defecto. Son controles del volumen: en un
    # `.uos` que no lo trae, emitirlos —aunque sea vacios— da a entender que hay un plano
    # que cortar y una ventana que ajustar. Cuando el volumen si viaja, callarlos es el
    # error contrario: el §7 los define y un visor los espera.
    mpr: Mpr | None = None
    clip_planes: list[Plane] | None = None

    # El cursor de la timeline de SEÑALES (§7). Se lee y no se emite: este emisor no produce
    # ninguna, y un cursor temporal sobre un caso sin serie temporal no apunta a nada.
    time_cursor_s: float | None = Field(default=None, exclude=True)


def _distancia(pos: np.ndarray, centro: np.ndarray, direccion: np.ndarray) -> float:
    return distancia_para_encuadrar(
        pos, centro, direccion, fov_grados=FOV_GRADOS, margen=_MARGEN
    )


def _camara(
    pos: np.ndarray, objetivo: np.ndarray, direccion: np.ndarray, arriba: np.ndarray
) -> Camera:
    d = _distancia(pos, objetivo, direccion)
    return Camera(
        position=[round(float(x), 3) for x in objetivo + direccion * d],
        target=[round(float(x), 3) for x in objetivo],
        up=[round(float(x), 3) for x in arriba],
    )


def build_views(
    posiciones: np.ndarray,
    etiquetas: np.ndarray,
    *,
    visita: str,
    piezas: list[str] | None = None,
    con_apariencia: bool = False,
    con_volumen: bool = False,
) -> tuple[list[View], list[str]]:
    """Las vistas del caso y los motivos por los que falte alguna.

    `piezas` son los codigos FDI que merecen su propia vista: los que llevan contenido
    clinico. Una vista por diente etiquetado seria mecanico —catorce entradas que dicen
    lo mismo— y lo que hace util un deep-link es que apunte a algo que alguien anoto.
    """
    marco, motivo = anatomical_frame(posiciones, etiquetas)
    if marco is None:
        return [], [f"el .uos no lleva vistas ({VIEWS} va vacio): {motivo}"]

    marco = de_frente(marco, posiciones, etiquetas)

    pos = np.asarray(posiciones, dtype=np.float64)
    etq = np.asarray(etiquetas, dtype=np.int64)
    capas = {"mesh": LayerState()}
    if con_apariencia:
        # La apariencia va por DEBAJO de 1.0: es reconstruida contra renders, no medida, y
        # el visor tiene que poder dejar ver la malla por debajo.
        capas["gs"] = LayerState(opacity=0.85)
    if con_volumen:
        # ⚠️ APAGADO por defecto, y no por prudencia: el §11.2 advierte que componer GS
        # translucido con volumen translucido no tiene solucion exacta con dos pasadas
        # independientes. Encender el volumen de entrada dejaria la vista guardada en el
        # unico estado que el propio spec reconoce como mal definido.
        capas["volume"] = LayerState(visible=False, opacity=0.6)
    extra: dict[str, Any] = (
        {"mpr": Mpr(enabled=False), "clip_planes": []} if con_volumen else {}
    )

    vistas = [
        # Se mira DESDE donde muerde la pieza, o sea contra el eje oclusal.
        View(id="view.oclusal", label="Oclusal", visit=visita, layers=dict(capas), **extra,
              camera=_camara(pos, marco.centro, marco.oclusal, marco.anterior)),
        View(id="view.frontal", label="Frontal", visit=visita, layers=dict(capas), **extra,
              camera=_camara(pos, marco.centro, marco.anterior, marco.superior)),
        View(id="view.vestibular_derecha", label="Vestibular derecha", visit=visita,
              layers=dict(capas), **extra,
              camera=_camara(pos, marco.centro, marco.derecha, marco.superior)),
        View(id="view.vestibular_izquierda", label="Vestibular izquierda", visit=visita,
              layers=dict(capas), **extra,
              camera=_camara(pos, marco.centro, -marco.derecha, marco.superior)),
    ]

    sin_etiquetar: list[str] = []
    for codigo in piezas or []:
        m = etq == int(codigo)
        if not m.any():
            sin_etiquetar.append(codigo)
            continue
        objetivo = pos[m].mean(axis=0)
        # Vestibular de ESA pieza: hacia fuera de la arcada, perpendicular a lo oclusal.
        # Sale del centro de la arcada al centro del diente, que es la definicion.
        fuera = ortogonaliza(objetivo - marco.centro, marco.superior)
        if not fuera.any():
            # Un incisivo puede caer casi sobre el eje: se encuadra desde lo anterior.
            fuera = marco.anterior
        vistas.append(View(
            id=f"view.pieza_{codigo}", label=f"Pieza {codigo}", visit=visita,
            layers=dict(capas), **extra,
            camera=_camara(pos[m], objetivo, normaliza(fuera + marco.superior * 0.35),
                           marco.superior),
        ))

    # ⚠️ Un aviso, no uno por pieza. Un caso con solo el maxilar escaneado y un informe
    # que habla de las dos arcadas produce dieciseis lineas que dicen lo mismo, y el gate
    # ya lleva una que lo explica entera. Repetirlo por diente entierra los motivos que
    # solo aparecen una vez, que son justo los que hay que leer.
    avisos = [] if not sin_etiquetar else [
        f"el informe habla de {len(sin_etiquetar)} pieza(s) que el escaner no trae "
        f"etiquetadas, asi que {VIEWS} no lleva vista que apunte a ellas: "
        + ", ".join(f"FDI {c}" for c in sin_etiquetar)
    ]
    return vistas, avisos
