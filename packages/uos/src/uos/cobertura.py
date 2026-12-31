"""Qué dientes caben en el campo de un CBCT, cuando el escaneo ya está encajado en él.

La corona se sabe: la midió el escáner. El ápice **no**: nadie lo ha medido, así que se mira
dónde puede estar con lo que se conoce del diente. Si todas las posiciones posibles tienen imagen,
está dentro; si todas caen fuera del campo, está fuera; y si no, o si a esas alturas faltan cortes,
no se sabe. Es a propósito más prudente que útil: decir «dentro» de un ápice que no sale en ninguna
imagen es el error caro.

⚠️ Los números de los dientes los puso un modelo y el encaje lo calculó un programa, así que lo que
sale de aquí es tan bueno como ellos. Por eso no va en la capa medida de un caso.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from export_agents.anatomia import Base, anatomical_frame
from ingestion_agents.ontology import Dentition, ToothType, describe, is_valid_fdi

from uos.serie import Campo

# Lo que mide un diente permanente de punta a ápice: el más corto y el más largo de cada tipo en
# las tablas de G. V. Black, *Descriptive Anatomy of the Human Teeth*, 2.ª ed., pp. 10-11
# (Biblioteca Nacional de Medicina de EE. UU., dominio público). El autor avisa de que puede
# haberlos mayores, y raros.
LARGO_MM = {
    ToothType.INCISOR: (16.0, 27.0),
    ToothType.CANINE: (20.0, 32.5),
    ToothType.PREMOLAR: (16.0, 27.0),
    ToothType.MOLAR: (14.0, 24.0),
}
# Cuánto puede apartarse la raíz de la perpendicular a la mordida, hacia cualquier lado. Es una
# holgura nuestra, amplia a propósito, no una medida.
INCLINACION = np.radians(30.0)


@dataclass(frozen=True)
class Pieza:
    fdi: int
    corona: str
    """`inside`, `partly` u `outside`."""
    borde_mm: float
    """Del punto de la corona más cercano al borde del campo. Negativo si queda fuera."""
    apice: str
    """`inside`, `outside` o `unknown`. Estimado: nadie ha medido la raíz."""
    sin_cortes_mm: float
    """Cuántos milímetros de la altura de la corona no salen en ningún corte."""


def _apices(corona: np.ndarray, base: Base, fdi: int) -> np.ndarray | None:
    """Las posiciones posibles del ápice, o `None` si no hay tabla para ese diente."""
    if not is_valid_fdi(str(fdi)):   # el escaneo trae el número que alguien le puso
        return None
    diente = describe(str(fdi))
    if diente.dentition is not Dentition.PERMANENT:
        return None
    punta = corona.mean(axis=0)
    punta += (float((corona @ base.oclusal).max()) - punta @ base.oclusal) * base.oclusal
    aparta, giro = (m.ravel() for m in np.meshgrid(
        np.linspace(0, INCLINACION, 3), np.linspace(0, 2 * np.pi, 12, endpoint=False)))
    haz = (-np.outer(np.cos(aparta), base.oclusal)
           + np.outer(np.sin(aparta) * np.cos(giro), base.derecha)
           + np.outer(np.sin(aparta) * np.sin(giro), base.anterior))
    return np.vstack([punta + largo * haz for largo in LARGO_MM[diente.tooth_type]])


def _apice(campo: Campo, huecos: Sequence[tuple[float, float]], donde: np.ndarray) -> str:
    """Si el ápice sale en la imagen, cuando todas las posiciones posibles dicen lo mismo."""
    dentro = campo.borde_mm(donde) > 0
    if not dentro.any():
        return "outside"
    z0, z1 = donde[:, 2].min(), donde[:, 2].max()
    sin_imagen = any(a < z1 and b > z0 for a, b in huecos)
    return "inside" if dentro.all() and not sin_imagen else "unknown"


def cobertura(
    campo: Campo, huecos: Sequence[tuple[float, float]], vertices: np.ndarray,
    etiquetas: np.ndarray,
) -> list[Pieza]:
    """Por cada diente del escaneo, si su corona y su ápice caen dentro del campo.

    `vertices` son los del escaneo, ya llevados al marco del CBCT, y `etiquetas` su código FDI,
    `0` en la encía. `huecos` son las alturas sin imagen dentro del campo.
    """
    v, etq = np.asarray(vertices, dtype=np.float64), np.asarray(etiquetas)
    base, _ = anatomical_frame(v, etq)
    piezas = []
    for fdi in (int(c) for c in np.unique(etq) if c > 0):
        corona = v[etq == fdi]
        borde = campo.borde_mm(corona)
        apices = None if base is None else _apices(corona, base, fdi)
        z0, z1 = float(corona[:, 2].min()), float(corona[:, 2].max())
        piezas.append(Pieza(
            fdi, "inside" if (borde > 0).all() else "partly" if (borde > 0).any() else "outside",
            float(borde.min()), "unknown" if apices is None else _apice(campo, huecos, apices),
            sum(max(0.0, min(z1, b) - max(z0, a)) for a, b in huecos)))
    return piezas
