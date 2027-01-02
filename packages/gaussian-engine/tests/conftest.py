"""La boca inventada y una foto suya, que tardan en hacerse y las usan varios ficheros."""

from __future__ import annotations

import boca_de_prueba as bp
import numpy as np
import pytest
from gaussian_engine.camara_foto import Boca, Camara, prepara_boca
from gaussian_engine.dientes_foto import DienteFoto


@pytest.fixture(scope="session")
def mallas() -> tuple[bp.Malla, bp.Malla]:
    return bp.arcada(True), bp.arcada(False)


@pytest.fixture(scope="session")
def boca(mallas: tuple[bp.Malla, bp.Malla]) -> Boca:
    return prepara_boca(*(tuple(m) for m in mallas))


@pytest.fixture(scope="session")
def frente(mallas: tuple[bp.Malla, bp.Malla]) -> tuple[list[DienteFoto], np.ndarray, Camara]:
    """Los dientes de una foto de frente, qué diente hay en cada píxel y la cámara."""
    camara = bp.camara(bp.DE_FRENTE)
    return *bp.foto(list(mallas), camara), camara
