"""El sentido oclusal de una arcada escaneada, leído del borde abierto de la malla (§6.19).

**Por qué existe.** `fusion_agents.marco.marco_canonico` decide hacia dónde está el oclusal
comparando lo bien que una parábola se ajusta a cada extremo del eje axial. Cuando las dos
orientaciones se ajustan igual —razón de dispersión cerca de 1— elige mal a veces: en 10 de
840 arcadas de Teeth3DS+ el eje oclusal canónico apunta hacia la encía. C2 y D, entrenados
con rotaciones de ±15°, pierden entonces la arcada casi entera en las 18 poses de referencia,
y el voto no puede rescatarla. De ahí salen 21 de las 28 coronas que C2 daña frente a B
en `reserva-2`.
Ver `docs/research/segmentacion-fdi-escaner.md`, §6.18 y §6.19.

**La regla.** Un escaneo intraoral es un casquete abierto por abajo: el corte de la malla
está en la encía, del lado apical. Si la mediana de los vértices del borde abierto queda por
encima del centro sobre el eje oclusal, el eje está al revés y se da la vuelta. En las 840
arcadas medidas, las bien orientadas dan como mucho −0,58 desviaciones típicas y las
invertidas al menos +0,91.

Lo demás es `marco_canonico` tal cual: sin borde, o con el borde ya abajo, sale el mismo
marco. No se cambia `fusion_agents.marco`, que también usa el registro.
"""

from __future__ import annotations

import numpy as np
from fusion_agents.marco import MarcoEspecular, curva_arco, marco_arcada
from scipy.spatial import cKDTree


def vertices_de_borde(tri: np.ndarray) -> np.ndarray:
    """Vértices que tocan una arista usada por una sola cara: el borde abierto de la malla."""
    tri = np.asarray(tri, dtype=np.int64)
    aristas = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    unicas, cuentas = np.unique(aristas, axis=0, return_counts=True)
    return np.unique(unicas[cuentas == 1])


def marco_orientado(V: np.ndarray, tri: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """`(centro, R, razón, volteado)`: `marco_canonico` con el sentido oclusal del borde.

    `R` tiene filas `[lateral, anterior, oclusal]`, como `marco_canonico`. `volteado` dice
    si el borde contradijo al ajuste de la parábola y se dio la vuelta al eje oclusal.
    """
    V = np.asarray(V, dtype=np.float64)
    centro, ejes, P, razon = marco_arcada(V)
    borde = vertices_de_borde(tri)
    volteado = bool(len(borde) and np.median(P[borde, 2]) > 0)
    if volteado:
        # Como en `marco_arcada`: se voltean DOS ejes para que el marco no salga especular.
        ejes = ejes.copy()
        ejes[1] *= -1
        ejes[2] *= -1
        P = (V - centro) @ ejes.T
    coef, _ = curva_arco(P)
    anterior = -ejes[1] if coef[0] > 0 else ejes[1]
    oclusal = ejes[2]
    R = np.stack([np.cross(anterior, oclusal), anterior, oclusal])
    if np.linalg.det(R) < 0:
        raise MarcoEspecular(
            "el marco orientado salió a izquierdas; invertir un eje espejaría la arcada")
    return centro, R, razon, volteado


# El eje de simetría se busca con la mitad de la malla que más sobresale, donde están los dientes.
PERCENTIL_DE_DIENTES = 50
PUNTOS_DE_SIMETRIA = 1500


def marco_de_frente(V: np.ndarray, tri: np.ndarray, del_reves: bool = False
                    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """`marco_orientado` con los incisivos siempre delante y la línea media en el eje.

    Es la pose en que se entrena y se usa el modelo abierto (`docs/research/modelo-fdi-abierto.md`).
    `marco_orientado` acierta hacia dónde muerden los dientes, pero en el plano de mordida no basta:

    - **Delante y detrás.** El signo que usa no es el de la apertura del arco, y deja el frente
      atrás en 141 de las 159 arcadas abiertas de Poseidon3D. Aquí lo da una parábola de grado 2.
    - **El giro en planta.** Sale de los ejes de mayor extensión, que en una arcada casi tan ancha
      como larga son arbitrarios: se equivoca hasta 36 grados. Aquí se busca el eje respecto al que
      la arcada es más simétrica, y se queda a menos de 12.

    `del_reves` mira la arcada por el otro lado, para cuando la malla viene cerrada con una base y
    no hay borde que diga dónde está la encía.

    C3 no lo usa: sus 18 referencias traen los dos sentidos y el voto elige.
    """
    centro, R, razon, volteado = marco_orientado(V, tri)
    if del_reves:
        R, volteado = R * np.array([[-1.0], [1.0], [-1.0]]), not volteado
    Q = (np.asarray(V, dtype=np.float64) - centro) @ R.T
    if np.polyfit(Q[:, 0], Q[:, 1], 2)[0] > 0:
        R = R * np.array([[-1.0], [-1.0], [1.0]])  # los dos a la vez: uno solo la espejaría
        Q = Q * np.array([-1.0, -1.0, 1.0])
    return centro, _gira(_giro_de_simetria(Q)) @ R, razon, volteado


def _gira(grados: float) -> np.ndarray:
    """Giro alrededor del eje oclusal."""
    c, s = np.cos(np.radians(grados)), np.sin(np.radians(grados))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _giro_de_simetria(Q: np.ndarray) -> float:
    """Los grados que hay que girar en planta para que la arcada sea simétrica respecto a su eje."""
    P = Q[Q[:, 2] > np.percentile(Q[:, 2], PERCENTIL_DE_DIENTES), :2]
    P = P[:: max(1, len(P) // PUNTOS_DE_SIMETRIA)]
    arbol = cKDTree(P)

    def asimetria(grados: float) -> float:
        G = _gira(grados)[:2, :2]
        q = P @ G.T
        medio = np.percentile(q[:, 0], [2, 98]).mean()
        mejor = np.inf
        for d in (-3.0, -1.5, 0.0, 1.5, 3.0):
            espejo = np.c_[2 * (medio + d) - q[:, 0], q[:, 1]] @ G
            mejor = min(mejor, float(np.minimum(arbol.query(espejo)[0], 5.0).mean()))
        return mejor

    grueso = min(np.arange(-60.0, 61.0, 4.0), key=asimetria)
    return float(min(grueso + np.arange(-3.0, 4.0), key=asimetria))
