"""Reparto de la suite en trozos para el CI: `pytest --trozo 2/5`.

Sin `--trozo` no hace nada: la suite es la de siempre.

Existe porque pytest-split, que es lo que se usó primero, reparte TESTS, y aquí lo caro no
siempre es un test: es un fixture de módulo que varios comparten. La referencia de
las pruebas del registro anatómico, que ya no están, costaba ~170 s en un runner y se calculaba
una vez por proceso; repartir sus consumidores en cinco trozos la pagaba cinco veces, y el CI
medido (PR #122) se quedó en 11 min con dos trozos en 4 min 50 s y uno en 10 min 20 s.

Un módulo declara qué fixtures son así con `CI_MISMO_TROZO = ("referencia",)`, y todos sus
tests que piden alguno —directa o indirectamente— viajan juntos al mismo trozo. El resto se
reparte test a test. El reparto es el voraz clásico: unidades de mayor a menor duración,
cada una al trozo que menos lleva. Es determinista: el mismo fichero de duraciones y los
mismos tests dan el mismo reparto en los cinco runners, que es lo que hace falta para que
cada test corra en exactamente uno.

Las duraciones salen de `.test_durations` (`{nodeid: segundos}`), que el job `coverage` del
CI publica medido en los propios runners. Un test que no esté ahí cuenta con la mediana: un
fichero viejo no rompe nada, solo equilibra peor.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

DURACIONES = Path(__file__).resolve().parent / ".test_durations"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--trozo",
        default=None,
        metavar="I/N",
        help="ejecuta solo el trozo I de N (reparto por duraciones, ver conftest.py)",
    )


def _trozo(valor: str) -> tuple[int, int]:
    try:
        i, n = (int(x) for x in valor.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--trozo espera I/N, no {valor!r}") from None
    if not 1 <= i <= n:
        raise pytest.UsageError(f"--trozo {valor}: I tiene que estar entre 1 y N")
    return i, n


def _unidad(item: pytest.Item) -> str:
    """Los tests de un módulo que piden CUALQUIERA de sus fixtures en `CI_MISMO_TROZO`
    comparten unidad. Una por módulo y no una por fixture: un test que pide dos de ellos
    no puede estar en dos trozos, y repartirlos por separado volvería a pagar alguno dos
    veces. `fixturenames` incluye los fixtures que se piden indirectamente."""
    modulo = getattr(item, "module", None)
    juntos = getattr(modulo, "CI_MISMO_TROZO", ())
    if any(nombre in getattr(item, "fixturenames", ()) for nombre in juntos):
        return f"{item.nodeid.split('::')[0]}::<{'+'.join(juntos)}>"
    return item.nodeid


def reparte(unidades: dict[str, float], n: int) -> list[list[str]]:
    """Voraz de mayor a menor; los empates se rompen por nombre para que sea determinista."""
    cargas = [0.0] * n
    trozos: list[list[str]] = [[] for _ in range(n)]
    for nombre, segundos in sorted(unidades.items(), key=lambda u: (-u[1], u[0])):
        destino = min(range(n), key=lambda k: (cargas[k], k))
        cargas[destino] += segundos
        trozos[destino].append(nombre)
    return trozos


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    valor = config.getoption("--trozo")
    if not valor:
        return
    i, n = _trozo(valor)

    medidas: dict[str, float] = {}
    if DURACIONES.exists():
        medidas = json.loads(DURACIONES.read_text())
    conocidas = [medidas[it.nodeid] for it in items if it.nodeid in medidas]
    por_defecto = statistics.median(conocidas) if conocidas else 1.0

    unidades: dict[str, float] = {}
    de_cada: dict[str, str] = {}
    for item in items:
        unidad = _unidad(item)
        de_cada[item.nodeid] = unidad
        unidades[unidad] = unidades.get(unidad, 0.0) + medidas.get(item.nodeid, por_defecto)

    trozos = reparte(unidades, n)
    mio = set(trozos[i - 1])
    quedan = [it for it in items if de_cada[it.nodeid] in mio]
    fuera = [it for it in items if de_cada[it.nodeid] not in mio]
    if fuera:
        config.hook.pytest_deselected(items=fuera)
    items[:] = quedan

    estimado = sum(unidades[u] for u in mio)
    config._trozo_resumen = (  # type: ignore[attr-defined]
        f"trozo {i}/{n}: {len(quedan)} tests, {estimado:.0f} s estimados "
        f"(duraciones de {DURACIONES.name}; mediana {por_defecto:.2f} s si falta)"
    )


def pytest_report_collectionfinish(config: pytest.Config) -> str | None:
    return getattr(config, "_trozo_resumen", None)
