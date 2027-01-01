"""El reparto de la suite en trozos (`--trozo I/N`, en el `conftest.py` de la raíz).

Lo que importa de un reparto del CI es que cada test corra en exactamente un trozo: si uno
cae en dos se paga dos veces, y si no cae en ninguno el CI sale verde sin haberlo mirado.
Los cinco runners calculan el reparto cada uno por su cuenta, así que tiene que ser
determinista.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("conftest_raiz", RAIZ / "conftest.py")
assert _spec and _spec.loader
trozos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trozos)


def test_cada_unidad_cae_en_exactamente_un_trozo() -> None:
    unidades = {f"t{k}": float(k % 7) for k in range(50)}
    reparto = trozos.reparte(unidades, 5)
    todas = [u for trozo in reparto for u in trozo]
    assert sorted(todas) == sorted(unidades)


def test_el_reparto_es_determinista_aunque_cambie_el_orden_de_entrada() -> None:
    unidades = {f"t{k}": float(k % 4) for k in range(30)}
    al_reves = dict(reversed(list(unidades.items())))
    assert trozos.reparte(unidades, 4) == trozos.reparte(al_reves, 4)


def test_lo_caro_se_reparte_primero_y_equilibra() -> None:
    """Voraz de mayor a menor: cuatro piezas de 10 y muchas de 1 en dos trozos."""
    unidades = {"a": 10.0, "b": 10.0, "c": 10.0, "d": 10.0, **{f"x{k}": 1.0 for k in range(8)}}
    cargas = [sum(unidades[u] for u in t) for t in trozos.reparte(unidades, 2)]
    assert cargas == [24.0, 24.0]


def test_la_suite_entera_cae_una_vez_entre_los_trozos() -> None:
    """Sobre la colección real: la unión de los cinco trozos es la suite, sin repetidos."""

    def recoge(*extra: str) -> list[str]:
        hecho = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
             *extra],
            cwd=RAIZ, capture_output=True, text=True, check=True,
        )
        return [linea for linea in hecho.stdout.splitlines() if "::" in linea]

    toda = recoge()
    por_trozo = [recoge("--trozo", f"{i}/5") for i in range(1, 6)]
    juntos = [nodo for trozo in por_trozo for nodo in trozo]
    assert sorted(juntos) == sorted(toda)
    assert all(por_trozo)


def test_los_consumidores_de_un_fixture_caro_viajan_juntos() -> None:
    """`CI_MISMO_TROZO` en `test_registro_navaja_arranques.py`: su registro se paga una vez."""
    fichero = "tests/test_registro_navaja_arranques.py"
    con_fixture = []
    for i in range(1, 6):
        salida = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
             "--trozo", f"{i}/5", fichero, "-k", "equivarianza_exacta or en_caliente"],
            cwd=RAIZ, capture_output=True, text=True,
        ).stdout
        con_fixture.append(sum("::" in linea for linea in salida.splitlines()))
    assert sorted(con_fixture) == [0, 0, 0, 0, 2]
