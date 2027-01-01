"""El sorteo: el orden en que se prueban los defectos y los avisos, con semilla fija.

    python3 sorteo.py

Se cogen los 12 primeros defectos y los 2 primeros avisos. Si uno no se puede hacer sin romper otra
cosa, se pasa al siguiente y se apunta en `acta.md`.
"""
import hashlib
import random
from pathlib import Path

from defectos import AVISOS, DEFECTOS

SEMILLA = 20270101


def orden(formas: list[tuple]) -> list[tuple]:
    quedan = [f for f in formas if f[3] is None]
    random.Random(SEMILLA).shuffle(quedan)
    return quedan


if __name__ == "__main__":
    lista = Path(__file__).with_name("defectos.py").read_bytes()
    print("lista", hashlib.sha256(lista).hexdigest(), "· semilla", SEMILLA)
    for titulo, formas, n in (("DEFECTOS", DEFECTOS, 12), ("AVISOS", AVISOS, 2)):
        print(f"\n{titulo}: {sum(f[3] is None for f in formas)} en el sorteo")
        for i, (check, seccion, que, _) in enumerate(orden(formas)[: n + 10], 1):
            print(f"{'*' if i <= n else ' '} {i:2} {check:4} {seccion:14} {que}")
