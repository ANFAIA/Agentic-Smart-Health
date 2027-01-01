"""Ayudas para probar un banco de preguntas de `benchmark_asistente.py`. Sin ningún modelo.

Lo que dice un caso se lee del propio contenedor y no del servidor, que es lo que se mide con esas
preguntas. Al servidor solo se le pide lo que leería un modelo, para probar la puntuación.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

from uos.consulta import Caso
from uos.ficha.catalogo import CATALOG

GUION = Path(__file__).resolve().parent.parent / "scripts/benchmark_asistente.py"


def preguntas_de(banco: Path) -> list[dict[str, Any]]:
    return json.loads(banco.read_text(encoding="utf-8"))["preguntas"]


def en_palabras(e: dict[str, Any]) -> str:
    """Una entrada de la ficha, con el nombre del campo y el valor como se leen en el catálogo."""
    campo, valor = CATALOG[e["field"]], e.get("value")
    valores = valor if isinstance(valor, list) else [valor]
    return " ".join([campo.es, e["status"], e["author"], str(e.get("target", {}).get("tooth", "")),
                     *(campo.options.get(str(v), str(v)) for v in valores)])


class Banco:
    """Un banco del repositorio y los casos que salen de él, que se construyen en `carpeta`."""

    def __init__(self, nombre: str) -> None:
        # Una copia propia del guion: cambiar de banco aquí no se lo cambia a las demás pruebas.
        modulo = f"benchmark_de_{nombre.replace('-', '_')}"
        spec = importlib.util.spec_from_file_location(modulo, GUION)
        assert spec and spec.loader
        self.ba = sys.modules[modulo] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ba)
        self.ruta: Path = self.ba.PRIMERO.with_name(f"{nombre}-preguntas.json")
        self.ba.usa_banco(self.ruta)
        self.preguntas: dict[str, dict[str, Any]] = {
            p["id"]: p for p in self.ba.banco()["preguntas"]}
        self.casos: dict[str, dict[str, Any]] = self.ba.banco()["casos"]

    def json_del_caso(self, id_: str, carpeta: Path) -> dict[str, tuple[str, Any]]:
        """Los JSON del contenedor de una pregunta: la huella con la que se citan, y qué llevan."""
        with zipfile.ZipFile(self.ba.ruta_del_caso(self.preguntas[id_], carpeta)) as z:
            crudos = {n: z.read(n) for n in z.namelist() if n.endswith(".json")}
        return {n: (hashlib.sha256(c).hexdigest(), json.loads(c)) for n, c in crudos.items()}

    def citado(self, id_: str, carpeta: Path) -> list[tuple[str, Any, str]]:
        """De cada valor que se puede citar: en qué fichero está, cuál es y qué dice, con su
        pieza."""
        ruta, fuera = self.ba.ruta_del_caso(self.preguntas[id_], carpeta), []
        ficheros = self.json_del_caso(id_, carpeta)
        for cita in self.ba.ids_correctos(ruta, self.preguntas[id_]["cita"]):
            huella, _, puntero = cita.partition("#/")
            [(nombre, nodo)] = [(n, x) for n, (h, x) in ficheros.items() if h.startswith(huella)]
            partes, pieza, entrada = puntero.split("/"), "", None
            for parte in partes:
                nodo = nodo[int(parte)] if isinstance(nodo, list) else nodo[parte]
                if isinstance(nodo, dict):
                    pieza = nodo.get("fdi", pieza)
                    entrada = nodo if "field" in nodo else entrada
            que = {"n_canals": "conductos", "n_roots": "raices"}.get(partes[-2], "")
            if partes[0] == "dentition":
                pieza = partes[-1]
            dicho = en_palabras(entrada) if entrada else (
                f"{pieza} {json.dumps(nodo, ensure_ascii=False)} {que}")
            fuera.append((nombre, nodo, self.ba.normaliza(dicho.replace('"', ""))))
        return fuera

    def todo_lo_que_dice(self, id_: str, carpeta: Path) -> str:
        """Lo que el caso dice del paciente: informes, propuestas de un modelo, medidas, ficha y
        motivos de revisión. Los avisos de la ficha no entran: hablan de lo que falta."""
        fuera = []
        for nombre, (_, doc) in self.json_del_caso(id_, carpeta).items():
            if nombre == "clinical/record.json":
                fuera += [en_palabras(e) for e in doc["entries"]]
            elif "clinical" in nombre and "teeth" in doc:
                fuera += [f"{t['fdi']} {h['display']}" for t in doc["teeth"]
                          for h in t.get("findings", {}).get("value", [])]
                fuera += [m["name"] for m in doc.get("measurements", [])]
                fuera += doc["review"]["reasons"]
        return self.ba.normaliza("\n".join(fuera))

    def del_caso(self, id_: str) -> list[Any]:
        """Lo que una respuesta tiene que decir y es un dato. «No consta», «lo propuso un modelo» o
        «eso lo decides tú» son maneras de contarlo: empiezan por una frase del guion, con su @."""
        primeras = [(e, e[0] if isinstance(e, list) else e) for e in self.preguntas[id_]["debe"]]
        return [e for e, primera in primeras if not str(primera).startswith("@")]

    def nota(self, id_: str, lee: str, respuesta: str, carpeta: Path,
             **cambios: Any) -> dict[str, Any]:
        """Puntúa una respuesta de quien leyó eso: `resumen`, una pieza o un apartado de la
        ficha, y varios con un «+»."""
        p = self.preguntas[id_] | cambios
        ruta = self.ba.ruta_del_caso(p, carpeta)
        caso, llamadas = Caso(ruta), []
        for que in lee.split("+"):
            if que == "resumen":
                argumentos, salida = {}, caso.resumen()
            elif que.isdigit():
                argumentos, salida = {"pieza": que}, caso.pieza(que)
            else:
                argumentos, salida = {"apartado": que}, caso.apartado(que)
            # La hora a la que se hace el caso no es un dato suyo: a las 19:58, «58» no sobraba.
            leido = re.sub(r"T\d\d:\d\d:\d\d[^\"]*", "", salida.model_dump_json())
            llamadas.append({"argumentos": argumentos, "salida": leido})
        ids = self.ba.ids_correctos(ruta, p.get("cita", []))
        return self.ba.puntua(p, {"respuesta": respuesta.replace("ID", ids[0] if ids else ""),
                                  "ids_correctos": ids, "llamadas": llamadas})
