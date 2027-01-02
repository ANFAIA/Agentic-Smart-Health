"""El guardián de documentación: que la versión de la ficha sea la del código.

El caso que lo originó: el 2026-08-10 el `geometric-fusion-agent` pasó a 0.2.0 —cambió
de dónde sale su confianza— y nada habría avisado si la ficha se hubiera quedado
describiendo la 0.1.0. Es la misma deriva que el recuento de tests que decía 166
cuando eran 265.

`scripts/` no es un paquete instalado, así que se importa por ruta.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_RUTA = Path(__file__).resolve().parents[1] / "scripts" / "docs_sync.py"
_spec = importlib.util.spec_from_file_location("docs_sync", _RUTA)
assert _spec and _spec.loader
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)


FICHA_SIMPLE = """
### `mesh-agent` — Agente de ingesta

| Campo | Valor |
|---|---|
| **Versión** | `0.1.0` |
| **Estado** | `active` |
"""

# Una ficha puede documentar varios agentes con versiones distintas.
FICHA_COMPARTIDA = """
### Agentes de fusión — `geometric-fusion-agent` · `semantic-fusion-agent`

| Campo | Valor |
|---|---|
| **Versión** | `geometric-fusion-agent` **0.2.0** · `semantic-fusion-agent` `0.1.0` |
| **Estado** | `active` |
"""


def _agentes(**versiones: str) -> dict[str, tuple[str, str]]:
    return {n: (f"packages/x/src/{n}.py", v) for n, v in versiones.items()}


# --- el caso normal --------------------------------------------------------- #
def test_la_version_que_cuadra_no_da_problema():
    assert ds.revisar_versiones(_agentes(**{"mesh-agent": "0.1.0"}), FICHA_SIMPLE) == []


def test_una_version_desincronizada_se_declara():
    problemas = ds.revisar_versiones(_agentes(**{"mesh-agent": "0.2.0"}), FICHA_SIMPLE)
    assert len(problemas) == 1
    assert "0.2.0" in problemas[0] and "0.1.0" in problemas[0]


# --- ficha compartida: el punto delicado ------------------------------------ #
def test_en_una_ficha_compartida_cada_agente_lleva_la_suya():
    agentes = _agentes(
        **{"geometric-fusion-agent": "0.2.0", "semantic-fusion-agent": "0.1.0"}
    )
    assert ds.revisar_versiones(agentes, FICHA_COMPARTIDA) == []


def test_la_version_del_vecino_no_tapa_el_hueco():
    """Sin recortar la celda, un `0.2.0` del vecino daría por buena la del otro."""
    agentes = _agentes(**{"semantic-fusion-agent": "0.2.0"})  # la ficha dice 0.1.0
    problemas = ds.revisar_versiones(agentes, FICHA_COMPARTIDA)
    assert len(problemas) == 1
    assert "semantic-fusion-agent" in problemas[0]


# --- lo que NO debe hacer saltar la alarma ---------------------------------- #
@pytest.mark.parametrize(
    ("agentes", "texto", "motivo"),
    [
        (_agentes(**{"fantasma-agent": "1.0.0"}), FICHA_SIMPLE, "sin ficha"),
        (_agentes(**{"mesh-agent": ""}), FICHA_SIMPLE, "sin version en el codigo"),
        (_agentes(**{"mesh-agent": "0.1.0"}), "### `mesh-agent`\n\ntexto suelto", "sin fila"),
    ],
    ids=["sin-ficha", "sin-version", "ficha-sin-fila-de-version"],
)
def test_no_dispara_donde_no_hay_nada_que_comparar(agentes, texto, motivo):
    """Un guardián que grita por casos que no puede juzgar acaba desinstalado."""
    assert ds.revisar_versiones(agentes, texto) == [], motivo


# --- lectura del código ------------------------------------------------------ #
def test_lee_name_y_version_del_codigo_real():
    """Contra el repositorio de verdad: la clase declara las dos cosas."""
    agentes = ds.agentes_implementados(ds.versionados())
    ruta, version = agentes["geometric-fusion-agent"]
    assert ruta.endswith("fusion_agents/geometric.py")
    assert version.count(".") == 2  # SemVer, no una cadena cualquiera


def test_el_repositorio_esta_sincronizado_ahora_mismo():
    """El guardián aplicado a sí mismo: hoy no hay deriva de versiones."""
    texto = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    assert ds.revisar_versiones(ds.agentes_implementados(ds.versionados()), texto) == []


# --- guardianes: lo que corre sin que nadie lo pida -------------------------- #
def test_los_guardianes_del_repositorio_estan_registrados():
    """El guardián aplicado a sí mismo, otra vez."""
    texto = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    assert ds.revisar_guardianes(ds.versionados(), texto) == []


def test_un_guardian_sin_ficha_se_declara():
    """El hueco real: tres scripts bloqueando commits y abriendo PRs sin registrar."""
    problemas = ds.revisar_guardianes(ds.versionados(), "AGENTS.md sin una sola ruta")
    citados = " ".join(problemas)
    for script in ("data_guard.py", "docs_sync.py", "watch_literature.py"):
        assert script in citados


def test_compartir_ficha_con_otro_agente_vale():
    """`audit_pr.py` vive dentro de la ficha del `ai-code-reviewer`, y está bien así.

    Exigir sección propia sería imponer un formato; lo que se comprueba es un hecho:
    que el documento lo mencione.
    """
    solo_uno = "menciona `scripts/audit_pr.py` y nada más"
    problemas = ds.revisar_guardianes(ds.versionados(), solo_uno)
    assert not any("audit_pr" in p for p in problemas)


def test_un_script_que_solo_se_lanza_a_mano_no_es_un_agente():
    """La frontera: `resolucion_modalidades.py` lo teclea una persona, no un disparador."""
    autonomos = ds.guardianes_autonomos(ds.versionados())
    assert "scripts/resolucion_modalidades.py" not in autonomos
    assert "scripts/watch_literature.py" in autonomos


# --- qué comprueba un guardián: el sustituto de versionarlos ----------------- #
FICHA_CON_TABLA = """
### `docs-guardian` — Guardián

| Campo | Valor |
|---|---|
| **Ubicación** | [`scripts/docs_sync.py`](scripts/docs_sync.py) |

| Comprobación | Qué caza |
|---|---|
| `env` | variables leídas por el código |
| `inventario` y `arbol` | las dos direcciones de la cita |

**Reglas de delegación**

- `algo` que no es una comprobación y va fuera de la tabla.
"""


def test_lee_los_identificadores_del_registro_del_codigo():
    """Contra el script de verdad: los identificadores salen de `COMPROBACIONES`."""
    registradas = ds.comprobaciones_del_codigo("scripts/docs_sync.py")
    assert "comprobaciones" in registradas
    assert len(registradas) == len(set(registradas))  # sin duplicados


def test_una_fila_puede_documentar_dos_comprobaciones():
    """`inventario` y `arbol` comparten fila, y contar por separado no aportaría nada."""
    assert ds.comprobaciones_de_la_ficha(FICHA_CON_TABLA) == {"env", "inventario", "arbol"}


def test_solo_se_leen_los_identificadores_de_la_tabla():
    """Lo de fuera es prosa: un `algo` suelto no es una comprobación declarada."""
    assert "algo" not in ds.comprobaciones_de_la_ficha(FICHA_CON_TABLA)


def test_sin_tabla_de_comprobaciones_no_hay_identificadores():
    assert ds.comprobaciones_de_la_ficha(FICHA_SIMPLE) == set()


def test_un_script_sin_registro_queda_fuera():
    """Declarar `COMPROBACIONES` es voluntario: `audit_pr.py` delega el criterio en un
    modelo y no tiene una lista de comprobaciones que enumerar."""
    assert ds.comprobaciones_del_codigo("scripts/audit_pr.py") == []
    assert ds.revisar_comprobaciones({"scripts/audit_pr.py"}, "sin ficha ninguna") == []


def test_el_repositorio_documenta_hoy_lo_que_comprueba():
    """El guardián aplicado a sí mismo, una vez más."""
    texto = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    assert ds.revisar_comprobaciones(ds.versionados(), texto) == []


def test_una_comprobacion_sin_documentar_se_declara():
    """El caso que justifica todo esto: añadir una comprobación y olvidar la ficha."""
    ficha = FICHA_CON_TABLA.replace("| `env` | variables leídas por el código |\n", "")
    problemas = ds.revisar_comprobaciones({"scripts/docs_sync.py", ".githooks/pre-commit"}, ficha)
    assert any("`env`" in p and "no la documenta" in p for p in problemas)


def test_una_comprobacion_anunciada_y_no_hecha_se_declara():
    """La deriva contraria: la ficha promete una vigilancia que ya no existe."""
    ficha = FICHA_CON_TABLA.replace("| `env` |", "| `fantasma` |")
    problemas = ds.revisar_comprobaciones({"scripts/docs_sync.py", ".githooks/pre-commit"}, ficha)
    assert any("`fantasma`" in p and "ya no hace" in p for p in problemas)


def test_una_ficha_sin_tabla_no_pasa_por_defecto():
    """Borrar la tabla no puede ser la forma de aprobar: el registro existe, luego se enumera."""
    ficha = "### `docs-guardian`\n\n| Campo | Valor |\n|---|---|\n| **Ubicación** | `scripts/docs_sync.py` |\n"  # noqa: E501
    problemas = ds.revisar_comprobaciones({"scripts/docs_sync.py", ".githooks/pre-commit"}, ficha)
    assert len(problemas) == 1
    assert "no las enumera" in problemas[0]


# --- constantes: un número de la prosa contra su valor en el código --------- #
CODIGO = """\
'''Modulo de mentira, para la prueba.'''
REVERSIBILITY_BUDGET_MM = 0.1
RENDER_PSNR_BUDGET_DB = 40.0
DESPLAZAMIENTO_MM: float = -0.5
VERSION_CONTRATO = "1.4.0"
minusculas = 3.0
"""


@pytest.fixture
def repo_falso(tmp_path: Path, monkeypatch):
    """Un repositorio en miniatura: un módulo con constantes y un documento que las cita.

    Se sustituye `REPO` en vez de escribir en el repositorio real: la comprobación lee
    ficheros del disco, y una prueba que ensucia el árbol de trabajo acaba desactivada.
    """
    (tmp_path / "pkg" / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "pkg" / "src" / "pkg" / "base.py").write_text(CODIGO, encoding="utf-8")
    monkeypatch.setattr(ds, "REPO", tmp_path)

    def revisar(markdown: str) -> list[str]:
        (tmp_path / "doc.md").write_text(markdown, encoding="utf-8")
        return ds.revisar_constantes({"pkg/src/pkg/base.py", "doc.md"})

    return revisar


def test_lee_las_constantes_por_ast(repo_falso, tmp_path: Path):
    """Por AST y no importando: un guardián que ejecuta lo que vigila falla por otra cosa."""
    constantes = ds.constantes_del_codigo({"pkg/src/pkg/base.py"})
    assert constantes["REVERSIBILITY_BUDGET_MM"] == {0.1}
    assert constantes["RENDER_PSNR_BUDGET_DB"] == {40.0}
    assert constantes["DESPLAZAMIENTO_MM"] == {-0.5}, "el negativo es un unario, no un literal"
    assert constantes["VERSION_CONTRATO"] == {"1.4.0"}, "las cadenas también, por SCHEMA_VERSION"
    assert "minusculas" not in constantes


def test_una_version_de_contrato_desincronizada_se_declara(repo_falso):
    """El caso que motivó admitir cadenas.

    El README anunciaba el esquema `1.2.0` cuando el código iba por `1.3.0`, y esta
    comprobación pasaba en verde porque solo miraba números — «1.2.0» ni siquiera es uno.
    """
    assert repo_falso("contrato en **`1.4.0`** <!--const:VERSION_CONTRATO-->") == []
    problemas = repo_falso("contrato en **`1.2.0`** <!--const:VERSION_CONTRATO-->")
    assert len(problemas) == 1
    assert "1.4.0" in problemas[0] and "VERSION_CONTRATO" in problemas[0]


def test_el_numero_que_cuadra_no_da_problema(repo_falso):
    assert repo_falso("presupuesto de 0,1 mm <!--const:REVERSIBILITY_BUDGET_MM-->") == []


def test_la_coma_decimal_cuenta_como_decimal(repo_falso):
    """Se escribe en español: `0,1` y `0.1` son el mismo número."""
    assert repo_falso("presupuesto de 0.1 mm <!--const:REVERSIBILITY_BUDGET_MM-->") == []


def test_un_numero_que_dejo_de_ser_cierto_se_declara(repo_falso):
    """El caso que justifica la comprobación: «ε = 0,5 mm» sobrevive al cambio del código."""
    problemas = repo_falso("presupuesto de 0,2 mm <!--const:REVERSIBILITY_BUDGET_MM-->")
    assert len(problemas) == 1
    assert "REVERSIBILITY_BUDGET_MM" in problemas[0] and "0.1" in problemas[0]


def test_una_constante_renombrada_deja_el_numero_sin_respaldo(repo_falso):
    problemas = repo_falso("presupuesto de 0,1 mm <!--const:PRESUPUESTO_VIEJO-->")
    assert len(problemas) == 1
    assert "no existe en el codigo" in problemas[0]


def test_dos_constantes_con_el_mismo_nombre_y_distinto_valor_son_ambiguas(tmp_path, monkeypatch):
    """Replicar una constante vale si vale lo mismo; si no, la cita no dice a cuál apunta."""
    for n, valor in ((1, "0.1"), (2, "0.9")):
        (tmp_path / f"p{n}" / "src").mkdir(parents=True)
        (tmp_path / f"p{n}" / "src" / "b.py").write_text(f"TOPE = {valor}\n", encoding="utf-8")
    (tmp_path / "doc.md").write_text("el tope es 0,1 <!--const:TOPE-->", encoding="utf-8")
    monkeypatch.setattr(ds, "REPO", tmp_path)

    problemas = ds.revisar_constantes({"p1/src/b.py", "p2/src/b.py", "doc.md"})
    assert len(problemas) == 1 and "ambigua" in problemas[0]


def test_un_marcador_de_ejemplo_no_es_una_cita(repo_falso):
    """La ficha del guardián enseña cómo se escribe un marcador. Eso no es una afirmación.

    Documentar la sintaxis rompía la comprobación en cuanto se escribió la ficha, que es
    la forma más rápida de aprender que el ejemplo y la cita no son lo mismo.
    """
    assert repo_falso("se escribe `<!--const:NOMBRE-->` al final") == []
    assert repo_falso("```markdown\n0,9 <!--const:NOMBRE-->\n```") == []


def test_el_numero_dentro_de_comillas_invertidas_si_cuenta(repo_falso):
    """La otra mitad: el valor suele escribirse en código en línea, y ahí sí es una cita."""
    assert repo_falso("presupuestos `RENDER_PSNR_BUDGET_DB = 40` <!--const:RENDER_PSNR_BUDGET_DB-->") == []  # noqa: E501


def test_el_repositorio_no_miente_hoy_en_ningun_numero_marcado():
    """El guardián aplicado a sí mismo, una vez más."""
    assert ds.revisar_constantes(ds.versionados()) == []


# --- componentes documentados y vacíos --------------------------------------- #
def _monta(tmp_path: Path, monkeypatch, codigo: str, ficha: str) -> list[str]:
    """Un repo de mentira con un componente y su sección del README."""
    (tmp_path / "apps" / "algo" / "src").mkdir(parents=True)
    (tmp_path / "apps" / "algo" / "src" / "server.py").write_text(codigo, encoding="utf-8")
    (tmp_path / "README.md").write_text(f"### `algo`\n\n{ficha}\n", encoding="utf-8")
    monkeypatch.setattr(ds, "__file__", str(tmp_path / "scripts" / "docs_sync.py"))
    return ds.revisar_componentes_vacios({"apps/algo/src/server.py", "README.md"})


def test_un_componente_vacio_documentado_en_presente_se_declara(tmp_path, monkeypatch):
    """El fantasma exacto: `apps/slicer-mcp-server` tenía un `server.py` de 0 líneas y el
    README decía «expone una interfaz» y «permite que los agentes interactúen». Ninguna
    comprobación lo vio — la de rutas pasaba porque el directorio existía."""
    problemas = _monta(
        tmp_path, monkeypatch, "", "Servidor MCP que expone una interfaz y permite X."
    )
    assert len(problemas) == 1
    assert "ni una linea de codigo" in problemas[0]


def test_un_placeholder_declarado_es_legitimo(tmp_path, monkeypatch):
    """`3dgs-engine` lo es, y lleva años siéndolo sin mentir. Lo que se exige no es que
    haya código: es que si no lo hay, la ficha lo diga."""
    assert _monta(tmp_path, monkeypatch, "", "Hoy es un **placeholder**: vive en notebooks.") == []


def test_con_codigo_no_hace_falta_declarar_nada(tmp_path, monkeypatch):
    """No es un aviso permanente: en cuanto el componente existe de verdad, calla."""
    assert _monta(tmp_path, monkeypatch, "def x():\n    return 1\n", "Hace cosas.") == []


def test_sin_ficha_no_hay_mentira_que_cazar(tmp_path, monkeypatch):
    """Un directorio vacío que nadie documenta no afirma nada. Es `inventario` quien
    decide si algo debería estar citado, no esta comprobación."""
    (tmp_path / "apps" / "algo" / "src").mkdir(parents=True)
    (tmp_path / "apps" / "algo" / "src" / "server.py").write_text("", encoding="utf-8")
    (tmp_path / "README.md").write_text("### `otra cosa`\n\nnada\n", encoding="utf-8")
    monkeypatch.setattr(ds, "__file__", str(tmp_path / "scripts" / "docs_sync.py"))
    assert ds.revisar_componentes_vacios({"apps/algo/src/server.py", "README.md"}) == []



# --------------------------------------------------------------------------- #
# `tag_esquema`: tambien los esquemas cuyo `$id` no nombra un tag.

def _repo_esquemas(tmp_path: Path, ids: dict[str, str], tag: str = "uos-spec-v9.9-draft"):
    import json
    import subprocess

    (tmp_path / "schemas").mkdir()
    for nombre, ident in ids.items():
        (tmp_path / "schemas" / nombre).write_text(json.dumps({"$id": ident}) + "\n")
    for orden in (["init", "-q"], ["add", "."],
                  ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c"],
                  ["tag", tag]):
        subprocess.run(["git", *orden], cwd=tmp_path, check=True)
    return {f"schemas/{n}" for n in ids}


_URL = "https://example.org/{tag}/schemas/a.json"


def test_esquema_sin_tag_se_compara_con_el_de_su_familia(tmp_path, monkeypatch):
    ficheros = _repo_esquemas(tmp_path, {
        "a.json": _URL.format(tag="uos-spec-v9.9-draft"), "b.json": "extension/1.0"})
    monkeypatch.setattr(ds, "REPO", tmp_path)
    assert ds.revisar_tag_esquema(ficheros) == []
    (tmp_path / "schemas" / "b.json").write_text('{"$id": "extension/1.0", "x": 1}\n')
    [problema] = ds.revisar_tag_esquema(ficheros)
    assert "`schemas/b.json` no nombra tag" in problema and "uos-spec-v9.9-draft" in problema


def test_esquema_sin_tag_y_familia_ambigua_no_se_adivina(tmp_path, monkeypatch):
    ficheros = _repo_esquemas(tmp_path, {
        "a.json": _URL.format(tag="uos-spec-v9.9-draft"),
        "c.json": _URL.format(tag="uos-spec-v9.8"), "b.json": "extension/1.0"})
    monkeypatch.setattr(ds, "REPO", tmp_path)
    (tmp_path / "schemas" / "b.json").write_text('{"$id": "extension/1.0", "x": 1}\n')
    assert ds.revisar_tag_esquema(ficheros) == []


# --- la version del formato en la animacion de la portada ------------------- #
def test_la_animacion_de_la_portada_dice_la_version_del_formato(monkeypatch):
    """Es un fichero generado que nadie regenera: decia 0.2 con el formato en 0.4."""
    assert not [p for p in ds.revisar_version_uos(set()) if "pipeline-demo.svg" in p]
    monkeypatch.setattr(ds, "_uos_version", lambda: "9.9")
    avisos = [p for p in ds.revisar_version_uos(set()) if "pipeline-demo.svg" in p]
    assert len(avisos) == 1
    assert "9.9" in avisos[0] and "demo_pipeline_readme.py" in avisos[0]


def test_la_portada_de_la_norma_y_el_tag_dicen_lo_mismo(monkeypatch):
    """Publicar es cambiar la portada, el sufijo y la dirección impresa, y a medias no vale."""
    assert not [p for p in ds.revisar_version_uos(set()) if "portada" in p or "direccion" in p]
    real = ds._constante_str
    hoy = real("packages/uos/src/uos/esquema.py", "PRELANZAMIENTO")
    monkeypatch.setattr(ds, "_constante_str", lambda ruta, nombre: "" if hoy else "-draft")
    avisos = [p for p in ds.revisar_version_uos(set()) if "portada" in p or "direccion" in p]
    assert len(avisos) == 2 and all("uos-format-spec" in a for a in avisos)


def test_si_la_animacion_no_esta_donde_se_busca_se_dice(tmp_path, monkeypatch):
    """Con otro nombre, y cambiado tambien en el README, ninguna otra comprobacion lo ve."""
    monkeypatch.setattr(ds, "REPO", tmp_path)
    monkeypatch.setattr(ds, "_uos_version", lambda: "9.9")
    avisos = [p for p in ds.revisar_version_uos(set()) if "pipeline-demo.svg" in p]
    assert len(avisos) == 1 and avisos[0].startswith("falta ")
