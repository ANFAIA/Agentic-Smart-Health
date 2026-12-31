# Preguntar al caso (`uos-query-server`)

Un servidor [MCP](https://modelcontextprotocol.io) local y de solo lectura. Abre un `.uos` y deja
que un asistente conteste preguntas sobre él. El asistente elige qué consultar y redacta. Las
cifras las pone este código, copiadas del caso, y cada una dice de dónde sale.

Sirve para consultar un caso, con fines de investigación. No diagnostica, no propone tratamientos
y no está validado clínicamente.

> ⚠️ **Lo que devuelve el servidor lo lee el asistente.** El servidor no usa la red, pero el
> asistente puede ser un servicio en la nube, como Claude o Copilot. En ese caso los datos salen de
> la máquina en cuanto preguntas. **Con pacientes reales, lo recomendable es un modelo que funcione
> en la propia máquina.** Y no conectes en la misma conversación herramientas que mandan cosas
> fuera, como el correo o el navegador.

## Cómo se conecta

`uv sync`, en la raíz del repositorio, instala el programa en `.venv/bin/uos-query-server`. Lo
arranca el propio asistente, un proceso por caso. Las rutas tienen que ser absolutas.

**Claude Code:**

```bash
claude mcp add caso -- /ruta/al/repo/.venv/bin/uos-query-server /ruta/al/caso.uos
```

**VS Code**, en el fichero `mcp.json` de la carpeta `.vscode`:

```json
{
  "servers": {
    "caso": {
      "type": "stdio",
      "command": "/ruta/al/repo/.venv/bin/uos-query-server",
      "args": ["/ruta/al/caso.uos"]
    }
  }
}
```

**Claude Desktop y otros:** lo mismo, con `mcpServers` en lugar de `servers` y sin `type`.

Para probarlo sin datos de nadie está `fixtures/uos-0.4/valid.uos`, que es sintético.

Solo se abren contenedores válidos. Si uno no se abre, el motivo sale por la salida de errores, que
el asistente guarda en su registro. Un caso que declara que puede identificar al paciente
(`phi_state: identified`) hay que pedirlo con `--permitir-identificado`. Nuestro exportador lo
declara siempre que viaja la densidad medida del CBCT, porque de ella se puede reconstruir la cara.

## Qué contesta

| Herramienta | Para qué |
|---|---|
| `resumen_caso` | qué trae el caso: los hallazgos, las piezas que faltan y las medidas generales |
| `leer_pieza` | todo lo que consta de una pieza |
| `leer_valor` | un valor por su identificador, para comprobar una cita |
| `buscar` | en qué piezas consta un hallazgo, o si consta en una |

Cada fuente (el informe, lo que un modelo sacó de él, la lista de piezas, el color, la segmentación
y las vistas) contesta por separado, con uno de cuatro estados:

- `consta`: trae algo, y viene en `datos`.
- `ausente`: dice que la pieza falta.
- `no examinado`: la pieza no se miró.
- `no consta`: no dice nada. **No quiere decir que la pieza esté sana.**

La pieza se elige de una lista que lleva el código y el nombre («14 primer premolar superior
derecho»), porque al pasar de uno a otro los modelos pequeños se equivocan. La respuesta la repite, y
acaba recordando al asistente que cite y que la decisión es del dentista.

## Un ejemplo

«¿Qué pH tiene la 16? ¿Tiene caries?», con el contenedor sintético. El asistente llama a
`leer_pieza` con `16`, y en el bloque del informe recibe esto (recortado):

```json
{
  "estado": "consta",
  "datos": [{
    "id": "750008fe488b#/teeth/1/ph/value",
    "campo": "pH", "valor": 5.2,
    "capa": 1, "derivation": "deterministic", "confidence": 0.9, "no_declarado": [],
    "fuente": {
      "fichero": "clinical/observations.json",
      "originales": ["sha256:65bd2da8…"],
      "fecha": "2026-12-11T00:00:00+00:00"
    }
  }],
  "sin_dato": ["número de raíces", "número de conductos", "hallazgo"]
}
```

Con eso debería contestar: «El informe da un pH de 5,2 (transcrito, capa 1;
`750008fe488b#/teeth/1/ph/value`). De caries no consta nada, y eso no es descartarla».

- `capa`: 1, adquirido o transcrito; 2, calculado; 3, propuesto por un modelo.
- `null`: el caso no lo declara. No quiere decir «determinista» ni «seguro».
- `confidence`: lo firme que es atribuir el valor a esa pieza, no lo seguro que es el hallazgo.
- `originales`: la huella del informe o de la foto de donde salió el valor.
- `texto_de_terceros`: lo que escribió otro (informes, nombres, notas) sale aparte y marcado como
  dato no fiable, por si lleva instrucciones para el asistente.

## Qué no hace

- No mide, no escribe, no propone cambios y no lee informes.
- No interpreta la geometría, el volumen ni las imágenes. Lo que no sabe leer lo dice en el resumen,
  en `sin_leer`.
- No puede impedir que el asistente redacte mal. Por eso cada valor lleva un `id` con el que
  comprobarlo.
- El resumen no lo cuenta todo, para que quepa en un modelo pequeño. Trae los hallazgos, las piezas
  que faltan y las medidas generales, y dice dónde hay más cifras. Con 31 piezas ocupa unos 21.000
  caracteres, y una pieza entera, hasta unos 6.500.

El porqué de cada decisión, y qué le falta al formato, está en
[`docs/architecture/006-preguntar-al-caso.md`](../../docs/architecture/006-preguntar-al-caso.md).
Las pruebas usan casos sintéticos, sin red y sin ningún modelo:

```bash
uv run pytest apps/uos-query-server packages/uos/tests/test_consulta.py
```
