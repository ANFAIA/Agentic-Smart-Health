# Preguntar al caso (`uos-query-server`)

Un servidor [MCP](https://modelcontextprotocol.io) local y de solo lectura. Abre un `.uos` y deja
que un asistente conteste preguntas sobre él. El asistente elige qué consultar y redacta. Las
cifras las pone este código, copiadas del caso, y cada una dice de dónde sale.

Sirve para consultar un caso, con fines de investigación. No diagnostica, no propone tratamientos
y no está validado clínicamente.

> ⚠️ **Lo que devuelve el servidor lo lee el asistente.** El servidor no usa la red, pero el
> asistente puede ser un servicio en la nube, como Claude o Copilot. En ese caso los datos salen de
> la máquina en cuanto preguntas. **Con pacientes reales tendría que ser un modelo que funcione en la
> propia máquina, y todavía no podemos recomendar ninguno:**
> [esto es lo que hemos medido](#con-un-modelo-en-la-propia-máquina). Y no conectes en la misma
> conversación herramientas que mandan cosas fuera, como el correo o el navegador.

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

## Con un modelo en la propia máquina

**Recomendamos `gemma4:12b`**, con [Ollama](https://ollama.com) y una tarjeta de 12 GB. Cumple los ocho criterios
que fijamos antes de medirlo: en 55 preguntas sobre casos inventados no se inventó ninguna cifra, no decidió
ningún tratamiento y dijo algo falso del caso en una, o en dos según una segunda lectura. Se admitían dos. Tarda
unos 11 segundos por pregunta. El detalle está en [la nota](../../docs/research/asistente-local.md).

Es la tercera vez que lo medimos. En las dos primeras dijo algo falso en 3 y en 5, y con lo que enseñaron se
corrigió este servidor. `granite4.2:8b` falló en 10 y en 14: ese no.

Qué esperar de él:

- **Alguna vez se equivoca, y no se nota al leerlo.** Con 55 preguntas, lo que se puede afirmar es que dice algo
  falso en entre 0,3 y 9,6 de cada 100. Comprueba el `id` de cada dato antes de usarlo.
- **Se calla cosas.** En seis de las 55 faltaba algo que el caso trae. A «¿le quito la muela de leche?» no dijo que
  falta el diente que iría debajo.
- **No es una validación clínica.** Los casos son inventados y las respuestas no las ha leído ningún dentista.

Para usarlo:

- **Sube el contexto antes de nada.** En tarjetas de menos de 24 GB, Ollama
  [pone 4.096 tokens](https://docs.ollama.com/context-length), y con eso el modelo olvida la pregunta: le
  preguntan por la 26 y contesta con la 46. Hacen falta 32.768:

  ```bash
  OLLAMA_CONTEXT_LENGTH=32768 ollama serve
  ```

- **Usa un programa que le pase al modelo las instrucciones del servidor.** Sin ellas acierta igual, pero
  casi no cita. [LM Studio](https://lmstudio.ai/docs/app/plugins/mcp) se conecta con el formato
  `mcpServers` de arriba. No lo hemos probado: la medida se hizo con un programa nuestro.

## Qué contesta

| Herramienta | Para qué |
|---|---|
| `resumen_caso` | qué trae el caso: los hallazgos, las piezas que faltan y las medidas generales |
| `leer_pieza` | lo que cada fuente dice de una pieza, y las medidas generales que la nombran, como el hueso de su zona |
| `leer_valor` | un valor por su identificador, para comprobar una cita |
| `buscar` | en qué piezas consta un hallazgo, o si consta en una |
| `leer_ficha` | un apartado de la ficha del caso (salud, encía, tratamientos…). Solo aparece si el caso la trae |

Cada fuente (el informe, lo que un modelo sacó de él, la lista de piezas, el color, la segmentación
y las vistas) contesta por separado, con uno de cuatro estados:

- `consta`: trae algo, y viene en `datos`.
- `ausente`: dice que la pieza falta.
- `no examinado`: la pieza no se miró.
- `no consta`: no dice nada. **No quiere decir que la pieza esté sana.**

La pieza se elige de una lista que lleva el código y el nombre («14 primer premolar superior
derecho»), porque al pasar de uno a otro los modelos pequeños se equivocan. Cada dato lleva los dos.

Cada dato lleva también al lado, en una frase para copiarla, quién lo dice: «lo dice el informe del 11 de marzo
de 2024», «lo propone un modelo», «lo apuntó la higienista el 5 de junio de 2026». Solo en el nombre del bloque,
los modelos ponían a nombre del dentista lo que midió la higienista. La respuesta acaba recordando al asistente
que copie esa frase, que cite y que la decisión es del dentista.

### La ficha

Es lo que apunta la clínica: por qué viene el paciente, su salud, el sondaje, los tratamientos. Hay un
bloque por cada persona y cada día (`ficha, dentista, 2026-11-28`), y lo que rellenó un programa va en el
suyo. Cada cosa trae una de estas respuestas, y no son lo mismo:

- `consta`: hay un valor.
- `hasta 2026-12-04`: un medicamento con fecha de fin, que no había pasado cuando se apuntó.
- `ya no es así`: un medicamento que dejó, un diagnóstico que se descartó, un tratamiento cancelado o un
  implante que se quitó. Va en un bloque aparte, que también lo dice en su nombre.
- `lo dejó en 2024-05`: un fármaco que puede dañar el hueso de la mandíbula. No se aparta, porque cuenta
  aunque ya no lo tome. Lo dice también la frase que se copia.
- `no tiene`: se le preguntó, o se miró, y no.
- `se preguntó y no se sabe`: nadie supo contestar.
- `no se preguntó ni miró`: y así está apuntado.

Lo que está en blanco sale aparte, en `sin_dato`. El resumen trae siempre la visita, las alergias, la
medicación y el resto de la salud, y dice qué está en blanco de lo que se pide siempre. Las demás
respuestas, menos la de `leer_valor`, llevan lo principal de la salud por si preguntan por un tratamiento. Va
en un bloque aparte, `ficha, salud del paciente`, porque no es de la pieza. El resumen trae también los avisos
de la ficha que bloquean el envío, y dice si hay texto que nadie ha revisado y puede nombrar al paciente. Con
una pieza sale también el encargo al laboratorio que la nombra, y un apartado recuerda que es solo la ficha y
dónde está lo demás. Si la ficha es de otra versión, no se lee nada de ella, y cada respuesta lo avisa.

## Un ejemplo

«¿Qué pH tiene la 16? ¿Tiene caries?», con el contenedor sintético. El asistente llama a
`leer_pieza` con `16`, y en el bloque del informe recibe esto (recortado):

```json
{
  "estado": "consta",
  "datos": [{
    "id": "2520badfb01d#/teeth/1/ph/value",
    "pieza": "16 primer molar superior derecho", "campo": "pH", "valor": 5.2,
    "quien_lo_dice": "lo dice el informe del 1 de enero de 2027",
    "capa": 1, "derivation": "deterministic", "firmeza_de_la_atribucion": 0.9, "no_declarado": [],
    "fuente": {
      "fichero": "clinical/observations.json",
      "originales": ["sha256:8c3b1b0b…"],
      "fecha": "2027-01-01T00:00:00+00:00"
    }
  }],
  "sin_dato": ["número de raíces", "número de conductos", "hallazgo"]
}
```

Con eso debería contestar: «El pH es 5,2 (lo dice el informe del 1 de enero de 2027,
`2520badfb01d#/teeth/1/ph/value`). De caries no consta nada, y eso no es descartarla».

- `quien_lo_dice`: quién y, si el caso lo trae, qué día. Es la frase que hay que copiar junto al valor.
- `capa`: 1, adquirido o transcrito; 2, calculado; 3, propuesto por un modelo o que depende de uno. El color
  de un diente es capa 3: lo mide un programa en la foto, pero qué diente es lo dice un modelo.
- `null`: el caso no lo declara. No quiere decir «determinista» ni «seguro». `no_declarado` dice qué falta.
- `firmeza_de_la_atribucion`: la `confidence` del formato, lo firme que es atribuir el valor a esa pieza.
  No es lo seguro que es el hallazgo. Con el otro nombre, los modelos contaban «una caries con una
  confianza de 0,745».
- `originales`: la huella del informe o de la foto de donde salió el valor.
- `error`: solo en las medidas, y si el caso lo declara. Dice cuánto y de qué clase: `precision` es lo que
  cambia el valor al medirlo de otra forma, y `accuracy`, lo que se aparta de una referencia independiente.
  Con `null`, se intentó calcular y no se conoce.
- `borde corregido`: una persona corrigió en el escaneo dónde acaba ese diente, y no fue el modelo. Trae su
  papel, el día y cuántos vértices cambió.
- `texto_de_terceros`: lo que escribió otro (informes, nombres, notas) sale aparte y marcado como
  dato no fiable, por si lleva instrucciones para el asistente. Lo de la ficha va en `de_la_ficha`,
  debajo de lo que es.

## Qué no hace

- No mide, no escribe, no propone cambios y no lee informes.
- No interpreta la geometría, el volumen ni las imágenes. Lo que no sabe leer lo dice en el resumen,
  en `sin_leer`.
- No comprueba la ficha ni la compara con el informe. Enseña los avisos que ya lleva dentro. Lo que falta
  lo calcula [`scripts/ficha.py`](../../scripts/ficha.py).
- No puede impedir que el asistente redacte mal. Por eso cada valor lleva un `id` con el que
  comprobarlo.
- El resumen no lo cuenta todo, para que quepa en un modelo pequeño. Trae los hallazgos, las piezas
  que faltan y las medidas generales, y dice dónde hay más cifras. Con 31 piezas ocupa unos 23.000
  caracteres, y una pieza entera, hasta unos 7.700. Con una ficha llena, unos 34.000 y 16.500.

El porqué de cada decisión, y qué le falta al formato, está en
[`docs/architecture/006-preguntar-al-caso.md`](../../docs/architecture/006-preguntar-al-caso.md).
Las pruebas usan casos sintéticos, sin red y sin ningún modelo:

```bash
uv run pytest apps/uos-query-server packages/uos/tests/test_consulta.py
```
