# ADR 006 — Preguntar al caso

| | |
|---|---|
| **Estado** | **Propuesto** |
| **Fecha** | 2026-12-28 |
| **Ámbito** | Consultar un `.uos` desde un asistente: quién pone las cifras y cómo se sabe de dónde salen |
| **Código** | [`uos.consulta`](../../packages/uos/src/uos/consulta.py), qué consta · [`uos-query-server`](../../apps/uos-query-server/README.md), el protocolo MCP |

## 1. El problema

Un asistente entiende la pregunta y redacta bien, pero a veces escribe cifras que no están en
ninguna parte. Quien lee no distingue la copiada de la inventada. Y el silencio también engaña: que
un informe no nombre una caries no quiere decir que no la haya.

## 2. Qué se decide

**El modelo elige qué consultar y redacta. El código pone las cifras y dice de dónde salen.**

- **Un solo sitio añade valores.** `Caso._anota` no recibe el valor: recibe el fichero y la ruta, y
  lo copia de ahí. Las consultas solo filtran esa lista. Una prueba hace todas las preguntas
  posibles a un caso sintético y sigue cada cifra hasta el contenedor con un lector aparte.
- **Lo que el caso no declara sale `null`** y se nombra en `no_declarado`. No se rellena.
- **Hay cuatro respuestas, no dos.** `no consta` es la de por defecto. `ausente` y `no examinado`
  solo salen si el caso lo declara:

  | Estado | Cuándo |
  |---|---|
  | `consta` | la fuente trae el valor |
  | `ausente` | el informe da la pieza por ausente, o lo dice la lista de piezas |
  | `no examinado` | lo dice la lista de piezas; o el caso declara una sola arcada, las etiquetas lo confirman y la pieza es de la otra |
  | `no consta` | todo lo demás |

- **Cada fuente contesta en su bloque.** Lo que propuso un modelo no se junta con lo transcrito. La
  lista de piezas tiene el suyo: la dio una persona o un informe, aunque viaje con la segmentación.
  Por eso sale sin capa. Con la del fichero, que es 3, los asistentes contaban que una pieza falta
  «según un modelo».
- **La pieza se copia de una lista, con su código y su nombre.** Un modelo pequeño, al pasar «segundo
  molar superior derecho» a código FDI, consultaba otra pieza en 8 de 32 casos, y quien lee no lo
  nota. Explicarle los códigos no lo arregló, y admitir solo las palabras, tampoco: seguía
  traduciendo. Si el código y el nombre que da no son de la misma pieza, la herramienta lo rechaza. En
  la respuesta van también los dos: con solo el código, un modelo le puso a la 16 el nombre de la 26.
- **Lo que no puede faltar va en la respuesta.** El protocolo no obliga a que el programa le pase al
  modelo las instrucciones del servidor. Por eso cada respuesta acaba pidiéndole que cite y que no
  decida.
- **Cada campo se llama por lo que es.** Con los nombres del formato, los modelos contaron un `ph` como
  milímetros de pulpa, `occlusion` como la mordida del paciente y `confidence` como lo segura que es
  una caries. Un aviso al lado no lo arregló, y el nombre sí: en ocho preguntas, `gemma4` lo contó mal en
  tres con `confidence` y en ninguna con `firmeza_de_la_atribucion`.
- **El texto que escribió otro va aparte.** Junto a un valor solo salen cifras, fechas, huellas y
  palabras de una lista cerrada. Lo demás va a `texto_de_terceros`, marcado como dato no fiable.
- **Si no se entiende, no se abre.** Se rechaza el contenedor inválido, el que exige una extensión
  desconocida y el que trae otra versión de la capa clínica: abrir este último contestaría «no
  consta» a cosas que sí constan. El que puede identificar al paciente se abre solo si lo pide
  quien arranca el servidor.
- **Un proceso, un caso, por `stdio`.** La ruta se da al arrancar y ninguna herramienta acepta otra.
  Sin red y sin escribir en disco. Es lo que limita el daño si un informe trae órdenes y el
  asistente les hace caso: aquí no hay nada que enviar ni que cambiar.

## 3. El identificador se deriva

El formato no identifica cada valor. Aquí se forma con los 12 primeros caracteres del sha256 del fichero
y la ruta dentro de su JSON ([RFC 6901](https://www.rfc-editor.org/rfc/rfc6901)):

```
750008fe488b#/teeth/1/ph/value
```

Sale igual en cualquier máquina y se comprueba abriendo el ZIP. Tiene un límite serio: **cambia en
cuanto cambia un byte del fichero**, aunque el valor sea el mismo. Una cita vale para esa versión
del caso y no para la siguiente. Con la versión nueva, `leer_valor` contesta que no consta, y no
otro valor.

## 4. Qué debería añadir el formato

Para después de la 0.4. Aquí no se ha tocado nada.

1. **Un identificador por valor**, puesto al escribirlo y conservado en las versiones siguientes.
   Es lo que haría falta para seguir un valor entre visitas o citarlo desde fuera.
2. **La huella de los sidecars y de `views.json`.** El manifiesto no la lleva. Comprobado: si se
   quita una pieza de la segmentación o una vista, el contenedor sigue siendo válido. Aquí se avisa
   con `huella_declarada: false`.
3. **«No examinada» en la capa clínica.** Solo lo dice la lista de piezas, que viaja con la
   segmentación y es opcional.
4. **Contar en la especificación lo que ya escribe el exportador** en el sidecar de la segmentación:
   qué piezas hay (`labels.present`), el recorte de cada una y la lista de piezas (`dentition`). Sin
   lo primero no se puede decir si una pieza se encontró.
5. **`confidence` y `derivation` en cada pieza segmentada**, y otro nombre para `confidence`: se lee
   como lo seguro que es el hallazgo, y es lo firme que es atribuirlo a esa pieza.
6. **Una marca para el texto que escribió otro.** Aquí se trata así todo lo que no es de una lista
   cerrada.

## 5. Lo que esto no resuelve

- **El asistente puede redactar mal lo que recibe bien.** Las pruebas automáticas llegan hasta el
  protocolo y no usan ningún modelo. Aparte se midieron dos modelos locales
  ([la nota](../research/asistente-local.md)), y ninguno cumple lo que se pidió para recomendarlo: el
  mejor, `gemma4:12b`, dijo algo falso en 3 de 55 respuestas. Y con poco contexto contesta sobre otra
  pieza, cosa que el servidor no puede ver ni impedir.
- **No lee la ficha del caso** ([ADR 007](007-ficha-completa.md)), donde van las alergias y la
  medicación. Si el caso la lleva, cada respuesta lo dice y pide que no se conteste «no consta» a eso.
- **Marcar un texto como no fiable ayuda, pero no garantiza** que el modelo no le haga caso.
- **Los datos salen de la máquina si el asistente está en la nube.** Se avisa en el README; el
  servidor no puede saberlo ni impedirlo.
- **No es una validación clínica.** Dice lo que hay en el caso, no si es correcto.
