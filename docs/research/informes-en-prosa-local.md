# Leer informes en prosa con un modelo que no sale de la máquina

> **Estado (2026-12-28): en diseño.** Todavía no hay cifras que valgan como prueba.

## 1. El problema

Las reglas del `report-agent` leen casi todo lo que viene en tabla y menos de la mitad de lo que
viene en prosa. Sobre el corpus sintético en español:

| Informes | Lo que dicen y se lee | Valores falsos |
|---|---:|---:|
| En tabla (8) | 97,8 % | 0 |
| En prosa (7) | 43,5 % | 2 |

Un modelo de lenguaje lee prosa, pero un informe es el único dato donde el nombre del paciente puede
estar en cualquier frase. Por eso el modelo corre en la propia máquina.

## 2. La idea

**El modelo propone y el código decide.** Por cada hallazgo, el modelo copia la frase del informe que
lo dice y nombra las piezas. El código lo rechaza si la frase no está en el informe palabra por
palabra, si la frase no nombra esa pieza, o si el hallazgo no está en el vocabulario del contrato
(`ingestion_agents.lector_local`).

- **Lo que el informe solo sospecha no entra.** «Posible caries en el 37» va a revisión, porque el
  contrato no tiene dónde guardar la duda y quien lo leyera la tomaría por un hecho.
- **Las reglas leen también, y solo entra lo que lee el modelo.** Lo que leen los dos sigue siendo
  una transcripción (capa 1). Lo que solo lee el modelo es una inferencia (capa 3) y va a revisión.
  Lo que solo leen las reglas no entra: en «sin caries» leen una caries.
- **La frase se enseña y no se guarda.** Quien revisa ve cada valor con su frase en la terminal. En
  el caso solo queda la pieza, el hallazgo y el motivo, porque la frase puede llevar un nombre.
- **Un informe no puede dar órdenes.** La respuesta solo puede ser una ficha con esos campos, y cada
  línea se comprueba contra el texto.

La frase no protege de que el modelo entienda mal algo que sí está escrito. Eso es lo que hay que
medir.

## 3. Los datos

No hay informes en español con respuesta conocida. Se usan los de
[Bite2Text](dataset-bite2text.md): los escriben ortodoncistas mirando un escaneo o unas fotos, en
italiano, y nadie los escribió pensando en este programa. No traen anotado qué dicen de cada pieza,
así que se anota aquí (§4). Textos, anotaciones y lecturas se quedan fuera del repositorio.

El reparto es por paciente, según una huella de su nombre, y de cada paciente se toma un informe:

| Parte | Nombran una pieza junto a un hallazgo | Nombran piezas por otra cosa | No nombran ninguna | Para qué |
|---|---:|---:|---:|---|
| `diseno` | 40 | 14 | 6 | Elegir el modelo y las instrucciones. **No es prueba** |
| `prueba` | 110 | 35 | 15 | Una sola ejecución, con todo fijado |

De todos los informes, el 32 % es del primer grupo, el 26 % del segundo y el 42 % del tercero.

**En español.** Los mismos informes, traducidos por un modelo de lenguaje que no ve las anotaciones,
con la orden de conservar dudas, negaciones y descuidos. Se comprueba que los números de pieza son los
mismos. Lo que un informe dice de cada pieza no cambia al traducirlo, así que la anotación vale igual.

## 4. Cómo se anota

Se anota **lo que dice el texto**, no lo que tiene el paciente. Dos anotadores trabajan por separado
y sin ver ninguna lectura del modelo; donde no coinciden, decide un tercero con el texto delante. Son
modelos de lenguaje más capaces que el que se mide, no personas. Cada `[pieza, hallazgo]` va a una de
tres listas:

- **`afirmado`**: el informe lo da por hecho.
- **`dudoso`**: lo menciona con duda («posible», «parece», «quizá», «a valorar», «en observación»).
- **`no_puntua`**: dos personas razonables anotarían cosas distintas. No cuenta ni a favor ni en
  contra.

Qué es cada hallazgo:

| Hallazgo | Sí | No |
|---|---|---|
| `ausente` | Falta, extraída, perdida, agenesia | Sin erupcionar o incluida (`no_puntua` si dice que falta de la arcada) |
| `restauracion` | Empaste, obturación, reconstrucción, incrustación, corona, puente apoyado en la pieza, «cura conservadora» | Sellado de fisuras, blanqueamiento |
| `caries` | Lesión de caries actual | Pigmentación, desmineralización, caries ya tratada |
| `perdida_osea_periodontal` | Pérdida de hueso en esa pieza | Recesión, inflamación, sarro |
| `calculo_pulpar` | Calcificación dentro de la pulpa | Sarro |
| `aparato_ortodoncico` | Bracket, banda, botón, *attachment*, férula o retenedor pegado a esa pieza | Alineador o placa que se quita |

Reglas:

1. Solo piezas con su **número escrito**, o dentro de un tramo escrito («del 33 al 43» son seis).
2. Una pieza dicha con palabras («los cordales», «de lateral a lateral») va a `no_puntua`.
3. En un puente «entre 13 y 11», el 13 y el 11 llevan `restauracion`. Lo que se diga del 12 va a
   `no_puntua`.
4. Una negación no se anota.
5. Si una frase mezcla sellados y empastes sin decir cuál es de cada pieza, `no_puntua`.
