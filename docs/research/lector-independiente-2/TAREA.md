# Un lector de `.uos` escrito solo con la norma

UOS es un formato de contenedor para casos dentales. Queremos saber si su norma se basta sola: si alguien que no
ha visto nuestro código puede escribir con ella un lector que dé los mismos veredictos.

## Lo que puedes usar

Solo lo que hay en esta carpeta:

- `norma/norma.pdf`, y su fuente, `norma/norma.tex`. Con ellas va `norma/uos-fidelity-provenance-v1.md`, el documento de una
  extensión que la norma da por parte suya.
- `schemas/`, los esquemas que la norma publica.
- `casos/`, 20 contenedores de prueba. Unos son válidos, otros son válidos pero hay algo que avisar, y otros
  tienen un defecto. No se dice cuáles ni cuántos.

**No mires fuera de esta carpeta ni busques en internet**, aunque la norma nombre un repositorio, un visor o un
paquete de Python. Si lo haces, la prueba no vale. No lances subagentes.

## Lo que hay que escribir

Un programa en Go, en `lector/`, solo con la biblioteca estándar.

`lector validar CASO.uos` escribe un JSON:

```json
{"verdict": "valid | warning | error",
 "findings": [{"severity": "error | warning", "section": "sección de la norma", "message": "…", "path": "…"}],
 "distributable": true}
```

- `error`: la norma dice que ese contenedor no es válido.
- `warning`: es válido, y la norma manda avisar de algo que **no** pasa en cualquier contenedor corriente.
- `valid`: lo demás. Los avisos de rutina van en `findings` y no cambian el veredicto.

`lector leer CASO.uos` escribe un JSON con lo que se pueda leer de esto, y `null` en lo que el caso no traiga:

1. `centro_mm`: el centro de la gaussiana 680 de `scene/field.ply`, contando desde 0, en el marco canónico.
2. `gris_field` y `gris_field_fit`: el valor de gris del CBCT en ese punto, según `scene/field.ply` y según
   `derived/field_fit.ply`.
3. `color_diente_44`: el color de la pieza 44 en la capa de apariencia, en sRGB de 0 a 1.

## Lo que tienes que dejar

- `lector/`, el programa, y cómo se compila y se ejecuta en una línea.
- `resultados.json`: el resultado de `validar` y de `leer` en los 20 casos.
- `dudas.md`: **lo más útil**. Cada sitio en el que la norma no dice algo que te hizo falta, lo dice de dos formas
  o no se entiende; con su sección, qué decidiste y por qué. Si al ver un caso cambiaste de idea sobre lo que
  quería decir la norma, dilo también.

Escribe primero las reglas a partir de la norma y pasa los casos después. No ajustes una regla para que un caso
salga de una forma: no sabes de qué forma tiene que salir.
