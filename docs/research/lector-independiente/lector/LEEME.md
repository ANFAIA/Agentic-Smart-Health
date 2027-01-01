# Lector de `.uos`

Escrito solo con la norma 0.4 y los esquemas que publica. Go, sin nada fuera de la biblioteca estándar.

```sh
cd lector && go build -o lector . && ./lector validar ../casos/c01.uos
```

- `lector validar CASO.uos`: el veredicto, los hallazgos y si se puede distribuir.
- `lector leer CASO.uos`: el centro de la gaussiana 1957, su gris según las dos capas y el color del diente 11.
- `lector todos CARPETA`: las dos cosas para cada `.uos`. Así se hizo `resultados.json`: `./lector todos ../casos > ../resultados.json`.

Cada hallazgo lleva en `message` el código que pide §13.3 (`UOS-E-017b`) y en `section`, la fila de la tabla y el
apartado que pone la regla. Los que empiezan por «sin comprobación en §13.3» son cosas que la norma pide y que su
tabla no comprueba: se dicen y no cambian el veredicto.

`leer` añade `verdict` y, si hay algo que decir, `notas`: un caso que no es válido no se puede presentar como si lo fuera (§1.4).

`go test .` prueba las reglas con contenedores que se construyen a partir del manifiesto del apéndice C. No usa los casos.
Las tablas de la ficha dental (`tablas/*.tsv`) salen del apéndice D con `tablas/extrae.py`.
