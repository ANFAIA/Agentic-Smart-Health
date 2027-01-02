# Dataset — CBCT-Report (informes de CBCT en prosa)

> **Estado (2027-01-02):** descargado de GitHub, fuera del repositorio. Se usa solo para medir el
> lector de informes en prosa ([`informes-en-prosa-local.md`](informes-en-prosa-local.md)).
>
> **Sin licencia escrita.** Mientras sus autores no digan otra cosa, no se publica nada suyo: ni
> textos, ni etiquetas, ni pesos ajustados con ellos.

## 1. Identidad

- **Nombre:** CBCT-Report, del AImageLab (Universidad de Módena y Reggio Emilia).
- **Fuente:** <https://github.com/AImageLab-zip/CBCT-Report>, commit `e809ec3`.
- **Artículo:** *Ontology-Grounded Structured Prediction for Dental CBCT Reporting*, MICCAI 2026.
- **Contenido:** 893 informes en italiano de 529 pacientes, escritos sin plantilla por dos
  radiólogos y seis cirujanos maxilofaciales. Los CBCT son los de ToothFairy3 y no están ahí.
- **Etiquetas:** por paciente, qué hallazgo tiene cada pieza. Las escribió GPT-5.2 y las revisaron
  clínicos. El artículo no dice cuántas corrigieron.

## 2. Licencia

El repositorio no trae ninguna. Los CBCT de los que parte son CC BY-NC-SA 4.0. Aquí se leen los
textos para medir y se publican solo cifras agregadas.

## 3. Cómo se usa

- **Los textos**, para el lector: los 168 pacientes con un solo informe se gastaron en diseñarlo (32)
  y en la primera prueba (136). De los 361 que tienen dos o tres, 136 se gastaron en la segunda, con un
  informe de cada uno. Quedan 225 pacientes sin usar.
- **Las etiquetas no se usan como verdad**, porque no responden a la misma pregunta: dan por hecho lo
  que el informe duda («verosimile»), marcan como ausentes piezas que el texto no nombra y ponen
  prótesis en todo el tramo de un puente. Se anota de nuevo con las reglas de la nota.
- Copia local: `~/anfaia/research_notes/informes-en-prosa-local/muestras/cbct_report/repo`. Los
  textos repartidos, sus traducciones, la anotación y las lecturas, en
  `data/processed/benchmark-informes/`, que git ignora.
