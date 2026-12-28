# La mordida: resalte y solapamiento en milímetros

> **Estado: en diseño.** Todavía no se ha medido nada sobre casos sin mirar.

Con las dos arcadas de un paciente escaneadas en mordida se miden dos cosas en milímetros:

- **Resalte** (overjet): cuánto sobresalen hacia delante los incisivos de arriba respecto a los
  de abajo.
- **Solapamiento** (overbite): cuánto los tapan en vertical.

El código es `analysis_agents.mordida`. [`scripts/mordida.py`](../../scripts/mordida.py) lo pasa
por un caso y [`scripts/benchmark_mordida.py`](../../scripts/benchmark_mordida.py) lo compara con
lo que escribieron los clínicos de [Bite2Text](dataset-bite2text.md).
