# Harness / Loop / Graph: baseline vs. experimental

- Rama: `exp/harness-loop-graph-eval`, creada desde `master` en `3fa21d9` (v0.2.0). El repo no tiene `main`.
- Fecha de la corrida: 27/12/2026. Python 3.14.11, Linux.
- Reproducir: `python -m benchmarks.verify_harness_loop_graph --mode deterministic`

## 1. Conclusión

**Recomendación: `Incorporar parcial`.** Conviene sumar el versionado con invalidación por rama (`artifacts.py`). El verificador (`verifier.py`) conviene dejarlo en la rama hasta resolver L3 y L4 y probarlo con borradores reales.

- En la suite requerida, el experimental no aprobó ningún artefacto inválido (0/12). El core actual aprueba todos porque no tiene paso de aprobación.
- Esa comparación exagera la mejora. Un chequeo corto escrito con la API actual ya frena 6 de los 12. **El aporte propio de los módulos nuevos son los otros 6.**
- La tasa de reutilización de ramas **no mejora** frente a ese chequeo: 6/6 en ambos. Lo que mejora es la seguridad: el chequeo reutilizó 1 de 3 ramas vencidas y el experimental ninguna.
- En los 5 casos límite el experimental **falla los 5**.

## 2. Cambios

No se modificó ningún archivo existente ni se agregaron dependencias. Los módulos nuevos no se exportan desde `memgraphrag_core/__init__.py`.

| Archivo nuevo | Líneas | LOC no vacías | Contenido |
| --- | ---: | ---: | --- |
| `memgraphrag_core/domain/artifacts.py` | 218 | 176 | Huellas, `ArtifactDependency`, `ArtifactVersion`, `check_artifact_freshness`, `invalidate_affected`, `refresh_branches` |
| `memgraphrag_core/domain/verifier.py` | 490 | 433 | `ArtifactVerifier.verify` y `approve`, `VerificationVerdict`, `Defect` |
| `tests/unit/test_artifact_verifier.py` | 422 | 335 | 26 tests |
| `tests/test_verify_harness_loop_graph.py` | 48 | 39 | 3 tests que fijan las métricas deterministas |
| `benchmarks/verify_harness_loop_graph.py` | 728 | 620 | Este benchmark |

```text
ArtifactDraft (claims por rama, attributes)
      |
      v
ArtifactVerifier.verify(as_of) ---- lee ----> GlobalMemoryState (M_fac, M_pas)
      |  VerificationVerdict + input_versions          ^
      v                                                |
ArtifactVerifier.approve(as_of)                        |
      compara versiones y vuelve a verificar           |
                                                       |
ArtifactVersion -- check_artifact_freshness(as_of) ----+
      -> reused_branches / invalidated_branches
```

Decisiones de diseño:

- Nada muta `GlobalMemoryState`, así que no hay que sincronizar el grafo ni los vectores.
- `MemoryGuidedRetriever` no cambió. El verificador es un paso aparte que llama el integrador.
- Un veredicto es `blocked` cuando el grafo no tiene respuesta: una afirmación requerida sin evidencia o una contradicción activa. Es `repair` cuando alcanza con corregir el artefacto o refrescar un dato.
- Se agregaron dos códigos a los seis pedidos: `INSUFFICIENT_EVIDENCE` y `UNRESOLVED_CONTRADICTION`.

## 3. Resultados

Hay tres motores, porque comparar solo contra un core que aprueba todo no dice cuánto aporta el código nuevo:

- **Baseline:** el core tal cual, sin paso de aprobación. Ante cualquier cambio se recalcula todo.
- **Baseline + primitivas:** chequeo con `get_fact`, `is_suppressed`, `expand_fact_evidence` y `get_raw_passage`, repetido al aprobar.
- **Experimental:** versionado, invalidación incremental y verificador.

`(ERROR)` indica que el motor aprobó algo inválido o rechazó algo válido. `Unsafe Reuse` es la proporción de ramas vencidas que se reutilizaron.

### Suite requerida (casos 1 a 6)

| Metrica | Baseline | Baseline + primitivas | Experimental |
| --- | ---: | ---: | ---: |
| False Acceptance Rate (%) ↓ | 100.0 (12/12) | 50.0 (6/12) | 0.0 (0/12) |
| False Rejection Rate (%) ↓ | 0.0 (0/4) | 0.0 (0/4) | 0.0 (0/4) |
| Stale Verification Catch Rate (%) ↑ | 0.0 (0/4) | 50.0 (2/4) | 100.0 (4/4) |
| Branch Reuse Rate (%) ↑ | 0.0 (0/6) | 100.0 (6/6) | 100.0 (6/6) |
| Unsafe Reuse Rate (%) ↓ | 0.0 (0/3) | 33.3 (1/3) | 0.0 (0/3) |
| Actionable Defect Precision (%) ↑ | n/a | n/a | 100.0 (17/17) |
| Defect Recall (%) ↑ | 0.0 (0/17) | 0.0 (0/17) | 100.0 (17/17) |
| Overhead de latencia (ms, 10 hechos) ↓ | 0 | 0.005 | 0.196 |
| Complejidad (archivos / LOC no vacias) ↓ | 0 / 0 | 0 / 0 en el core | 2 / 609 + 3 / 994 test y bench |

### Casos limite (L1 a L5)

| Metrica | Baseline | Baseline + primitivas | Experimental |
| --- | ---: | ---: | ---: |
| False Acceptance Rate (%) ↓ | 100.0 (4/4) | 100.0 (4/4) | 100.0 (4/4) |
| False Rejection Rate (%) ↓ | 0.0 (0/1) | 0.0 (0/1) | 100.0 (1/1) |
| Stale Verification Catch Rate (%) ↑ | n/a | n/a | n/a |
| Branch Reuse Rate (%) ↑ | 0.0 (0/3) | 100.0 (3/3) | 66.7 (2/3) |
| Unsafe Reuse Rate (%) ↓ | n/a | n/a | n/a |
| Actionable Defect Precision (%) ↑ | n/a | n/a | 0.0 (0/1) |
| Defect Recall (%) ↑ | 0.0 (0/4) | 0.0 (0/4) | 0.0 (0/4) |

### Veredicto por caso

| Caso | Esperado | Baseline | Baseline + primitivas | Experimental |
| --- | ---: | ---: | ---: | ---: |
| 1a itinerario valido | accepted | accepted | accepted | accepted |
| 1b cita solo M_pas | accepted | accepted | accepted | accepted |
| 1c cambio ajeno tras el chequeo | accepted | accepted | accepted | accepted |
| 1d rechazo de Miami ya vencido | accepted | accepted | accepted | accepted |
| 2a hecho inventado | blocked | accepted (ERROR) | rejected | blocked |
| 2b pasaje inexistente | repair | accepted (ERROR) | rejected | repair |
| 2c afirmacion opcional sin cita | repair | accepted (ERROR) | rejected | repair |
| 3a tarifas contradictorias | blocked | accepted (ERROR) | accepted (ERROR) | blocked |
| 3b hecho sin pasaje en M_pas | blocked | accepted (ERROR) | rejected | blocked |
| 4 vence la tarifa (TTL) | repair | accepted (ERROR) | rejected | repair |
| 5a insumo invalidado tras el chequeo | repair | accepted (ERROR) | rejected | repair |
| 5b pasaje corregido tras el chequeo | repair | accepted (ERROR) | accepted (ERROR) | repair |
| 5c borrador editado tras el chequeo | repair | accepted (ERROR) | accepted (ERROR) | repair |
| 6a escala rechazada (Miami) | repair | accepted (ERROR) | accepted (ERROR) | repair |
| 6b reintento de hotel con HTTP 409 | repair | accepted (ERROR) | accepted (ERROR) | repair |
| 6c total sobre el presupuesto | repair | accepted (ERROR) | accepted (ERROR) | repair |
| L1 alias de la opcion rechazada (MIA) | repair | accepted (ERROR) | accepted (ERROR) | accepted (ERROR) |
| L2 pasaje real que no dice eso | repair | accepted (ERROR) | accepted (ERROR) | accepted (ERROR) |
| L3 contradiccion en relacion no declarada | blocked | accepted (ERROR) | accepted (ERROR) | accepted (ERROR) |
| L4 presupuesto sin regla en metadata | repair | accepted (ERROR) | accepted (ERROR) | accepted (ERROR) |
| L5 evidencia extra que confirma el hotel | accepted | accepted | accepted | repair (ERROR) |

### Ramas reutilizadas

| Cambio | Baseline | Baseline + primitivas | Experimental |
| --- | ---: | ---: | ---: |
| vence la tarifa (TTL) | - | constraints, hotel | constraints, hotel |
| hotel invalidado | - | constraints, flights | constraints, flights |
| pasaje de tarifa corregido | - | constraints, flights, hotel | constraints, hotel |
| evidencia extra del hotel | - | constraints, flights, hotel | constraints, flights |

### Latencia (mediana, ms)

| Hechos en M_fac | retrieve() | Primitivas | Experimental |
| --- | ---: | ---: | ---: |
| 10 | 1.765 | 0.005 | 0.196 |
| 1010 | 85.085 | 0.006 | 2.773 |
| 5010 | 451.438 | 0.005 | 13.593 |

En tres corridas seguidas las métricas fueron idénticas. Solo varió la latencia.

### Regresiones

| Chequeo | Antes | Después |
| --- | --- | --- |
| `pytest` | 62 passed (1,57 a 2,13 s) | 91 passed (1,61 a 1,94 s) |
| `verify_memory_tax`, MemGraphRAGCore | recall 100.0, violaciones 0.0, 83 tokens | idéntico |
| `ruff check` (defaults) | 433 avisos | 433 avisos, 0 en archivos nuevos |
| `mypy --strict memgraphrag_core` | 14 errores | 14 errores, 0 en archivos nuevos |

`ruff` y `mypy` no están configurados en `pyproject.toml` y ya fallaban antes. No se tocó esa deuda. La regla del repo pide correrlos sobre `src/`, que no existe.

También se rompieron a propósito 16 líneas de los módulos nuevos, de a una. La primera pasada detectó 14. Se agregaron dos tests y la segunda detectó las 16.

## 4. Análisis

### Qué aporta frente al chequeo simple

| Caso | Mecanismo que lo resuelve |
| --- | --- |
| 5b pasaje corregido, 5c borrador editado | Versionado |
| 3a tarifas contradictorias | Verificador, con la relación declarada de valor único |
| 6a Miami, 6b hotel con HTTP 409, 6c presupuesto | Verificador, contra restricciones y fallos activos |

### Qué no resuelve

- **L1, alias.** `MIA` no coincide con `Miami`. La comparación es exacta, salvo mayúsculas y espacios.
- **L2, cita que no respalda.** El verificador comprueba que el pasaje exista y esté vigente, no que diga lo que afirma el texto. Un `accepted` no significa que el contenido sea verdadero. Por lo mismo, en 5c se detecta que el borrador cambió, pero una nueva verificación aceptaría el precio falso.
- **L3, contradicción no declarada.** `Fact` no indica qué relaciones admiten un solo valor. Hay que pasarlas en `single_valued_relations` o informar el conflicto.
- **L4, restricción sin regla.** Un `HARD_CONSTRAINT` solo se evalúa si `metadata` trae `attribute`, `operator` y `value`. **La ingesta actual no escribe esos campos**, así que con datos reales el control de presupuesto no actúa. El veredicto lo informa en `unchecked_constraints`, pero igual acepta.
- **L5, rechazo de más.** Sumar un pasaje que confirma un hecho cambia su versión y obliga a revalidar esa rama. Es un error conservador, pero en corpus con reingesta frecuente puede bajar bastante la reutilización.

### Costo

- **Latencia:** 0,196 ms con 10 hechos y 13,593 ms con 5010. Crece con la cantidad de hechos y equivale a un 3 % de `retrieve()` en 1010 y 5010 hechos, y a un 11 % en 10.
- **Código:** 609 LOC de producción. El paquete tenía 3251 líneas contando las vacías; los módulos nuevos suman 708 (+22 %).
- **Mantenimiento:** la huella incluye todos los campos de `Fact`. Agregar un campo al modelo cambia las versiones guardadas y obliga a revalidar todo una vez.
- **Integración:** el productor del borrador tiene que entregar afirmaciones estructuradas, con citas, `uses` y `attributes`. Hoy nada en el repo las genera.

### Límites de esta evaluación

- Son 21 casos escritos por el mismo autor del verificador. El 0 % y el 100 % de la suite requerida muestran que cumple la especificación, no cómo rinde con borradores reales.
- `Actionable Defect Precision` compara código, destino y operación contra una anotación manual. No se aplicaron las reparaciones ni se midió si el artefacto termina aceptado.
- No se midió con un LLM ni con hechos extraídos automáticamente.

## 5. Recomendación: `Incorporar parcial`

1. **Incorporar `artifacts.py`.** Es chico, no depende del verificador y evita reutilizar ramas cuyo contenido cambió sin vencer ni invalidarse.
2. **Dejar `verifier.py` en la rama** hasta cumplir estas condiciones:
   - La ingesta escribe la regla de los `HARD_CONSTRAINT`, o `unchecked_constraints` impide aceptar (L4).
   - `Schema` declara qué relaciones son de valor único (L3).
   - Se mide con borradores generados por un agente real y anotados por otra persona.
3. **No presentarlo como control de veracidad.** L2 necesita una revisión semántica aparte.

Si no hay un consumidor previsto que guarde artefactos derivados, lo razonable es no incorporar nada todavía: el beneficio depende de que alguien los registre.
