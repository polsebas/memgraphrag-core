# Security Policy & Architectural Invariants — `memgraphrag-core`

`memgraphrag-core` es una librería *in-process* de memoria estructurada en tres capas (`M_ont`, `M_fac`, `M_pas`) con recuperación híbrida guiada por Personalized PageRank (`LayeredPPRCalculator` + `HybridReranker`).

## 1. Fronteras y Garantías de Seguridad

1. **Sin red ni manejo de credenciales en el núcleo:**
   - El dominio (`memgraphrag_core.domain`), el motor PPR (`memgraphrag_core.retrieval`) y los almacenes embebidos (`NetworkXGraphStore`, `InMemoryVectorStore`) operan 100 % en memoria sin abrir sockets ni leer variables de entorno.
   - Cualquier credencial necesaria para proveedores LLM en `ingestion` o `indexing` es inyectada por el caller y nunca se persiste dentro de `Passage.metadata` ni `Fact.metadata`.

2. **Sanitización previa a `M_pas` y `M_fac`:**
   - El caller es responsable de ejecutar redacción de secretos/PII y truncado (`Redact → Truncate → Persist`) antes de construir `Passage` o `Fact`. Los adaptadores dentro de este repositorio no deben registrar textos crudos en logs de nivel `INFO`/`WARNING`/`ERROR`.

3. **Integridad Temporal y de Restricciones (`TTL` y `FactCategory`):**
   - `Fact.is_expired(as_of)` y `Fact.is_suppressed(as_of)` deben respetarse en toda ruta de consulta (`W_EXPIRED = 0` en el subgrafo de consulta). Un hecho vencido o invalidado (`is_invalidated=True`) nunca puede aparecer en `RetrievalResult.facts`.
   - Los hechos marcados como `FactCategory.HARD_CONSTRAINT` y `FactCategory.REJECTED_OPTION` mantienen el refuerzo `ALPHA_CONSTRAINT` para evitar que restricciones críticas sean desplazadas por similitud léxica superficial.

4. **Superficie mínima de dependencias:**
   - El núcleo obligatorio depende exclusivamente de `pydantic`, `networkx`, `numpy` y `agno`. Integraciones pesadas (`chromadb`, `onnxruntime`, clientes de grafos externos) permanecen aisladas en extras opcionales (`[project.optional-dependencies]`) y adaptadores de `infrastructure/`.

## 2. Reporte de Vulnerabilidades

Para reportar fallos de seguridad o fugas de datos en adaptadores, contactá directamente al mantenedor del repositorio antes de divulgar detalles públicamente.
