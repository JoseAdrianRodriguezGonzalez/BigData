# Corridas RAG-02

Cada ejecución de `../rag02_check.py` crea un archivo con timestamp y no
sobrescribe corridas anteriores. Las respuestas inválidas y errores de transporte
se guardan como `outcome: fail`; no se eliminan ni se convierten en aprobadas.

La primera corrida usa la fixture controlada `tests/fixtures/rag02_context_cases.json`.
Las corridas con evidencias ML reales requieren los artefactos de embeddings que
no están versionados en este repositorio.
