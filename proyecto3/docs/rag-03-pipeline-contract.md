# RAG-03 Pipeline Contract

`RagPipeline.run(recommendation, ml_response)` receives the official REC response and
the ML-03 response already retrieved for the same query. It does not perform another
semantic search. It builds RAG-01 context, limits it, and produces one RAG-02
explanation for every REC Top/Bottom destination.

The output preserves `destination_id`, `ranking`, and `rank`. A generation failure is
isolated as `context_status=\"generation_failed\"`; it never exposes provider details or
removes successful destinations. Invalid input contracts return `status=\"invalid\"` and
no destinations.
