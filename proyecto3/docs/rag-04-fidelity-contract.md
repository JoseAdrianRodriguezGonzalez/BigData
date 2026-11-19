# RAG-04 Fidelity Contract

RAG-04 audits an explanation against the exact RAG-01 destination context used to
generate it. Every claim has an immutable human annotation with one verdict:
`supported`, `unsupported`, `contradicted`, or `unverifiable`.

The auditor verifies mechanically that cited evidence exists, belongs to the cited
preference, and agrees with the claim polarity. Semantic issues such as invented
attributes and excessive generalizations are captured by the annotated verdicts,
not by an opaque LLM judge. Reports are separated into Top and Bottom metrics.

The baseline fixture deliberately includes one invented attribute and one claim
contradicted by a negated source. Prompt or context changes are only made after a
repeated error category appears in a representative real RAG-03 evaluation.
