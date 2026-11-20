# LLM-02 Generic Relations V3

V3 represents prepositions as relation objects, never as artificial nodes. A relation
has a literal `predicate` and ordered `arguments`, so it supports binary and multi-argument
expressions without mapping them to the destination ontology.

REC-01 only receives independently mappable clauses. A clause with a generic relation is
preserved in `generic_graph` and disclosed as unresolved until a downstream component can
evaluate that relation. V1 remains the active REC baseline and is not changed by V3.
