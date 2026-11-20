# LLM-02 Generic Relations V3

V3 represents prepositions as relation objects, never as artificial nodes. A relation
has a literal `predicate` and ordered `arguments`, so it supports binary and multi-argument
expressions without mapping them to the destination ontology.

REC receives independently mappable clauses as scoreable preferences. A clause with a
validated generic relation is preserved in the REC 2.0 `unsupported_conditions` field,
including its original wording, intent, and requirement. It is not an ambiguity, is not
scored, and must be disclosed as unsupported; REC does not receive the complete graph.
The relation predicate, arguments, and evidence remain available in `result["generic_graph"]`.

Relations of the form `en <lugar>` where `<lugar>` resolves to an official region are
projected as REC `locations` filters instead of `unsupported_conditions`.

V1 remains the default interpretation graph unless the service is configured for V3.
