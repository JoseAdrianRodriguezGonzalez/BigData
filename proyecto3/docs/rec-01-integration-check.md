# Integración local de REC-01 en LLM-02

## Alcance

Se resolvió el único conflicto del merge, en `.gitignore`, conservando las
reglas de LLM-02 y agregando `*.cache` de REC-01. Se eliminó la entrada repetida
de `__pycache__/`. Los archivos de recomendación y sus pruebas se incorporaron
sin modificaciones respecto de `origin/REC-01`.

Esta integración permite utilizar el contrato y `validate_preferences` reales
de Marco. No implementa #175 ni demuestra todavía el intercambio completo
LLM → normalizador → REC.

## Verificación ejecutada

```bash
python3 -m pytest tests/unit/test_rec_preferences.py tests/unit/test_recommendation_engine.py tests/unit/test_interpretation_prompt.py -q
```

Resultado: **31 aprobadas y 3 fallidas**. Las 22 pruebas de segmentación están
incluidas entre las aprobadas. Los tres fallos corresponden a pruebas recibidas
de REC; no se modificaron expectativas ni código para convertirlos en aciertos.

| Prueba fallida | Observación |
|---|---|
| `test_unknown_feature_stays_unresolved_without_guessing` | Espera que `playas` sea el último elemento de `unresolved`, pero el último es `chidas`. Hay que revisar la expectativa de orden frente al comportamiento del validador. |
| `test_initial_fact_template_has_no_unverified_tourist_claims` | Espera 10 destinos y hechos vacíos; el catálogo entregado contiene 40 destinos con hechos candidatos pendientes de revisión, según el README. Falla primero en el conteo. |
| `test_selector_limits_lists_and_keeps_top_bottom_disjoint` | Prepara ocho destinos y exige cinco en cada lista sin solapamiento. El selector devuelve cinco en Top y tres en Bottom. Diez destinos distintos no pueden obtenerse de ocho. |

Se comprobó que no existen diferencias respecto de la rama entrante en
`backend/recommendation/` ni en los dos archivos de pruebas de REC. Esto
identifica inconsistencias presentes en lo recibido, no certifica que todo el
motor sea correcto. Los fallos quedan pendientes de revisión con su responsable.

No se realizaron publicaciones en GitHub ni cambios en ramas ajenas.
