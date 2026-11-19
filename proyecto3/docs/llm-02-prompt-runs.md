# #174 — Inventario completo de corridas

Generado con `python3 experiments/llm02_report.py`. No filtra fallos ni selecciona la mejor repetición.

Los ejemplos no miden generalización. Las expectativas son juicios de referencia propuestos, no evaluación externa.

## 20261112T182120.881239Z-baseline

- Grupo: `development`; schema: `False`; legacy: `True`.
- Resultado: **5/18**; fallos: **13**; solicitudes previstas: 18.
- Prompt SHA-256: `0dfb729757f0c212c5dfe78ae81f1b52c9989b14b8bacc2d5f4798b9c5c188fa`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 10, 'duplicates': 4, 'extraction': 10, 'literalness': 3, 'unsupported': 5}`.
- Mediana de duración: 0.540 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182120.881239Z-baseline/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| d01 | 1 | PASS |  |
| d02 | 1 | PASS |  |
| d03 | 1 | FAIL | literalness: busca: fragmento no literal 'playa tranquila'; extraction: busca: falta 'Playa' |
| d04 | 1 | FAIL | classification: evita: inesperado 'Bacalar'; extraction: excluye_destinos: falta 'Bacalar' |
| d05 | 1 | FAIL | extraction: busca: falta 'clima frío'; classification: no_resueltas: inesperado 'clima frío'; unsupported: El prompt inicial no representa señales vinculadas |
| d06 | 1 | PASS |  |
| d07 | 1 | FAIL | extraction: busca: falta 'montañas'; extraction: evita: falta 'No quiero playas'; classification: ubicaciones: inesperado 'montañas' |
| d08 | 1 | FAIL | duplicates: Fragmento duplicado: 'chido'; classification: busca: inesperado 'chido' |
| d09 | 1 | FAIL | extraction: no_resueltas: falta 'No sé si playa o bosque' |
| d10 | 1 | FAIL | duplicates: Fragmento duplicado: 'bosque'; duplicates: Fragmento duplicado: 'bosque'; extraction: evita: falta 'no quiero bosque'; classification: no_resueltas: inesperado 'bosque' |
| d11 | 1 | FAIL | literalness: busca: fragmento no literal 'tranculidad'; extraction: busca: falta 'tranquilidad'; classification: busca: inesperado 'tranculidad'; classification: evita: inesperado 'Tequila'; extraction: excluye_destinos: falta 'Tequila' |
| d12 | 1 | FAIL | extraction: busca: falta 'museos'; classification: no_resueltas: inesperado 'museos'; unsupported: El prompt inicial no representa señales vinculadas |
| d13 | 1 | FAIL | duplicates: Fragmento duplicado: 'multitudes'; extraction: evita: falta 'evitar multitudes'; classification: no_resueltas: inesperado 'multitudes'; unsupported: El prompt inicial no representa señales vinculadas |
| d14 | 1 | PASS |  |
| d15 | 1 | PASS |  |
| d16 | 1 | FAIL | literalness: busca: fragmento no literal 'playa'; extraction: busca: falta 'PLAYA'; classification: busca: inesperado 'playa' |
| d17 | 1 | FAIL | unsupported: El prompt inicial no representa señales vinculadas |
| d18 | 1 | FAIL | duplicates: Fragmento duplicado: 'museos'; classification: no_resueltas: inesperado 'museos'; unsupported: El prompt inicial no representa señales vinculadas |

## 20261112T182239.197152Z-revised-free

- Grupo: `development`; schema: `False`; legacy: `False`.
- Resultado: **5/18**; fallos: **13**; solicitudes previstas: 18.
- Prompt SHA-256: `2ed3629cb41263e9491aa1a980357ffbe5c6a26885f762a04d30575fb8fc0323`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 8, 'duplicates': 5, 'extraction': 6, 'literalness': 6, 'signal_link': 2, 'signal_scope': 7, 'structure': 3}`.
- Mediana de duración: 0.603 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182239.197152Z-revised-free/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| d01 | 1 | PASS |  |
| d02 | 1 | FAIL | literalness: evita: fragmento no literal 'nada de fiesta'; extraction: evita: falta 'sin fiesta'; classification: evita: inesperado 'nada de fiesta'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'pueblo colonial', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida tradicional', 'tipo': 'obligatoriedad'} |
| d03 | 1 | FAIL | literalness: busca: fragmento no literal 'playa'; literalness: ubicaciones: fragmento no literal 'playa'; literalness: Señal no literal: {'texto': 'Playa tranquila para descansar', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'Playa'; extraction: busca: falta 'tranquila'; classification: busca: inesperado 'playa'; classification: ubicaciones: inesperado 'playa'; signal_scope: Señal inesperada: {'texto': 'Playa tranquila para descansar', 'preferencia': 'playa', 'tipo': 'obligatoriedad'} |
| d04 | 1 | FAIL | duplicates: Fragmento duplicado: 'Bacalar'; classification: evita: inesperado 'Bacalar' |
| d05 | 1 | FAIL | structure: no_resueltas: texto/razon inválidos; literalness: Señal no literal: {'texto': 'necesito', 'preferencia': 'clima frío', 'tipo': 'obligatoriedad'}; signal_link: Señal sin preferencia exacta: {'texto': 'necesito', 'preferencia': 'clima frío', 'tipo': 'obligatoriedad'} |
| d06 | 1 | PASS |  |
| d07 | 1 | FAIL | duplicates: Fragmento duplicado: 'playas'; structure: Señal inválida |
| d08 | 1 | FAIL | classification: busca: inesperado 'chido'; extraction: no_resueltas: falta 'chido'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'chido', 'tipo': 'importancia'} |
| d09 | 1 | PASS |  |
| d10 | 1 | FAIL | duplicates: Fragmento duplicado: 'bosque'; structure: no_resueltas: texto/razon inválidos; structure: Señal inválida |
| d11 | 1 | FAIL | duplicates: Fragmento duplicado: 'Tequila'; classification: evita: inesperado 'Tequila'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'tranquilidad', 'tipo': 'obligatoriedad'} |
| d12 | 1 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'Lo más importante', 'preferencia': 'descansar', 'tipo': 'importancia'}; extraction: busca: falta 'descansar'; extraction: busca: falta 'museos'; classification: no_resueltas: inesperado 'Lo más importante es descansar' |
| d13 | 1 | FAIL | extraction: evita: falta 'evitar multitudes'; signal_scope: Falta señal vinculada: {'texto': 'Es indispensable', 'preferencia': 'evitar multitudes', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Es indispensable', 'preferencia': 'multitudes', 'tipo': 'obligatoriedad'} |
| d14 | 1 | FAIL | literalness: no_resueltas: fragmento no literal 'algo bonito' |
| d15 | 1 | PASS |  |
| d16 | 1 | FAIL | literalness: busca: fragmento no literal 'playa'; literalness: Señal no literal: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'PLAYA'; classification: busca: inesperado 'playa'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'café', 'tipo': 'obligatoriedad'} |
| d17 | 1 | PASS |  |
| d18 | 1 | FAIL | duplicates: Fragmento duplicado: 'museos'; literalness: Señal no literal: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; classification: no_resueltas: inesperado 'museos'; signal_scope: Falta señal vinculada: {'texto': 'no es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'} |

## 20261112T182254.774649Z-revised-schema

- Grupo: `development`; schema: `True`; legacy: `False`.
- Resultado: **5/18**; fallos: **13**; solicitudes previstas: 18.
- Prompt SHA-256: `2ed3629cb41263e9491aa1a980357ffbe5c6a26885f762a04d30575fb8fc0323`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 11, 'duplicates': 5, 'extraction': 9, 'literalness': 7, 'signal_link': 1, 'signal_scope': 10}`.
- Mediana de duración: 0.596 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182254.774649Z-revised-schema/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| d01 | 1 | PASS |  |
| d02 | 1 | FAIL | literalness: evita: fragmento no literal 'nada de fiesta'; extraction: evita: falta 'sin fiesta'; classification: evita: inesperado 'nada de fiesta'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'pueblo colonial', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida tradicional', 'tipo': 'obligatoriedad'} |
| d03 | 1 | FAIL | literalness: busca: fragmento no literal 'playa'; literalness: ubicaciones: fragmento no literal 'playa'; literalness: Señal no literal: {'texto': 'Playa tranquila para descansar', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'Playa'; extraction: busca: falta 'tranquila'; classification: busca: inesperado 'playa'; classification: ubicaciones: inesperado 'playa'; signal_scope: Señal inesperada: {'texto': 'Playa tranquila para descansar', 'preferencia': 'playa', 'tipo': 'obligatoriedad'} |
| d04 | 1 | FAIL | duplicates: Fragmento duplicado: 'Bacalar'; classification: evita: inesperado 'Bacalar' |
| d05 | 1 | FAIL | literalness: no_resueltas: fragmento no literal 'necesito'; literalness: Señal no literal: {'texto': 'necesito', 'preferencia': 'bosque', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'clima frío'; classification: no_resueltas: inesperado 'necesito'; signal_scope: Falta señal vinculada: {'texto': 'Necesito', 'preferencia': 'bosque', 'tipo': 'obligatoriedad'}; signal_scope: Falta señal vinculada: {'texto': 'preferiría', 'preferencia': 'clima frío', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'necesito', 'preferencia': 'bosque', 'tipo': 'obligatoriedad'} |
| d06 | 1 | PASS |  |
| d07 | 1 | FAIL | duplicates: Fragmento duplicado: 'playas'; extraction: busca: falta 'montañas'; extraction: evita: falta 'No quiero playas'; classification: excluye_destinos: inesperado 'playas'; classification: ubicaciones: inesperado 'montañas'; signal_scope: Señal inesperada: {'texto': 'No quiero', 'preferencia': 'playas', 'tipo': 'obligatoriedad'} |
| d08 | 1 | FAIL | classification: busca: inesperado 'chido'; extraction: no_resueltas: falta 'chido'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'chido', 'tipo': 'importancia'} |
| d09 | 1 | PASS |  |
| d10 | 1 | FAIL | duplicates: Fragmento duplicado: 'bosque'; literalness: no_resueltas: fragmento no literal 'No quiero'; literalness: Señal no literal: {'texto': 'No quiero', 'preferencia': 'bosque', 'tipo': 'flexibilidad'}; extraction: evita: falta 'no quiero bosque'; classification: no_resueltas: inesperado 'No quiero'; signal_scope: Señal inesperada: {'texto': 'No quiero', 'preferencia': 'bosque', 'tipo': 'flexibilidad'} |
| d11 | 1 | FAIL | duplicates: Fragmento duplicado: 'Tequila'; classification: evita: inesperado 'Tequila'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'tranquilidad', 'tipo': 'obligatoriedad'} |
| d12 | 1 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'Lo más importante', 'preferencia': 'descansar', 'tipo': 'importancia'}; extraction: busca: falta 'descansar'; extraction: busca: falta 'museos'; classification: no_resueltas: inesperado 'Lo más importante es descansar' |
| d13 | 1 | FAIL | extraction: evita: falta 'evitar multitudes'; signal_scope: Falta señal vinculada: {'texto': 'Es indispensable', 'preferencia': 'evitar multitudes', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Es indispensable', 'preferencia': 'multitudes', 'tipo': 'obligatoriedad'} |
| d14 | 1 | FAIL | literalness: no_resueltas: fragmento no literal 'algo bonito' |
| d15 | 1 | PASS |  |
| d16 | 1 | FAIL | literalness: busca: fragmento no literal 'playa'; literalness: Señal no literal: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'PLAYA'; classification: busca: inesperado 'playa'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'café', 'tipo': 'obligatoriedad'} |
| d17 | 1 | PASS |  |
| d18 | 1 | FAIL | duplicates: Fragmento duplicado: 'museos'; literalness: Señal no literal: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; classification: no_resueltas: inesperado 'museos'; signal_scope: Falta señal vinculada: {'texto': 'no es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'} |

## 20261112T182347.785254Z-compact-free

- Grupo: `development`; schema: `False`; legacy: `False`.
- Resultado: **3/18**; fallos: **15**; solicitudes previstas: 18.
- Prompt SHA-256: `8b0acacea80b7bf1ebd87dcd64de23f21ecebde23bc86fe19ace0d2f3c33e02c`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 8, 'duplicates': 4, 'extraction': 9, 'literalness': 2, 'signal_scope': 10, 'structure': 2}`.
- Mediana de duración: 0.630 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182347.785254Z-compact-free/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| d01 | 1 | FAIL | signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'playas cálidas', 'tipo': 'importancia'} |
| d02 | 1 | FAIL | extraction: evita: falta 'sin fiesta'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'pueblo colonial', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida tradicional', 'tipo': 'obligatoriedad'} |
| d03 | 1 | FAIL | literalness: busca: fragmento no literal 'playa tranquila'; structure: Señal inválida |
| d04 | 1 | FAIL | duplicates: Fragmento duplicado: 'Yucatán'; classification: evita: inesperado 'Bacalar'; extraction: excluye_destinos: falta 'Bacalar'; classification: excluye_destinos: inesperado 'Yucatán'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'cenotes', 'tipo': 'obligatoriedad'} |
| d05 | 1 | FAIL | extraction: busca: falta 'clima frío'; signal_scope: Falta señal vinculada: {'texto': 'preferiría', 'preferencia': 'clima frío', 'tipo': 'flexibilidad'} |
| d06 | 1 | FAIL | signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'museos', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida regional', 'tipo': 'obligatoriedad'} |
| d07 | 1 | FAIL | duplicates: Fragmento duplicado: 'playas'; extraction: busca: falta 'montañas'; extraction: evita: falta 'No quiero playas'; classification: excluye_destinos: inesperado 'playas'; classification: ubicaciones: inesperado 'montañas'; signal_scope: Señal inesperada: {'texto': 'No quiero', 'preferencia': 'playas', 'tipo': 'flexibilidad'} |
| d08 | 1 | FAIL | extraction: busca: falta 'bosque'; classification: no_resueltas: inesperado 'bosque' |
| d09 | 1 | FAIL | extraction: no_resueltas: falta 'No sé si playa o bosque' |
| d10 | 1 | FAIL | duplicates: Fragmento duplicado: 'bosque'; duplicates: Fragmento duplicado: 'bosque'; extraction: evita: falta 'no quiero bosque'; classification: no_resueltas: inesperado 'bosque'; classification: no_resueltas: inesperado 'no quiero' |
| d11 | 1 | FAIL | literalness: busca: fragmento no literal 'tranculidad'; literalness: Señal no literal: {'texto': 'Quiero', 'preferencia': 'tranculidad', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'tranquilidad'; classification: busca: inesperado 'tranculidad'; classification: evita: inesperado 'Tequila'; extraction: excluye_destinos: falta 'Tequila'; classification: excluye_destinos: inesperado 'Jalisco'; extraction: ubicaciones: falta 'Jalisco'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'tranculidad', 'tipo': 'obligatoriedad'} |
| d12 | 1 | FAIL | extraction: busca: falta 'descansar'; extraction: busca: falta 'museos'; classification: no_resueltas: inesperado 'Lo más importante'; classification: no_resueltas: inesperado 'quiero museos'; signal_scope: Falta señal vinculada: {'texto': 'Lo más importante', 'preferencia': 'descansar', 'tipo': 'importancia'} |
| d13 | 1 | FAIL | structure: Señal inválida |
| d14 | 1 | PASS |  |
| d15 | 1 | PASS |  |
| d16 | 1 | FAIL | duplicates: Fragmento duplicado: 'Coatepec'; classification: excluye_destinos: inesperado 'Coatepec'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'PLAYA', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'café', 'tipo': 'obligatoriedad'} |
| d17 | 1 | PASS |  |
| d18 | 1 | FAIL | classification: evita: inesperado 'obligatorio'; signal_scope: Falta señal vinculada: {'texto': 'no es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'museos', 'tipo': 'obligatoriedad'} |

## 20261112T182402.359429Z-compact-schema

- Grupo: `development`; schema: `True`; legacy: `False`.
- Resultado: **3/18**; fallos: **15**; solicitudes previstas: 18.
- Prompt SHA-256: `8b0acacea80b7bf1ebd87dcd64de23f21ecebde23bc86fe19ace0d2f3c33e02c`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 9, 'duplicates': 4, 'extraction': 11, 'literalness': 2, 'signal_scope': 12}`.
- Mediana de duración: 0.586 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182402.359429Z-compact-schema/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| d01 | 1 | FAIL | signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'playas cálidas', 'tipo': 'importancia'} |
| d02 | 1 | FAIL | extraction: evita: falta 'sin fiesta'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'pueblo colonial', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida tradicional', 'tipo': 'obligatoriedad'} |
| d03 | 1 | FAIL | literalness: busca: fragmento no literal 'playa tranquila'; extraction: busca: falta 'Playa'; extraction: busca: falta 'descansar'; extraction: busca: falta 'mar'; classification: evita: inesperado 'descansar'; classification: ubicaciones: inesperado 'mar'; signal_scope: Señal inesperada: {'texto': 'Playa tranquila para descansar', 'preferencia': 'descansar', 'tipo': 'flexibilidad'} |
| d04 | 1 | FAIL | duplicates: Fragmento duplicado: 'Yucatán'; classification: evita: inesperado 'Bacalar'; extraction: excluye_destinos: falta 'Bacalar'; classification: excluye_destinos: inesperado 'Yucatán'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'cenotes', 'tipo': 'obligatoriedad'} |
| d05 | 1 | FAIL | extraction: busca: falta 'clima frío'; signal_scope: Falta señal vinculada: {'texto': 'preferiría', 'preferencia': 'clima frío', 'tipo': 'flexibilidad'} |
| d06 | 1 | FAIL | signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'museos', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida regional', 'tipo': 'obligatoriedad'} |
| d07 | 1 | FAIL | duplicates: Fragmento duplicado: 'playas'; extraction: busca: falta 'montañas'; extraction: evita: falta 'No quiero playas'; classification: excluye_destinos: inesperado 'playas'; classification: ubicaciones: inesperado 'montañas'; signal_scope: Señal inesperada: {'texto': 'No quiero', 'preferencia': 'playas', 'tipo': 'flexibilidad'} |
| d08 | 1 | FAIL | extraction: busca: falta 'bosque'; classification: no_resueltas: inesperado 'bosque' |
| d09 | 1 | FAIL | extraction: no_resueltas: falta 'No sé si playa o bosque' |
| d10 | 1 | FAIL | duplicates: Fragmento duplicado: 'bosque'; duplicates: Fragmento duplicado: 'bosque'; extraction: evita: falta 'no quiero bosque'; classification: no_resueltas: inesperado 'bosque'; classification: no_resueltas: inesperado 'no quiero' |
| d11 | 1 | FAIL | literalness: busca: fragmento no literal 'tranculidad'; literalness: Señal no literal: {'texto': 'Quiero', 'preferencia': 'tranculidad', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'tranquilidad'; classification: busca: inesperado 'tranculidad'; classification: evita: inesperado 'Tequila'; extraction: excluye_destinos: falta 'Tequila'; classification: excluye_destinos: inesperado 'Jalisco'; extraction: ubicaciones: falta 'Jalisco'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'tranculidad', 'tipo': 'obligatoriedad'} |
| d12 | 1 | FAIL | extraction: busca: falta 'descansar'; extraction: busca: falta 'museos'; classification: no_resueltas: inesperado 'Lo más importante'; classification: no_resueltas: inesperado 'quiero museos'; signal_scope: Falta señal vinculada: {'texto': 'Lo más importante', 'preferencia': 'descansar', 'tipo': 'importancia'} |
| d13 | 1 | FAIL | extraction: evita: falta 'evitar multitudes'; signal_scope: Falta señal vinculada: {'texto': 'Es indispensable', 'preferencia': 'evitar multitudes', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Es indispensable', 'preferencia': 'multitudes', 'tipo': 'obligatoriedad'} |
| d14 | 1 | PASS |  |
| d15 | 1 | PASS |  |
| d16 | 1 | FAIL | duplicates: Fragmento duplicado: 'Coatepec'; classification: excluye_destinos: inesperado 'Coatepec'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'PLAYA', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'café', 'tipo': 'obligatoriedad'} |
| d17 | 1 | PASS |  |
| d18 | 1 | FAIL | classification: evita: inesperado 'obligatorio'; signal_scope: Falta señal vinculada: {'texto': 'no es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'museos', 'tipo': 'obligatoriedad'} |

## 20261112T182608.157577Z-selected-schema

- Grupo: `development`; schema: `True`; legacy: `False`.
- Resultado: **4/18**; fallos: **14**; solicitudes previstas: 18.
- Prompt SHA-256: `58056a1d3ba987ab8091720b041315b05f98ae162443587c31c54b82662440ad`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 12, 'duplicates': 6, 'extraction': 10, 'literalness': 8, 'signal_scope': 7}`.
- Mediana de duración: 0.666 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182608.157577Z-selected-schema/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| d01 | 1 | FAIL | duplicates: Fragmento duplicado: 'cálidas'; classification: no_resueltas: inesperado 'cálidas' |
| d02 | 1 | FAIL | literalness: evita: fragmento no literal 'nada de fiesta'; extraction: evita: falta 'sin fiesta'; classification: evita: inesperado 'nada de fiesta'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'pueblo colonial', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida tradicional', 'tipo': 'obligatoriedad'} |
| d03 | 1 | FAIL | literalness: busca: fragmento no literal 'playa tranquila'; literalness: no_resueltas: fragmento no literal 'playa tranquila'; extraction: busca: falta 'Playa'; extraction: busca: falta 'mar'; classification: ubicaciones: inesperado 'mar'; classification: no_resueltas: inesperado 'playa tranquila' |
| d04 | 1 | FAIL | duplicates: Fragmento duplicado: 'Bacalar'; classification: evita: inesperado 'Bacalar' |
| d05 | 1 | FAIL | literalness: no_resueltas: fragmento no literal 'necesito'; literalness: Señal no literal: {'texto': 'necesito', 'preferencia': 'bosque', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'clima frío'; classification: no_resueltas: inesperado 'necesito'; signal_scope: Falta señal vinculada: {'texto': 'Necesito', 'preferencia': 'bosque', 'tipo': 'obligatoriedad'}; signal_scope: Falta señal vinculada: {'texto': 'preferiría', 'preferencia': 'clima frío', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'necesito', 'preferencia': 'bosque', 'tipo': 'obligatoriedad'} |
| d06 | 1 | PASS |  |
| d07 | 1 | FAIL | duplicates: Fragmento duplicado: 'playas'; extraction: busca: falta 'montañas'; extraction: evita: falta 'No quiero playas'; classification: excluye_destinos: inesperado 'playas'; classification: ubicaciones: inesperado 'montañas'; signal_scope: Señal inesperada: {'texto': 'No quiero', 'preferencia': 'playas', 'tipo': 'flexibilidad'} |
| d08 | 1 | FAIL | classification: busca: inesperado 'chido'; extraction: no_resueltas: falta 'chido' |
| d09 | 1 | PASS |  |
| d10 | 1 | FAIL | duplicates: Fragmento duplicado: 'bosque'; literalness: no_resueltas: fragmento no literal 'No quiero'; literalness: Señal no literal: {'texto': 'No quiero', 'preferencia': 'bosque', 'tipo': 'flexibilidad'}; extraction: evita: falta 'no quiero bosque'; classification: no_resueltas: inesperado 'No quiero'; signal_scope: Señal inesperada: {'texto': 'No quiero', 'preferencia': 'bosque', 'tipo': 'flexibilidad'} |
| d11 | 1 | FAIL | literalness: busca: fragmento no literal 'tranculidad'; duplicates: Fragmento duplicado: 'Tequila'; extraction: busca: falta 'tranquilidad'; classification: busca: inesperado 'tranculidad'; classification: evita: inesperado 'Tequila' |
| d12 | 1 | FAIL | extraction: busca: falta 'museos'; classification: no_resueltas: inesperado 'Lo más importante es descansar' |
| d13 | 1 | FAIL | extraction: evita: falta 'evitar multitudes'; signal_scope: Falta señal vinculada: {'texto': 'Es indispensable', 'preferencia': 'evitar multitudes', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Es indispensable', 'preferencia': 'multitudes', 'tipo': 'obligatoriedad'} |
| d14 | 1 | FAIL | literalness: no_resueltas: fragmento no literal 'algo bonito' |
| d15 | 1 | PASS |  |
| d16 | 1 | FAIL | literalness: busca: fragmento no literal 'playa'; literalness: Señal no literal: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'PLAYA'; classification: busca: inesperado 'playa'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'café', 'tipo': 'obligatoriedad'} |
| d17 | 1 | PASS |  |
| d18 | 1 | FAIL | duplicates: Fragmento duplicado: 'museos'; literalness: Señal no literal: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; classification: no_resueltas: inesperado 'museos'; signal_scope: Falta señal vinculada: {'texto': 'no es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'} |

## 20261112T182624.986407Z-selected-free

- Grupo: `development`; schema: `False`; legacy: `False`.
- Resultado: **4/18**; fallos: **14**; solicitudes previstas: 18.
- Prompt SHA-256: `58056a1d3ba987ab8091720b041315b05f98ae162443587c31c54b82662440ad`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 9, 'duplicates': 6, 'extraction': 7, 'literalness': 8, 'signal_link': 1, 'signal_scope': 4, 'structure': 3}`.
- Mediana de duración: 0.628 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182624.986407Z-selected-free/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| d01 | 1 | FAIL | duplicates: Fragmento duplicado: 'cálidas'; classification: no_resueltas: inesperado 'cálidas' |
| d02 | 1 | FAIL | literalness: evita: fragmento no literal 'nada de fiesta'; extraction: evita: falta 'sin fiesta'; classification: evita: inesperado 'nada de fiesta'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'pueblo colonial', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'comida tradicional', 'tipo': 'obligatoriedad'} |
| d03 | 1 | FAIL | literalness: busca: fragmento no literal 'playa tranquila'; literalness: no_resueltas: fragmento no literal 'playa tranquila'; extraction: busca: falta 'Playa'; extraction: busca: falta 'mar'; classification: ubicaciones: inesperado 'mar'; classification: no_resueltas: inesperado 'playa tranquila' |
| d04 | 1 | FAIL | duplicates: Fragmento duplicado: 'Bacalar'; classification: evita: inesperado 'Bacalar' |
| d05 | 1 | FAIL | structure: no_resueltas: texto/razon inválidos; literalness: Señal no literal: {'texto': 'necesito', 'preferencia': 'clima frío', 'tipo': 'obligatoriedad'}; signal_link: Señal sin preferencia exacta: {'texto': 'necesito', 'preferencia': 'clima frío', 'tipo': 'obligatoriedad'} |
| d06 | 1 | PASS |  |
| d07 | 1 | FAIL | duplicates: Fragmento duplicado: 'playas'; structure: Señal inválida |
| d08 | 1 | FAIL | classification: busca: inesperado 'chido'; extraction: no_resueltas: falta 'chido' |
| d09 | 1 | PASS |  |
| d10 | 1 | FAIL | duplicates: Fragmento duplicado: 'bosque'; structure: no_resueltas: texto/razon inválidos; literalness: Señal no literal: {'texto': 'No quiero', 'preferencia': 'bosque', 'tipo': 'flexibilidad'} |
| d11 | 1 | FAIL | literalness: busca: fragmento no literal 'tranculidad'; duplicates: Fragmento duplicado: 'Tequila'; extraction: busca: falta 'tranquilidad'; classification: busca: inesperado 'tranculidad'; classification: evita: inesperado 'Tequila' |
| d12 | 1 | FAIL | extraction: busca: falta 'museos'; classification: no_resueltas: inesperado 'Lo más importante es descansar' |
| d13 | 1 | FAIL | extraction: evita: falta 'evitar multitudes'; signal_scope: Falta señal vinculada: {'texto': 'Es indispensable', 'preferencia': 'evitar multitudes', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Es indispensable', 'preferencia': 'multitudes', 'tipo': 'obligatoriedad'} |
| d14 | 1 | FAIL | literalness: no_resueltas: fragmento no literal 'algo bonito' |
| d15 | 1 | PASS |  |
| d16 | 1 | FAIL | literalness: busca: fragmento no literal 'playa'; literalness: Señal no literal: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'PLAYA'; classification: busca: inesperado 'playa'; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'playa', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'Quiero', 'preferencia': 'café', 'tipo': 'obligatoriedad'} |
| d17 | 1 | PASS |  |
| d18 | 1 | FAIL | duplicates: Fragmento duplicado: 'museos'; literalness: Señal no literal: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; classification: no_resueltas: inesperado 'museos'; signal_scope: Falta señal vinculada: {'texto': 'no es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'No es obligatorio', 'preferencia': 'museos', 'tipo': 'flexibilidad'} |

## 20261112T182829.935443Z-reserved

- Grupo: `reserved`; schema: `True`; legacy: `False`.
- Resultado: **3/36**; fallos: **33**; solicitudes previstas: 36.
- Prompt SHA-256: `58056a1d3ba987ab8091720b041315b05f98ae162443587c31c54b82662440ad`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'classification': 21, 'duplicates': 3, 'extraction': 33, 'literalness': 9, 'signal_link': 12, 'signal_scope': 24}`.
- Mediana de duración: 0.688 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182829.935443Z-reserved/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| r01 | 1 | FAIL | extraction: busca: falta 'caminar entre pinos'; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'caminar', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'pinos', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'pan artesanal', 'tipo': 'importancia'} |
| r01 | 2 | FAIL | extraction: busca: falta 'caminar entre pinos'; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'caminar', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'pinos', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'pan artesanal', 'tipo': 'importancia'} |
| r01 | 3 | FAIL | extraction: busca: falta 'caminar entre pinos'; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'caminar', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'pinos', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Me gustaría', 'preferencia': 'pan artesanal', 'tipo': 'importancia'} |
| r02 | 1 | FAIL | extraction: evita: falta 'Sin bares ni discotecas'; signal_scope: Señal inesperada: {'texto': 'Sin bares ni discotecas', 'preferencia': 'bares', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'Sin bares ni discotecas', 'preferencia': 'discotecas', 'tipo': 'flexibilidad'} |
| r02 | 2 | FAIL | extraction: evita: falta 'Sin bares ni discotecas'; signal_scope: Señal inesperada: {'texto': 'Sin bares ni discotecas', 'preferencia': 'bares', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'Sin bares ni discotecas', 'preferencia': 'discotecas', 'tipo': 'flexibilidad'} |
| r02 | 3 | FAIL | extraction: evita: falta 'Sin bares ni discotecas'; signal_scope: Señal inesperada: {'texto': 'Sin bares ni discotecas', 'preferencia': 'bares', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'Sin bares ni discotecas', 'preferencia': 'discotecas', 'tipo': 'flexibilidad'} |
| r03 | 1 | FAIL | classification: evita: inesperado 'Cholula'; extraction: excluye_destinos: falta 'Cholula'; signal_scope: Señal inesperada: {'texto': 'En Puebla', 'preferencia': 'arquitectura colonial', 'tipo': 'importancia'} |
| r03 | 2 | FAIL | classification: evita: inesperado 'Cholula'; extraction: excluye_destinos: falta 'Cholula'; signal_scope: Señal inesperada: {'texto': 'En Puebla', 'preferencia': 'arquitectura colonial', 'tipo': 'importancia'} |
| r03 | 3 | FAIL | classification: evita: inesperado 'Cholula'; extraction: excluye_destinos: falta 'Cholula'; signal_scope: Señal inesperada: {'texto': 'En Puebla', 'preferencia': 'arquitectura colonial', 'tipo': 'importancia'} |
| r04 | 1 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'si se puede', 'preferencia': 'lagunas', 'tipo': 'flexibilidad'}; extraction: busca: falta 'lagunas' |
| r04 | 2 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'si se puede', 'preferencia': 'lagunas', 'tipo': 'flexibilidad'}; extraction: busca: falta 'lagunas' |
| r04 | 3 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'si se puede', 'preferencia': 'lagunas', 'tipo': 'flexibilidad'}; extraction: busca: falta 'lagunas' |
| r05 | 1 | FAIL | literalness: evita: fragmento no literal 'no vida nocturna'; literalness: Señal no literal: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'}; signal_link: Señal sin preferencia exacta: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'}; extraction: busca: falta 'gastronomía'; extraction: evita: falta 'no la vida nocturna'; classification: evita: inesperado 'no vida nocturna'; classification: no_resueltas: inesperado 'Mi prioridad es la gastronomía, no la vida nocturna'; signal_scope: Falta señal vinculada: {'texto': 'Mi prioridad', 'preferencia': 'gastronomía', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'} |
| r05 | 2 | FAIL | literalness: evita: fragmento no literal 'no vida nocturna'; literalness: Señal no literal: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'}; signal_link: Señal sin preferencia exacta: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'}; extraction: busca: falta 'gastronomía'; extraction: evita: falta 'no la vida nocturna'; classification: evita: inesperado 'no vida nocturna'; classification: no_resueltas: inesperado 'Mi prioridad es la gastronomía, no la vida nocturna'; signal_scope: Falta señal vinculada: {'texto': 'Mi prioridad', 'preferencia': 'gastronomía', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'} |
| r05 | 3 | FAIL | literalness: evita: fragmento no literal 'no vida nocturna'; literalness: Señal no literal: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'}; signal_link: Señal sin preferencia exacta: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'}; extraction: busca: falta 'gastronomía'; extraction: evita: falta 'no la vida nocturna'; classification: evita: inesperado 'no vida nocturna'; classification: no_resueltas: inesperado 'Mi prioridad es la gastronomía, no la vida nocturna'; signal_scope: Falta señal vinculada: {'texto': 'Mi prioridad', 'preferencia': 'gastronomía', 'tipo': 'importancia'}; signal_scope: Señal inesperada: {'texto': 'Mi prioridad', 'preferencia': 'gastonomía', 'tipo': 'importancia'} |
| r06 | 1 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'lago', 'preferencia': 'lago', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'lagos'; classification: busca: inesperado 'padre'; extraction: no_resueltas: falta 'padre'; signal_scope: Señal inesperada: {'texto': 'padre', 'preferencia': 'padre', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'lago', 'preferencia': 'lago', 'tipo': 'obligatoriedad'} |
| r06 | 2 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'lago', 'preferencia': 'lago', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'lagos'; classification: busca: inesperado 'padre'; extraction: no_resueltas: falta 'padre'; signal_scope: Señal inesperada: {'texto': 'padre', 'preferencia': 'padre', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'lago', 'preferencia': 'lago', 'tipo': 'obligatoriedad'} |
| r06 | 3 | FAIL | signal_link: Señal sin preferencia exacta: {'texto': 'lago', 'preferencia': 'lago', 'tipo': 'obligatoriedad'}; extraction: busca: falta 'lagos'; classification: busca: inesperado 'padre'; extraction: no_resueltas: falta 'padre'; signal_scope: Señal inesperada: {'texto': 'padre', 'preferencia': 'padre', 'tipo': 'obligatoriedad'}; signal_scope: Señal inesperada: {'texto': 'lago', 'preferencia': 'lago', 'tipo': 'obligatoriedad'} |
| r07 | 1 | PASS |  |
| r07 | 2 | PASS |  |
| r07 | 3 | PASS |  |
| r08 | 1 | FAIL | duplicates: Fragmento duplicado: 'silencio'; literalness: Señal no literal: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'}; signal_link: Señal sin preferencia exacta: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'}; extraction: busca: falta 'ruido'; classification: no_resueltas: inesperado 'silencio'; signal_scope: Señal inesperada: {'texto': 'quiero', 'preferencia': 'silencio', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'} |
| r08 | 2 | FAIL | duplicates: Fragmento duplicado: 'silencio'; literalness: Señal no literal: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'}; signal_link: Señal sin preferencia exacta: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'}; extraction: busca: falta 'ruido'; classification: no_resueltas: inesperado 'silencio'; signal_scope: Señal inesperada: {'texto': 'quiero', 'preferencia': 'silencio', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'} |
| r08 | 3 | FAIL | duplicates: Fragmento duplicado: 'silencio'; literalness: Señal no literal: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'}; signal_link: Señal sin preferencia exacta: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'}; extraction: busca: falta 'ruido'; classification: no_resueltas: inesperado 'silencio'; signal_scope: Señal inesperada: {'texto': 'quiero', 'preferencia': 'silencio', 'tipo': 'flexibilidad'}; signal_scope: Señal inesperada: {'texto': 'no quiero', 'preferencia': 'ruido', 'tipo': 'flexibilidad'} |
| r09 | 1 | FAIL | extraction: busca: falta 'artesanías'; classification: evita: inesperado 'Taxco'; extraction: excluye_destinos: falta 'Taxco'; classification: no_resueltas: inesperado 'No me recomiendes Taxco' |
| r09 | 2 | FAIL | extraction: busca: falta 'artesanías'; classification: evita: inesperado 'Taxco'; extraction: excluye_destinos: falta 'Taxco'; classification: no_resueltas: inesperado 'No me recomiendes Taxco' |
| r09 | 3 | FAIL | extraction: busca: falta 'artesanías'; classification: evita: inesperado 'Taxco'; extraction: excluye_destinos: falta 'Taxco'; classification: no_resueltas: inesperado 'No me recomiendes Taxco' |
| r10 | 1 | FAIL | literalness: evita: fragmento no literal 'nada de fiesta'; extraction: evita: falta 'no tener fiesta'; classification: evita: inesperado 'nada de fiesta'; signal_scope: Falta señal vinculada: {'texto': 'preferiría', 'preferencia': 'no tener fiesta', 'tipo': 'flexibilidad'} |
| r10 | 2 | FAIL | literalness: evita: fragmento no literal 'nada de fiesta'; extraction: evita: falta 'no tener fiesta'; classification: evita: inesperado 'nada de fiesta'; signal_scope: Falta señal vinculada: {'texto': 'preferiría', 'preferencia': 'no tener fiesta', 'tipo': 'flexibilidad'} |
| r10 | 3 | FAIL | literalness: evita: fragmento no literal 'nada de fiesta'; extraction: evita: falta 'no tener fiesta'; classification: evita: inesperado 'nada de fiesta'; signal_scope: Falta señal vinculada: {'texto': 'preferiría', 'preferencia': 'no tener fiesta', 'tipo': 'flexibilidad'} |
| r11 | 1 | FAIL | classification: ubicaciones: inesperado '¿Dónde?'; extraction: no_resueltas: falta '¿Dónde?' |
| r11 | 2 | FAIL | classification: ubicaciones: inesperado '¿Dónde?'; extraction: no_resueltas: falta '¿Dónde?' |
| r11 | 3 | FAIL | classification: ubicaciones: inesperado '¿Dónde?'; extraction: no_resueltas: falta '¿Dónde?' |
| r12 | 1 | FAIL | extraction: evita: falta 'sin aglomeraciones'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'CAFÉ', 'tipo': 'obligatoriedad'} |
| r12 | 2 | FAIL | extraction: evita: falta 'sin aglomeraciones'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'CAFÉ', 'tipo': 'obligatoriedad'} |
| r12 | 3 | FAIL | extraction: evita: falta 'sin aglomeraciones'; signal_scope: Señal inesperada: {'texto': 'Busco', 'preferencia': 'CAFÉ', 'tipo': 'obligatoriedad'} |

## 20261112T182859.741721Z-examples

- Grupo: `examples`; schema: `True`; legacy: `False`.
- Resultado: **6/7**; fallos: **1**; solicitudes previstas: 7.
- Prompt SHA-256: `58056a1d3ba987ab8091720b041315b05f98ae162443587c31c54b82662440ad`.
- Fixture SHA-256: `3f2b93367c73010bc927da930e747470fb038876ae2e69b996da4d789589c56e`.
- Casos con error por dimensión (pueden solaparse): `{'extraction': 1, 'signal_scope': 1}`.
- Mediana de duración: 0.633 s.
- Archivo completo: `experiments/llm02_outputs/20261112T182859.741721Z-examples/`.

| Caso | Repetición | Resultado | Errores |
|---|---|---|---|
| e1 | 1 | PASS |  |
| e2 | 1 | PASS |  |
| e3 | 1 | PASS |  |
| e4 | 1 | PASS |  |
| e5 | 1 | PASS |  |
| e6 | 1 | FAIL | extraction: busca: falta 'artesanías'; signal_scope: Falta señal vinculada: {'texto': 'si es posible', 'preferencia': 'artesanías', 'tipo': 'flexibilidad'} |
| e7 | 1 | PASS |  |

## Integridad del inventario

- Respuestas guardadas: 169; PASS: 38; FAIL: 131.
- Corridas incompletas: ninguna.
- El total mezcla desarrollo, ejemplos, versiones y repeticiones; **no es una métrica de calidad del modelo**.
