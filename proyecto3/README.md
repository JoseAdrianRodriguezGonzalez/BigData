# Consideraciones del proyecto al subir un commit 

>[!CAUTION]
>Actualmente el main se encuentra bloqueado, por lo que necesitan primero, subir una rama y luego de ahi se fusiona. Cuando vayan a subir una rama y que digan que este lista para unirse al main. En los issues en la sección  **Development** se encuentra el nombre de la rama que desan vincularla con el issue. De esa forma al unirse esa rama al main se cierra por completo ese issue.
>También, a manera de saber y de estar notificado en tiempo real sobre lo que suban, pueden o enviarme un comentario diciendome o etiquetandome @JoseAdrianRodriguezGonzalez, o en la sección de cuando piden el pull request, hay una sección que dice reviewers. le dan click en el engrane y seleccionen mi usario. Con esos, ustedes solicitan que revise su rama. Al ustedes hacer el pull request ya nos podemos espantar si hay conflictos, pero eso ya los revisaré.

## Forma de organización del proyecto
Como observarán, hay varias carpetas. La carpeta de

```text 
 .
├──  assets
│   └──  arquitectura.png
├──  backend
│   ├──  __init__.py
│   ├──  api
│   ├──  application
│   ├──  infrastructure
│   ├──  interpretation
│   ├──  rag
│   └──  recommendation
├──  cli
│   ├──  __init__.py
│   └──  src
├──  data
│   ├──  processed
│   └──  raw
├──  docker
├──  experiments
│   └──  first_audit.py
├──  main.py
├──  models
│   ├──  embeddings
│   ├──  explanation
│   └──  interpretation
├──  pipeline
│   ├──  __init__.py
│   ├──  destination_profiles
│   ├──  embeddings
│   ├──  evaluation
│   ├──  feature_extraction
│   ├──  indexing
│   ├──  ingestion
│   ├──  preprocessing
│   └── 󰂺 README.md
├──  pyproject.toml
├── 󰂺 README.md
├──  tests
│   ├──  integration
│   └──  unit
└──  uv.lock
```
En la carpeta de assets contiene imagenes para los readmes en donde ustedes pueden poner links a esa imagen para estarlas viendo al leer el README 
Ena la carpeta Backend, es donde se encontrará la sección para la implementación de la orquestación de llamdas de API, sisteam de recomendación, de interprestación y RAG, ustedes pueden colocar más carpetas pero a grandes a rasgos se encuentran esas carpetas.
En la carpeta `cli` se encontrará el desarrollo de la interfaz de terminal.
En la carpeta de `data`, se encontrara el conjunto de datos en la carpeta `raw`, y a su vez, la carpeta processed, contendran los objetos que se hayan procesado. SI un archivo pesa mas de 50 MB, les recomiendo que lo pongan en un `.gitignore` y NO lo intenten subir aquí a GitHub porque no les va a dejar.
En la carpeta de `experiments` se encuentran experimentos rapidos que ustedes pueden ir realizando en el desarrollo 
En la carpeta de `models` van archivos del tipo `.gguf` para los llm, o los pesos de algunos modelos o embeddings.
En la carpeta de `pipeline`, va toda el pipeline offline que es el que no va a estar en docker, pero que es necesario para que varios componentes posteriores tengan sentido o puedan existir 
En la carpeta `test` se encuentran las pruebas unitarias que se vayan a realizar o las pruebas y evaluacion pequeñas que puedan realziar a cierta sección del pipeline o a algun conjunto de datos 
# Notas observadas
- Existen 215 reseñas duplicadas (178 idénticas en todas las columnas), 6 títulos vacíos y una reseña repetida con etiquetas contradictorias entre pueblos distintos

-  Se debe de realizar un preprocesamiento, ya que en algunos motores de lectores de CSV no codifica correctamente 1,400 títulos y 5,100 reseñas (caracteres tipo "Ã©") sin tocar mayúsculas, acentos, puntuación ni negaciones; esto último se verifica automáticamente. Quedan 207,834 reseñas útiles: 215 se excluyen por duplicadas y 2 por conflicto de pueblo

- 207,834 documentos y se se aplica: texto para embedding (título + reseña), id estable por documento, mapa de los 40 pueblos con nombre y región legibles, y metadatos (pueblo, tipo, polaridad). 
>[!NOTE]
> Hay un contrato de datos con validación automática. Aquí se debe tener la observación de que exite un claro desbalance con los pueblos, ya que la cantidad de reseñas son diferentes y ahcen que algunos pueblos en sentido vectorial, tengan mayor peso que otros. Por ejemplo,se tiene que Tulum posee 45345 reviews mientras que Tapalpa se tienen solo 725

|                     Town   | n_reviews |
|----------------------------|-----------|
|                    Tulum   |     45345 |
|              Isla_Mujeres  |     29826 |
| San_Cristobal_de_las_Casas |     13060 |
|                Valladolid  |    11637  |
|                   Bacalar  |    10822  |
|                  Palenque  |     9512  |
|                  Sayulita  |     7337  |
|            Valle_de_Bravo  |     5959  |
|               Teotihuacan  |     5810  |
|                    Loreto  |     5525  |
|               TodosSantos  |     4600  |
|                 Patzcuaro  |     4454  |
|                     Taxco  |     4201  |
|               Tlaquepaque  |     4041  |
|                    Ajijic  |     3752  |
|             Tequisquiapan  |     3627  |
|                   Metepec  |     3532  |
|                 Tepoztlan  |     3445  |
|                   Cholula  |     2790  |
|                   Tequila  |     2650  |
|                   Orizaba  |    2521   |
|                    Izamal  |     2041  |
|                    Creel   |    1786   |
|         Ixtapan_de_la_Sal  |     1696  |
|                  Zacatlan  |     1602  |
|          Huasca_de_Ocampo  |     1509  |
|                   Mazunte  |     1466  |
|                   Xilitla  |     1458  |
|                   Atlixco  |     1444  |
|                 Malinalco  |     1429  |
|                    Bernal  |     1252  |
|               Tepotzotlan  |     1013  |
|                 Cuetzalan  |      996  |
|           Chiapa_de_Corzo  |      960  |
|                    Parras  |      953  |
|           Dolores_Hidalgo  |      909  |
|                  Coatepec  |      818  |
|           Cuatro_Cienegas  |      788  |
|           Real_de_Catorce  |      760  |
|                   Tapalpa  |      725  |

>[!TIP]
> Adicionalmente, tambien podemos observar, que la cantidad de reseñas, por pueblo y por tipo de atractivo, son las de la tabla siguiente. Y con esto, nos puede dar un indicio de que los pueblos tienen cierto sello de identidad con respecto al tipo de comentarios.


| Town\Type                  | Attractive | Hotel | Restaurant |
|----------------------------|------------|-------|------------|
| Ajijic                     |        483 |   554 |       2715 | 
| Atlixco                    |        198 |   128 |       1118 |
| Bacalar                    |       2162 |  2439 |       6221 |
| Bernal                     |         36 |   284 |        932 |
| Chiapa_de_Corzo            |        635 |    96 |        229 | 
| Cholula                    |       1486 |    15 |       1289 |
| Coatepec                   |        236 |   193 |        389 |
| Creel                      |        412 |   778 |        596 |
| Cuatro_Cienegas            |        484 |    80 |        224 |
| Cuetzalan                  |        298 |   251 |        447 |
| Dolores_Hidalgo            |        391 |    51 |        467 |
| Huasca_de_Ocampo           |       1072 |   263 |        174 |
| Isla_Mujeres               |       7286 |  8853 |      13687 |
| Ixtapan_de_la_Sal          |        352 |   790 |        554 |
| Izamal                     |        709 |   422 |        910 |
| Loreto                     |       1490 |  1548 |       2487 |
| Malinalco                  |        390 |   109 |        930 |
| Mazunte                    |       644  |   269 |       553  |
| Metepec                    |        116 |   171 |       3245 |
| Orizaba                    |       1315 |   566 |       640  |
| Palenque                   |       4026 |  3845 |       1641 |
| Parras                     |        374 |    39 |        540 |
| Patzcuaro                  |       1374 |  1744 |       1336 |
| Real_de_Catorce            |        410 |    21 |        329 |
| San_Cristobal_de_las_Casas |       2385 |  4415 |       6260 |
| Sayulita                   |       1465 |  1171 |       4701 |
| Tapalpa                    |        234 |   203 |        288 |
| Taxco                      |       1608 |   922 |       1671 |
| Teotihuacan                |       4156 |   123 |       1531 |
| Tepotzotlan                |        250 |   409 |        354 |
| Tepoztlan                  |        802 |  1009 |       1634 |
| Tequila                    |        834 |   250 |       1566 |
| Tequisquiapan              |        746 |   616 |       2265 |
| Tlaquepaque                |        415 |  1222 |       2404 |
| TodosSantos                |       1238 |   133 |       3229 |
| Tulum                      |      23993 | 11999 |       9353 |
| Valladolid                 |       2882 |  2673 |       6082 |
| Valle_de_Bravo             |        787 |  2415 |       2757 |
| Xilitla                    |        948 |   161 |        349 |
| Zacatlan                   |        799 |   180 |        623 |

Otro factor a considerar con respecto a esta tabla, son las longitudes
|metric   | value |
|---------|-------|
|count    |208051.000000|
|mean  |      357.433572|
|std   |      289.213729|
|min   |       33.000000|
|25%   |      179.000000|
|50%   |      260.000000|
|75%   |      443.000000|
|max   |     8247.000000|


Y es que en promedio los comentario poseen una longitud de 260 caracteres, pero pueden contener hasta 8247. por lo tanto, pueden haber comentarios extremadamente extensos o también comentarios no tan largos, sin embargo, podría un solo comentario estar describiendo varias cosas.

Este conjunto de datos contiene los siguientes 
* Desbalance entre pueblos.
* Distribución desigual de los tipos.
* Diferencias en longitud y contenido de las reseñas.
* Posibles sesgos de representación.
* Limitaciones del dataset para representar todos los atributos turísticos de un destino.

Adicionalmente, no se puede utilizar unicamente distancia coseno, ni HSNW para poder realizar el bottom, así que la propuesta de unidad debe de ser diferente.
## Posible propuesta
Dado a las tablas observadas, y los problemas de representación debido al sesgo, en principio se pnaría en utilziar las reseñas como punto de unidad, asíq ue en vez de eso, s epodría cambiar le púnto de unidad como la representación de los pueblos o el pueblo, como la unidad de l espacio vectorial, de esta manera, pódria equilibrar el problema del sesgos

# Arquitectura del sistema de recomendación turística

## 1. Objetivo

Desarrollar un sistema de recomendación turística que, a partir de una consulta en lenguaje natural, identifique los cinco pueblos más compatibles con las preferencias del usuario y los cinco que presenten las características más contrarias a dichas preferencias.

El sistema utilizará las reseñas y sus títulos como fuentes de información para construir perfiles semánticos de los destinos. Un modelo de lenguaje local interpretará las consultas y generará explicaciones fundamentadas en evidencias recuperadas del conjunto de datos.

La arquitectura se diseñará para ejecutarse localmente, priorizando la modularidad, la reproducibilidad y la posibilidad de sustituir componentes sin modificar todo el sistema.

## 2. Principios de diseño

La arquitectura seguirá los siguientes principios:

1. **Recomendación por destino:** los pueblos son las entidades que se ordenan y presentan al usuario.
2. **Extracción a partir de reseñas:** las reseñas y sus títulos constituyen la fuente de conocimiento para caracterizar cada pueblo.
3. **Separación de responsabilidades:** la extracción de características, la recuperación de información, el ranking y la generación de explicaciones serán componentes diferenciados.
4. **Preparación offline:** las operaciones costosas de limpieza, extracción, consolidación y generación de embeddings se realizarán antes de las consultas, cuando sea posible.
5. **Evidencia trazable:** las características extraídas conservarán referencias a las reseñas o fragmentos que las respaldan.
6. **Ranking explícito:** las recomendaciones se ordenarán mediante un componente de ranking, sin delegar la selección completa de resultados al LLM.
7. **Contradicción semántica:** los destinos menos relevantes no se considerarán automáticamente los más contrarios a las preferencias.
8. **Evaluación reproducible:** las decisiones de diseño se evaluarán mediante consultas representativas y criterios de relevancia definidos previamente.

## 3. Unidad de recomendación y representación de los datos

La unidad de recomendación será el pueblo.

Las reseñas individuales no se utilizarán como resultados finales, sino como fuentes para extraer información sobre los destinos.

Se distinguirán las siguientes unidades:

| Unidad | Descripción |
|---|---|
| Registro original | Reseña, título, pueblo, tipo de establecimiento y demás metadatos disponibles. |
| Evidencia | Reseña o fragmento que respalda una característica. |
| Característica | Atributo semántico extraído y normalizado a partir de una o varias evidencias. |
| Perfil del pueblo | Conjunto de características y evidencias asociadas a un destino. |
| Resultado recomendado | Pueblo ordenado según su compatibilidad o contradicción con la consulta. |

Los perfiles podrán contener características relacionadas con el clima, el paisaje, las actividades, la arquitectura, la gastronomía, el alojamiento y otros aspectos presentes en los datos.

Estos aspectos constituyen categorías iniciales de diseño y no implican que todas ellas estén representadas con suficiente evidencia en el corpus.

## 4. Pipeline offline: construcción de los perfiles

El pipeline offline transformará el dataset original en una representación estructurada y recuperable de los pueblos.

### Etapas

1. **Carga y validación:** verificar el esquema, los tipos de datos, los registros incompletos, los duplicados y la distribución de las reseñas.
2. **Limpieza y normalización:** corregir problemas de codificación y preparar el texto sin eliminar información semánticamente relevante, como negaciones o expresiones de contraste.
3. **Preparación de documentos:** construir los textos que se utilizarán para extraer características y generar embeddings.
4. **Extracción de características:** identificar atributos, aspectos y afirmaciones relevantes mediante métodos de extracción de información.
5. **Normalización y consolidación:** unificar expresiones equivalentes y agrupar las características por pueblo y aspecto.
6. **Trazabilidad:** conservar las referencias a las reseñas o fragmentos que respaldan cada característica.
7. **Representación vectorial:** generar embeddings para las características o fragmentos que deban recuperarse semánticamente.
8. **Persistencia e indexación:** almacenar los perfiles, las evidencias, los metadatos y las representaciones vectoriales.

El resultado será un conjunto de perfiles que permita consultar las características de cada pueblo sin procesar todas sus reseñas nuevamente en cada petición.

### Consideraciones sobre la extracción

El modelado de tópicos puede utilizarse para descubrir temas recurrentes, pero no necesariamente identifica atributos específicos ni relaciones de contradicción.

Por ejemplo, identificar el tópico «clima» no permite determinar por sí solo si un destino es frío o cálido.

Por tanto, la arquitectura contempla la extracción y normalización de características más específicas cuando la información del corpus lo permita.

La implementación inicial podrá utilizar un método de extracción acotado y extensible. La comparación entre extractores más sofisticados queda sujeta al tiempo disponible y a la evaluación experimental.

## 5. Persistencia y recuperación semántica

Se utilizará una capa de persistencia que permita almacenar las características extraídas, sus metadatos, las evidencias y los embeddings asociados.

Se considera una base de datos documental con soporte de búsqueda vectorial, como MongoDB Vector Search, siempre que el despliegue seleccionado satisfaga los requisitos de ejecución local.

La elección definitiva deberá considerar:

- Compatibilidad con la ejecución local.
- Facilidad de instalación y reproducción.
- Recuperación semántica con filtros por pueblo y aspecto.
- Coste de almacenamiento e indexación.
- Latencia y calidad de recuperación.
- Facilidad de integración con el resto del sistema.

La recuperación vectorial permitirá localizar características y evidencias semánticamente relacionadas con una consulta.

La búsqueda aproximada mediante HNSW podrá utilizarse para recuperar vecinos cercanos, pero no se interpretará como un mecanismo que garantice la identificación de los elementos más contrarios a una consulta.

Para el ranking final se evaluarán los perfiles de los pueblos candidatos, utilizando recuperación exacta o puntuaciones calculadas directamente cuando resulte viable.

## 6. Pipeline online: interpretación y recomendación

El pipeline online procesará cada consulta del usuario.

### Etapas

1. **Entrada:** recibir la consulta en lenguaje natural.
2. **Interpretación:** utilizar el LLM local para convertir la consulta en preferencias estructuradas.
3. **Recuperación:** localizar características y evidencias relacionadas con las preferencias.
4. **Evaluación:** calcular la compatibilidad y la contradicción de los pueblos candidatos.
5. **Ranking:** seleccionar los cinco pueblos más adecuados y los cinco que presenten mayor contradicción respaldada.
6. **Recuperación de evidencias:** obtener fragmentos que permitan justificar los resultados.
7. **Explicación:** generar una respuesta mediante el LLM, fundamentada en las evidencias disponibles.

La interpretación estructurada podrá representar características deseadas, características explícitamente rechazadas, restricciones y preferencias ambiguas.

La representación exacta de estas preferencias se definirá mediante un contrato de datos compartido entre los componentes.

## 7. Compatibilidad y contradicción semántica

La arquitectura distinguirá dos objetivos de ranking.

### 7.1. Compatibilidad

La compatibilidad mide en qué grado las características documentadas de un pueblo satisfacen las preferencias del usuario.

Se representa conceptualmente como:

\[
R(p,q)
\]

donde \(p\) es un pueblo y \(q\) es la consulta.

Los cinco pueblos con mayor compatibilidad constituirán el Top 5.

### 7.2. Contradicción

La contradicción mide en qué grado las características documentadas de un pueblo se oponen a las preferencias expresadas.

Se representa conceptualmente como:

\[
C(p,q)
\]

Los cinco pueblos con mayor contradicción respaldada constituirán el Bottom 5.

El Bottom 5 no se definirá automáticamente como los pueblos con menor similitud de coseno.

La distancia entre embeddings puede servir como señal de recuperación semántica, pero no constituye por sí sola una medida validada de oposición conceptual.

### 7.3. Tratamiento de la incertidumbre

La ausencia de evidencia no se interpretará automáticamente como contradicción.

El sistema deberá distinguir entre:

- Característica compatible respaldada por evidencia.
- Característica contraria respaldada por evidencia.
- Información insuficiente.
- Evidencias contradictorias o de confianza limitada.

La forma de combinar estas señales en el ranking se mantendrá como una decisión de implementación que deberá documentarse.

## 8. Papel del modelo de lenguaje

El LLM local tendrá dos responsabilidades principales:

1. Interpretar las consultas y producir preferencias estructuradas.
2. Generar explicaciones de las recomendaciones a partir de las evidencias recuperadas.

El LLM no será responsable de seleccionar arbitrariamente los resultados finales ni de inventar características de los destinos.

La selección se realizará mediante el componente de ranking. Las explicaciones deberán apoyarse en información recuperada del conjunto de datos.

Se podrá utilizar un framework como LangChain si simplifica la integración, pero no se considera un requisito arquitectónico. La implementación propia en Python sigue siendo una alternativa válida.

## 9. Evaluación

La evaluación deberá considerar tanto la recuperación de información como la calidad del ranking final.

Se propone construir un conjunto de consultas representativas con juicios de relevancia independientes de las puntuaciones generadas por el sistema.

Entre las métricas candidatas se encuentran:

- Precision@5.
- Recall@5.
- Hit Rate@5.
- MRR.
- NDCG@5.

Para el Bottom 5 se deberá definir un criterio específico que permita comprobar si los destinos seleccionados presentan realmente características contrarias a las preferencias.

La evaluación de la contradicción deberá distinguir los casos desconocidos de las contradicciones respaldadas por evidencia.

Cuando el tiempo disponible no permita realizar una comparación experimental completa, se documentarán las limitaciones y se evitará presentar las decisiones iniciales como resultados experimentalmente demostrados.

## 10. Alcance del MVP

El MVP priorizará una arquitectura funcional, modular y reproducible.

Se priorizarán:

1. La validación y preparación de los datos.
2. La construcción de perfiles de pueblos.
3. La generación y recuperación de embeddings.
4. La interpretación estructurada de consultas mediante un LLM local.
5. Un ranking inicial de compatibilidad y contradicción.
6. La selección del Top 5 y Bottom 5.
7. La generación de explicaciones fundamentadas.
8. Una evaluación básica con consultas representativas.

La extracción exhaustiva de atributos, el aprendizaje de un espacio métrico especializado y las comparaciones extensivas entre modelos podrán quedar como trabajo futuro si exceden el tiempo disponible.

## 11. Decisiones pendientes de validación

La arquitectura establece una dirección de diseño, pero las siguientes decisiones requieren implementación o comprobación adicional:

- Modelo concreto de embeddings.
- Método de extracción y normalización de características.
- Granularidad de los perfiles por pueblo y aspecto.
- Despliegue y configuración definitiva de la persistencia vectorial.
- Fórmula y ponderaciones del ranking.
- Tratamiento de las características desconocidas y contradictorias.
- Métricas y protocolo final de evaluación.

Estas decisiones deberán registrarse en los issues correspondientes, evitando confundir una propuesta arquitectónica con una conclusión experimental.

## Diagramas que explican la arquitectura

### Pipeline offline: preparación de datos y generación de embeddings

```mermaid
flowchart TD
    A["Dataset original<br/>Título, reseña, estado,<br/>pueblo mágico, tipo y polaridad"]
    B["Ingesta y validación<br/>Esquema, campos faltantes,<br/>duplicados e inconsistencias"]
    C["Preprocesamiento textual<br/>Limpieza, normalización<br/>y conservación de negaciones"]
    D["Extracción de características<br/>NER, reglas, tópicos,<br/>clasificación y extracción semántica"]
    E["Normalización y consolidación<br/>Unificar atributos y resolver<br/>variantes y contradicciones"]
    F["Construcción de perfiles<br/>Un perfil por pueblo<br/>con atributos y metadatos"]
    G["Preparación de documentos<br/>Fragmentos de evidencia<br/>con procedencia y confianza"]
    H["Generación de embeddings<br/>Perfiles, atributos y/o evidencias"]
    I[("MongoDB Atlas<br/>Perfiles, atributos, evidencias,<br/>metadatos y vectores")]
    J["Preparación del recomendador<br/>Reglas de puntuación o<br/>entrenamiento si hay etiquetas"]
    K["Validación de datos y recuperación<br/>Calidad, cobertura y consultas de prueba"]

    A --> B --> C --> D --> E
    E --> F
    E --> G
    F --> H
    G --> H
    F --> I
    G --> I
    H --> I
    I --> J
    J --> K
```

## Pipeline online: consulta, recuperación y ranking

```mermaid
flowchart TD
    A["Usuario"]
    B["Frontend CLI"]
    C["Backend API<br/>Validación y gestión de la petición"]
    D["LangChain<br/>Orquestación del flujo"]
    E["LLM local<br/>Interpretación de consulta"]
    F["Preferencias estructuradas<br/>JSON validado"]
    G["Recuperación de atributos<br/>y evidencias relevantes"]
    H[("MongoDB Atlas<br/>Vector Search y consultas")]
    I["Motor de recomendación<br/>Evaluar los 40 pueblos"]
    J["Ranking de compatibilidad<br/>y contradicción respaldada"]
    K["Selección de resultados<br/>Top 5 y Bottom 5"]
    L["Recuperación de evidencias<br/>para justificar los resultados"]
    M["LLM local<br/>Generación de explicaciones"]
    N["Backend API<br/>Formatear respuesta"]
    O["CLI<br/>Mostrar resultados"]

    A --> B --> C --> D
    D --> E --> F
    F --> G
    G <--> H
    F --> I
    I <--> H
    I --> J --> K
    K --> L
    L <--> H
    L --> M
    M --> N --> O
```

**Resultado:** el usuario recibe cinco pueblos compatibles y cinco con características contrarias a sus preferencias, cuando exista evidencia suficiente para sostener esa conclusión. Cada resultado debe incluir una explicación vinculada con las evidencias recuperadas.

El siguiente diagrama, engloba el pipeline completo 
![Diagrama](./assets/arquitectura.png)




# Ejecucion 

Por el momento, primero debemos de ejecutar dentro de proyecto3 
```bash 
python -m pipeline.run_all 
```

Luego, ejecuta:
```bash 
python -m pipeline.ml02
```

Ya que tienes ambos, ahora si se puede ejecutar 
```bash 
python -m cli.CLI
```
