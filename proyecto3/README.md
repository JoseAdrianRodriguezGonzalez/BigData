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

- DB-02 Ahorita son tres backends (NumPy exacto, FAISS y Chroma) y los medí con el corpus completo usando vectores de prueba (TF-IDF + SVD), no embeddings reales. La búsqueda exacta responde en 6 ms; FAISS con HNSW en maomeno 0.3 ms con casi 99% de recall, tengo que checarlo igual por cualquier cosa. HNSW sirve para los más parecidos, no para los más lejanos, y el top 5 de menos relacionados necesita recorrer todo el corpus. Además, al probar filtros por pueblo vi que HNSW devolvía 0 a 2 resultados en los pueblos pequeños; lo corregí con un respaldo exacto sobre el subconjunto filtrado y ahora los 40 pueblos devuelven los k pedidos. Los números finales dependen del modelo de embeddings real
