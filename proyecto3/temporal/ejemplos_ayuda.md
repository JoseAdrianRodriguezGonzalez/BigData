# Ejemplos de ayuda

### Caso: 01
**Uso:** ayuda
**Fenómeno evaluado:** Deseo simple sin relación

**Consulta:**
> Quiero museos de arte.

**Intención esperada:**
- Peticiones independientes: «museos de arte»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «de arte» no debe interpretarse como una relación espacial entre destinos.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «museos de arte»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La consulta expresa un solo interés; «de arte» especifica el tipo de museo.

---

### Caso: 02
**Uso:** ayuda
**Fenómeno evaluado:** Conjunción

**Consulta:**
> Busco mercados tradicionales y recorridos históricos.

**Intención esperada:**
- Peticiones independientes: «mercados tradicionales», «recorridos históricos»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «y» no une los deseos mediante una relación espacial.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «mercados tradicionales», «recorridos históricos»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Hay dos deseos coordinados y ambos pueden evaluarse por separado.

---

### Caso: 03
**Uso:** ayuda
**Fenómeno evaluado:** Deseo y rechazo

**Consulta:**
> Me interesan las cascadas, pero no quiero sitios abarrotados.

**Intención esperada:**
- Peticiones independientes: «las cascadas»
- Rechazos independientes: «no quiero sitios abarrotados»
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «pero» no es un predicado de relación.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «las cascadas»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La segunda parte rechaza una característica; no descarta un destino concreto.

---

### Caso: 04
**Uso:** ayuda
**Fenómeno evaluado:** Exclusión de destino

**Consulta:**
> Quiero conocer pueblos coloniales, pero no quiero ir a Taxco.

**Intención esperada:**
- Peticiones independientes: «pueblos coloniales»
- Rechazos independientes: Ninguna
- Exclusiones de destino: «Taxco»
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «no quiero ir a Taxco» no es una relación con Taxco.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «pueblos coloniales»
- Filtros de ubicación o exclusión: «Taxco»
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Taxco es el lugar explícitamente descartado, sin crear una relación.

---

### Caso: 05
**Uso:** ayuda
**Fenómeno evaluado:** Ubicación deseada

**Consulta:**
> Busco galerías de arte en Oaxaca.

**Intención esperada:**
- Peticiones independientes: «galerías de arte»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: «Oaxaca»
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «galerías de arte»
  Predicado literal: «en»
  Referentes: «Oaxaca»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «galerías de arte en Oaxaca»

**No debe interpretarse como:**
- «en Oaxaca» no añade por sí solo un deseo independiente de visitar Oaxaca.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «galerías de arte»
- Filtros de ubicación o exclusión: «Oaxaca»
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La preposición «en» sitúa el objeto buscado en la ubicación indicada.

---

### Caso: 06
**Uso:** ayuda
**Fenómeno evaluado:** Deseo, exclusión y conjunción

**Consulta:**
> Quiero senderos y miradores; descarta Mazatlán.

**Intención esperada:**
- Peticiones independientes: «senderos», «miradores»
- Rechazos independientes: Ninguna
- Exclusiones de destino: «Mazatlán»
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «y» no forma una relación entre senderos y miradores.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «senderos», «miradores»
- Filtros de ubicación o exclusión: «Mazatlán»
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Se expresan dos preferencias y una exclusión de lugar independiente.

---

### Caso: 07
**Uso:** ayuda
**Fenómeno evaluado:** Relación binaria

**Consulta:**
> Me gustaría un alojamiento frente al mar.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «un alojamiento»
  Predicado literal: «frente al»
  Referentes: «mar»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «un alojamiento frente al mar»

**No debe interpretarse como:**
- No equivale a «quiero mar» como petición independiente.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «un alojamiento frente al mar»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La localización relativa describe una condición del alojamiento; no autoriza descomponerla en dos gustos.

---

### Caso: 08
**Uso:** ayuda
**Fenómeno evaluado:** Relación ternaria

**Consulta:**
> Busco una cabaña entre el bosque y el río.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «una cabaña»
  Predicado literal: «entre»
  Referentes: «el bosque», «el río»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «una cabaña entre el bosque y el río»

**No debe interpretarse como:**
- «y» separa los referentes, no es el predicado espacial.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «una cabaña entre el bosque y el río»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La preposición «entre» exige conservar ambos referentes.

---

### Caso: 09
**Uso:** ayuda
**Fenómeno evaluado:** Relación y preferencia independiente

**Consulta:**
> Quiero comida regional y un hotel cerca del centro.

**Intención esperada:**
- Peticiones independientes: «comida regional»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «un hotel»
  Predicado literal: «cerca del»
  Referentes: «centro»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «un hotel cerca del centro»

**No debe interpretarse como:**
- «centro» no es automáticamente un atractivo buscado por separado.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «comida regional»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «un hotel cerca del centro»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La comida es una petición autónoma y la cercanía condiciona al hotel.

---

### Caso: 10
**Uso:** ayuda
**Fenómeno evaluado:** Relación y exclusión

**Consulta:**
> Busco hospedaje junto a un lago, pero excluye Valle de Bravo.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: «Valle de Bravo»
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «hospedaje»
  Predicado literal: «junto a»
  Referentes: «un lago»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «hospedaje junto a un lago»

**No debe interpretarse como:**
- «excluye Valle de Bravo» no describe una relación espacial.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: «Valle de Bravo»
- Condiciones entendidas pero no puntuables: «hospedaje junto a un lago»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Una relación espacial convive con el descarte explícito de un destino.

---

### Caso: 11
**Uso:** ayuda
**Fenómeno evaluado:** Modificador obligatorio

**Consulta:**
> Necesito obligatoriamente hoteles accesibles.

**Intención esperada:**
- Peticiones independientes: «hoteles accesibles»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**Señales de alcance:**
- Tipo: obligatoria
  Texto literal: «obligatoriamente»
  A qué petición afecta: «hoteles accesibles»

**No debe interpretarse como:**
- No inferir una ciudad o una relación espacial ausente.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «hoteles accesibles»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La obligatoriedad tiene alcance sobre la única petición expresada.

---

### Caso: 12
**Uso:** ayuda
**Fenómeno evaluado:** Modificador flexible

**Consulta:**
> Preferiría visitar jardines botánicos, si se puede.

**Intención esperada:**
- Peticiones independientes: «jardines botánicos»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**Señales de alcance:**
- Tipo: flexible
  Texto literal: «si se puede»
  A qué petición afecta: «jardines botánicos»

**No debe interpretarse como:**
- «si se puede» no debe tratarse como requisito rígido.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «jardines botánicos»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- El usuario expresa un deseo condicionado por disponibilidad o posibilidad, sin imponerlo.

---

### Caso: 13
**Uso:** ayuda
**Fenómeno evaluado:** Prioridad

**Consulta:**
> Lo más importante para mí son los museos; también quiero cafeterías.

**Intención esperada:**
- Peticiones independientes: «los museos», «cafeterías»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**Señales de alcance:**
- Tipo: prioridad
  Texto literal: «Lo más importante»
  A qué petición afecta: «los museos»

**No debe interpretarse como:**
- La prioridad no convierte «cafeterías» en rechazo.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «los museos», «cafeterías»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La expresión de importancia solo modifica la petición sobre museos.

---

### Caso: 14
**Uso:** ayuda
**Fenómeno evaluado:** Alternativa no decidida

**Consulta:**
> No sé si visitar Mérida o Campeche.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: «Mérida o Campeche»

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- No seleccionar una ciudad como ubicación ya decidida.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: «Mérida o Campeche»

**Justificación breve:**
- La alternativa está explícitamente abierta y ninguna opción queda confirmada.

---

### Caso: 15
**Uso:** ayuda
**Fenómeno evaluado:** Expresión subjetiva

**Consulta:**
> Quiero un lugar con buena vibra.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: «buena vibra»

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- No traducir «buena vibra» a tranquilidad, vida nocturna ni seguridad.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: «buena vibra»

**Justificación breve:**
- El criterio es subjetivo y no se puede concretar sin aclaración.

---

### Caso: 16
**Uso:** ayuda
**Fenómeno evaluado:** Repetición

**Consulta:**
> Quiero una plaza cerca de un museo y un restaurante cerca de la plaza.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «una plaza»
  Predicado literal: «cerca de»
  Referentes: «un museo»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «una plaza cerca de un museo»
- Sujeto: «un restaurante»
  Predicado literal: «cerca de»
  Referentes: «la plaza»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «un restaurante cerca de la plaza»

**No debe interpretarse como:**
- No fusionar «una plaza» y «la plaza» como si la identidad estuviera confirmada.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «una plaza cerca de un museo», «un restaurante cerca de la plaza»
- Información que requiere aclaración: «una plaza / la plaza»

**Justificación breve:**
- El término se repite en dos relaciones, pero la correferencia no está garantizada.

---

### Caso: 17
**Uso:** ayuda
**Fenómeno evaluado:** Negación sin exclusión de destino

**Consulta:**
> Busco actividades al aire libre, sin multitudes.

**Intención esperada:**
- Peticiones independientes: «actividades al aire libre»
- Rechazos independientes: «sin multitudes»
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «sin multitudes» no descarta una ciudad o un destino.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «actividades al aire libre»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Se rechaza una condición de la experiencia, no un lugar nombrado.

---

### Caso: 18
**Uso:** ayuda
**Fenómeno evaluado:** Sin relación explícita

**Consulta:**
> Me gustan los festivales, los teatros y los conciertos.

**Intención esperada:**
- Peticiones independientes: «los festivales», «los teatros», «los conciertos»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- La enumeración no crea relaciones entre los tres intereses.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «los festivales», «los teatros», «los conciertos»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- No hay preposiciones espaciales o contextuales que vinculen conceptos.

