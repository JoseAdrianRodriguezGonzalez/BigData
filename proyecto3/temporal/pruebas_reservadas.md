# Casos reservados de prueba

### Caso: 01
**Uso:** prueba reservada
**Fenómeno evaluado:** Deseo simple sin relación

**Consulta:**
> Me interesan los sitios arqueológicos.

**Intención esperada:**
- Peticiones independientes: «los sitios arqueológicos»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- No atribuirle una ubicación ausente.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «los sitios arqueológicos»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Solo aparece una categoría turística deseada.

---

### Caso: 02
**Uso:** prueba reservada
**Fenómeno evaluado:** Conjunción

**Consulta:**
> Quisiera probar antojitos locales e ir a espectáculos culturales.

**Intención esperada:**
- Peticiones independientes: «probar antojitos locales», «ir a espectáculos culturales»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «e» no es una relación espacial.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «probar antojitos locales», «ir a espectáculos culturales»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Dos actividades son solicitadas de forma coordinada.

---

### Caso: 03
**Uso:** prueba reservada
**Fenómeno evaluado:** Deseo y rechazo

**Consulta:**
> Me gustaría hacer rutas en bicicleta, pero sin pendientes pronunciadas.

**Intención esperada:**
- Peticiones independientes: «hacer rutas en bicicleta»
- Rechazos independientes: «sin pendientes pronunciadas»
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «pero» no une entidades en una relación espacial.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «hacer rutas en bicicleta»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La condición negativa afecta a las rutas, no a un destino específico.

---

### Caso: 04
**Uso:** prueba reservada
**Fenómeno evaluado:** Exclusión de destino

**Consulta:**
> Busco playas tranquilas; no quiero visitar Cancún.

**Intención esperada:**
- Peticiones independientes: «playas tranquilas»
- Rechazos independientes: Ninguna
- Exclusiones de destino: «Cancún»
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «no quiero visitar Cancún» no es una relación entre playa y ciudad.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «playas tranquilas»
- Filtros de ubicación o exclusión: «Cancún»
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La ciudad se descarta literalmente y la petición positiva permanece.

---

### Caso: 05
**Uso:** prueba reservada
**Fenómeno evaluado:** Ubicación deseada

**Consulta:**
> Quisiera visitar viñedos en Querétaro.

**Intención esperada:**
- Peticiones independientes: «visitar viñedos»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: «Querétaro»
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «viñedos»
  Predicado literal: «en»
  Referentes: «Querétaro»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «viñedos en Querétaro»

**No debe interpretarse como:**
- «en Querétaro» no establece que todos los viñedos estén allí.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «visitar viñedos»
- Filtros de ubicación o exclusión: «Querétaro»
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- El lugar deseado y la preposición locativa constan expresamente.

---

### Caso: 06
**Uso:** prueba reservada
**Fenómeno evaluado:** Deseo, exclusión y conjunción

**Consulta:**
> Me interesan los cenotes y las zonas arqueológicas; evita Tulum.

**Intención esperada:**
- Peticiones independientes: «los cenotes», «las zonas arqueológicas»
- Rechazos independientes: Ninguna
- Exclusiones de destino: «Tulum»
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «y» no es una relación y «evita Tulum» no es un predicado espacial.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «los cenotes», «las zonas arqueológicas»
- Filtros de ubicación o exclusión: «Tulum»
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Dos categorías separadas coexisten con la exclusión del destino.

---

### Caso: 07
**Uso:** prueba reservada
**Fenómeno evaluado:** Relación binaria

**Consulta:**
> Quiero una posada a orillas del río.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «una posada»
  Predicado literal: «a orillas del»
  Referentes: «río»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «una posada a orillas del río»

**No debe interpretarse como:**
- «río» no debe convertirse en una petición independiente de actividades acuáticas.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «una posada a orillas del río»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La locución solo expresa la ubicación relativa de la posada.

---

### Caso: 08
**Uso:** prueba reservada
**Fenómeno evaluado:** Relación ternaria

**Consulta:**
> Me gustaría una terraza entre la iglesia y el mercado.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «una terraza»
  Predicado literal: «entre»
  Referentes: «la iglesia», «el mercado»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «una terraza entre la iglesia y el mercado»

**No debe interpretarse como:**
- No convertir «y» en una segunda relación.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «una terraza entre la iglesia y el mercado»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Ambos referentes forman la misma relación introducida por «entre».

---

### Caso: 09
**Uso:** prueba reservada
**Fenómeno evaluado:** Relación y preferencia independiente

**Consulta:**
> Busco talleres artesanales y una cafetería al lado del parque.

**Intención esperada:**
- Peticiones independientes: «talleres artesanales»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «una cafetería»
  Predicado literal: «al lado del»
  Referentes: «parque»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «una cafetería al lado del parque»

**No debe interpretarse como:**
- No inferir que se solicitan actividades dentro del parque.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «talleres artesanales»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «una cafetería al lado del parque»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La primera preferencia es autónoma; la segunda describe una condición de localización.

---

### Caso: 10
**Uso:** prueba reservada
**Fenómeno evaluado:** Relación y exclusión

**Consulta:**
> Me interesa un hostal cerca de la estación, pero descarta Puebla.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: «Puebla»
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «un hostal»
  Predicado literal: «cerca de»
  Referentes: «la estación»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «un hostal cerca de la estación»

**No debe interpretarse como:**
- «descarta Puebla» no es una relación del hostal con Puebla.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: «Puebla»
- Condiciones entendidas pero no puntuables: «un hostal cerca de la estación»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La proximidad es una condición distinta de la exclusión.

---

### Caso: 11
**Uso:** prueba reservada
**Fenómeno evaluado:** Modificador obligatorio

**Consulta:**
> Es indispensable encontrar restaurantes veganos.

**Intención esperada:**
- Peticiones independientes: «restaurantes veganos»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**Señales de alcance:**
- Tipo: obligatoria
  Texto literal: «Es indispensable»
  A qué petición afecta: «restaurantes veganos»

**No debe interpretarse como:**
- No deducir una ubicación ni otra condición no escrita.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «restaurantes veganos»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La señal de obligatoriedad se aplica al restaurante especificado.

---

### Caso: 12
**Uso:** prueba reservada
**Fenómeno evaluado:** Modificador flexible

**Consulta:**
> Me vendría bien algún paseo en barco, aunque no es necesario.

**Intención esperada:**
- Peticiones independientes: «algún paseo en barco»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**Señales de alcance:**
- Tipo: flexible
  Texto literal: «aunque no es necesario»
  A qué petición afecta: «algún paseo en barco»

**No debe interpretarse como:**
- «aunque no es necesario» no expresa rechazo del paseo.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «algún paseo en barco»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La solicitud positiva se formula como prescindible.

---

### Caso: 13
**Uso:** prueba reservada
**Fenómeno evaluado:** Prioridad

**Consulta:**
> Sobre todo quiero visitar monumentos; también me interesan las ferias.

**Intención esperada:**
- Peticiones independientes: «visitar monumentos», «las ferias»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**Señales de alcance:**
- Tipo: prioridad
  Texto literal: «Sobre todo»
  A qué petición afecta: «visitar monumentos»

**No debe interpretarse como:**
- No aplicar «Sobre todo» a «las ferias».

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «visitar monumentos», «las ferias»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La frase de prioridad recae únicamente en la visita a monumentos.

---

### Caso: 14
**Uso:** prueba reservada
**Fenómeno evaluado:** Alternativa no decidida

**Consulta:**
> Estoy entre viajar a Guanajuato o a Zacatecas; todavía no decido.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: «Guanajuato o a Zacatecas»

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «entre» aquí expresa indecisión, no posición espacial entre dos destinos.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: «Guanajuato o a Zacatecas»

**Justificación breve:**
- La formulación explicita que la selección está pendiente; «entre» no describe una ubicación.

---

### Caso: 15
**Uso:** prueba reservada
**Fenómeno evaluado:** Expresión subjetiva

**Consulta:**
> Busco un destino que se sienta auténtico.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: «auténtico»

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- No interpretar «auténtico» como rural, barato o poco turístico.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: «auténtico»

**Justificación breve:**
- La cualidad no tiene definición operacional en el enunciado.

---

### Caso: 16
**Uso:** prueba reservada
**Fenómeno evaluado:** Repetición

**Consulta:**
> Quiero un mirador frente a una iglesia y una banca detrás del mirador.

**Intención esperada:**
- Peticiones independientes: Ninguna
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Sujeto: «un mirador»
  Predicado literal: «frente a»
  Referentes: «una iglesia»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «un mirador frente a una iglesia»
- Sujeto: «una banca»
  Predicado literal: «detrás del»
  Referentes: «mirador»
  Intención de la cláusula: solicitud
  Fragmento completo que respalda la relación: «una banca detrás del mirador»

**No debe interpretarse como:**
- No introducir equivalencias técnicas entre «un mirador» y «del mirador».

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: Ninguna
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: «un mirador frente a una iglesia», «una banca detrás del mirador»
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- El mismo concepto reaparece como sujeto y referente, en dos relaciones literales.

---

### Caso: 17
**Uso:** prueba reservada
**Fenómeno evaluado:** Negación sin exclusión de destino

**Consulta:**
> Quiero paseos guiados, no recorridos nocturnos.

**Intención esperada:**
- Peticiones independientes: «paseos guiados»
- Rechazos independientes: «no recorridos nocturnos»
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- «no recorridos nocturnos» no significa excluir una ciudad.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «paseos guiados»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- La negación rechaza una modalidad de recorrido.

---

### Caso: 18
**Uso:** prueba reservada
**Fenómeno evaluado:** Sin relación explícita

**Consulta:**
> Prefiero balnearios, mercados y centros culturales.

**Intención esperada:**
- Peticiones independientes: «balnearios», «mercados», «centros culturales»
- Rechazos independientes: Ninguna
- Exclusiones de destino: Ninguna
- Ubicaciones solicitadas: Ninguna
- Expresiones ambiguas o no resueltas: Ninguna

**Relaciones explícitas:**
- Ninguna

**No debe interpretarse como:**
- La coma y «y» no expresan cercanía ni dependencia.

**Resultado esperado para el recomendador:**
- Preferencias independientes que sí podría usar: «balnearios», «mercados», «centros culturales»
- Filtros de ubicación o exclusión: Ninguna
- Condiciones entendidas pero no puntuables: Ninguna
- Información que requiere aclaración: Ninguna

**Justificación breve:**
- Tres categorías aparecen sin vínculo relacional explícito.

