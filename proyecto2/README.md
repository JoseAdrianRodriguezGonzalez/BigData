# Proyecto 2: Rest-mex 

En estre poryecto vamos a trabajar unicamente con scala en spark.
Y se tomara en cuenta las siguientes tareas
* Información general del conjunto: número de registros, variables, tipos de datos, valores faltantes, etc.
* Balance de las clases: distribución de las variables Type y Polarity (cuántas muestras hay por cada categoría).
* Tópicos: temas recurrentes detectados en las reseñas.
* Destinos más populares: aquellos con mayor número de reseñas.
* Principales quejas identificadas en los textos.
* Fortalezas destacadas por los usuarios.

Les muestro y adjunto el articulo que subi en el 2026 del RestMEX, aunque el problema es diferente de generacion de texto, pero la idea si tiene cosas muy similares. [Articulo](./docs/Hybrid_Markov_BERT_Approach_For_Synthetic_Comment_Generation.pdf). 

Son seis parte,así que perfectamente se pueden repartir en 6 personas


aquí les dejo el repositorio de BERTopic
[BERTopic](https://github.com/MaartenGr/BERTopic)

# Configuración del entorno
>[!CAUTION]
> Un IDE les ahorra todas estas instalaciones


Este proyecto utiliza:

* **Java 21**
* **Scala 2.12**
* **sbt**
* **Apache Spark 3.5.1**

## 1. Instalar Java

Se requiere **JDK 21**.

### Linux — Debian/Ubuntu

```bash
sudo apt update
sudo apt install openjdk-21-jdk
```

Comprobar:

```bash
java -version
```

Debe aparecer una versión `21.x`.

### Windows

Instalar un JDK 21, por ejemplo desde [Eclipse Temurin](https://adoptium.net/).
O pueden instalarlo desde el sitio web directo buscando JDK 

Después comprobar desde PowerShell:

```powershell
java -version
```

---

## 2. Instalar Scala

Se requiere **Scala 2.12**.

La forma recomendada es utilizar **Coursier**, que permite instalar Scala y las herramientas relacionadas. Ademas de que el scala, no estaria de manera global en la terminal, sino que estaria como un entorno. 

### Linux/macOS

Instalar Coursier siguiendo su documentación oficial y después:

Para instalar coursier en sistemas basados en debian, se hace de la siguiente manera

```bash
  curl -fLo cs.gz https://github.com/coursier/launchers/raw/master/cs-x86_64-pc-linux.gz
  gzip -d cs-x86_64-pc-linux.gz
  chmod +x cs
  ./cs setup
```
```
```

Si en dado caso, al hacer este ultimo paso, no lo agrega al path, coloquen lo siguiente 

```bash

echo 'export PATH="$HOME/.local/share/coursier/bin:$PATH"' >> ~/.bashrc
```
```
```
Y sourcen, con 

```bash
source ~/.bashrc
```
```
```

Si su shell es bash, si otra, puede que tengan que buscar su archivo de shell respectivo, ya sea si `zsh` o `fish`. En dado caso, ya con esto, automaticamente les instala scala.  y lo pueden comprobar solamente
Comprobar:

```bash
scala -version
```

Si hubiera un error, entonces prueben instalando manualmente
```bash
cs install scala
```



---

## 3. Instalar sbt

`sbt` es el sistema de construcción utilizado por el proyecto.
Inclusive, al haber instaldo courser, ya se instala  `sbt`
Comprobar:

```bash
sbt --version
```

En Windows se puede instalar desde la página oficial de sbt.

---

## 4. Apache Spark

No es necesario instalar Spark globalmente si el proyecto utiliza las dependencias definidas en `build.sbt`. Spark se define en build.sbt

Las dependencias de Spark se especifican directamente en:

```text
build.sbt
```

Por ejemplo:

```scala
libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % "3.5.1",
  "org.apache.spark" %% "spark-sql"  % "3.5.1"
)
```
Y de esa forma, pueden ir cargando las dependencias que vayan necesitando 
`sbt` descargará automáticamente las dependencias necesarias.

---

## 5. Clonar el repositorio

```bash
git clone https://github.com/JoseAdrianRodriguezGonzalez/BigData.git
cd proyecto2/
```

---

## 6. Descargar las dependencias

Desde la raíz del proyecto,( osea, en la carpeta proyecto2):

```bash
sbt update
```

Esto descargará Scala, Spark y las demás dependencias especificadas en `build.sbt`.

---

## 7. Compilar

```bash
sbt compile
```

Si la compilación termina correctamente, el entorno está configurado.

---

## 8. Ejecutar

```bash
sbt run
```

También se puede abrir una consola interactiva de sbt:

```bash
sbt
```

y posteriormente:

```text
compile
run
```

## Versiones utilizadas

| Herramienta  | Versión |
| ------------ | ------- |
| Java         | 21      |
| Scala        | 2.12.18 |
| Apache Spark | 3.5.1   |
| sbt          | 1.x     |


>[!NOTE]
> **Nota:** No subir al repositorio las carpetas generadas por sbt (`target/`) ni archivos específicos de los IDEs. Utilizar el `.gitignore` incluido en el proyecto.

## Notas de creacion de archivos
para un proyecto en scala, por lo general, se crea un `src/main` y es el codigo principal, si quieres ahcer otra carpeta al nivel de main, por lo general es otro tipo de configuracion y esta pensado para realizar pruebas unitarias. Dentro de `src/main`, se coloca el lenguaje de programacion, como sbt permite compilar lenguaje java, kotlin y scala, no necesitas hacer el javac y java, sbt se encarga de eso y de abstraerlo para estos tres lenguajes, pero el estandar indica, que es mas recomendable que si usas un lenguaje distinto, lo indiques como `src/main/scala` o `src/main/java` y adentro de esas carpetas, coloquen todas las carpetas necesarias para su proyecto. Igual un idea como IntellIJ Idea o eclipse ya les ahorraria todas las instalaciones
