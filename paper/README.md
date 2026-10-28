# Notas de uso 
Aquí les dejare notas de uso.
Primero, verán las siguiente estructura de carpets 
```txt 
mi-articulo/
├── llncs.cls
├── splncs04.bst
├── main.tex
├── references.bib
├── compile.sh
├── figures/
│   ├── architecture.pdf
│   └── results.png
├── tables/
│   └── results.tex
└── README.md
```

## Introducción por parte de springer
Dear llncs user,
The files in this directory belong to the LaTeX2e package 
for Springer's Lecture Notes in Computer Science (LNCS) and 
other proceedings book series.
It consists of the following files:
  history.txt        the version history of the package
  llncs.cls          the LaTeX2e document class
  samplepaper.tex    a sample paper
  fig1.eps           a figure used in the sample paper
  llncsdoc.pdf       the documentation of the class (PDF version)
  splncs04.bst       current LNCS BibTeX style with alphabetic sorting
> [!IMPORTANT]
> Antes había un archivo readme.txt que incluía esta breve descripción por parte de Springer.


## Instalación

> [!WARNING]
> Al haber ya hecho merge, asegurense de tener en su sistema lo siguiente 

```bash 
sudo apt update
sudo apt install latexmk texlive-latex-recommended \
                textlive-latex-extra texlive-fonts-recommended \
              texlive-bibtex-extra 
```
Y luego checan si fue instalado correctamente
```bash
latexmk -v 
pdflatex --version 
bibtex --version 
```

## Compilación 
Teniendo ya esos paquetes, pueden utilizar el script llamado `compile.sh`, que contiene los comandos necesarios para poder compilar y generar el archivo pdf 
