# Como hacer un cluster desde cluster

En este tutorial, vendrá una guía documentada de como hacer un cluster desde cero.
Esta guía se dividirá en las 7 capas OSI, el objeto final es que un modelo se entrene en Spark, de manera distribuida, por lo que este flujo vendrá siguiendo y asegurando el funcionamiento de las 7 capas.

## Tabla de contenido
- [Capa 1](#capa-1)
- [Capa 2](#capa-2)
- [Capa 3](#capa-3)
- [Capa 4](#capa-4)
- [Capa 5](#capa-5)
- [Capa 6](#capa-6)
- [Capa 7](#capa-7)

## Capa 1
Para la capa 1 fisica , consiste en la etapa física de la conexión, es decir, tener un cable ethernet, una ponchadora, conectores RJ45, probadores de cables y finalmente tener un cable ethernet.

### Como ponchar un cable?
![Tutorial](./how-to-crimp-rj45-connector.jpg)

La imagen que se muestra es el mejor tutorial, solamente que se necesita otra imaggen pare describir el paso 4 

1. Primeramente, tienes que cortar la cobertura del cable utp, cuidando de no cortar el UTP, por si mismo, lo recomendable es recortar hasta 3.8 cm o un poquito mas del componente RJ45,(que es el plastico que permite coenctar los dispositivos)

2. Segundo,Desamarra y separa los cables y dependiendo del cable, tendran o un hilo de seguimiento o un plastico, recortalo lo más pequeño posible. 





> [!WARNING]
> Después, para el paso 3, la recomendación es que antes tomes de referencia la imagen ![conexion](./rj45.png), esto indica como debes de colocar los cables en los conectores del RJ45, asegurate que los dientes de metal esten mirando hacia arriba. Dependiendo de lo que vayas a conectar debes de seguir uno u otro patrón, aunque en hardware moderno, ya no hay problema con eso, y por lo general maneja el estándar T-568B

4. Ya que te aseguraste de ordenar y emparejarlos, recorta los cables al punto que queden nivelados todos, ya que si un cables es más grande que otro, puede hacer que no empaten bien con los dientes.

5. Aqui, acorde a la imagen del tutorial,coloca el RJ45 y empuja el cable hasta que lleguen al tope fisico del RJ45. Por seguridad, es recomendable que parte del cable protector quede dentro del rj45, esto evitara problemas a futuro de que el cable UTP se llegue a romper, por eso la recomendación del tamaño de recorte.

6. Según la imagen de tutorial, la siguiente parte, es que ya teniendo colocadoos y de haber asegurado los cables, ahora se momento de crimpar. Coloca el componente de plastico en la entrada de la muesca de arriba del crimpador, tiene dos lados, uno con placa metal que presenta muescas, es aqui, donde el otro lado de ese orifico, insertas el RJ45, los diente se acomodan a esas muescas. Y crimpas.
7. Finalmente, si se tiene un tester de cables, para ver si funciona, se coloca una parte del cable en la caja mas grande del ester y el otro extremo en el mas pequeño, esto simula una conexion externa. Los ledes deben de prender del 1 al 8 seguidos, al mismo tiempo, una conexion erronea, podria ser que un led no encienda o que el led 4 de la caja mayor encienda y el led 5 de la caja chica encienda, (un ejemplo).

Teniendo esto, ahora si se puede probar conectando el cable ethernet 
Podmos obsevar el diagrama de conexión en la imagen



# Topología de red

```mermaid
flowchart TD
    R["Router"]
    S["Switch"]

    R -- "Cable Ethernet desde puerto LAN" --> S

    S --- PC1["PC 1"]
    S --- PC2["PC 2"]
    S --- PC3["PC 3"]
    S --- PC4["PC 4"]

    classDef network fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef computer fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px

    class R,S network
    class PC1,PC2,PC3,PC4 computer
```

Al haber asegurado esta conexión, podemos probar en las computadoras en linux, si esta conectando
```bash
ip link
ip addr
ip route
```


Sin embargo, para un diagnostico rapido y comprimido, pueden ejecutar `netdiag.sh` en sus sistemas linux. 
```bash
chmod +x ./netdiag.sh
./netdiag.sh
``` 


Este diagnostico te puede indicar desde que ip tienes, mac,el estado,  de la itnerfaz que detecto, el enrutamiento, y si se puede comunicar con otro nodo

Para capa 1, lo importante es la información que está en la sección de _*Interfaz fisica*_ y 4 sobre la velocidad. Sin embargo necesita un paquete llamado `ethtool`, 

> [!TIP]
> Debian
> ```bash
>  sudo apt install ethtool 
> ```
> Arch 
> ```bash
> sudo pacman -S ethtool 
> ```
> Gentoo 
> ```bash 
> sudo emerge --ask sys-apps/ethtool 
> ```
> Nixos 
> ```bash 
> sudo nano /etc/nixos/configuration.nix 
> {pkgs, ...};
> {
> environment.systemPackages = with pkgs; [ethtool];
> }
> ```

> [!IMPORTANT] 
> Lo importante a observar aqui, es la velocidad, por lo general se espera que sea de 1000 y que diga `Link detected: yes `

## Capa 2
Para la capa 2 de enlace, lo importante es obtener el valor de mac del dispositivo actual, es decir las interfaces, las direcciones IP, vecinos y rutas, esto principalmente se puede hacer con el comando `ip neigh`, pero con el script `netdiag.sh`, ademas de mencionar los resumens de mac, puedes observar los posbiles vecinos que pueden ser alcanzados, en el script, si tu colocas la ip de otro nodo 
```bash 
./netdiag.sh enp6s0 192.168.1.103
``` 

El dispositivo de consulta aprende la mac de ese nuevo dispositivo. EL primer parametro es el nombre de la interfaz que tengas de ethernet, y es importante que coloques un nombre que empiece con `enp`, ya que es el indicador de linux para decir que es una conexión por medio de ethernet. 
./netdiag.sh enp6s0 192.168.1.103
## Capa 3

Para la capa 3 de red, el script `netdiag.sh`, hace gran parte de analisis de esta sección, ya que comandos como 
```bash
ip -4 addr 
ip -6 addr 
ip -4 route 
```
Ya comprobamos la capa de enlace, ahora, esta sección nos debe de indicar nuestra dirección IPv4 e IPv6

Esta sección es importante, por que de aquí se definirán las siguientes fases, y es que, aquí se comenzará a definir nuestra topología lógica, y para la cantidad de computadoras que se desea conectar, es importante verificar con netdiag.sh sus, ips, que red están, para poder hacer la sub red

## Creación de subred 
La idea es tener una computadora que tenga doble interfaz red, una con wifi, y otra con Ethernet, para este ejemplo, la computadora que cumple con ese requisito será arch linux. Esto le permite estar conectado al internet pero a su vez, gestionar la subred creada. Para esta tarea, primero hay que confirmar que si exista forma de enlace

```bash
ip -br link 
ip -br addr 

```

Con esto, se cofirma si tenemos esos enlaces, y es importante ver que diga `wlan`
y coon `ip route`, podemos ver la manera en que la interfaz usa la computadora para la salida a internet 
```
```

Ahora, revisemos las interfaces activas
```bash
nmcli -f NAME,TYPE,DEVICE connection show --active
```

# Topologia de red final 
```mermaid 

flowchart TD
    INTERNET((Internet))
    ROUTER["Router doméstico<br/>192.168.1.254"]

    WIFI["Arch Linux<br/>wlan0 · Wi-Fi"]
    GATEWAY["Arch Linux<br/>enp0s31f6 · Ethernet"]

    SWITCH["Switch Ethernet<br/>8 puertos · No administrable"]

    DEBIAN["Nodo 1 · Debian<br/>Spark Master + Worker"]
    NODE2["Nodo 2<br/>Worker"]
    NODE3["Nodo 3<br/>Worker"]
    NODE4["Nodo 4<br/>Worker"]

    INTERNET --- ROUTER
    ROUTER -. "Wi-Fi" .-> WIFI
    WIFI --- ARCH["Mismo equipo físico: Arch Linux"]
    ARCH --- GATEWAY
    GATEWAY -- "Cable Ethernet" --> SWITCH

    SWITCH -- "Ethernet" --> DEBIAN
    SWITCH -- "Ethernet" --> NODE2
    SWITCH -- "Ethernet" --> NODE3
    SWITCH -- "Ethernet" --> NODE4

    classDef gateway fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef cluster fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef network fill:#f3f4f6,stroke:#6b7280,color:#111827

    class WIFI,GATEWAY,ARCH gateway
    class DEBIAN,NODE2,NODE3,NODE4 cluster
    class ROUTER,SWITCH network
```


## Capa 4
## Capa 5
## Capa 6


## Capa 7
