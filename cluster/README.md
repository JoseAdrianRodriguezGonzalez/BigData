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
![Tutorial](./network/how-to-crimp-rj45-connector.jpg)

La imagen que se muestra es el mejor tutorial, solamente que se necesita otra imaggen pare describir el paso 4 

1. Primeramente, tienes que cortar la cobertura del cable utp, cuidando de no cortar el UTP, por si mismo, lo recomendable es recortar hasta 3.8 cm o un poquito mas del componente RJ45,(que es el plastico que permite coenctar los dispositivos)

2. Segundo,Desamarra y separa los cables y dependiendo del cable, tendran o un hilo de seguimiento o un plastico, recortalo lo más pequeño posible. 





> [!WARNING]
> Después, para el paso 3, la recomendación es que antes tomes de referencia la imagen ![conexion](./network/rj45.png), esto indica como debes de colocar los cables en los conectores del RJ45, asegurate que los dientes de metal esten mirando hacia arriba. Dependiendo de lo que vayas a conectar debes de seguir uno u otro patrón, aunque en hardware moderno, ya no hay problema con eso, y por lo general maneja el estándar T-568B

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

Esta sección es importante, por que de aquí se definirán las siguientes fases, y es que, aquí se comenzará a definir nuestra topología lógica, y para la cantidad de computadoras que se desea conectar, podemos definir una red privada. Aqui el uso de un router externo es importante, sin embargo, para experimentos iniciales, podemos seguir instanciandonos de un router de la casa global


## Capa 4

Para la capa 4, una forma de comprobarlo es con el paquete `iperf3`, este permite que el nodo maestro, pueda reibir peticiones, y verificar si esas peticiones si son enviadas, si son recibidas, y los puertos.
Para esta capa, se deben de realizar varios experimentos, el primero. En la computadora maestra, que tiene un sistema operativo debe de ejecutar
```bash
sudo apt install iperf3 
iperf3 -s 
```

Por medio de esto, indicamos que el será el servidor. Ahora cada nodo, prueba 
lo siguiente 

```bash
iperf3 -c IP_DEL_SERVIDOR 
```

Esa ip la pueden encontrar ejecutando en ese servidor el archvio de aqui llamada `netdiag.sh` o `ip -br addr`
Ese comando, mide el rendimiento TCP  entre los equipos

```bash
iperf3 -c IP_DEL_SERVIDOR -R 
```

Ahora con ese comando, puedes ver el flujo inverso.
Y para observar conexiones simultaneas 

```bash
iperf3 -c IP_DEL_SERVIDOR  -P 4 
```

Se puede adicionalmente probar el UDP y la pérdida de paquetes con iperf3,
```bash
iperf3 -c IP_DEL_SERVIDOR -u -b 20M -t 30  
```
Esta prueba envia UDP  a 20 megabits por segundo durante 30 segundos, puedes enviar mas pero depende de la velocidad de transferencia que tenga tu dispositivo yl que te haay dicho netdiag

4. Verificar puertos TCP
Además de medir el rendimiento, vamos a comprobar que puedes establecer conexiones TCP.
En Debian, con iperf3 -s todavía en ejecución, desde Arch ejecuta:
```bash
nc -vz -w 3 IP_DE_DEBIAN 5201
```
Si nc no está instalado:
- Debian: ` sudo apt install netcat-openbsd`
- Arch: ` sudo pacman -S openbsd-netcat` 
- Gentoo: puedes instalar netcat según el paquete disponible en tu perfil.
- NixOS: `nix-shell -p netcat-openbsd `

## Capa 5
Para esta capa y la siguiente, no existe como tal, una separación real en linux, y la mejor forma que se puede comprobar es con la capa 7, ya que ahí directamente podemos hacer envios y trasnferencias de archivos, con esto se comprueba que la capa 5,6 y 7 están correctas y listo para montar un cluster de apache spark 
Y finalmente 

```bash 
ss -lntp | grep 5201
```
 Esto en el servidor o computadora maestra aun ejecutando iperf3 

## Capa 6
Lo mencionado anterior

## Capa 7

Como funcionara inicialmente:

```mermaid
flowchart LR
    A["Arch Linux<br/>Cliente SSH"] -->|"TCP · Puerto 22"| B["Debian<br/>Servidor SSH"]
    C["Gentoo<br/>Cliente SSH"] -->|"TCP · Puerto 22"| B
    D["NixOS<br/>Cliente SSH"] -->|"TCP · Puerto 22"| B
    B --> E["Shell remota<br/>Comandos y administración"]

    classDef client fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef server fill:#dcfce7,stroke:#16a34a,color:#14532d
    class A,C,D client
    class B,E server
```


Para instalar ssh,se hace asi en sistemas basados en debian 
```bash 
sudo apt update
sudo apt install openssh-server openssh-client
sudo systemctl enable --now ssh
```
Sistemas basados en arch 
```bash
sudo pacman -S openssh
sudo systemctl enable --now sshd
```
Gentoo 
```bash 
sudo emerge --ask net-misc/openssh
sudo rc-update add sshd default
sudo rc-service sshd start
```
Nixos
```bash
services.openssh = {
  enable = true;
  settings = {
    PasswordAuthentication = true;
    PermitRootLogin = "no";
  };
};
```
Y finalmente `sudo nixos-rebuild switch` 
### Verificar que el servidor está funcionando
En cada computadora donde activaste el servidor, ejecuta el comando adecuado.
En Debian:
```bash 
systemctl status ssh
```

En Arch:
```bash 

systemctl status sshd
```


En Gentoo con OpenRC:
```bash 

sudo rc-service sshd status
```


En NixOS:
```bash 

systemctl status sshd
```


Después verifica el puerto de escucha:
```bash
sudo ss -lntp | grep ':22'
```

Obtenemos las direcciones ip, ya sea con el bash script de `netdiag.sh`.
Para mandar algo, o hacer una conexion, uno hace lo siguiente
```bash 
ssh USUARIO@IP
```
Es decir, el USUARIO, es el nombre del usuario que tiene la computadora a la que se va a acceder y la direccion IP, es la IP que tiene ese ordenador.
Antes, cuando es la primera conexión, te dará una advertencia, y lo primero que debes de hacer es validar que el fingerprint que te da la advertencia, sea el mismo que tenga la computadora que recibira la peticion. Para esto, debes de ejecutar el siguiente comando
```bash
sudo ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

Y con eso, se genera la clave en el otro rodenador y de nuevo,deberas de hacer la conexion `ssh` anterior y entras, finalmente ejecutas
```bash
hostname
whoami
```
COn esto, ya aseguras que tienes una conexion ssh con la otra comptuadroa.
Ahora, para mandar un archivo
```bash
echo "Prueba de conectividad Arch-Debian" > prueba_cluster.txt
```

Luego, se calcula su hash
```bash
sha256sum prueba_cluster.txt
```

Y finalmente se transfiere
```bash
scp prueba_cluster.txt USUARIO@IP:~/
```

Lo vamos a mandar al directorio raiz, pero puede ser al que gustes y finalmente, verificamos su integridad

```bash
sha256sum ~/prueba_cluster.txt
cat ~/prueba_cluster.txt
```
Con estos simples pasos, puedes verficar todas las capas de OSI. Y esto se deb de realizar en cada ordenador para validar que si este funcionando todo correctamente. Los comandos casi que se repiten, solamente tener la consideración del manejador de daemons de gentoo o de distros que no usen systemd, sin embargo, lo demás, se mantiene intacto.

