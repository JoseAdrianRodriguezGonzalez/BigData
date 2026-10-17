#!/usr/bin/env bash

# Diagnóstico básico de red para nodos Linux.
# Uso: ./netdiag.sh [interfaz] [IP_de_otro_nodo]

set -u

IFACE="${1:-$(ip -o route show default | awk 'NR==1 {print $5}')}"
PEER="${2:-}"

if [[ -z "$IFACE" || ! -e "/sys/class/net/$IFACE" ]]; then
  echo "ERROR: no se encontró la interfaz: ${IFACE:-ninguna}"
  echo "Interfaces disponibles:"
  ip -br link
  exit 1
fi

PASS=0
WARN=0
FAIL=0

ok() {
  printf '[ OK ] %s\n' "$*"
  ((PASS += 1))
}
warn() {
  printf '[WARN] %s\n' "$*"
  ((WARN += 1))
}
fail() {
  printf '[FAIL] %s\n' "$*"
  ((FAIL += 1))
}
info() { printf '[INFO] %s\n' "$*"; }

section() {
  printf '\n--- %s ---\n' "$1"
}

section "1. Interfaz física / enlace"

FLAGS="$(ip -o link show dev "$IFACE")"
MAC="$(cat "/sys/class/net/$IFACE/address")"
STATE="$(cat "/sys/class/net/$IFACE/operstate")"
CARRIER="$(cat "/sys/class/net/$IFACE/carrier" 2>/dev/null || echo 0)"

info "Interfaz: $IFACE"
info "MAC: $MAC"
info "Estado: $STATE"
info "Flags: $FLAGS"

if [[ "$FLAGS" == *"<"*UP* ]]; then
  ok "Interfaz administrativamente habilitada"
else
  fail "Interfaz deshabilitada"
fi

if [[ "$CARRIER" == "1" ]]; then
  ok "Enlace físico detectado (carrier=1)"
else
  fail "Sin enlace físico; revisar cable, puerto o adaptador"
fi

section "2. Direccionamiento IP"

if ip -4 -o addr show dev "$IFACE" scope global |
  grep -q .; then
  ip -4 -o addr show dev "$IFACE" scope global |
    awk '{print "IPv4: " $4}'
  ok "Existe una IPv4 global"
else
  fail "No hay IPv4 global en $IFACE"
fi

ip -6 -o addr show dev "$IFACE" scope global |
  awk '{print "IPv6: " $4}'

section "3. Enrutamiento"

ROUTE="$(ip -4 route show default dev "$IFACE")"

if [[ -n "$ROUTE" ]]; then
  info "$ROUTE"
  ok "Existe una ruta IPv4 predeterminada por esta interfaz"
  GW="$(awk '{for(i=1;i<=NF;i++) if($i=="via"){print $(i+1); exit}}' <<<"$ROUTE")"
else
  warn "No hay ruta IPv4 predeterminada por $IFACE"
  GW=""
fi

section "4. Gateway"

if [[ -n "${GW:-}" ]]; then
  if ping -I "$IFACE" -c 2 -W 2 "$GW" >/dev/null 2>&1; then
    ok "Gateway responde: $GW"
  else
    warn "Gateway sin respuesta ICMP: $GW"
    info "Puede bloquear ping; comprobar ARP y conectividad adicional"
  fi

  ip neigh show dev "$IFACE" |
    awk -v gw="$GW" '$1==gw {print "Vecino del gateway: " $0}'
else
  warn "No se puede probar el gateway IPv4"
fi

section "5. Ethernet y velocidad"

if command -v ethtool >/dev/null 2>&1; then
  ETHTOOL="$(ethtool "$IFACE" 2>/dev/null || true)"
  grep -E 'Speed:|Duplex:|Auto-negotiation:|Link detected:' \
    <<<"$ETHTOOL" || true
else
  warn "ethtool no instalado; velocidad no comprobada"
fi

section "6. Bridge Linux"

if command -v bridge >/dev/null 2>&1; then
  BRIDGE_INFO="$(bridge link show dev "$IFACE" 2>/dev/null || true)"
  if [[ -n "$BRIDGE_INFO" ]]; then
    info "$BRIDGE_INFO"
    if grep -q 'master ' <<<"$BRIDGE_INFO"; then
      ok "La interfaz pertenece a un bridge Linux"
    else
      info "No aparece asociada a un bridge Linux"
    fi
  else
    info "Sin información de bridge para $IFACE"
  fi
else
  warn "Comando bridge no disponible"
fi

section "7. DNS e Internet"

if getent ahosts deb.debian.org >/dev/null 2>&1; then
  ok "Resolución DNS funcional para deb.debian.org"
else
  warn "No se pudo resolver deb.debian.org"
fi

if ping -I "$IFACE" -c 2 -W 2 1.1.1.1 >/dev/null 2>&1; then
  ok "IP externa responde por ICMP (1.1.1.1)"
else
  warn "Sin respuesta ICMP de 1.1.1.1"
fi

section "8. Comunicación con otro nodo"

if [[ -n "$PEER" ]]; then
  if ping -I "$IFACE" -c 2 -W 2 "$PEER" >/dev/null 2>&1; then
    ok "Nodo accesible por ICMP: $PEER"
  else
    fail "Nodo sin respuesta ICMP: $PEER"
  fi
else
  info "Omitido: ejecuta ./netdiag.sh $IFACE IP_DEL_NODO"
fi

section "Resumen"

printf 'OK: %d | Advertencias: %d | Fallos: %d\n' \
  "$PASS" "$WARN" "$FAIL"
