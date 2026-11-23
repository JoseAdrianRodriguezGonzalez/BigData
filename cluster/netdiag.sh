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
section "4 Velocidad Ethernet"

if sudo sh -c 'command -v ethtool >/dev/null 2>&1'; then
  ETHTOOL="$(sudo ethtool "$IFACE")"
  grep -E 'Speed:|Duplex:|Auto-negotiation:|Link detected:' \
    <<<"$ETHTOOL" || true
else
  warn "ethtool no instalado"
fi
section "5. Enlace de datos"

info "MAC local: $(cat "/sys/class/net/$IFACE/address")"

if command -v ip >/dev/null 2>&1; then
  ip neigh show dev "$IFACE"

  if [[ -n "$PEER" ]]; then
    # Genera tráfico para intentar descubrir al vecino.
    ping -I "$IFACE" -c 1 -W 2 "$PEER" >/dev/null 2>&1 || true

    NEIGH="$(ip neigh show to "$PEER" dev "$IFACE")"

    if [[ -n "$NEIGH" ]]; then
      info "$NEIGH"

      if grep -Eq 'lladdr [[:xdigit:]:]+' <<<"$NEIGH" &&
        ! grep -Eq ' (FAILED|INCOMPLETE)( |$)' <<<"$NEIGH"; then
        ok "Dirección MAC del vecino aprendida"
      else
        warn "Vecino sin una dirección MAC válida confirmada"
      fi
    else
      warn "No hay entrada del vecino $PEER en la tabla"
    fi
  else
    info "Para comprobar otro nodo: ./netdiag.sh $IFACE IP_DEL_NODO"
  fi
fi

section "6. Comunicación con otro nodo"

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
