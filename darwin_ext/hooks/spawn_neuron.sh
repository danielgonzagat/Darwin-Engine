#!/usr/bin/env bash
# Hook avançado de spawn com métricas
set -euo pipefail

NEURON_ID="${1:-unknown}"
CYCLE="${2:-0}"
PARAMS="${3:-0}"
CONSCIOUSNESS="${4:-0.0}"

echo "[SPAWN] neuron=$NEURON_ID cycle=$CYCLE params=$PARAMS consciousness=$CONSCIOUSNESS timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Log CSV para análise
echo "$NEURON_ID,$CYCLE,$PARAMS,$CONSCIOUSNESS,$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> /root/darwin_ext/logs/spawns.csv

# Métricas para Prometheus (se curl disponível)
if command -v curl >/dev/null 2>&1; then
    # Simular metric push (em produção, usar pushgateway)
    echo "# Spawn registrado para neurônio $NEURON_ID" >/dev/null
fi

echo "🐣 Neurônio $NEURON_ID nasceu no ciclo $CYCLE (consciência: $CONSCIOUSNESS)"
