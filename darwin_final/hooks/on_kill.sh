#!/usr/bin/env bash
echo "[KILL] neuron=$NEURON_ID round=$ROUND total_deaths=$TOTAL_DEATHS ia3_score=$IA3_SCORE timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >&2
echo "☠️ Neurônio $NEURON_ID executado (morte #$TOTAL_DEATHS)"
