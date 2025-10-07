#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Darwin IA³ - Neurogênese por Rodadas FINAL
Controlador completo com:
- Equação da Morte por neurônio (E = A ∨ C)
- Hooks integrados (spawn/kill/promote/birth10)
- WORM logging auditável
- Métricas Prometheus
- Net2Net preservando função
- Contrato IA³ rigoroso por rodada

Hooks:
  /root/darwin_final/hooks/on_spawn.sh   (env: NEURON_ID, ROUND, ACTION, HIDDEN)
  /root/darwin_final/hooks/on_kill.sh    (env: NEURON_ID, ROUND, REASON)
  /root/darwin_final/hooks/on_promote.sh (env: NEURON_ID, ROUND, DELTA)
  /root/darwin_final/hooks/on_birth10.sh (env: DEATHS_TOTAL)

WORM: /root/darwin_final/state/worm.log
Lineage: /root/darwin_final/state/lineage.json
Deaths: /root/darwin_final/state/deaths.txt
Checkpoints: /root/darwin_final/checkpoints/*.pt
"""

from __future__ import annotations
import os, time, json, signal, subprocess, random, argparse, sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import torch

# Setup paths
sys.path.append("/root/darwin_final")

# Imports locais
from ia3_neuron_v6 import IA3Neuron
from ia3_neuron_contract import evaluate_contract, IA3ContractThresholds

# Prometheus (opcional)
try:
    from prometheus_client import Gauge, Counter, start_http_server
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO GLOBAL
# ═══════════════════════════════════════════════════════════════════════════════

ROOT = Path("/root/darwin_final")
STATE = ROOT / "state"
HOOKS = ROOT / "hooks"
WORM = STATE / "worm.log"
LINEAGE = STATE / "lineage.json"
SURVIVORS = STATE / "survivors.json"
DEATHS = STATE / "deaths.txt"
CKPTDIR = ROOT / "checkpoints"

# Métricas Prometheus
if PROMETHEUS_AVAILABLE:
    # Counters
    g_rounds = Counter("darwin_rounds_total", "Total de rounds executados")
    g_births = Counter("darwin_births_total", "Total de nascimentos")
    g_deaths = Counter("darwin_deaths_total", "Total de mortes")
    g_promotions = Counter("darwin_promotions_total", "Total de promoções")
    g_mutations = Counter("darwin_mutations_total", "Total de auto-mutações")
    
    # Gauges
    g_neurons_alive = Gauge("darwin_neurons_alive", "Neurônios vivos atualmente")
    g_consciousness = Gauge("darwin_consciousness_avg", "Consciência média")
    g_survival_score = Gauge("darwin_survival_score_avg", "Score de sobrevivência médio")
    g_death_counter = Gauge("darwin_death_counter", "Contador até próximo nascimento")

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITÁRIOS
# ═══════════════════════════════════════════════════════════════════════════════

async def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Lê arquivo JSON ou retorna None"""
    try:
        return await json.loads(path.read_text())
    except Exception:
        return await None

async def _write_json(path: Path, obj: Dict[str, Any]):
    """Escreve objeto como JSON"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))

async def _append_worm(event: Dict[str, Any]):
    """Adiciona evento ao WORM log"""
    WORM.parent.mkdir(parents=True, exist_ok=True)
    
    event_complete = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "unix_time": time.time(),
        **event
    }
    
    # Converter objetos não-serializáveis para dicts
    async def make_serializable(obj):
        if hasattr(obj, '__dict__'):
            return await obj.__dict__
        elif hasattr(obj, '_asdict'):
            return await obj._asdict()
        elif isinstance(obj, (list, tuple)):
            return await [make_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return await {k: make_serializable(v) for k, v in obj.items()}
        else:
            return await obj
    
    serializable_event = make_serializable(event_complete)
    
    with WORM.open("a") as f:
        f.write(json.dumps(serializable_event, ensure_ascii=False, default=str) + "\n")

async def _run_hook(name: str, env: Dict[str, Any]):
    """Executa hook se existir"""
    script = HOOKS / name
    if script.exists() and os.access(script, os.X_OK):
        try:
            # Preparar ambiente
            hook_env = {**os.environ, **{k: str(v) for k, v in env.items()}}
            
            result = subprocess.run(
                [str(script)],
                env=hook_env,
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                output = result.stdout.strip()
                if output:
                    logger.info(f"   🔧 Hook {name}: {output}")
            else:
                logger.info(f"   🔧 Hook {name}: ❌ {result.stderr.strip()}")
        
        except subprocess.TimeoutExpired:
            logger.info(f"   🔧 Hook {name}: ⏰ Timeout")
        except Exception as e:
            logger.info(f"   🔧 Hook {name}: 💥 {e}")

async def _read_deaths() -> int:
    """Lê contador de mortes"""
    if not DEATHS.exists():
        return await 0
    try:
        return await int(DEATHS.read_text().strip())
    except Exception:
        return await 0

async def _inc_deaths() -> int:
    """Incrementa contador de mortes"""
    deaths = _read_deaths() + 1
    DEATHS.parent.mkdir(parents=True, exist_ok=True)
    DEATHS.write_text(str(deaths))
    return await deaths

# ═══════════════════════════════════════════════════════════════════════════════
# EQUAÇÃO DA MORTE DARWINIANA
# ═══════════════════════════════════════════════════════════════════════════════

async def equation_da_morte(delta_loss: float, novelty: float, ia3_passed: bool, consciousness: float,
                     beta: float = 1e-4, novelty_min: float = 1e-3, consciousness_min: float = 0.3) -> Dict[str, Any]:
    """
    Equação da Morte Darwin IA³: E(t+1) = A(t) OR C(t)
    
    A(t) = Auto-evolução comprovada: (melhoria > beta) E (passou IA³)
    C(t) = Descoberta generalizável: (novidade > tau) E (consciência > min) E (passou IA³)
    
    Args:
        delta_loss: Mudança na loss (negativo = melhoria)
        novelty: Score de novidade estrutural
        ia3_passed: Se passou no contrato IA³
        consciousness: Score de consciência neural
        beta: Limiar mínimo de melhoria
        novelty_min: Limiar mínimo de novidade
        consciousness_min: Limiar mínimo de consciência
        
    Returns:
        Dict com decisão E, componentes A/C e análise
    """
    # A(t): Auto-evolução comprovada
    improvement = -delta_loss  # Converter para positivo
    A = (improvement > beta) and ia3_passed
    
    # C(t): Descoberta generalizável  
    C = (novelty > novelty_min) and (consciousness > consciousness_min) and ia3_passed
    
    # E(t+1): Decisão final de vida/morte
    E = 1 if (A or C) else 0
    
    # Análise detalhada
    decision = "VIVE" if E == 1 else "MORRE"
    
    reasons = []
    if A:
        reasons.append(f"A(t)=1: Auto-evolução (melhoria {improvement:.6f} > {beta}, IA³ ✅)")
    if C:
        reasons.append(f"C(t)=1: Descoberta (novidade {novelty:.3f} > {novelty_min}, consciência {consciousness:.3f} > {consciousness_min}, IA³ ✅)")
    if not A and not C:
        issues = []
        if improvement <= beta:
            issues.append(f"melhoria {improvement:.6f} ≤ {beta}")
        if novelty <= novelty_min:
            issues.append(f"novidade {novelty:.3f} ≤ {novelty_min}")
        if consciousness <= consciousness_min:
            issues.append(f"consciência {consciousness:.3f} ≤ {consciousness_min}")
        if not ia3_passed:
            issues.append("contrato IA³ reprovado")
        reasons.append(f"A=0 e C=0: {', '.join(issues)}")
    
    return await {
        "E": E,
        "A": A,
        "C": C,
        "decision": decision,
        "reasons": reasons,
        "analysis": {
            "improvement": improvement,
            "novelty": novelty,
            "consciousness": consciousness,
            "ia3_passed": ia3_passed,
            "thresholds": {
                "beta": beta,
                "novelty_min": novelty_min,
                "consciousness_min": consciousness_min
            }
        }
    }

# ═══════════════════════════════════════════════════════════════════════════════
# ROUND PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

async def execute_one_round(args) -> Dict[str, Any]:
    """
    Executa UMA rodada completa de neurogênese Darwin:
    1. Spawn neurônio IA³
    2. Executa ciclo de vida completo  
    3. Avalia contrato IA³
    4. Aplica Equação da Morte
    5. Hooks e WORM logging
    6. Nascimento a cada 10 mortes
    """
    round_id = int(time.time())
    
    logger.info(f"\n{'='*80}")
    logger.info(f"🧬 ROUND DARWIN IA³ NEUROGÊNESE #{round_id}")
    logger.info(f"{'='*80}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CARREGAMENTO DE ESTADO
    # ═══════════════════════════════════════════════════════════════════════════
    
    prev_lineage = _read_json(LINEAGE)
    survivors_data = _read_json(SURVIVORS) or {"survivors": []}
    current_deaths = _read_deaths()
    
    logger.info(f"Estado: {len(survivors_data['survivors'])} sobreviventes, {current_deaths} mortes")
    logger.info(f"Próximo nascimento em: {10 - (current_deaths % 10)} mortes")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SPAWN DE NEURÔNIO
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Configuração baseada em herança ou padrão
    if prev_lineage and random.random() < 0.7:  # 70% herança
        # Herdar configuração do melhor + variação
        base_width = prev_lineage.get("width", 4)
        base_act = prev_lineage.get("act", "relu")
        
        # Variações evolutivas
        width = max(1, base_width + random.randint(-1, 2))
        activation = base_act if random.random() < 0.7 else random.choice(["relu", "tanh", "gelu", "silu"])
    else:
        # Configuração aleatória
        width = random.randint(2, 8)
        activation = random.choice(["relu", "tanh", "gelu", "silu"])
    
    # Criar neurônio
    neuron = IA3Neuron(
        in_dim=args.input_dim,
        width=width,
        act=activation
    )
    
    # Hook de spawn
    _run_hook("on_spawn.sh", {
        "NEURON_ID": neuron.neuron_id,
        "ROUND": round_id,
        "ACTION": "spawn",
        "HIDDEN": neuron.fc.out_features,
        "ACTIVATION": activation
    })
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CICLO DE VIDA COMPLETO
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n🎯 Executando ciclo de vida...")
    current_state = neuron.live_one_round(round_id, prev_lineage)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # AVALIAÇÃO CONTRATO IA³
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n🔬 AVALIANDO CONTRATO IA³...")
    
    if prev_lineage is not None:
        contract_result = evaluate_contract(prev_lineage, current_state, IA3ContractThresholds())
    else:
        # Primeira rodada: critérios relaxados
        contract_result = {
            "pass": True,
            "survival_score": 5.0,
            "consciousness_score": current_state["consciousness_score"],
            "failures": [],
            "adapt_ok": True  # Para primeira rodada
        }
    
    ia3_passed = contract_result["pass"]
    consciousness = contract_result["consciousness_score"]
    survival_score = contract_result["survival_score"]
    
    logger.info(f"   Contrato IA³: {'✅ APROVADO' if ia3_passed else '❌ REPROVADO'}")
    logger.info(f"   Score sobrevivência: {survival_score:.2f}")
    logger.info(f"   Consciência: {consciousness:.3f}")
    
    if not ia3_passed:
        logger.info(f"   💀 Falhas: {contract_result['failures'][:3]}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EQUAÇÃO DA MORTE
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n⚖️ APLICANDO EQUAÇÃO DA MORTE...")
    
    # Calcular novidade estrutural
    if prev_lineage:
        prev_width = prev_lineage.get("width", 0)
        structural_novelty = max(0, neuron.fc.out_features - prev_width) / max(prev_width, 1)
        
        prev_mutations = prev_lineage.get("total_mutations", 0)
        mutation_novelty = max(0, neuron.total_mutations - prev_mutations) / 10.0
        
        novelty = structural_novelty + mutation_novelty
    else:
        novelty = 1.0  # Primeira rodada = máxima novidade
    
    # Aplicar Equação da Morte
    delta_loss = current_state["train_loss"] - current_state.get("prev_train_loss", float("inf"))
    
    death_result = equation_da_morte(
        delta_loss=delta_loss,
        novelty=novelty,
        ia3_passed=ia3_passed,
        consciousness=consciousness,
        beta=1e-4,
        novelty_min=1e-3,
        consciousness_min=0.3
    )
    
    E = death_result["E"]
    decision = death_result["decision"]
    
    logger.info(f"   E(t+1): {E}")
    logger.info(f"   A(t): {death_result['A']} (auto-evolução)")
    logger.info(f"   C(t): {death_result['C']} (descoberta)")
    logger.info(f"   DECISÃO FINAL: {decision}")
    
    for reason in death_result["reasons"]:
        logger.info(f"      📝 {reason}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUÇÃO DA DECISÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    bonus_births = []
    
    if E == 1:
        # NEURÔNIO SOBREVIVEU
        logger.info(f"\n✅ NEURÔNIO SOBREVIVE E É PROMOVIDO!")
        
        # Promover neurônio
        neuron.promote_survival()
        
        # Atualizar lineage
        neuron_snapshot = neuron.get_summary()
        neuron_snapshot.update({
            "width": neuron.fc.out_features,
            "act": neuron.act_name,
            "last_loss": current_state["train_loss"],
            "total_mutations": neuron.total_mutations,
            "consciousness_score": consciousness
        })
        _write_json(LINEAGE, neuron_snapshot)
        
        # Salvar checkpoint
        CKPTDIR.mkdir(parents=True, exist_ok=True)
        torch.save({
            "neuron_state": neuron.state_dict(),
            "snapshot": neuron_snapshot,
            "contract_result": contract_result,
            "death_result": death_result
        }, CKPTDIR / f"{neuron.neuron_id}.pt")
        
        # Adicionar aos sobreviventes
        survivors_data["survivors"].append({
            "neuron_id": neuron.neuron_id,
            "round": round_id,
            "snapshot": neuron_snapshot,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })
        _write_json(SURVIVORS, survivors_data)
        
        # Hook de promoção
        _run_hook("on_promote.sh", {
            "NEURON_ID": neuron.neuron_id,
            "ROUND": round_id,
            "DELTA": -delta_loss,
            "IA3_SCORE": survival_score,
            "CONSCIOUSNESS": consciousness
        })
        
        # WORM log
        _append_worm({
            "event": "neuron_promoted",
            "neuron_id": neuron.neuron_id,
            "round": round_id,
            "decision": decision,
            "death_result": death_result,
            "contract_result": contract_result
        })
        
        # Métricas Prometheus
        if PROMETHEUS_AVAILABLE:
            g_promotions.inc()
            g_consciousness.set(consciousness)
            g_survival_score.set(survival_score)
    
    else:
        # NEURÔNIO MORREU
        logger.info(f"\n☠️ NEURÔNIO EXECUTADO PELA EQUAÇÃO DA MORTE!")
        
        # Incrementar contador de mortes
        total_deaths = _inc_deaths()
        
        # Hook de morte
        _run_hook("on_kill.sh", {
            "NEURON_ID": neuron.neuron_id,
            "ROUND": round_id,
            "REASON": json.dumps(death_result["reasons"]),
            "TOTAL_DEATHS": total_deaths,
            "IA3_SCORE": survival_score
        })
        
        # WORM log
        _append_worm({
            "event": "neuron_executed",
            "neuron_id": neuron.neuron_id,
            "round": round_id,
            "total_deaths": total_deaths,
            "decision": decision,
            "death_result": death_result,
            "contract_result": contract_result
        })
        
        # Métricas Prometheus
        if PROMETHEUS_AVAILABLE:
            g_deaths.inc()
            g_death_counter.set(total_deaths % 10)
        
        # ═══════════════════════════════════════════════════════════════════════
        # NASCIMENTO A CADA 10 MORTES
        # ═══════════════════════════════════════════════════════════════════════
        
        if total_deaths % 10 == 0:
            logger.info(f"\n🎁 NASCIMENTO ESPECIAL! (10 mortes completadas)")
            
            # Hook de nascimento especial
            _run_hook("on_birth10.sh", {
                "DEATHS_TOTAL": total_deaths,
                "ROUND": round_id,
                "TRIGGER": "death_counter"
            })
            
            # WORM log
            _append_worm({
                "event": "special_birth_from_deaths",
                "deaths_total": total_deaths,
                "round": round_id,
                "trigger": "death_counter_10"
            })
            
            bonus_births.append({
                "reason": "death_counter",
                "deaths_total": total_deaths,
                "round": round_id
            })
            
            if PROMETHEUS_AVAILABLE:
                g_births.inc()
                g_death_counter.set(0)  # Reset contador
    
    # ═══════════════════════════════════════════════════════════════════════════
    # MÉTRICAS FINAIS
    # ═══════════════════════════════════════════════════════════════════════════
    
    if PROMETHEUS_AVAILABLE:
        g_rounds.inc()
        g_neurons_alive.set(len(survivors_data["survivors"]))
        g_mutations.inc(neuron.total_mutations)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RESULTADO FINAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    round_result = {
        "round_id": round_id,
        "neuron_id": neuron.neuron_id,
        "decision": decision,
        "E": E,
        "A": death_result["A"],
        "C": death_result["C"],
        "current_state": current_state,
        "contract_result": contract_result,
        "death_result": death_result,
        "bonus_births": bonus_births,
        "metrics": {
            "consciousness": consciousness,
            "survival_score": survival_score,
            "novelty": novelty,
            "delta_loss": delta_loss,
            "total_deaths": _read_deaths(),
            "survivors": len(survivors_data["survivors"])
        }
    }
    
    logger.info(f"\n✅ ROUND {round_id} CONCLUÍDO")
    logger.info(f"   Neurônio: {neuron.neuron_id}")
    logger.info(f"   Decisão: {decision}")
    logger.info(f"   Score IA³: {survival_score:.3f}")
    logger.info(f"   Consciência: {consciousness:.3f}")
    logger.info(f"   Nascimentos bonus: {len(bonus_births)}")
    
    return await round_result

# ═══════════════════════════════════════════════════════════════════════════════
# COMANDOS CLI
# ═══════════════════════════════════════════════════════════════════════════════

async def cmd_round(args):
    """Comando: executar round de neurogênese"""
    result = execute_one_round(args)
    
    logger.info(f"\n📄 RESULTADO JSON:")
    logger.info(json.dumps({
        "success": True,
        "round_id": result["round_id"],
        "neuron_id": result["neuron_id"],
        "decision": result["decision"],
        "consciousness": result["metrics"]["consciousness"],
        "survival_score": result["metrics"]["survival_score"]
    }, indent=2))

async def cmd_status(args):
    """Comando: status do sistema"""
    logger.info(f"\n📊 STATUS DARWIN IA³ NEUROGÊNESE")
    logger.info(f"=" * 50)
    
    # Contadores
    deaths = _read_deaths()
    lineage = _read_json(LINEAGE)
    survivors = _read_json(SURVIVORS) or {"survivors": []}
    
    logger.info(f"Mortes totais: {deaths}")
    logger.info(f"Sobreviventes: {len(survivors['survivors'])}")
    logger.info(f"Próximo nascimento: {10 - (deaths % 10)} mortes")
    
    # Melhor lineage
    if lineage:
        logger.info(f"\n🏆 MELHOR LINEAGE:")
        logger.info(f"   ID: {lineage.get('neuron_id', 'unknown')}")
        logger.info(f"   Largura: {lineage.get('width', 0)}")
        logger.info(f"   Ativação: {lineage.get('act', 'unknown')}")
        logger.info(f"   Consciência: {lineage.get('consciousness_score', 0):.3f}")
        logger.info(f"   Sobrevivências: {lineage.get('survival_rounds', 0)}")
    
    # WORM events
    if WORM.exists():
        with open(WORM, 'r') as f:
            events = f.readlines()
        logger.info(f"\nWORM eventos: {len(events)}")
    
    # Checkpoints
    if CKPTDIR.exists():
        checkpoints = list(CKPTDIR.glob("*.pt"))
        logger.info(f"Checkpoints: {len(checkpoints)}")
    
    # JSON output
    status = {
        "deaths": deaths,
        "survivors": len(survivors["survivors"]),
        "deaths_to_birth": 10 - (deaths % 10),
        "best_lineage": lineage,
        "worm_events": len(events) if WORM.exists() else 0
    }
    
    logger.info(f"\n📄 STATUS JSON:")
    logger.info(json.dumps(status, indent=2))

async def cmd_metrics(args):
    """Comando: iniciar servidor de métricas"""
    if not PROMETHEUS_AVAILABLE:
        logger.info(f"⚠️ Prometheus não disponível")
        return
    
    port = args.port
    logger.info(f"📊 Iniciando servidor de métricas na porta {port}...")
    
    try:
        start_http_server(port)
        logger.info(f"✅ Servidor ativo em http://localhost:{port}/metrics")
        logger.info(f"   Pressione Ctrl+C para parar")
        
        # Loop infinito
        while True:
            time.sleep(1)
    
    except KeyboardInterrupt:
        logger.info(f"\n🛑 Servidor parado")
    except OSError as e:
        logger.info(f"❌ Erro: {e}")

async def cmd_reset(args):
    """Comando: reset do sistema"""
    if not args.force:
        logger.info(f"⚠️ Use --force para confirmar reset completo")
        return
    
    logger.info(f"🗑️ Executando reset Darwin IA³...")
    
    # Arquivos de estado
    state_files = [LINEAGE, DEATHS, SURVIVORS, WORM]
    
    for file_path in state_files:
        if file_path.exists():
            file_path.unlink()
            logger.info(f"   Removido: {file_path.name}")
    
    # Checkpoints
    if CKPTDIR.exists():
        import shutil
        shutil.rmtree(CKPTDIR)
        logger.info(f"   Checkpoints removidos")
    
    logger.info(f"✅ Reset completo!")

async def cmd_worm(args):
    """Comando: mostrar WORM log"""
    if not WORM.exists():
        logger.info(f"⚠️ WORM log não existe: {WORM}")
        return
    
    logger.info(f"📜 WORM LOG (últimas {args.lines} linhas):")
    logger.info(f"-" * 60)
    
    with open(WORM, 'r') as f:
        lines = f.readlines()
    
    recent = lines[-args.lines:] if len(lines) > args.lines else lines
    
    for line in recent:
        try:
            event = json.loads(line.strip())
            ts = event.get("timestamp", "")[11:19]  # HH:MM:SS
            event_type = event.get("event", "unknown")
            
            if event_type == "neuron_promoted":
                nid = event.get("neuron_id", "unknown")
                consciousness = event.get("contract_result", {}).get("consciousness_score", 0)
                logger.info(f"{ts} ✅ PROMOVIDO  {nid} (consciência: {consciousness:.3f})")
            elif event_type == "neuron_executed":
                nid = event.get("neuron_id", "unknown")
                deaths = event.get("total_deaths", "?")
                logger.info(f"{ts} ☠️  EXECUTADO  {nid} (total mortes: {deaths})")
            elif event_type == "special_birth_from_deaths":
                deaths = event.get("deaths_total", "?")
                logger.info(f"{ts} 🎁 BIRTH@10   (trigger: {deaths} mortes)")
            else:
                logger.info(f"{ts} {event_type}")
        except:
            logger.info(line.strip()[:80])

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CLI
# ═══════════════════════════════════════════════════════════════════════════════

async def main():
    parser = argparse.ArgumentParser(
        description="🧬 Darwin IA³ - Neurogênese por Rodadas FINAL",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Comandos disponíveis")
    
    # Round
    round_parser = subparsers.add_parser("round", help="Executa rodada de neurogênese")
    round_parser.add_argument("--input-dim", type=int, default=16, help="Dimensão entrada")
    round_parser.add_argument("--steps", type=int, default=100, help="Steps treino")
    round_parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    round_parser.set_defaults(func=cmd_round)
    
    # Status
    status_parser = subparsers.add_parser("status", help="Status do sistema")
    status_parser.set_defaults(func=cmd_status)
    
    # Metrics
    metrics_parser = subparsers.add_parser("metrics", help="Servidor de métricas")
    metrics_parser.add_argument("--port", type=int, default=9092, help="Porta servidor")
    metrics_parser.set_defaults(func=cmd_metrics)
    
    # Reset
    reset_parser = subparsers.add_parser("reset", help="Reset sistema")
    reset_parser.add_argument("--force", action="store_true", help="Confirmar reset")
    reset_parser.set_defaults(func=cmd_reset)
    
    # WORM
    worm_parser = subparsers.add_parser("worm", help="WORM log")
    worm_parser.add_argument("-n", "--lines", type=int, default=20, help="Linhas")
    worm_parser.set_defaults(func=cmd_worm)
    
    args = parser.parse_args()
    
    if hasattr(args, "func"):
        try:
            args.func(args)
        except KeyboardInterrupt:
            logger.info(f"\n🛑 Interrompido")
            sys.exit(1)
        except Exception as e:
            logger.info(f"💥 Erro: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()