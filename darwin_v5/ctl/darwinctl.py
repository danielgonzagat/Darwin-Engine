#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DARWINctl v5 - Neurogênese Viva
- Roda 1 rodada de evolução:
  1) spawn → neurônio IA³
  2) muta/treina/avalia
  3) prova IA³-like (9 critérios rigorosos)
  4) Equação da Morte: vive (promove) ou morre (mata + WORM)
  5) a cada 10 mortes: nascimento especial (hook)

Hooks integrados:
  /root/darwin_v5/hooks/on_spawn.sh   (env: NEURON_ID, ROUND, ACTION, HIDDEN)
  /root/darwin_v5/hooks/on_kill.sh    (env: NEURON_ID, ROUND, REASON)
  /root/darwin_v5/hooks/on_promote.sh (env: NEURON_ID, ROUND, DELTA)
  /root/darwin_v5/hooks/on_birth10.sh (env: DEATHS_TOTAL)

WORM (append-only): /root/darwin_v5/state/worm.log
Best lineage: /root/darwin_v5/state/lineage.json
Deaths counter: /root/darwin_v5/state/deaths.txt
Checkpoints: /root/darwin_v5/checkpoints/*.pt
"""

import os, json, math, time, argparse, subprocess, random, sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple, Optional

import torch
from torch.utils.data import TensorDataset, DataLoader

# Setup paths
sys.path.append("/root/darwin_v5")
sys.path.append("/root/darwin_v5/neurons")

from neurons.ia3_neuron_v5 import IA3Neuron

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO GLOBAL
# ═══════════════════════════════════════════════════════════════════════════════

ROOT = Path("/root/darwin_v5")
STATE = ROOT / "state"
HOOKS = ROOT / "hooks"
WORM = STATE / "worm.log"
LINEAGE = STATE / "lineage.json"
DEATHS = STATE / "deaths.txt"
SURVIVORS = STATE / "survivors.json"
CKPTDIR = ROOT / "checkpoints"

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITÁRIOS
# ═══════════════════════════════════════════════════════════════════════════════

async def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Lê arquivo JSON ou retorna None se não existir"""
    try:
        return await json.loads(path.read_text())
    except Exception:
        return await None

async def _write_json(path: Path, obj: Dict[str, Any]):
    """Escreve objeto como JSON"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))

async def _append_worm(event: Dict[str, Any]):
    """Adiciona evento ao WORM log append-only"""
    WORM.parent.mkdir(parents=True, exist_ok=True)
    
    event_with_timestamp = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "unix_time": time.time(),
        **event
    }
    
    with WORM.open("a") as f:
        f.write(json.dumps(event_with_timestamp, ensure_ascii=False) + "\n")

async def _run_hook(hook_name: str, env_vars: Dict[str, Any]):
    """Executa hook se existir"""
    script = HOOKS / hook_name
    if script.exists() and os.access(script, os.X_OK):
        try:
            # Converter todos os valores para string
            env = {**os.environ, **{k: str(v) for k, v in env_vars.items()}}
            
            result = subprocess.run(
                [str(script)], 
                env=env,
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                logger.info(f"   🔧 Hook {hook_name}: ✅ {result.stdout.strip()}")
            else:
                logger.info(f"   🔧 Hook {hook_name}: ❌ {result.stderr.strip()}")
                
        except subprocess.TimeoutExpired:
            logger.info(f"   🔧 Hook {hook_name}: ⏰ Timeout")
        except Exception as e:
            logger.info(f"   🔧 Hook {hook_name}: 💥 {e}")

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
    current_deaths = _read_deaths()
    new_deaths = current_deaths + 1
    DEATHS.parent.mkdir(parents=True, exist_ok=True)
    DEATHS.write_text(str(new_deaths))
    return await new_deaths

# ═══════════════════════════════════════════════════════════════════════════════
# GERAÇÃO DE DADOS SINTÉTICOS
# ═══════════════════════════════════════════════════════════════════════════════

async def make_synthetic_dataset(n=512, input_dim=16, seed=42, complexity_level=2):
    """
    Cria dataset sintético para treino/validação
    """
    torch.manual_seed(seed)
    random.seed(seed)
    
    x = torch.randn(n, input_dim)
    
    if complexity_level == 1:
        # Nível 1: Função linear simples
        w = torch.randn(input_dim) * 0.1
        y = x @ w + 0.05 * torch.randn(n)
    
    elif complexity_level == 2:
        # Nível 2: Função não-linear suave (padrão)
        y = (x[:, :4].sum(dim=1) + 0.5 * torch.sin(x[:, 4:8]).sum(dim=1))
        y = (y - y.mean()) / (y.std() + 1e-6)
    
    else:
        # Nível 3: Função complexa multimodal
        y1 = torch.sum(x[:, :4], dim=1)
        y2 = torch.prod(x[:, 4:8].abs() + 1e-6, dim=1).log()
        y3 = torch.norm(x[:, 8:12], dim=1)
        y = (y1 + y2 + y3) / 3
        y = (y - y.mean()) / (y.std() + 1e-6)
    
    # Split treino/validação
    n_train = int(0.8 * n)
    return await (x[:n_train], y[:n_train]), (x[n_train:], y[n_train:])

# ═══════════════════════════════════════════════════════════════════════════════
# EQUAÇÃO DA MORTE V5
# ═══════════════════════════════════════════════════════════════════════════════

async def equation_da_morte(delta_loss: float, novelty: float, ia3_passed: bool,
                     beta: float = 1e-4, novelty_min: float = 1e-3) -> Dict[str, Any]:
    """
    Equação da Morte Darwin v5: E(t+1) = A(t) OR C(t)
    
    A(t) = Auto-evolução comprovada: melhoria > beta
    C(t) = Descoberta generalizável: novidade > tau E passou IA³
    
    Args:
        delta_loss: Mudança na loss (negativo = melhoria)
        novelty: Score de novidade estrutural/paramétrica
        ia3_passed: Se passou na prova IA³ completa
        beta: Limiar mínimo de melhoria
        novelty_min: Limiar mínimo de novidade
    
    Returns:
        Dict com decisão E, componentes A/C e razões
    """
    # A(t): Auto-evolução comprovada
    A = (-delta_loss) > beta  # Melhoria suficiente
    
    # C(t): Descoberta generalizável
    C = (novelty > novelty_min) and ia3_passed
    
    # E(t+1): Decisão final
    E = 1 if (A or C) else 0
    
    # Razões detalhadas
    reasons = []
    if A:
        reasons.append(f"A(t)=1: Melhoria {-delta_loss:.6f} > {beta}")
    if C:
        reasons.append(f"C(t)=1: Novidade {novelty:.6f} > {novelty_min} + IA³ aprovado")
    if not A and not C:
        reasons.append(f"A=0 e C=0: Melhoria {-delta_loss:.6f} ≤ {beta}, Novidade {novelty:.6f} ≤ {novelty_min}")
    
    return await {
        "E": E,
        "A": A,
        "C": C,
        "decision": "VIVE" if E == 1 else "MORRE",
        "reasons": reasons,
        "metrics": {
            "delta_loss": delta_loss,
            "novelty": novelty,
            "ia3_passed": ia3_passed,
            "beta_threshold": beta,
            "novelty_threshold": novelty_min
        }
    }

# ═══════════════════════════════════════════════════════════════════════════════
# ROUND PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

async def execute_round(args) -> Dict[str, Any]:
    """
    Executa uma rodada completa de neurogênese Darwin v5
    """
    round_id = int(time.time())
    input_dim = args.input_dim
    seed = int(os.getenv("SEED", str(42 + round_id % 1000)))
    
    logger.info(f"\n{'='*80}")
    logger.info(f"🔄 ROUND DARWIN V5 #{round_id}")
    logger.info(f"{'='*80}")
    logger.info(f"Seed: {seed}, Input dim: {input_dim}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CARREGAMENTO DE ESTADO E HERANÇA
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Carregar estado anterior e lineage
    prev_lineage = _read_json(LINEAGE)
    survivors_data = _read_json(SURVIVORS) or {"survivors": []}
    current_deaths = _read_deaths()
    
    logger.info(f"Estado: {len(survivors_data['survivors'])} sobreviventes, {current_deaths} mortes")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # GERAÇÃO DE DADOS
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Dados de treino/validação
    (x_train, y_train), (x_val, y_val) = make_synthetic_dataset(
        n=args.n, 
        input_dim=input_dim, 
        seed=seed,
        complexity_level=2
    )
    
    logger.info(f"Dataset: {x_train.size(0)} treino, {x_val.size(0)} validação")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SPAWN DE NEURÔNIO
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Escolher configuração (herança ou nova)
    if prev_lineage is None:
        # Primeira rodada
        hidden_dim = 1
        activation = "relu"
        lr = args.lr
    else:
        # Herança do melhor + variação
        hidden_dim = max(1, prev_lineage.get("hidden_dim", 1))
        activation = random.choice(["relu", "tanh", "gelu", "silu"])
        lr = args.lr * (0.8 + random.random() * 0.4)  # Variação na learning rate
    
    # Criar neurônio
    neuron = IA3Neuron(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        activation=activation
    )
    
    # Auto-mutação inicial
    mutation_action = random.choice(["net2wider", "switch_act", "jitter_gate"])
    mutation_result = neuron.mutate_self(action=mutation_action)
    
    logger.info(f"🧬 Neurônio {neuron.id} spawned")
    logger.info(f"   Mutação inicial: {mutation_action}")
    
    # Hook de spawn
    _run_hook("on_spawn.sh", {
        "NEURON_ID": neuron.id,
        "ROUND": round_id,
        "ACTION": mutation_action,
        "HIDDEN": neuron.core.out_features
    })
    
    # ═══════════════════════════════════════════════════════════════════════════
    # TREINAMENTO E AVALIAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n📚 Treinamento adaptativo...")
    
    # Treinar neurônio
    loss_initial, loss_final = neuron.train_and_eval(
        x_train, y_train, x_val, y_val,
        steps=args.steps,
        lr=lr,
        seed=seed
    )
    
    delta_loss = loss_final - loss_initial
    
    # Calcular novidade vs estado anterior
    novelty = neuron.calculate_novelty(prev_lineage)
    
    logger.info(f"   Loss: {loss_initial:.6f} → {loss_final:.6f} (Δ={delta_loss:.6f})")
    logger.info(f"   Novidade: {novelty:.6f}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PROVA IA³ RIGOROSA
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n🔬 PROVA IA³ RIGOROSA...")
    
    ia3_passed, ia3_reasons = neuron.prove_ia3_like(
        prev_snapshot=prev_lineage,
        curr_loss=loss_final,
        thresholds={
            "min_improve": 1e-3,
            "min_actions": 1,
            "min_steps": 50,
            "min_consciousness": 0.2,
            "min_contribution": 0.1
        }
    )
    
    consciousness = ia3_reasons["consciousness_score"]
    ia3_score = ia3_reasons["ia3_score"]
    
    logger.info(f"   Score IA³: {ia3_score:.3f}")
    logger.info(f"   Consciência: {consciousness:.3f}")
    logger.info(f"   Critérios aprovados: {sum(ia3_reasons['criteria_individual'].values())}/9")
    
    # Mostrar detalhes dos critérios
    for criterion, passed in ia3_reasons["criteria_individual"].items():
        status = "✅" if passed else "❌"
        logger.info(f"      {status} {criterion}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EQUAÇÃO DA MORTE
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n⚖️ APLICANDO EQUAÇÃO DA MORTE...")
    
    death_verdict = equation_da_morte(
        delta_loss=delta_loss,
        novelty=novelty,
        ia3_passed=ia3_passed,
        beta=1e-4,
        novelty_min=1e-3
    )
    
    E = death_verdict["E"]
    decision = death_verdict["decision"]
    A = death_verdict["A"]
    C = death_verdict["C"]
    
    logger.info(f"   E(t+1): {E}")
    logger.info(f"   A(t): {A} (auto-evolução)")
    logger.info(f"   C(t): {C} (descoberta)")
    logger.info(f"   DECISÃO: {decision}")
    
    for reason in death_verdict["reasons"]:
        logger.info(f"      📝 {reason}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUÇÃO DA DECISÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    round_summary = {
        "round_id": round_id,
        "neuron_id": neuron.id,
        "metrics": {
            "loss_initial": loss_initial,
            "loss_final": loss_final,
            "delta_loss": delta_loss,
            "novelty": novelty,
            "ia3_score": ia3_score,
            "consciousness": consciousness
        },
        "death_verdict": death_verdict,
        "ia3_details": ia3_reasons,
        "mutation_result": mutation_result
    }
    
    bonus_births = []
    
    if E == 1:
        # SOBREVIVEU - Promover
        logger.info(f"\n✅ NEURÔNIO PROMOVIDO!")
        
        # Atualizar lineage com melhor neurônio
        neuron_snapshot = neuron.snapshot()
        _write_json(LINEAGE, neuron_snapshot)
        
        # Salvar checkpoint
        CKPTDIR.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": neuron.state_dict(),
            "snapshot": neuron_snapshot,
            "round_summary": round_summary
        }, CKPTDIR / f"{neuron.id}.pt")
        
        # Adicionar aos sobreviventes
        survivors_data["survivors"].append({
            "neuron_id": neuron.id,
            "round": round_id,
            "snapshot": neuron_snapshot,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })
        _write_json(SURVIVORS, survivors_data)
        
        # Hook de promoção
        _run_hook("on_promote.sh", {
            "NEURON_ID": neuron.id,
            "ROUND": round_id,
            "DELTA": -delta_loss,
            "IA3_SCORE": ia3_score,
            "CONSCIOUSNESS": consciousness
        })
        
        # Log WORM de sobrevivência
        _append_worm({
            "event": "neuron_survival",
            "neuron_id": neuron.id,
            "round": round_id,
            **round_summary
        })
        
    else:
        # MORREU - Executar
        logger.info(f"\n☠️ NEURÔNIO EXECUTADO!")
        
        # Incrementar contador de mortes
        total_deaths = _inc_deaths()
        
        # Hook de morte
        _run_hook("on_kill.sh", {
            "NEURON_ID": neuron.id,
            "ROUND": round_id,
            "REASON": json.dumps(death_verdict["reasons"]),
            "IA3_SCORE": ia3_score,
            "FINAL_LOSS": loss_final
        })
        
        # Log WORM de morte
        _append_worm({
            "event": "neuron_death",
            "neuron_id": neuron.id,
            "round": round_id,
            "total_deaths": total_deaths,
            **round_summary
        })
        
        # ═══════════════════════════════════════════════════════════════════════
        # NASCIMENTO A CADA 10 MORTES
        # ═══════════════════════════════════════════════════════════════════════
        
        if total_deaths % 10 == 0:
            logger.info(f"\n🎁 NASCIMENTO ESPECIAL! ({total_deaths} mortes)")
            
            # Hook de nascimento especial
            _run_hook("on_birth10.sh", {
                "DEATHS_TOTAL": total_deaths,
                "ROUND": round_id
            })
            
            # Log WORM de nascimento
            _append_worm({
                "event": "birth_from_deaths",
                "deaths_total": total_deaths,
                "round": round_id,
                "trigger": "death_counter_10"
            })
            
            bonus_births.append({
                "trigger": "death_counter",
                "deaths_total": total_deaths,
                "round": round_id
            })
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SNAPSHOT FINAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Criar snapshot do round
    round_snapshot = {
        "round_id": round_id,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "neuron_id": neuron.id,
        "decision": decision,
        "E": E,
        "state": {
            "current_deaths": _read_deaths(),
            "survivors_count": len(survivors_data["survivors"]),
            "bonus_births": bonus_births
        },
        "summary": round_summary
    }
    
    # Salvar snapshot
    snapshot_path = CKPTDIR / f"round_{round_id}.json"
    _write_json(snapshot_path, round_snapshot)
    
    logger.info(f"\n📸 Snapshot: {snapshot_path.name}")
    logger.info(f"📊 Resultado: {decision} (E={E}, A={A}, C={C})")
    
    return await round_summary

# ═══════════════════════════════════════════════════════════════════════════════
# COMANDOS CLI
# ═══════════════════════════════════════════════════════════════════════════════

async def cmd_round(args):
    """Comando: executar round de neurogênese"""
    result = execute_round(args)
    
    logger.info(f"\n📄 RESULTADO FINAL:")
    logger.info(json.dumps({
        "success": True,
        "round_id": result["round_id"],
        "neuron_id": result["neuron_id"],
        "decision": result["death_verdict"]["decision"],
        "E": result["death_verdict"]["E"],
        "ia3_score": result["metrics"]["ia3_score"],
        "consciousness": result["metrics"]["consciousness"]
    }, indent=2))

async def cmd_status(args):
    """Comando: mostrar status do sistema"""
    logger.info(f"\n📊 STATUS DARWIN V5")
    logger.info(f"=" * 40)
    
    # Estado dos contadores
    deaths = _read_deaths()
    lineage = _read_json(LINEAGE)
    survivors = _read_json(SURVIVORS) or {"survivors": []}
    
    logger.info(f"Mortes totais: {deaths}")
    logger.info(f"Próximo nascimento em: {10 - (deaths % 10)} mortes")
    logger.info(f"Sobreviventes: {len(survivors['survivors'])}")
    
    if lineage:
        logger.info(f"\nMelhor lineage:")
        logger.info(f"   ID: {lineage.get('id', 'unknown')}")
        logger.info(f"   Hidden: {lineage.get('hidden_dim', 0)}")
        logger.info(f"   Ativação: {lineage.get('act', 'unknown')}")
        logger.info(f"   Loss: {lineage.get('last_loss', 'unknown')}")
        logger.info(f"   Consciência: {lineage.get('consciousness_score', 0):.3f}")
    
    # WORM stats
    if WORM.exists():
        with open(WORM, 'r') as f:
            events = f.readlines()
        logger.info(f"\nWORM eventos: {len(events)}")
        
        if events:
            try:
                last_event = json.loads(events[-1])
                logger.info(f"Último evento: {last_event.get('event', 'unknown')} ({last_event.get('timestamp', 'unknown')})")
            except:
                pass
    
    # Checkpoints
    if CKPTDIR.exists():
        checkpoints = list(CKPTDIR.glob("*.pt")) + list(CKPTDIR.glob("*.json"))
        logger.info(f"Checkpoints: {len(checkpoints)}")
    
    # Status JSON
    status = {
        "deaths": deaths,
        "deaths_to_birth": 10 - (deaths % 10),
        "survivors": len(survivors["survivors"]),
        "best_lineage": lineage,
        "worm_events": len(events) if WORM.exists() else 0,
        "checkpoints": len(checkpoints) if CKPTDIR.exists() else 0
    }
    
    logger.info(f"\n📄 STATUS JSON:")
    logger.info(json.dumps(status, indent=2))

async def cmd_reset(args):
    """Comando: reset completo do sistema (CUIDADO!)"""
    logger.info(f"⚠️ RESET DARWIN V5 - Esta operação remove TODOS os dados!")
    
    if not args.force:
        logger.info(f"Use --force para confirmar o reset")
        return
    
    # Remover arquivos de estado
    files_to_remove = [LINEAGE, DEATHS, SURVIVORS, WORM]
    
    for file_path in files_to_remove:
        if file_path.exists():
            file_path.unlink()
            logger.info(f"   🗑️ Removido: {file_path}")
    
    # Limpar checkpoints
    if CKPTDIR.exists():
        import shutil
        shutil.rmtree(CKPTDIR)
        logger.info(f"   🗑️ Checkpoints removidos")
    
    logger.info(f"✅ Reset completo executado!")

async def cmd_worm(args):
    """Comando: mostrar WORM log"""
    if not WORM.exists():
        logger.info(f"⚠️ WORM log não existe: {WORM}")
        return
    
    logger.info(f"📜 WORM LOG (últimas {args.lines} linhas):")
    logger.info(f"-" * 60)
    
    with open(WORM, 'r') as f:
        lines = f.readlines()
    
    recent_lines = lines[-args.lines:] if len(lines) > args.lines else lines
    
    for line in recent_lines:
        try:
            event = json.loads(line.strip())
            ts = event.get("timestamp", "unknown")[11:19]  # HH:MM:SS
            event_type = event.get("event", "unknown")
            
            if event_type == "neuron_spawn":
                neuron_id = event.get("neuron_id", "unknown")
                logger.info(f"{ts} 🐣 SPAWN     {neuron_id}")
            elif event_type == "neuron_death":
                neuron_id = event.get("neuron_id", "unknown") 
                deaths = event.get("total_deaths", "?")
                logger.info(f"{ts} ☠️  MORTE     {neuron_id} (total: {deaths})")
            elif event_type == "neuron_survival":
                neuron_id = event.get("neuron_id", "unknown")
                score = event.get("metrics", {}).get("ia3_score", 0)
                logger.info(f"{ts} ✅ SOBREVIVE {neuron_id} (IA³: {score:.3f})")
            elif event_type == "birth_from_deaths":
                deaths = event.get("deaths_total", "?")
                logger.info(f"{ts} 🎁 BIRTH@10  (mortes: {deaths})")
            else:
                logger.info(f"{ts} {event_type}")
        except:
            logger.info(line.strip()[:80])

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CLI
# ═══════════════════════════════════════════════════════════════════════════════

async def main():
    parser = argparse.ArgumentParser(
        description="🧬 Darwin v5 - Neurogênese Viva com Equação da Morte",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Comandos disponíveis")
    
    # Round
    round_parser = subparsers.add_parser("round", help="Executa 1 rodada completa")
    round_parser.add_argument("--input-dim", type=int, default=16, help="Dimensão de entrada")
    round_parser.add_argument("--n", type=int, default=512, help="Tamanho do dataset")
    round_parser.add_argument("--steps", type=int, default=200, help="Steps de treino")
    round_parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    round_parser.set_defaults(func=cmd_round)
    
    # Status
    status_parser = subparsers.add_parser("status", help="Mostra estado do sistema")
    status_parser.set_defaults(func=cmd_status)
    
    # Reset
    reset_parser = subparsers.add_parser("reset", help="Reset completo (CUIDADO!)")
    reset_parser.add_argument("--force", action="store_true", help="Confirma reset")
    reset_parser.set_defaults(func=cmd_reset)
    
    # WORM
    worm_parser = subparsers.add_parser("worm", help="Mostra WORM log")
    worm_parser.add_argument("-n", "--lines", type=int, default=20, help="Número de linhas")
    worm_parser.set_defaults(func=cmd_worm)
    
    args = parser.parse_args()
    
    if hasattr(args, "func"):
        try:
            args.func(args)
        except KeyboardInterrupt:
            logger.info(f"\n🛑 Comando interrompido")
            sys.exit(1)
        except Exception as e:
            logger.info(f"💥 Erro: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        parser.print_help()

if __name__ == "__main__":
    import sys
    import math
    main()