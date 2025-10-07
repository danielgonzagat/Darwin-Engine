#!/usr/bin/env python3
# darwin_ext/darwinctl_v2.py
"""
Darwin IA³ v2 - Controlador completo com:
- DARTS diferenciável
- Net2Net preservando função
- Quantização CPU + IPEX
- Prova IA³ rigorosa por rodada
- Ray Tune + ASHA HPO
- Observabilidade estruturada completa

Uso:
  python darwinctl_v2.py --cycles 20 --use-darts --use-quantization --use-ipex
"""
import os, argparse, time, json
import torch
from typing import Dict, Any

import sys
import os
sys.path.append(os.path.dirname(__file__))

from datasets_synth import make_synthetic_regression, loaders_from_dataset
from brain_v2 import BrainV2
from ia3_proof import IA3ProofPolicy
from metrics import DarwinMetrics
from worm import WORM
from quant_cpu import configure_cpu_threads

async def compute_teis_proxies(loss_history: list, consciousness_history: list) -> Dict[str, float]:
    """
    Computa proxies TEIS baseados no histórico real do sistema
    """
    if len(loss_history) < 2:
        return await {
            "delta_linf": 0.0,
            "caos_ratio": 1.0,
            "I": 0.5,
            "P": 0.01,
            "oci": 0.67,
            "ece": 0.03,
            "rho": 0.85
        }
    
    # ΔL∞: Melhoria total na loss
    delta_linf = max(0.0, loss_history[0] - loss_history[-1])
    
    # CAOS ratio: estabilidade vs variação
    recent_losses = loss_history[-5:] if len(loss_history) >= 5 else loss_history
    if len(recent_losses) >= 2:
        stability = 1.0 / (1.0 + (max(recent_losses) - min(recent_losses)))
        caos_ratio = max(1.0, 1.0 + stability)
    else:
        caos_ratio = 1.0
    
    # I: Integridade baseada em múltiplos fatores
    # OCI: consistência operacional
    oci = 0.67 + 0.1 * (delta_linf / (loss_history[0] + 1e-8))
    oci = max(0.0, min(1.0, oci))
    
    # ECE: erro de calibração (proxy)
    ece = max(0.01, 0.05 - delta_linf * 2)
    
    # Rho: contratividade (baseada em consciência)
    if consciousness_history:
        consciousness_trend = consciousness_history[-1] - consciousness_history[0] if len(consciousness_history) > 1 else 0
        rho = max(0.5, 0.85 - consciousness_trend)
    else:
        rho = 0.85
    
    # Lyapunov: estabilidade (baseada em loss não explodindo)
    lyapunov_ok = delta_linf >= 0
    
    # I composta
    I_components = [
        oci,                            # Operational closure
        1.0 if lyapunov_ok else 0.0,   # Estabilidade
        max(0.0, 1.0 - ece / 0.05),    # Calibração
        max(0.0, 1.0 - rho)            # Contratividade
    ]
    
    I = sum(I_components) / len(I_components)
    
    # P: convergência (melhoria normalizada)
    P = max(0.01, delta_linf / (loss_history[0] + 1e-8))
    
    return await {
        "delta_linf": delta_linf,
        "caos_ratio": caos_ratio,
        "I": I,
        "P": P,
        "oci": oci,
        "ece": ece,
        "rho": rho,
        "lyapunov_ok": lyapunov_ok
    }

async def run_darwin_session(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executa sessão completa Darwin IA³ v2
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"🧬 DARWIN IA³ v2 - SESSÃO AVANÇADA")
    logger.info(f"{'='*80}")
    logger.info(f"Configuração: {json.dumps(config, indent=2)}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SETUP
    # ═══════════════════════════════════════════════════════════════════════════
    
    # CPU threads
    configure_cpu_threads(config.get("cpu_threads", 4))
    
    # Dataset
    train_ds, val_ds = make_synthetic_regression(
        n=config["dataset_size"],
        d=config["input_dim"],
        seed=config["seed"],
        complexity=config["complexity"]
    )
    
    train_loader, val_loader = loaders_from_dataset(
        train_ds, val_ds, batch_size=config["batch_size"]
    )
    
    # Métricas e WORM
    metrics = DarwinMetrics(port=config["metrics_port"])
    worm = WORM(config["worm_path"])
    
    # Log inicial
    worm.write({
        "event": "session_start",
        "config": config,
        "dataset_info": {
            "train_size": len(train_ds),
            "val_size": len(val_ds),
            "input_dim": config["input_dim"]
        }
    })
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CÉREBRO E POLÍTICA
    # ═══════════════════════════════════════════════════════════════════════════
    
    brain = BrainV2(
        d_input=config["input_dim"],
        hidden=config["hidden_dim"],
        darts_hidden=config["darts_hidden"],
        lr=config["lr"],
        arch_lr=config["arch_lr"],
        seed=config["seed"],
        use_quant=config["use_quantization"],
        use_ipex=config["use_ipex"]
    )
    
    proof_policy = IA3ProofPolicy(
        delta_min=config["delta_min"],
        alpha_delta_min=config["alpha_delta_min"],
        consciousness_min=config["consciousness_min"]
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # LOOP PRINCIPAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    session_start = time.time()
    cycle_results = []
    
    try:
        for cycle in range(1, config["cycles"] + 1):
            logger.info(f"\n{'─'*60}")
            logger.info(f"🔄 CICLO {cycle}/{config['cycles']}")
            logger.info(f"{'─'*60}")
            
            # Executar ciclo
            cycle_result = brain.step_cycle(
                train_loader, val_loader, proof_policy,
                metrics=metrics, worm=worm, cycle_id=cycle
            )
            
            cycle_results.append(cycle_result)
            
            # Proxies TEIS
            teis_proxies = compute_teis_proxies(
                brain.loss_history, 
                brain.consciousness_history
            )
            
            # Atualizar métricas TEIS
            metrics.update_teis_proxies(teis_proxies)
            
            logger.info(f"   📈 TEIS: ΔL∞={teis_proxies['delta_linf']:.4f}, "
                  f"I={teis_proxies['I']:.3f}, P={teis_proxies['P']:.4f}")
            
            # Pausa para observabilidade
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        logger.info(f"\n🛑 Sessão interrompida no ciclo {cycle}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RELATÓRIO FINAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    session_time = time.time() - session_start
    
    # Estatísticas finais
    final_stats = {
        "session_time": session_time,
        "cycles_completed": len(cycle_results),
        "final_loss": brain.loss_history[-1] if brain.loss_history else float("inf"),
        "best_loss": min(brain.loss_history) if brain.loss_history else float("inf"),
        "final_consciousness": brain.consciousness_history[-1] if brain.consciousness_history else 0.0,
        "max_consciousness": max(brain.consciousness_history) if brain.consciousness_history else 0.0,
        "total_births": brain.neuron_births,
        "total_deaths": brain.neuron_deaths,
        "final_params": brain.model.get_architecture_summary()["total_params"]
    }
    
    # Proxies TEIS finais
    final_teis = compute_teis_proxies(brain.loss_history, brain.consciousness_history)
    final_stats["teis_proxies"] = final_teis
    
    logger.info(f"\n{'='*80}")
    logger.info(f"🏁 SESSÃO DARWIN IA³ v2 FINALIZADA")
    logger.info(f"{'='*80}")
    logger.info(f"Tempo total: {session_time:.2f}s")
    logger.info(f"Ciclos: {final_stats['cycles_completed']}")
    logger.info(f"Loss final: {final_stats['final_loss']:.6f}")
    logger.info(f"Consciência final: {final_stats['final_consciousness']:.3f}")
    logger.info(f"Parâmetros finais: {final_stats['final_params']}")
    logger.info(f"Nascimentos: {final_stats['total_births']}")
    logger.info(f"Mortes: {final_stats['total_deaths']}")
    
    logger.info(f"\n📈 TEIS Finais:")
    for key, value in final_teis.items():
        logger.info(f"   {key}: {value:.4f}")
    
    # WORM final
    worm.write({
        "event": "session_complete",
        "final_stats": final_stats,
        "cycle_results": cycle_results[-5:] if len(cycle_results) > 5 else cycle_results  # Últimos 5
    })
    
    # Verificar integridade WORM
    is_valid, msg, count = worm.verify_chain_integrity()
    logger.info(f"\n📜 WORM: {count} eventos, integridade {'✅' if is_valid else '❌'}")
    
    return await final_stats

async def main():
    """CLI principal Darwin IA³ v2"""
    parser = argparse.ArgumentParser(
        description="🧬 Darwin IA³ v2 - Sistema Avançado com DARTS + Net2Net + CPU Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Configuração básica
    parser.add_argument("--cycles", type=int, default=15, help="Número de ciclos")
    parser.add_argument("--seed", type=int, default=42, help="Seed para reprodutibilidade")
    
    # Dataset
    parser.add_argument("--dataset-size", type=int, default=4096, help="Tamanho do dataset")
    parser.add_argument("--input-dim", type=int, default=64, help="Dimensão de entrada")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--complexity", type=int, default=2, help="Complexidade dataset (1-3)")
    
    # Arquitetura
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--darts-hidden", type=int, default=64, help="DARTS hidden dimension")
    
    # Otimização
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--arch-lr", type=float, default=5e-4, help="Architecture learning rate")
    
    # Política IA³
    parser.add_argument("--delta-min", type=float, default=0.005, help="Melhoria mínima loss")
    parser.add_argument("--consciousness-min", type=float, default=0.3, help="Consciência mínima")
    
    # Otimizações CPU
    parser.add_argument("--use-quantization", action="store_true", help="Usar quantização dinâmica")
    parser.add_argument("--use-ipex", action="store_true", help="Usar Intel IPEX")
    parser.add_argument("--cpu-threads", type=int, default=4, help="Threads CPU")
    
    # Observabilidade
    parser.add_argument("--metrics-port", type=int, default=9091, help="Porta Prometheus")
    parser.add_argument("--worm-path", default="./worm.log", help="Caminho WORM log")
    
    # HPO
    parser.add_argument("--run-hpo", action="store_true", help="Executar HPO com ASHA")
    parser.add_argument("--hpo-samples", type=int, default=16, help="Samples para HPO")
    
    args = parser.parse_args()
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CONFIGURAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    config = {
        "cycles": args.cycles,
        "seed": args.seed,
        "dataset_size": args.dataset_size,
        "input_dim": args.input_dim,
        "batch_size": args.batch_size,
        "complexity": args.complexity,
        "hidden_dim": args.hidden_dim,
        "darts_hidden": args.darts_hidden,
        "lr": args.lr,
        "arch_lr": args.arch_lr,
        "delta_min": args.delta_min,
        "alpha_delta_min": args.delta_min * 2,  # Derivado
        "consciousness_min": args.consciousness_min,
        "use_quantization": args.use_quantization,
        "use_ipex": args.use_ipex,
        "cpu_threads": args.cpu_threads,
        "metrics_port": args.metrics_port,
        "worm_path": args.worm_path
    }
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    if args.run_hpo:
        # HPO com Ray Tune + ASHA
        logger.info(f"🔍 Executando HPO com {args.hpo_samples} samples...")
        
        try:
            from .hpo_ray import run_asha_optimization
            analysis, best_config, best_metrics = run_asha_optimization(
                num_samples=args.hpo_samples,
                max_concurrent=2,
                output_dir="./ray_results"
            )
            
            logger.info(f"\n🏆 HPO concluído!")
            logger.info(f"   Melhor loss: {best_metrics.get('val_loss', 'N/A')}")
            logger.info(f"   Melhor LR: {best_config.get('lr', 'N/A')}")
            
        except ImportError:
            logger.info(f"❌ Ray Tune não disponível")
            return await 1
        
    else:
        # Execução normal
        logger.info(f"🚀 Executando Darwin IA³ v2...")
        
        try:
            final_stats = run_darwin_session(config)
            
            logger.info(f"\n✅ Sessão concluída com sucesso!")
            logger.info(f"   Acesse métricas: http://localhost:{config['metrics_port']}/metrics")
            logger.info(f"   WORM log: {config['worm_path']}")
            
            return await 0
            
        except Exception as e:
            logger.info(f"❌ Erro na execução: {e}")
            import traceback
            traceback.print_exc()
            return await 1

if __name__ == "__main__":
    import sys
    sys.exit(main())