#!/usr/bin/env python3
# /root/darwin_v3/darwin/darwinctl_v3.py
"""
Darwin v3 CLI - Controlador principal com:
- Datasets reais (TinyStories) + sintéticos
- Quantização dinâmica CPU
- Equação da Morte por neurônio
- Observabilidade completa
"""
import argparse, os, sys

# Setup path
sys.path.append(os.path.dirname(__file__))

from core.runner_v3 import RunnerCfg, DarwinRunnerV3

async def main():
    """CLI principal Darwin v3"""
    parser = argparse.ArgumentParser(
        description="🧬 Darwin v3 - Evolução Quantitativa e Qualitativa",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Configuração básica
    parser.add_argument("--dataset", default="synthetic", choices=["synthetic", "tinystories"],
                       help="Dataset a usar")
    parser.add_argument("--tinystories-split", default="train[:1%]",
                       help="Split do TinyStories")
    parser.add_argument("--seed", type=int, default=42,
                       help="Seed para reprodutibilidade")
    
    # Arquitetura
    parser.add_argument("--input-dim", type=int, default=32,
                       help="Dimensão de entrada")
    parser.add_argument("--hidden", type=int, default=64,
                       help="Neurônios hidden iniciais")
    parser.add_argument("--lr", type=float, default=3e-3,
                       help="Learning rate")
    
    # Treino
    parser.add_argument("--batch-size", type=int, default=64,
                       help="Batch size")
    parser.add_argument("--steps-per-round", type=int, default=50,
                       help="Steps de treino por round")
    parser.add_argument("--val-batches", type=int, default=5,
                       help="Batches para validação")
    parser.add_argument("--rounds", type=int, default=10,
                       help="Número de rounds")
    
    # Darwin/IA³
    parser.add_argument("--death-threshold", type=float, default=0.15,
                       help="Threshold para Equação da Morte global")
    parser.add_argument("--ia3-threshold", type=float, default=0.6,
                       help="Threshold IA³ por neurônio")
    
    # CPU otimizações
    parser.add_argument("--dynamic-quant", action="store_true",
                       help="Usar quantização dinâmica")
    
    # Observabilidade
    parser.add_argument("--export-every", type=int, default=0,
                       help="Exportar checkpoint a cada N rounds (0=desabilitado)")
    parser.add_argument("--export-dir", default="/root/darwin_v3/checkpoints",
                       help="Diretório para checkpoints")
    parser.add_argument("--metrics-port", type=int, default=9091,
                       help="Porta Prometheus")
    
    args = parser.parse_args()
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CONFIGURAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    cfg = RunnerCfg(
        seed=args.seed,
        input_dim=args.input_dim,
        hidden=args.hidden,
        device="cpu",
        lr=args.lr,
        batch_size=args.batch_size,
        steps_per_round=args.steps_per_round,
        val_batches=args.val_batches,
        dataset=args.dataset,
        dataset_split=args.tinystories_split,
        dynamic_quant_eval=args.dynamic_quant,
        export_every=args.export_every,
        export_dir=args.export_dir,
        metrics_port=args.metrics_port,
        death_threshold=args.death_threshold,
        ia3_threshold=args.ia3_threshold,
        max_rounds=args.rounds,
    )
    
    logger.info(f"🔥 Configuração Darwin v3:")
    logger.info(f"   Dataset: {cfg.dataset}")
    logger.info(f"   Rounds: {cfg.max_rounds}")
    logger.info(f"   Neurônios inicial: {cfg.hidden}")
    logger.info(f"   IA³ threshold: {cfg.ia3_threshold}")
    logger.info(f"   Quantização: {cfg.dynamic_quant_eval}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    try:
        runner = DarwinRunnerV3(cfg)
        results = runner.run_complete_session()
        
        if results:
            final_result = results[-1]
            logger.info(f"\n🎉 DARWIN V3 CONCLUÍDO COM SUCESSO!")
            logger.info(f"   Neurônios finais: {final_result['neurons_count']}")
            logger.info(f"   Parâmetros finais: {final_result['total_params']:,}")
            logger.info(f"   Consciência final: {final_result['consciousness_avg']:.3f}")
            return await 0
        else:
            logger.info(f"❌ Nenhum resultado obtido")
            return await 1
    
    except Exception as e:
        logger.info(f"❌ Erro na execução: {e}")
        import traceback
        traceback.print_exc()
        return await 1

if __name__ == "__main__":
    sys.exit(main())