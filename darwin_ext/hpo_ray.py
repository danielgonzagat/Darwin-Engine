# darwin_ext/hpo_ray.py
"""
HPO com Ray Tune + ASHA para Darwin IA³:
Explora hiperparâmetros com early-stopping agressivo em CPU
- Learning rates (weight + arch)
- Arquitetura (hidden dims, DARTS hidden)
- Política de crescimento/poda
- Configurações de CPU

Referência Ray Tune: https://docs.ray.io/en/latest/tune/
ASHA Scheduler: https://docs.ray.io/en/latest/tune/api/schedulers.html#asha-scheduler
"""
import os, time, tempfile
import torch
from typing import Dict, Any

try:
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    from ray.tune import CLIReporter
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

from .datasets_synth import make_synthetic_regression, loaders_from_dataset
from .brain_v2 import BrainV2
from .ia3_proof import IA3ProofPolicy

async def objective_function(config: Dict[str, Any]):
    """
    Função objetivo para otimização ASHA
    Executa Darwin IA³ com configuração específica e reporta métricas
    """
    if not RAY_AVAILABLE:
        raise RuntimeError("Ray Tune não disponível. Instale: pip install 'ray[tune]'")
    
    # Setup determinístico
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    
    # Dataset baseado na configuração
    train_ds, val_ds = make_synthetic_regression(
        n=config.get("dataset_size", 2048),
        d=config.get("input_dim", 64),
        train_frac=0.8,
        seed=seed,
        complexity=config.get("complexity", 2)
    )
    
    train_loader, val_loader = loaders_from_dataset(
        train_ds, val_ds, 
        batch_size=config.get("batch_size", 64)
    )
    
    # Cérebro com configuração específica
    brain = BrainV2(
        d_input=config.get("input_dim", 64),
        hidden=config.get("hidden_dim", 64),
        darts_hidden=config.get("darts_hidden", 64),
        lr=config.get("lr", 1e-3),
        arch_lr=config.get("arch_lr", 5e-4),
        seed=seed,
        use_quant=config.get("use_quantization", False),
        use_ipex=config.get("use_ipex", False)
    )
    
    # Política IA³ configurável
    proof_policy = IA3ProofPolicy(
        delta_min=config.get("delta_min", 0.005),
        alpha_delta_min=config.get("alpha_delta_min", 0.01),
        consciousness_min=config.get("consciousness_min", 0.3)
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUÇÃO COM BUDGET LIMITADO (ASHA)
    # ═══════════════════════════════════════════════════════════════════════════
    
    max_cycles = config.get("max_cycles", 10)
    best_loss = float("inf")
    total_consciousness = 0.0
    survival_count = 0
    
    for cycle in range(1, max_cycles + 1):
        # Executar ciclo
        cycle_result = brain.step_cycle(
            train_loader, val_loader, proof_policy,
            metrics=None, worm=None, cycle_id=cycle
        )
        
        # Extrair métricas
        val_loss = cycle_result["performance"]["val_loss"]
        consciousness = cycle_result["ia3_decision"]["evaluation"]["consciousness"]
        survived = cycle_result["ia3_decision"]["survive"]
        
        # Atualizar estatísticas
        best_loss = min(best_loss, val_loss)
        total_consciousness += consciousness
        if survived:
            survival_count += 1
        
        # Reportar progresso intermediário para ASHA
        intermediate_metrics = {
            "val_loss": val_loss,
            "best_loss": best_loss,
            "consciousness": consciousness,
            "avg_consciousness": total_consciousness / cycle,
            "survival_rate": survival_count / cycle,
            "param_count": cycle_result["performance"]["param_count"],
            "architecture_entropy": cycle_result["performance"]["architecture_entropy"]
        }
        
        tune.report(**intermediate_metrics)
        
        # Early stopping se performance muito ruim
        if val_loss > 10.0:  # Threshold de emergência
            break
    
    # Métricas finais
    final_metrics = {
        "final_val_loss": best_loss,
        "final_consciousness": total_consciousness / max(1, cycle),
        "final_survival_rate": survival_count / max(1, cycle),
        "total_cycles_completed": cycle,
        "final_param_count": cycle_result["performance"]["param_count"]
    }
    
    # Reportar resultado final
    tune.report(**final_metrics, done=True)

async def run_asha_optimization(num_samples: int = 20, max_concurrent: int = 4,
                         output_dir: str = "./ray_results"):
    """
    Executa otimização HPO com ASHA
    
    Args:
        num_samples: Número de configurações a testar
        max_concurrent: Máximo de trials simultâneos
        output_dir: Diretório para resultados
    """
    if not RAY_AVAILABLE:
        logger.info("❌ Ray Tune não disponível. Instale: pip install 'ray[tune]'")
        return await None
    
    logger.info(f"🔍 Iniciando HPO Darwin IA³ com ASHA...")
    logger.info(f"   Samples: {num_samples}")
    logger.info(f"   Concurrent: {max_concurrent}")
    logger.info(f"   Output: {output_dir}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ESPAÇO DE BUSCA
    # ═══════════════════════════════════════════════════════════════════════════
    
    search_space = {
        # Configuração básica
        "seed": 42,  # Fixo para reprodutibilidade
        "dataset_size": tune.choice([1024, 2048, 4096]),
        "input_dim": tune.choice([32, 64, 128]),
        "batch_size": tune.choice([32, 64, 128]),
        
        # Arquitetura
        "hidden_dim": tune.choice([32, 64, 96, 128]),
        "darts_hidden": tune.choice([16, 32, 64]),
        
        # Otimização
        "lr": tune.loguniform(1e-4, 5e-3),
        "arch_lr": tune.loguniform(1e-5, 1e-3),
        
        # Política IA³
        "delta_min": tune.loguniform(1e-4, 1e-2),
        "alpha_delta_min": tune.loguniform(1e-3, 1e-1),
        "consciousness_min": tune.uniform(0.1, 0.5),
        
        # Configurações CPU
        "use_quantization": tune.choice([True, False]),
        "use_ipex": tune.choice([True, False]),
        
        # Dataset
        "complexity": tune.choice([1, 2, 3]),
        
        # Budget
        "max_cycles": tune.choice([5, 8, 10, 12])
    }
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SCHEDULER ASHA
    # ═══════════════════════════════════════════════════════════════════════════
    
    scheduler = ASHAScheduler(
        time_attr="training_iteration",
        metric="val_loss",
        mode="min",
        max_t=12,  # Máximo de ciclos
        grace_period=2,  # Mínimo antes de parar
        reduction_factor=2,  # Agressividade do corte
        brackets=3  # Número de brackets
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # REPORTER PARA PROGRESS
    # ═══════════════════════════════════════════════════════════════════════════
    
    reporter = CLIReporter(
        metric_columns=["val_loss", "consciousness", "survival_rate", "param_count"],
        parameter_columns=["lr", "hidden_dim", "use_quantization", "use_ipex"]
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUTAR OTIMIZAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n🚀 Iniciando busca com ASHA...")
    
    analysis = tune.run(
        objective_function,
        config=search_space,
        metric="val_loss",
        mode="min",
        scheduler=scheduler,
        progress_reporter=reporter,
        num_samples=num_samples,
        max_concurrent_trials=max_concurrent,
        local_dir=output_dir,
        name="darwin_ia3_asha_optimization",
        resources_per_trial={"cpu": 2},  # 2 CPUs por trial
        verbose=1
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ANÁLISE DOS RESULTADOS
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n📊 ANÁLISE DOS RESULTADOS:")
    
    # Melhor configuração
    best_trial = analysis.get_best_trial("val_loss", "min")
    best_config = best_trial.config
    best_metrics = best_trial.last_result
    
    logger.info(f"\n🏆 MELHOR CONFIGURAÇÃO:")
    logger.info(f"   Loss final: {best_metrics.get('val_loss', 'N/A'):.6f}")
    logger.info(f"   Consciência: {best_metrics.get('consciousness', 'N/A'):.3f}")
    logger.info(f"   Taxa sobrevivência: {best_metrics.get('survival_rate', 'N/A'):.3f}")
    logger.info(f"   Parâmetros: {best_metrics.get('param_count', 'N/A')}")
    
    logger.info(f"\n🔧 Hiperparâmetros ótimos:")
    important_params = ["lr", "arch_lr", "hidden_dim", "darts_hidden", 
                       "use_quantization", "use_ipex", "consciousness_min"]
    for param in important_params:
        if param in best_config:
            logger.info(f"   {param}: {best_config[param]}")
    
    # Salvar melhor configuração
    best_config_path = os.path.join(output_dir, "best_config.json")
    os.makedirs(os.path.dirname(best_config_path), exist_ok=True)
    
    import json
    with open(best_config_path, "w") as f:
        json.dump({
            "best_config": best_config,
            "best_metrics": best_metrics,
            "optimization_info": {
                "num_samples": num_samples,
                "total_trials": len(analysis.trials),
                "optimization_time": time.time()
            }
        }, f, indent=2)
    
    logger.info(f"\n💾 Configuração salva: {best_config_path}")
    logger.info(f"📁 Resultados completos: {output_dir}")
    
    return await analysis, best_config, best_metrics

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="HPO Darwin IA³ com Ray Tune + ASHA")
    parser.add_argument("--samples", type=int, default=16, help="Número de configurações")
    parser.add_argument("--concurrent", type=int, default=2, help="Trials simultâneos")
    parser.add_argument("--output", default="./ray_results", help="Diretório output")
    
    args = parser.parse_args()
    
    if RAY_AVAILABLE:
        run_asha_optimization(
            num_samples=args.samples,
            max_concurrent=args.concurrent,
            output_dir=args.output
        )
    else:
        logger.info("❌ Ray Tune não disponível")
        logger.info("📦 Para instalar: pip install 'ray[tune]'")
        logger.info("📖 Documentação: https://docs.ray.io/en/latest/tune/")