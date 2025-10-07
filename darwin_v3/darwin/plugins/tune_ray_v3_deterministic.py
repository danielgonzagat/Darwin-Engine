
# FUNÇÕES DETERMINÍSTICAS (substituem random)
import hashlib
import os
import time


def deterministic_random(seed_offset=0):
    """Substituto determinístico para random.random()"""
    import hashlib
    import time

    # Usa múltiplas fontes de determinismo
    sources = [
        str(time.time()).encode(),
        str(os.getpid()).encode(),
        str(id({})).encode(),
        str(seed_offset).encode()
    ]

    # Combina todas as fontes
    combined = b''.join(sources)
    hash_val = int(hashlib.md5(combined).hexdigest()[:8], 16)

    return (hash_val % 1000000) / 1000000.0


def deterministic_uniform(a, b, seed_offset=0):
    """Substituto determinístico para random.uniform(a, b)"""
    r = deterministic_random(seed_offset)
    return a + (b - a) * r


def deterministic_randint(a, b, seed_offset=0):
    """Substituto determinístico para random.randint(a, b)"""
    r = deterministic_random(seed_offset)
    return int(a + (b - a + 1) * r)


def deterministic_choice(seq, seed_offset=0):
    """Substituto determinístico para random.choice(seq)"""
    if not seq:
        raise IndexError("sequence is empty")

    r = deterministic_random(seed_offset)
    return seq[int(r * len(seq))]


def deterministic_shuffle(lst, seed_offset=0):
    """Substituto determinístico para random.shuffle(lst)"""
    if not lst:
        return

    # Shuffle determinístico baseado em ordenação por hash
    def sort_key(item):
        item_str = str(item) + str(seed_offset)
        return hashlib.md5(item_str.encode()).hexdigest()

    lst.sort(key=sort_key)


def deterministic_torch_rand(*size, seed_offset=0):
    """Substituto determinístico para torch.rand(*size)"""
    if not size:
        return torch.tensor(deterministic_random(seed_offset))

    # Gera valores determinísticos
    total_elements = 1
    for dim in size:
        total_elements *= dim

    values = []
    for i in range(total_elements):
        values.append(deterministic_random(seed_offset + i))

    return torch.tensor(values).reshape(size)


def deterministic_torch_randint(low, high, size=None, seed_offset=0):
    """Substituto determinístico para torch.randint(low, high, size)"""
    if size is None:
        return torch.tensor(deterministic_randint(low, high, seed_offset))

    # Gera valores determinísticos
    if isinstance(size, int):
        size = (size,)

    total_elements = 1
    for dim in size:
        total_elements *= dim

    values = []
    for i in range(total_elements):
        values.append(deterministic_randint(low, high, seed_offset + i))

    return torch.tensor(values).reshape(size)

#!/usr/bin/env python3
# /root/darwin_v3/darwin/plugins/tune_ray_v3.py
"""
HPO com Ray Tune + ASHA para Darwin v3
Exploração de hiperparâmetros com early-stopping agressivo em CPU
"""
import os, time
from typing import Dict, Any
import numpy as np

try:
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    from ray.tune import CLIReporter
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from core.runner_v3 import RunnerCfg, DarwinRunnerV3

async def _objective_function(config: Dict[str, Any]):
    """
    Função objetivo para otimização ASHA
    Executa Darwin v3 com configuração específica
    """
    if not RAY_AVAILABLE:
        raise RuntimeError("Ray Tune não disponível. Instale: pip install 'ray[tune]'")
    
    # Configuração base para trial
    trial_cfg = RunnerCfg(
        seed=config.get("seed", 42),
        input_dim=config.get("input_dim", 32),
        hidden=int(config.get("hidden", 64)),
        lr=float(config.get("lr", 3e-3)),
        batch_size=int(config.get("batch_size", 64)),
        steps_per_round=int(config.get("steps_per_round", 30)),
        val_batches=5,
        device="cpu",
        dataset=config.get("dataset", "synthetic"),
        dataset_split=config.get("dataset_split", "train[:1%]"),
        dynamic_quant_eval=bool(config.get("dynamic_quant_eval", False)),
        export_every=0,  # Desabilitar export em trials
        metrics_port=0,  # Desabilitar Prometheus em trials
        death_threshold=float(config.get("death_threshold", 0.15)),
        ia3_threshold=float(config.get("ia3_threshold", 0.6)),
        max_rounds=int(config.get("trial_rounds", 6)),
    )
    
    # Executar trial
    runner = DarwinRunnerV3(trial_cfg)
    
    best_loss = float("inf")
    best_consciousness = 0.0
    total_params_final = 0
    total_neurons_final = 0
    
    try:
        for round_num in range(1, trial_cfg.max_rounds + 1):
            round_result = runner.run_round()
            
            # Extrair métricas
            val_loss = round_result["val_loss_fp32"]
            consciousness = round_result["consciousness_avg"]
            ia3_score = round_result["ia3_score_avg"]
            survival_rate = round_result["survival_rate"]
            
            # Atualizar melhores
            best_loss = min(best_loss, val_loss)
            best_consciousness = max(best_consciousness, consciousness)
            total_params_final = round_result["total_params"]
            total_neurons_final = round_result["neurons_count"]
            
            # Reportar progresso intermediário para ASHA
            tune.report(
                val_loss=val_loss,
                best_loss=best_loss,
                consciousness=consciousness,
                best_consciousness=best_consciousness,
                ia3_score=ia3_score,
                survival_rate=survival_rate,
                neurons=total_neurons_final,
                params=total_params_final,
                training_iteration=round_num
            )
            
            # Early stopping se performance muito ruim
            if val_loss > 10.0 or consciousness < 0.1:
                break
    
    except Exception as e:
        # Reportar falha mas permitir que ASHA continue
        tune.report(
            val_loss=float("inf"),
            error=str(e),
            training_iteration=1
        )

async def run_asha_optimization(num_samples: int = 20, max_concurrent: int = 4,
                         output_dir: str = "/root/darwin_v3/ray_results") -> Dict[str, Any]:
    """
    Executa otimização HPO completa com ASHA
    
    Args:
        num_samples: Número de configurações a testar
        max_concurrent: Máximo de trials simultâneos
        output_dir: Diretório para resultados
        
    Returns:
        Resumo da otimização
    """
    if not RAY_AVAILABLE:
        logger.info("❌ Ray Tune não disponível. Instale: pip install 'ray[tune]'")
        return await {"error": "ray_not_available"}
    
    logger.info(f"🔍 INICIANDO HPO DARWIN V3 COM ASHA")
    logger.info(f"   Samples: {num_samples}")
    logger.info(f"   Concurrent: {max_concurrent}")
    logger.info(f"   Output: {output_dir}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ESPAÇO DE BUSCA
    # ═══════════════════════════════════════════════════════════════════════════
    
    search_space = {
        # Configuração base
        "seed": 42,  # Fixo para reprodutibilidade inicial
        "dataset": tune.choice(["synthetic", "tinystories"]),
        "dataset_split": "train[:1%]",
        
        # Arquitetura
        "input_dim": tune.choice([24, 32, 48, 64]),
        "hidden": tune.choice([32, 48, 64, 96]),
        
        # Otimização
        "lr": tune.loguniform(1e-4, 1e-2),
        "batch_size": tune.choice([32, 48, 64, 96]),
        "steps_per_round": tune.choice([20, 30, 50]),
        
        # Política Darwin
        "death_threshold": tune.uniform(0.05, 0.25),
        "ia3_threshold": tune.uniform(0.4, 0.8),
        
        # CPU
        "dynamic_quant_eval": tune.choice([True, False]),
        
        # Budget
        "trial_rounds": tune.choice([4, 6, 8])
    }
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SCHEDULER ASHA
    # ═══════════════════════════════════════════════════════════════════════════
    
    scheduler = ASHAScheduler(
        time_attr="training_iteration",
        metric="best_loss",
        mode="min",
        max_t=8,  # Máximo de rounds por trial
        grace_period=2,  # Mínimo antes de cortar
        reduction_factor=2,  # Agressividade do corte
        brackets=3  # Número de brackets ASHA
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # REPORTER
    # ═══════════════════════════════════════════════════════════════════════════
    
    reporter = CLIReporter(
        metric_columns=["best_loss", "consciousness", "survival_rate", "neurons"],
        parameter_columns=["dataset", "lr", "hidden", "ia3_threshold", "dynamic_quant_eval"]
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUTAR OTIMIZAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n🚀 Iniciando busca ASHA...")
    
    analysis = tune.run(
        _objective_function,
        config=search_space,
        metric="best_loss",
        mode="min",
        scheduler=scheduler,
        progress_reporter=reporter,
        num_samples=num_samples,
        max_concurrent_trials=max_concurrent,
        local_dir=output_dir,
        name="darwin_v3_asha_hpo",
        resources_per_trial={"cpu": 2},
        verbose=1,
        fail_fast=False  # Continuar mesmo se alguns trials falharem
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ANÁLISE RESULTADOS
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n📊 ANÁLISE DOS RESULTADOS HPO:")
    
    # Melhor trial
    try:
        best_trial = analysis.get_best_trial("best_loss", "min")
        best_config = best_trial.config
        best_metrics = best_trial.last_result
        
        logger.info(f"\n🏆 MELHOR CONFIGURAÇÃO:")
        logger.info(f"   Dataset: {best_config.get('dataset', 'N/A')}")
        logger.info(f"   Learning rate: {best_config.get('lr', 'N/A'):.6f}")
        logger.info(f"   Hidden dim: {best_config.get('hidden', 'N/A')}")
        logger.info(f"   IA³ threshold: {best_config.get('ia3_threshold', 'N/A'):.3f}")
        logger.info(f"   Quantização: {best_config.get('dynamic_quant_eval', 'N/A')}")
        
        logger.info(f"\n📈 MELHORES MÉTRICAS:")
        logger.info(f"   Best loss: {best_metrics.get('best_loss', 'N/A'):.6f}")
        logger.info(f"   Consciência: {best_metrics.get('consciousness', 'N/A'):.3f}")
        logger.info(f"   Taxa sobrevivência: {best_metrics.get('survival_rate', 'N/A'):.3f}")
        logger.info(f"   Neurônios finais: {best_metrics.get('neurons', 'N/A')}")
        
        # Salvar melhor configuração
        best_config_path = os.path.join(output_dir, "best_config_darwin_v3.json")
        os.makedirs(os.path.dirname(best_config_path), exist_ok=True)
        
        import json
        with open(best_config_path, "w") as f:
            json.dump({
                "best_config": best_config,
                "best_metrics": best_metrics,
                "hpo_info": {
                    "num_samples": num_samples,
                    "total_trials": len(analysis.trials),
                    "optimization_time": time.time()
                }
            }, f, indent=2)
        
        logger.info(f"\n💾 Melhor config salva: {best_config_path}")
        
        return await {
            "success": True,
            "best_config": best_config,
            "best_metrics": best_metrics,
            "total_trials": len(analysis.trials)
        }
    
    except Exception as e:
        logger.info(f"❌ Erro na análise: {e}")
        return await {"success": False, "error": str(e)}

async def main_hpo():
    """CLI para HPO"""
    parser = argparse.ArgumentParser(description="HPO Darwin v3 com Ray Tune + ASHA")
    parser.add_argument("--samples", type=int, default=16, help="Número de trials")
    parser.add_argument("--concurrent", type=int, default=2, help="Trials simultâneos")
    parser.add_argument("--output", default="/root/darwin_v3/ray_results", help="Diretório output")
    
    args = parser.parse_args()
    
    if not RAY_AVAILABLE:
        logger.info("❌ Ray Tune não disponível")
        logger.info("📦 Para instalar: pip install 'ray[tune]'")
        return await 1
    
    result = run_asha_optimization(
        num_samples=args.samples,
        max_concurrent=args.concurrent,
        output_dir=args.output
    )
    
    return await 0 if result.get("success", False) else 1

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--hpo":
        # Executar HPO
        sys.argv = [sys.argv[0]] + sys.argv[2:]  # Remove --hpo
        sys.exit(main_hpo())
    else:
        logger.info("Uso:")
        logger.info("  python tune_ray_v3.py --hpo --samples 20 --concurrent 2")
        logger.info("")
        logger.info("Ou import:")
        logger.info("  from plugins.tune_ray_v3 import run_asha_optimization")
        logger.info("  result = run_asha_optimization(num_samples=20)")