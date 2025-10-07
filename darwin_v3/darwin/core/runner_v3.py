#!/usr/bin/env python3
# /root/darwin_v3/darwin/core/runner_v3.py
"""
Runner Darwin v3 com:
- Dados reais (TinyStories) + sintéticos
- Quantização dinâmica para CPU
- Checkpoints auditáveis
- Métricas Prometheus estruturadas
"""
import os, json, time, copy
from dataclasses import dataclass
from typing import Optional, Dict, Any
import torch
import torch.nn as nn

# Prometheus para métricas
from prometheus_client import start_http_server, Gauge, Counter

# Imports locais
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data.datasets import make_adapter
from core.brain_v3 import DarwinBrainV3

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RunnerCfg:
    """Configuração completa do Runner Darwin v3"""
    seed: int = 42
    input_dim: int = 32
    hidden: int = 64
    device: str = "cpu"
    lr: float = 3e-3
    batch_size: int = 64
    steps_per_round: int = 50
    val_batches: int = 5
    dataset: str = "synthetic"          # "synthetic" | "tinystories"
    dataset_split: str = "train[:1%]"   # TinyStories split
    dynamic_quant_eval: bool = False    # Quantização dinâmica na avaliação
    export_every: int = 0               # 0 = desabilitado
    export_dir: str = "/root/darwin_v3/checkpoints"
    metrics_port: int = 9091
    death_threshold: float = 0.15       # Limiar para Equação da Morte
    ia3_threshold: float = 0.6          # Threshold IA³ por neurônio
    max_rounds: int = 10

# ═══════════════════════════════════════════════════════════════════════════════
# WORM LOGGER SIMPLES
# ═══════════════════════════════════════════════════════════════════════════════

class WormLog:
    """WORM logger simples para auditoria"""
    async def __init__(self, path: str = "/root/darwin_v3/worm.log"):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        logger.info(f"📜 WORM log: {path}")

    async def append(self, record: Dict[str, Any]):
        """Adiciona registro ao WORM"""
        record["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record["unix_time"] = time.time()
        
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("EVENT:" + json.dumps(record, ensure_ascii=False) + "\n")

# ═══════════════════════════════════════════════════════════════════════════════
# RUNNER PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

class DarwinRunnerV3:
    """
    Runner Darwin v3 com evolução quantitativa e qualitativa
    """
    async def __init__(self, cfg: RunnerCfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        
        # Setup determinístico
        torch.manual_seed(cfg.seed)
        
        # Cérebro Darwin v3
        self.brain = DarwinBrainV3(
            input_dim=cfg.input_dim,
            hidden_dim=cfg.hidden,
            lr=cfg.lr,
            device=cfg.device,
            birth_period_deaths=10,
            ia3_threshold=cfg.ia3_threshold
        )
        
        # Dataset adapter
        self.adapter = make_adapter(
            cfg.dataset, 
            input_dim=cfg.input_dim, 
            device=self.device,
            split=cfg.dataset_split, 
            seed=cfg.seed
        )
        
        # WORM logger
        self.worm = WormLog(path="/root/darwin_v3/worm.log")
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS PROMETHEUS
        # ═══════════════════════════════════════════════════════════════════════
        
        # Iniciar servidor se possível
        try:
            start_http_server(cfg.metrics_port)
            logger.info(f"✅ Métricas Prometheus: :{cfg.metrics_port}")
        except OSError:
            logger.info(f"⚠️ Porta {cfg.metrics_port} já em uso")
        
        # Métricas quantitativas
        self.g_neurons = Gauge("darwin_neurons_total", "Neurônios ativos")
        self.g_params = Gauge("darwin_params_total", "Parâmetros totais")
        self.g_round = Gauge("darwin_round_current", "Round atual")
        
        # Métricas qualitativas
        self.g_loss_train = Gauge("darwin_loss_train", "Loss de treino")
        self.g_loss_val = Gauge("darwin_loss_val", "Loss de validação FP32")
        self.g_loss_val_quant = Gauge("darwin_loss_val_quantized", "Loss validação quantizada")
        self.g_consciousness = Gauge("darwin_consciousness_avg", "Consciência média")
        self.g_ia3_score = Gauge("darwin_ia3_score_avg", "Score IA³ médio")
        
        # Métricas evolutivas
        self.g_births = Counter("darwin_births_total", "Nascimentos totais")
        self.g_deaths = Counter("darwin_deaths_total", "Mortes totais")
        self.g_extinctions = Counter("darwin_extinctions_total", "Extinções totais")
        self.g_survival_rate = Gauge("darwin_survival_rate", "Taxa de sobrevivência")
        
        # TEIS proxies
        self.g_delta_linf = Gauge("darwin_delta_linf", "ΔL∞")
        self.g_integrity = Gauge("darwin_integrity_I", "Integridade I")
        self.g_novelty = Gauge("darwin_novelty", "Novidade")
        
        logger.info(f"🎯 DarwinRunnerV3 configurado:")
        logger.info(f"   Dataset: {cfg.dataset}")
        logger.info(f"   Quantização: {cfg.dynamic_quant_eval}")
        logger.info(f"   Rounds: {cfg.max_rounds}")

    # ═══════════════════════════════════════════════════════════════════════════
    # QUANTIZAÇÃO DINÂMICA
    # ═══════════════════════════════════════════════════════════════════════════
    
    @staticmethod
    async def _quantize_dynamic_for_eval(model: nn.Module) -> nn.Module:
        """
        Quantização dinâmica INT8 em nn.Linear para avaliação CPU
        Referência: PyTorch Dynamic Quantization
        """
        try:
            # Cópia do modelo para quantização
            model_copy = copy.deepcopy(model).cpu().eval()
            
            # Aplicar quantização dinâmica
            quantized_model = torch.ao.quantization.quantize_dynamic(
                model_copy, 
                {nn.Linear},  # Quantizar apenas Linear layers
                dtype=torch.qint8
            )
            
            logger.info(f"   ⚡ Quantização dinâmica aplicada (INT8)")
            return await quantized_model
            
        except Exception as e:
            logger.info(f"   ⚠️ Quantização falhou: {e}")
            return await model.cpu().eval()

    async def _evaluate_loss(self, model: nn.Module, use_quantization: bool = False) -> float:
        """
        Avalia loss do modelo (FP32 ou quantizado)
        
        Args:
            model: Modelo a avaliar
            use_quantization: Se deve aplicar quantização
            
        Returns:
            Loss média
        """
        if use_quantization:
            eval_model = self._quantize_dynamic_for_eval(model)
        else:
            eval_model = model
        
        eval_model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for _ in range(self.cfg.val_batches):
                x, y = self.adapter.next_batch(self.cfg.batch_size)
                
                # Mover dados para CPU se quantizado
                if use_quantization:
                    x, y = x.cpu(), y.cpu()
                
                pred = eval_model(x)
                loss = self.brain.loss_fn(pred, y)
                total_loss += float(loss.item())
        
        return await total_loss / max(1, self.cfg.val_batches)

    # ═══════════════════════════════════════════════════════════════════════════
    # TREINO E ROUND
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def _train_step(self) -> float:
        """Executa um step de treino"""
        self.brain.train()
        
        # Gerar batch
        x, y = self.adapter.next_batch(self.cfg.batch_size)
        
        # Forward + backward
        pred = self.brain(x)
        loss = self.brain.loss_fn(pred, y)
        
        self.brain.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.brain.parameters(), max_norm=1.0)
        
        self.brain.optimizer.step()
        
        return await float(loss.item())

    async def run_round(self) -> Dict[str, Any]:
        """
        Executa uma rodada completa Darwin v3:
        1. Treino (steps_per_round)
        2. Avaliação (FP32 + quantizada opcional)
        3. Análise por neurônio
        4. Equação da Morte por neurônio
        5. Nascimentos obrigatório + periódico
        6. Métricas e checkpoints
        """
        self.brain.round += 1
        round_start = time.time()
        
        logger.info(f"\n{'─'*70}")
        logger.info(f"🔄 ROUND DARWIN V3 #{self.brain.round}")
        logger.info(f"{'─'*70}")
        logger.info(f"Neurônios: {self.brain.neuron_count()}")
        logger.info(f"Parâmetros: {sum(p.numel() for p in self.brain.parameters()):,}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # TREINO
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n📚 Treino ({self.cfg.steps_per_round} steps)...")
        train_losses = []
        
        for step in range(self.cfg.steps_per_round):
            loss = self._train_step()
            train_losses.append(loss)
        
        train_loss = sum(train_losses) / len(train_losses)
        logger.info(f"   Loss média: {train_loss:.6f}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # AVALIAÇÃO
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n🔬 Avaliação...")
        
        # Avaliação FP32
        val_loss_fp32 = self._evaluate_loss(self.brain.model, use_quantization=False)
        logger.info(f"   Loss val (FP32): {val_loss_fp32:.6f}")
        
        # Avaliação quantizada (opcional)
        val_loss_quant = None
        if self.cfg.dynamic_quant_eval:
            val_loss_quant = self._evaluate_loss(self.brain.model, use_quantization=True)
            logger.info(f"   Loss val (INT8): {val_loss_quant:.6f}")
            
            # Comparação quantização
            quant_diff = abs(val_loss_fp32 - val_loss_quant)
            logger.info(f"   Diferença quantização: {quant_diff:.6f}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # ANÁLISE POR NEURÔNIO
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n🧠 Análise por neurônio...")
        
        # Coletar estatísticas
        sample_x = torch.randn(64, self.cfg.input_dim, device=self.device)
        self.brain._collect_neuron_statistics(sample_x)
        
        # Aplicar Equação da Morte
        death_results = self.brain.apply_death_equation_per_neuron(val_loss_fp32)
        
        # ═══════════════════════════════════════════════════════════════════════
        # NASCIMENTOS
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n🌱 Nascimentos...")
        
        # Obrigatório por rodada
        self.brain.mandatory_birth_per_round()
        
        # Periódico por mortes
        self.brain.periodic_birth_from_deaths()
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS E LOGGING
        # ═══════════════════════════════════════════════════════════════════════
        
        round_time = time.time() - round_start
        
        # Estatísticas do round
        round_stats = {
            "round": self.brain.round,
            "generation": self.brain.generation,
            "round_time": round_time,
            
            # Quantitativo
            "neurons_count": self.brain.neuron_count(),
            "total_params": sum(p.numel() for p in self.brain.parameters()),
            "births_total": self.brain.births_total,
            "deaths_total": self.brain.deaths_total,
            "extinctions_total": self.brain.extinctions_total,
            
            # Qualitativo
            "train_loss": train_loss,
            "val_loss_fp32": val_loss_fp32,
            "val_loss_quant": val_loss_quant,
            
            # IA³ e Darwin
            "death_results": death_results,
            "dataset_info": self.adapter.get_info()
        }
        
        # Calcular métricas agregadas
        if death_results["evaluations"]:
            evaluations = death_results["evaluations"]
            ia3_scores = [e["ia3_score"] for e in evaluations]
            consciousness_scores = [e["consciousness"] for e in evaluations]
            
            round_stats.update({
                "ia3_score_avg": sum(ia3_scores) / len(ia3_scores),
                "consciousness_avg": sum(consciousness_scores) / len(consciousness_scores),
                "survival_rate": death_results["survivors"] / len(evaluations)
            })
        else:
            round_stats.update({
                "ia3_score_avg": 0.0,
                "consciousness_avg": 0.0,
                "survival_rate": 0.0
            })
        
        # Atualizar métricas Prometheus
        self._update_prometheus_metrics(round_stats)
        
        # WORM log
        self.worm.append(round_stats)
        
        # Export checkpoint se configurado
        if self.cfg.export_every > 0 and (self.brain.round % self.cfg.export_every == 0):
            self._export_checkpoint(round_stats)
        
        # Log de progresso
        logger.info(f"\n✅ ROUND {self.brain.round} COMPLETO:")
        logger.info(f"   Tempo: {round_time:.2f}s")
        logger.info(f"   Neurônios: {round_stats['neurons_count']}")
        logger.info(f"   Parâmetros: {round_stats['total_params']:,}")
        logger.info(f"   Loss val: {val_loss_fp32:.6f}")
        logger.info(f"   IA³ avg: {round_stats['ia3_score_avg']:.3f}")
        logger.info(f"   Consciência: {round_stats['consciousness_avg']:.3f}")
        logger.info(f"   Sobrevivência: {round_stats['survival_rate']:.3f}")
        
        return await round_stats

    async def _update_prometheus_metrics(self, stats: Dict[str, Any]):
        """Atualiza métricas Prometheus"""
        # Quantitativas
        self.g_neurons.set(stats["neurons_count"])
        self.g_params.set(stats["total_params"])
        self.g_round.set(stats["round"])
        
        # Qualitativas
        self.g_loss_train.set(stats["train_loss"])
        self.g_loss_val.set(stats["val_loss_fp32"])
        if stats["val_loss_quant"] is not None:
            self.g_loss_val_quant.set(stats["val_loss_quant"])
        
        self.g_consciousness.set(stats["consciousness_avg"])
        self.g_ia3_score.set(stats["ia3_score_avg"])
        self.g_survival_rate.set(stats["survival_rate"])
        
        # Incrementar counters apenas quando há mudança
        # (implementação simplificada - em produção, verificar diferenças)
        if stats["round"] == 1:  # Primeira rodada
            self.g_births.inc(stats["births_total"])
            self.g_deaths.inc(stats["deaths_total"])
            self.g_extinctions.inc(stats["extinctions_total"])

    async def _export_checkpoint(self, metadata: Dict[str, Any]):
        """Exporta checkpoint auditável"""
        os.makedirs(self.cfg.export_dir, exist_ok=True)
        
        # Nomes dos arquivos
        round_tag = f"r{self.brain.round:04d}"
        pt_path = os.path.join(self.cfg.export_dir, f"darwin_brain_{round_tag}.pt")
        meta_path = os.path.join(self.cfg.export_dir, f"darwin_meta_{round_tag}.json")
        
        # Salvar estado do modelo
        checkpoint = {
            "model_state": self.brain.state_dict(),
            "config": self.cfg.__dict__,
            "round_metadata": metadata
        }
        
        torch.save(checkpoint, pt_path)
        
        # Salvar metadados em JSON
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"   💾 Checkpoint: {round_tag}")

    async def run_complete_session(self):
        """Executa sessão completa de evolução Darwin v3"""
        logger.info(f"\n{'='*80}")
        logger.info(f"🧬 INICIANDO SESSÃO DARWIN V3")
        logger.info(f"{'='*80}")
        
        session_start = time.time()
        round_results = []
        
        # Log inicial
        self.worm.append({
            "event": "session_start",
            "config": self.cfg.__dict__,
            "dataset_info": self.adapter.get_info(),
            "initial_params": sum(p.numel() for p in self.brain.parameters())
        })
        
        try:
            for round_num in range(1, self.cfg.max_rounds + 1):
                round_result = self.run_round()
                round_results.append(round_result)
                
                # Pausa para observabilidade
                time.sleep(0.05)
        
        except KeyboardInterrupt:
            logger.info(f"\n🛑 Sessão interrompida no round {round_num}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # RELATÓRIO FINAL
        # ═══════════════════════════════════════════════════════════════════════
        
        session_time = time.time() - session_start
        
        if round_results:
            final_stats = round_results[-1]
            initial_stats = round_results[0]
            
            # Calcular evolução quantitativa
            param_growth = final_stats["total_params"] - initial_stats["total_params"]
            neuron_growth = final_stats["neurons_count"] - initial_stats["neurons_count"]
            
            # Calcular evolução qualitativa
            consciousness_improvement = final_stats["consciousness_avg"] - initial_stats["consciousness_avg"]
            ia3_improvement = final_stats["ia3_score_avg"] - initial_stats["ia3_score_avg"]
            
            logger.info(f"\n{'='*80}")
            logger.info(f"🏁 SESSÃO DARWIN V3 FINALIZADA")
            logger.info(f"{'='*80}")
            logger.info(f"Tempo total: {session_time:.2f}s")
            logger.info(f"Rounds: {len(round_results)}")
            
            logger.info(f"\n📈 EVOLUÇÃO QUANTITATIVA:")
            logger.info(f"   Neurônios: {initial_stats['neurons_count']} → {final_stats['neurons_count']} (+{neuron_growth})")
            logger.info(f"   Parâmetros: {initial_stats['total_params']:,} → {final_stats['total_params']:,} (+{param_growth:,})")
            logger.info(f"   Nascimentos: {final_stats['births_total']}")
            logger.info(f"   Mortes: {final_stats['deaths_total']}")
            
            logger.info(f"\n📊 EVOLUÇÃO QUALITATIVA:")
            logger.info(f"   Consciência: {initial_stats['consciousness_avg']:.3f} → {final_stats['consciousness_avg']:.3f} ({consciousness_improvement:+.3f})")
            logger.info(f"   IA³ Score: {initial_stats['ia3_score_avg']:.3f} → {final_stats['ia3_score_avg']:.3f} ({ia3_improvement:+.3f})")
            logger.info(f"   Taxa sobrevivência: {final_stats['survival_rate']:.3f}")
            
            # WORM final
            self.worm.append({
                "event": "session_complete",
                "session_time": session_time,
                "rounds_completed": len(round_results),
                "evolution_summary": {
                    "quantitative": {
                        "neuron_growth": neuron_growth,
                        "param_growth": param_growth,
                        "births": final_stats['births_total'],
                        "deaths": final_stats['deaths_total']
                    },
                    "qualitative": {
                        "consciousness_improvement": consciousness_improvement,
                        "ia3_improvement": ia3_improvement,
                        "final_survival_rate": final_stats['survival_rate']
                    }
                },
                "final_stats": final_stats
            })
        
        return await round_results

if __name__ == "__main__":
    # Teste do runner
    logger.info("🧪 Testando DarwinRunnerV3...")
    
    # Configuração de teste
    cfg = RunnerCfg(
        seed=42,
        input_dim=16,
        hidden=8,
        dataset="synthetic",
        max_rounds=3,
        steps_per_round=20,
        dynamic_quant_eval=True,
        export_every=2
    )
    
    # Criar runner
    runner = DarwinRunnerV3(cfg)
    
    # Executar algumas rodadas
    results = runner.run_complete_session()
    
    logger.info(f"\n📊 Resultados: {len(results)} rounds executados")
    if results:
        final = results[-1]
        logger.info(f"   Final: {final['neurons_count']} neurônios, {final['total_params']} params")
        logger.info(f"   Consciência: {final['consciousness_avg']:.3f}")
    
    logger.info(f"\n✅ DarwinRunnerV3 funcionando!")