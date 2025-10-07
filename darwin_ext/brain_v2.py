# darwin_ext/brain_v2.py
"""
Cérebro IA³ v2 com integração completa:
- DARTS diferenciável
- Net2Net preservando função  
- Quantização CPU + IPEX
- Prova IA³ rigorosa por rodada
- Observabilidade completa
"""
import math, time
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, Tuple, List

import sys
import os
sys.path.append(os.path.dirname(__file__))

from darts_head import DartsHead
from growth_net2net import net2wider_linear, net2deeper_linear, validate_function_preservation
from quant_cpu import optimize_model_for_cpu
from ia3_proof import IA3ProofPolicy

class SmallMLP(nn.Module):
    """
    MLP compacto com cabeça DARTS:
    - Feature extraction layers
    - DARTS head com operações mistas
    - Compatível com Net2Net
    """
    async def __init__(self, input_dim: int, hidden: int = 64, darts_hidden: int = 64):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden
        
        # Feature extraction (compatível com Net2Net)
        self.feats = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),  # Esta camada pode crescer via Net2Wider
            nn.GELU(),
        )
        
        # Cabeça DARTS diferenciável
        self.head = DartsHead(in_dim=hidden, hidden=darts_hidden)
        
        # Inicialização
        self._initialize_weights()

    async def _initialize_weights(self):
        """Inicialização cuidadosa dos pesos"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                nn.init.zeros_(m.bias)

    async def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass completo"""
        features = self.feats(x)
        output = self.head(features)
        return await output

    @torch.no_grad()
    async def forward_with_mask(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward com máscara para ablação (teste de contribuição)"""
        # Features normais
        h = self.feats[0](x)  # Linear
        h = self.feats[1](h)  # GELU
        h = self.feats[2](h)  # Linear (pode ser mascarada)
        
        # Aplicar máscara se compatível
        if h.shape == mask.shape:
            h = h * mask
        elif h.shape[1] == mask.shape[1]:
            h = h * mask.unsqueeze(0)
        
        h = self.feats[3](h)  # GELU final
        
        # Cabeça DARTS
        return await self.head(h)

    async def get_architecture_summary(self) -> Dict[str, Any]:
        """Retorna resumo da arquitetura atual"""
        # Informações DARTS
        darts_info = self.head.get_architecture_info()
        
        # Contagem de parâmetros
        total_params = sum(p.numel() for p in self.parameters())
        
        # Largura efetiva (segunda Linear)
        effective_width = self.feats[2].out_features
        
        return await {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "effective_width": effective_width,
            "total_params": total_params,
            "darts_info": darts_info,
            "architecture_vector": darts_info["all_weights"]
        }

class BrainV2:
    """
    Cérebro Darwin IA³ v2 com todos os recursos avançados:
    - DARTS para busca arquitetural
    - Net2Net para crescimento
    - Quantização e IPEX para CPU
    - Prova IA³ rigorosa
    """
    async def __init__(self, 
                 d_input: int = 64, 
                 hidden: int = 64, 
                 darts_hidden: int = 64,
                 lr: float = 1e-3,
                 arch_lr: float = 5e-4,
                 seed: int = 42,
                 use_quant: bool = False,
                 use_ipex: bool = False,
                 device: str = "cpu"):
        
        # Setup determinístico
        torch.manual_seed(seed)
        
        # Criar modelo
        self.model = SmallMLP(d_input, hidden, darts_hidden).to(device)
        self.device = device
        self.criterion = nn.MSELoss()
        
        # Otimizadores separados (pesos + arquitetura)
        weight_params = [p for n, p in self.model.named_parameters() if "alphas" not in n]
        arch_params = [self.model.head.alphas]
        
        self.optimizer = optim.AdamW(weight_params, lr=lr, weight_decay=1e-5)
        self.arch_optimizer = optim.Adam(arch_params, lr=arch_lr)
        
        # Aplicar otimizações CPU
        self.use_quant = use_quant
        self.use_ipex = use_ipex
        
        if use_ipex or use_quant:
            self.model, self.optimizer, opt_info = optimize_model_for_cpu(
                self.model, self.optimizer, 
                use_quantization=use_quant, 
                use_ipex=use_ipex
            )
            logger.info(f"   🚀 Otimizações CPU: {opt_info}")
        
        # Estado para prova IA³
        self.prev_state = None
        self.neuron_births = 0
        self.neuron_deaths = 0
        self.cycle_count = 0
        
        # Histórico para análise
        self.loss_history = []
        self.consciousness_history = []
        
        logger.info(f"🧠 BrainV2 inicializado:")
        logger.info(f"   Modelo: {d_input} → {hidden} → 1")
        logger.info(f"   DARTS hidden: {darts_hidden}")
        logger.info(f"   LR: {lr}, Arch LR: {arch_lr}")
        logger.info(f"   Quantização: {use_quant}, IPEX: {use_ipex}")

    async def get_current_stats(self, x_batch: torch.Tensor, y_batch: torch.Tensor) -> Dict[str, Any]:
        """Coleta estatísticas atuais do modelo"""
        self.model.eval()
        
        with torch.no_grad():
            # Performance básica
            y_pred = self.model(x_batch.to(self.device))
            val_loss = self.criterion(y_pred, y_batch.to(self.device)).item()
            
            # Arquitetura
            arch_summary = self.model.get_architecture_summary()
            
            # Robustez a ruído
            noise = 0.01 * torch.randn_like(x_batch)
            y_pred_noisy = self.model((x_batch + noise).to(self.device))
            noise_loss = self.criterion(y_pred_noisy, y_batch.to(self.device)).item()
            noise_robust = -(noise_loss - val_loss)  # Negativo se degradou
        
        return await {
            "val_loss": val_loss,
            "param_count": arch_summary["total_params"],
            "alphas_norm": float(self.model.head.alphas.norm().item()),
            "noise_robust": noise_robust,
            "architecture_summary": arch_summary
        }

    async def train_epoch(self, train_loader, max_batches: int = 200, 
                   train_architecture: bool = True) -> float:
        """
        Treina uma época com otimização dual (pesos + arquitetura)
        
        Args:
            train_loader: DataLoader de treino
            max_batches: Máximo de batches por época
            train_architecture: Se deve treinar alphas DARTS
            
        Returns:
            Loss média da época
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for i, (x_batch, y_batch) in enumerate(train_loader):
            if i >= max_batches:
                break
            
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # ═══════════════════════════════════════════════════════════════════
            # TREINO DOS PESOS
            # ═══════════════════════════════════════════════════════════════════
            
            self.optimizer.zero_grad()
            y_pred = self.model(x_batch)
            loss = self.criterion(y_pred, y_batch)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # ═══════════════════════════════════════════════════════════════════
            # TREINO DA ARQUITETURA (DARTS)
            # ═══════════════════════════════════════════════════════════════════
            
            if train_architecture and i % 2 == 0:  # Treinar alphas em passos alternados
                self.arch_optimizer.zero_grad()
                
                # Re-forward para gradientes dos alphas
                y_pred_arch = self.model(x_batch)
                arch_loss = self.criterion(y_pred_arch, y_batch)
                arch_loss.backward()
                
                # Gradient clipping para alphas
                torch.nn.utils.clip_grad_norm_([self.model.head.alphas], max_norm=0.5)
                
                self.arch_optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return await total_loss / max(1, num_batches)

    async def weight_delta(self, prev_state_dict: Dict[str, torch.Tensor]) -> float:
        """Calcula mudança L2 nos pesos vs estado anterior"""
        if not prev_state_dict:
            return await 0.0
        
        delta_squared = 0.0
        current_state = self.model.state_dict()
        
        for key, param in current_state.items():
            if key in prev_state_dict:
                if "alphas" not in key:  # Excluir alphas (são arquiteturais)
                    delta = (param - prev_state_dict[key].to(param.device)).float()
                    delta_squared += delta.pow(2).sum().item()
        
        return await math.sqrt(delta_squared)

    async def birth_neuron(self, widen_by: int = 8):
        """Crescimento via Net2Wider na segunda camada Linear"""
        # Acessar segunda Linear do features
        target_layer = self.model.feats[2]  # nn.Linear
        old_out = target_layer.out_features
        new_out = old_out + widen_by
        
        # Aplicar Net2Wider
        expanded_layer = net2wider_linear(target_layer, new_out)
        self.model.feats[2] = expanded_layer
        
        # Recriar otimizadores para novos parâmetros
        weight_params = [p for n, p in self.model.named_parameters() if "alphas" not in n]
        
        old_lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer = optim.AdamW(weight_params, lr=old_lr, weight_decay=1e-5)
        
        self.neuron_births += widen_by
        
        logger.info(f"   🧬 Net2Wider aplicado: {old_out} → {new_out} neurônios (+{widen_by})")
        
        return await widen_by

    async def prune_neurons(self, ratio: float = 0.1):
        """
        Poda neurônios com menor contribuição (Net2Net reverso)
        """
        target_layer = self.model.feats[2]  # nn.Linear
        current_width = target_layer.out_features
        
        if current_width <= 8:  # Não podar se muito pequeno
            return await 0
        
        # Calcular importância por neurônio (norma dos pesos)
        with torch.no_grad():
            neuron_norms = torch.norm(target_layer.weight, dim=1)  # [out_features]
            
            # Número de neurônios a podar
            num_to_prune = max(1, int(ratio * current_width))
            
            # Índices dos piores neurônios
            _, worst_indices = torch.topk(neuron_norms, num_to_prune, largest=False)
            
            # Índices a manter
            keep_indices = [i for i in range(current_width) if i not in worst_indices.tolist()]
            
            # Criar nova camada reduzida
            new_width = len(keep_indices)
            new_layer = nn.Linear(target_layer.in_features, new_width, bias=target_layer.bias is not None)
            
            # Copiar pesos dos neurônios mantidos
            new_layer.weight.copy_(target_layer.weight[keep_indices])
            if target_layer.bias is not None:
                new_layer.bias.copy_(target_layer.bias[keep_indices])
            
            # Substituir camada
            self.model.feats[2] = new_layer
            
            # Recriar otimizadores
            weight_params = [p for n, p in self.model.named_parameters() if "alphas" not in n]
            old_lr = self.optimizer.param_groups[0]["lr"]
            self.optimizer = optim.AdamW(weight_params, lr=old_lr, weight_decay=1e-5)
        
        self.neuron_deaths += num_to_prune
        
        logger.info(f"   ✂️ Poda executada: {current_width} → {new_width} neurônios (-{num_to_prune})")
        
        return await num_to_prune

    async def maybe_quantize(self):
        """Aplica quantização dinâmica se habilitada"""
        if self.use_quant:
            try:
                from .quant_cpu import apply_dynamic_quantization
                self.model = apply_dynamic_quantization(self.model)
                logger.info(f"   ⚡ Quantização dinâmica aplicada")
            except Exception as e:
                logger.info(f"   ⚠️ Quantização falhou: {e}")

    async def step_cycle(self, train_loader, val_loader, proof_policy: IA3ProofPolicy,
                  metrics=None, worm=None, cycle_id: int = 0) -> Dict[str, Any]:
        """
        Executa um ciclo completo Darwin IA³:
        1. Backup estado anterior
        2. Treino com DARTS
        3. Avaliação IA³ rigorosa
        4. Aplicação da Equação da Morte
        5. Crescimento Net2Net
        6. Métricas e WORM logging
        """
        cycle_start = time.time()
        self.cycle_count += 1
        
        logger.info(f"\n{'─'*70}")
        logger.info(f"🔄 CICLO DARWIN IA³ v2 #{cycle_id}")
        logger.info(f"{'─'*70}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # BACKUP ESTADO ANTERIOR
        # ═══════════════════════════════════════════════════════════════════════
        
        # Snapshot dos pesos para Net2Net
        prev_state_dict = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        
        # Estatísticas anteriores para prova IA³
        val_batch = next(iter(val_loader))
        prev_stats = self.get_current_stats(val_batch[0], val_batch[1])
        
        if self.prev_state is None:
            self.prev_state = prev_stats.copy()
        
        logger.info(f"   📊 Estado anterior: loss={self.prev_state['val_loss']:.6f}, "
              f"params={self.prev_state['param_count']}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # TREINO COM DARTS
        # ═══════════════════════════════════════════════════════════════════════
        
        training_start = time.time()
        
        # Treinar modelo com busca arquitetural
        train_loss = self.train_epoch(
            train_loader, 
            max_batches=200, 
            train_architecture=True
        )
        
        training_time = time.time() - training_start
        logger.info(f"   📚 Treino: {train_loss:.6f} ({training_time:.2f}s)")
        
        # ═══════════════════════════════════════════════════════════════════════
        # AVALIAÇÃO ATUAL
        # ═══════════════════════════════════════════════════════════════════════
        
        evaluation_start = time.time()
        
        # Estatísticas atuais
        current_stats = self.get_current_stats(val_batch[0], val_batch[1])
        
        # Calcular mudança nos pesos
        weight_delta = self.weight_delta(prev_state_dict)
        current_stats["weight_l2_delta"] = weight_delta
        
        # Informações arquiteturais DARTS
        arch_info = self.model.get_architecture_summary()
        current_stats.update({
            "architecture_entropy": arch_info["darts_info"]["entropy"],
            "dominant_operation": arch_info["darts_info"]["dominant_operation"],
            "dominant_weight": arch_info["darts_info"]["dominant_weight"]
        })
        
        evaluation_time = time.time() - evaluation_start
        logger.info(f"   🔬 Avaliação: {evaluation_time:.3f}s")
        logger.info(f"   📈 Arquitetura: {current_stats['dominant_operation']} "
              f"({current_stats['dominant_weight']:.3f})")
        
        # ═══════════════════════════════════════════════════════════════════════
        # PROVA IA³ E EQUAÇÃO DA MORTE
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n⚖️ APLICANDO EQUAÇÃO DA MORTE IA³...")
        
        # Decisão de sobrevivência
        death_decision = proof_policy.decide_population_fate(self.prev_state, current_stats)
        
        logger.info(f"   E(t+1): {death_decision['E']}")
        logger.info(f"   A(t): {death_decision['A']} (auto-evolução)")
        logger.info(f"   C(t): {death_decision['C']} (descoberta)")
        logger.info(f"   Decisão: {'✅ SOBREVIVE' if death_decision['survive'] else '☠️ MORRE'}")
        logger.info(f"   IA³ Score: {death_decision['evaluation']['ia3_score']:.3f}")
        logger.info(f"   Consciência: {death_decision['evaluation']['consciousness']:.3f}")
        logger.info(f"   Razão: {death_decision['decision_reason']}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # APLICAR CONSEQUÊNCIAS
        # ═══════════════════════════════════════════════════════════════════════
        
        actions_taken = []
        
        # Se falhou, aplicar poda
        if not death_decision["survive"] and death_decision["kill_ratio"] > 0:
            pruned = self.prune_neurons(ratio=death_decision["kill_ratio"])
            actions_taken.append(f"pruned_{pruned}_neurons")
            
            if worm:
                worm.write({
                    "event": "neuron_pruning",
                    "cycle": cycle_id,
                    "pruned_count": pruned,
                    "reason": death_decision["decision_reason"],
                    "ia3_evaluation": death_decision["evaluation"]
                })
        
        # Nascimento obrigatório por rodada (crescimento contínuo)
        if current_stats["param_count"] < 10000:  # Limite de segurança CPU
            grown = self.birth_neuron(widen_by=4)
            actions_taken.append(f"birth_{grown}_neurons")
            
            if worm:
                worm.write({
                    "event": "neuron_birth",
                    "cycle": cycle_id,
                    "grown_count": grown,
                    "reason": "mandatory_growth",
                    "new_param_count": current_stats["param_count"] + grown * self.model.input_dim
                })
        
        # Quantização dinâmica no final do ciclo
        self.maybe_quantize()
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS E LOGGING
        # ═══════════════════════════════════════════════════════════════════════
        
        cycle_time = time.time() - cycle_start
        
        # Atualizar históricos
        self.loss_history.append(current_stats["val_loss"])
        self.consciousness_history.append(death_decision["evaluation"]["consciousness"])
        
        # Métricas Prometheus
        if metrics:
            metrics.update_cycle_metrics({
                "neurons_alive": current_stats["param_count"] // 100,  # Proxy
                "consciousness": death_decision["evaluation"]["consciousness"],
                "cycle_time": cycle_time
            })
            
            metrics.update_performance_metrics({
                "train_loss": train_loss,
                "val_loss": current_stats["val_loss"],
                "improvement": self.prev_state["val_loss"] - current_stats["val_loss"],
                "training_time": training_time
            })
            
            metrics.update_darts_metrics({
                "alphas_norm": current_stats["alphas_norm"],
                "entropy": current_stats["architecture_entropy"],
                "dominant_operation": arch_info["darts_info"]["arch_argmax"],
                "dominant_weight": current_stats["dominant_weight"]
            })
            
            metrics.update_net2net_metrics({
                "param_count": current_stats["param_count"],
                "model_width": arch_info["effective_width"],
                "model_depth": 4,  # Fixed para este modelo
                "growth_occurred": "birth" in str(actions_taken)
            })
            
            metrics.update_ia3_metrics({
                "ia3_score": death_decision["evaluation"]["ia3_score"],
                "survival_rate": 1.0 if death_decision["survive"] else 0.0,
                "criteria_rates": {
                    "adaptativo": 1.0 if death_decision["evaluation"]["criteria"]["adaptativo"] else 0.0,
                    "autoevolutivo": 1.0 if death_decision["evaluation"]["criteria"]["autoevolutivo"] else 0.0,
                    "autoarquitetavel": 1.0 if death_decision["evaluation"]["criteria"]["autoarquitetavel"] else 0.0
                }
            })
        
        # WORM logging
        if worm:
            worm.write({
                "event": "cycle_complete",
                "cycle": cycle_id,
                "performance": {
                    "train_loss": train_loss,
                    "val_loss": current_stats["val_loss"],
                    "improvement": self.prev_state["val_loss"] - current_stats["val_loss"],
                    "weight_delta": weight_delta
                },
                "architecture": current_stats["architecture_summary"],
                "ia3_decision": death_decision,
                "actions_taken": actions_taken,
                "timing": {
                    "cycle_time": cycle_time,
                    "training_time": training_time,
                    "evaluation_time": evaluation_time
                }
            })
        
        # Atualizar estado anterior
        self.prev_state = current_stats.copy()
        
        logger.info(f"   ⏱️ Ciclo: {cycle_time:.2f}s")
        logger.info(f"   🎯 Ações: {actions_taken}")
        logger.info(f"   📊 Parâmetros finais: {current_stats['param_count']}")
        
        return await {
            "cycle_id": cycle_id,
            "performance": current_stats,
            "ia3_decision": death_decision,
            "actions_taken": actions_taken,
            "timing": {
                "cycle_time": cycle_time,
                "training_time": training_time,
                "evaluation_time": evaluation_time
            }
        }

if __name__ == "__main__":
    # Teste do cérebro v2
    logger.info("🧪 Testando BrainV2...")
    
    from .datasets_synth import make_synthetic_regression, loaders_from_dataset
    
    # Dataset de teste
    train_ds, val_ds = make_synthetic_regression(n=1000, d=32, seed=42)
    train_loader, val_loader = loaders_from_dataset(train_ds, val_ds, batch_size=32)
    
    # Criar cérebro
    brain = BrainV2(
        d_input=32,
        hidden=16,
        darts_hidden=16,
        lr=1e-3,
        use_quant=False,  # Desligar para teste rápido
        use_ipex=False
    )
    
    # Política IA³
    proof_policy = IA3ProofPolicy()
    
    # Executar alguns ciclos
    for cycle in range(1, 4):
        result = brain.step_cycle(
            train_loader, val_loader, proof_policy,
            metrics=None, worm=None, cycle_id=cycle
        )
        
        logger.info(f"\n📊 Resultado ciclo {cycle}:")
        logger.info(f"   Loss: {result['performance']['val_loss']:.6f}")
        logger.info(f"   Sobrevive: {result['ia3_decision']['survive']}")
        logger.info(f"   Consciência: {result['ia3_decision']['evaluation']['consciousness']:.3f}")
    
    logger.info(f"\n✅ BrainV2 funcionando!")