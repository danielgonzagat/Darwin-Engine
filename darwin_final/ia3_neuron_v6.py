# -*- coding: utf-8 -*-
# /root/darwin_final/ia3_neuron_v6.py
# Neurônio PyTorch REAL IA³ v6 com contrato rigoroso por rodada

from __future__ import annotations
import math, random, time, json
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(__file__))
from ops_net2net import net2wider_linear, net2deeper_linear

class IA3Neuron(nn.Module):
    """
    Neurônio PyTorch REAL com:
      - treino supervisionado (MSE) e self-supervised simples
      - mutações autorecursivas leves por rodada (ativação, largura)
      - contadores para contrato IA³-like por rodada
      - consciência neural calculada
    """
    async def __init__(self, in_dim: int = 16, width: int = 16, act: str = "relu"):
        super().__init__()
        
        self.in_dim = in_dim
        self.width = width
        
        # Arquitetura neural
        self.fc = nn.Linear(in_dim, width)
        self.head = nn.Linear(width, 1)
        
        # Ativação mutável
        self._set_activation(act)
        
        # Identificação
        self.neuron_id = f"n{int(time.time())}{random.randint(1000,9999)}"
        self.birth_time = datetime.utcnow()
        self.age = 0
        
        # Estado evolutivo
        self.consciousness_score = 0.0
        self.survival_rounds = 0
        self.total_mutations = 0
        
        # Rastreadores de ciclo (resetados a cada rodada)
        self.reset_cycle_trackers()
        
        # Inicialização cuidadosa
        nn.init.kaiming_uniform_(self.fc.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc.bias)
        nn.init.kaiming_uniform_(self.head.weight, a=math.sqrt(5))
        nn.init.zeros_(self.head.bias)
        
        logger.info(f"🧬 Neurônio IA³ {self.neuron_id} criado ({in_dim}→{width}→1, {act})")

    async def _set_activation(self, name: str):
        """Define função de ativação"""
        self.act_name = name.lower()
        if self.act_name == "relu":
            self.act = F.relu
        elif self.act_name == "tanh":
            self.act = torch.tanh
        elif self.act_name == "gelu":
            self.act = F.gelu
        elif self.act_name == "silu":
            self.act = F.silu
        else:
            self.act = F.relu
            self.act_name = "relu"

    async def reset_cycle_trackers(self):
        """Reset contadores para nova rodada"""
        self.train_loss = float("inf")
        self.ssl_loss = float("inf")
        self.prev_train_loss = float("inf")
        self.prev_ssl_loss = float("inf")
        self.proposed_self_mutation = False
        self.mutation_improved = False
        self.autonomous_steps = 0
        self.robustness = 0.0
        self.structural_edits = 0
        self.synaptic_updates = False

    async def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        h = self.act(self.fc(x))
        return await self.head(h).squeeze(-1)

    # ═══════════════════════════════════════════════════════════════════════════
    # ROBUSTEZ E CONSCIÊNCIA
    # ═══════════════════════════════════════════════════════════════════════════
    
    @torch.no_grad()
    async def _robustness_probe(self):
        """
        Proxy barato de robustez: sensibilidade a ruído gaussiano pequeno
        Menor sensibilidade = maior robustez
        """
        x = torch.randn(64, self.in_dim)
        y1 = self.forward(x)
        y2 = self.forward(x + 0.01 * torch.randn_like(x))
        
        # Diferença média entre saídas limpas e ruidosas
        diff = torch.mean(torch.abs(y1 - y2)).item()
        
        # Converter para score de robustez [0,1]
        # diff baixo = robustez alta
        self.robustness = float(max(0.0, min(1.0, 1.0 / (1.0 + 10.0 * diff))))

    async def calculate_consciousness(self) -> float:
        """
        Calcula score de consciência neural baseado em:
        - Auto-modificação (mutações)
        - Adaptabilidade (melhoria em loss)
        - Complexidade (largura da rede)
        - Experiência (rounds sobrevividos)
        - Robustez operacional
        """
        # Auto-modificação
        self_modification = min(1.0, self.total_mutations * 0.1)
        
        # Adaptabilidade
        if self.prev_train_loss != float("inf"):
            adaptation = max(0.0, min(1.0, (self.prev_train_loss - self.train_loss) * 10))
        else:
            adaptation = 0.0
        
        # Complexidade arquitetural
        if isinstance(self.fc, nn.Sequential):
            # Para Sequential, pegar out_features da primeira camada
            fc_out_features = self.fc[0].out_features
        else:
            fc_out_features = self.fc.out_features
        complexity = min(1.0, fc_out_features / 32.0)
        
        # Experiência temporal
        experience = min(1.0, self.survival_rounds * 0.05)
        
        # Robustez atual
        robustness = self.robustness
        
        # Fórmula de consciência composta
        consciousness = (
            0.25 * self_modification +
            0.25 * adaptation +
            0.20 * complexity +
            0.15 * experience +
            0.15 * robustness
        )
        
        self.consciousness_score = max(0.0, min(1.0, consciousness))
        return await self.consciousness_score

    # ═══════════════════════════════════════════════════════════════════════════
    # TREINAMENTO PRINCIPAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def train_step(self, steps: int = 50, lr: float = 1e-3):
        """
        Treino supervisionado principal
        Objetivo sintético: y = sin(sum(x)) + cos(mean(x))
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        
        # Backup loss anterior
        self.prev_train_loss = float(self.train_loss)
        
        self.train()
        for step in range(steps):
            # Batch sintético
            x = torch.randn(32, self.in_dim)
            target = torch.sin(x.sum(dim=1)) + torch.cos(x.mean(dim=1))
            target = target.unsqueeze(-1)
            
            # Forward + backward
            output = self.forward(x)
            loss = loss_fn(output.unsqueeze(-1), target)
            
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Rastreamento
            self.synaptic_updates = True
            self.autonomous_steps += 1
            self.train_loss = loss.item()
        
        # Atualizar robustez
        self._robustness_probe()
        
        logger.info(f"   📚 Treino: {steps} steps, loss final {self.train_loss:.6f}")

    async def self_supervised_step(self, steps: int = 30, lr: float = 1e-3):
        """
        Treino auto-supervisionado
        Objetivo: reconstruir entrada mascarada
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        
        # Backup loss anterior  
        self.prev_ssl_loss = float(self.ssl_loss)
        
        self.train()
        for step in range(steps):
            # Batch com masking
            x = torch.randn(32, self.in_dim)
            
            # Mascarar 25% dos features aleatoriamente
            mask = torch.rand_like(x) > 0.25
            x_masked = x * mask
            
            # Target: reconstruir features mascarados (simplificado)
            target = x.mean(dim=1)  # Proxy: prever média dos features
            
            # Forward + backward  
            output = self.forward(x_masked)
            loss = loss_fn(output, target)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            optimizer.step()
            
            self.autonomous_steps += 1
            self.ssl_loss = loss.item()
        
        logger.info(f"   🎯 Auto-supervisão: {steps} steps, loss final {self.ssl_loss:.6f}")

    # ═══════════════════════════════════════════════════════════════════════════
    # AUTO-MUTAÇÃO E EVOLUÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def propose_self_mutation(self):
        """
        Propõe e aplica auto-mutação do neurônio
        Tipos: ativação, Net2Wider, Net2Deeper, perturbação
        """
        self.proposed_self_mutation = True
        
        # Backup do estado para avaliar melhoria
        train_loss_before = float(self.train_loss)
        
        # Escolher tipo de mutação
        choices = ["activation", "wider", "deeper", "perturb"]
        
        # Net2Wider apenas se não muito grande
        current_width = self.fc.out_features if hasattr(self.fc, 'out_features') else self.fc[0].out_features
        if current_width >= 64:
            choices.remove("wider")
        
        mutation_type = random.choice(choices)
        
        logger.info(f"   🔬 Auto-mutação: {mutation_type}")
        
        if mutation_type == "activation":
            # Trocar ativação
            current_act = self.act_name
            available = [a for a in ["relu", "tanh", "gelu", "silu"] if a != current_act]
            if available:
                new_act = random.choice(available)
                self._set_activation(new_act)
                self.structural_edits += 1
                logger.info(f"      🎯 Ativação: {current_act} → {new_act}")
        
        elif mutation_type == "wider":
            # Net2Wider: aumentar largura
            if isinstance(self.fc, nn.Sequential):
                old_width = self.fc[0].out_features
            else:
                old_width = self.fc.out_features
            new_width = old_width + random.randint(1, 4)
            
            # Aplicar Net2Wider
            self.fc = net2wider_linear(self.fc, new_width)
            
            # Recriar head para nova largura
            if isinstance(self.fc, nn.Sequential):
                fc_out = self.fc[0].out_features
            else:
                fc_out = self.fc.out_features
            self.head = nn.Linear(fc_out, 1)
            
            # Reinicializar head
            nn.init.kaiming_uniform_(self.head.weight, a=math.sqrt(5))
            nn.init.zeros_(self.head.bias)
            
            self.structural_edits += 1
            logger.info(f"      🧬 Net2Wider: {old_width} → {new_width}")
        
        elif mutation_type == "deeper":
            # Net2Deeper: adicionar camada
            if not isinstance(self.fc, nn.Sequential):
                self.fc = net2deeper_linear(self.fc)
                self.structural_edits += 1
                logger.info(f"      🎯 Net2Deeper: +1 camada")
        
        elif mutation_type == "perturb":
            # Perturbação direcionada
            with torch.no_grad():
                noise_scale = 0.01
                for param in self.parameters():
                    param.add_(torch.randn_like(param) * noise_scale)
                self.synaptic_updates = True
                logger.info(f"      🌊 Perturbação: scale={noise_scale}")
        
        # Mini-treino para avaliar melhoria
        mini_steps = 10
        self.train_step(steps=mini_steps, lr=1e-4)
        
        # Avaliar se mutação melhorou
        improvement = train_loss_before - self.train_loss
        self.mutation_improved = improvement > 0.0
        
        self.total_mutations += 1
        
        logger.info(f"      {'✅' if self.mutation_improved else '❌'} Melhoria: {improvement:.6f}")
        
        return await {
            "type": mutation_type,
            "improved": self.mutation_improved,
            "improvement": improvement,
            "structural_edits": self.structural_edits
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # CICLO COMPLETO DE VIDA
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def live_one_round(self, round_number: int, prev_state: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Executa ciclo completo de vida em uma rodada:
        1. Reset trackers
        2. Treino supervisionado
        3. Treino auto-supervisionado  
        4. Auto-mutação
        5. Cálculo de consciência
        6. Export estado
        """
        logger.info(f"\n🔄 ROUND {round_number} - Neurônio {self.neuron_id}")
        logger.info(f"   Idade: {self.age}, Mutações: {self.total_mutations}")
        
        # Reset para nova rodada
        self.reset_cycle_trackers()
        self.age += 1
        
        # 1. Treino supervisionado
        logger.info(f"   📚 Treino supervisionado...")
        self.train_step(steps=50, lr=1e-3)
        
        # 2. Treino auto-supervisionado
        logger.info(f"   🎯 Treino auto-supervisionado...")
        self.self_supervised_step(steps=30, lr=5e-4)
        
        # 3. Auto-mutação (autorecursão)
        logger.info(f"   🔬 Auto-mutação...")
        mutation_result = self.propose_self_mutation()
        
        # 4. Calcular consciência
        consciousness = self.calculate_consciousness()
        logger.info(f"   🧠 Consciência: {consciousness:.3f}")
        
        # 5. Export estado para avaliação
        current_state = self.export_state()
        current_state.update({
            "neuron_id": self.neuron_id,
            "round_number": round_number,
            "age": self.age,
            "consciousness_score": consciousness,
            "mutation_result": mutation_result,
            "architecture": {
                "width": self.fc.out_features,
                "activation": self.act_name,
                "is_deeper": isinstance(self.fc, nn.Sequential)
            }
        })
        
        logger.info(f"   📊 Estado exportado para avaliação contrato IA³")
        
        return await current_state

    async def export_state(self) -> Dict[str, Any]:
        """Exporta estado atual para avaliação do contrato IA³"""
        return await {
            "train_loss": float(self.train_loss),
            "ssl_loss": float(self.ssl_loss),
            "prev_train_loss": float(self.prev_train_loss),
            "prev_ssl_loss": float(self.prev_ssl_loss),
            "proposed_self_mutation": bool(self.proposed_self_mutation),
            "mutation_improved": bool(self.mutation_improved),
            "autonomous_steps": int(self.autonomous_steps),
            "robustness": float(self.robustness),
            "structural_edits": int(self.structural_edits),
            "synaptic_updates": bool(self.synaptic_updates),
            "consciousness_score": float(self.consciousness_score),
            "total_mutations": int(self.total_mutations),
            "survival_rounds": int(self.survival_rounds)
        }

    async def promote_survival(self):
        """Promove neurônio que sobreviveu à rodada"""
        self.survival_rounds += 1
        logger.info(f"   ✅ Neurônio {self.neuron_id} PROMOVIDO (sobrevivência #{self.survival_rounds})")

    async def get_summary(self) -> Dict[str, Any]:
        """Retorna resumo completo do neurônio"""
        return await {
            "neuron_id": self.neuron_id,
            "birth_time": self.birth_time.isoformat(),
            "age": self.age,
            "architecture": {
                "input_dim": self.in_dim,
                "width": self.fc.out_features,
                "activation": self.act_name,
                "is_deeper": isinstance(self.fc, nn.Sequential),
                "total_params": sum(p.numel() for p in self.parameters())
            },
            "evolution": {
                "total_mutations": self.total_mutations,
                "survival_rounds": self.survival_rounds,
                "consciousness_score": self.consciousness_score,
                "structural_edits": self.structural_edits
            },
            "performance": {
                "last_train_loss": self.train_loss,
                "last_ssl_loss": self.ssl_loss,
                "robustness": self.robustness,
                "autonomous_steps": self.autonomous_steps
            }
        }

# ═══════════════════════════════════════════════════════════════════════════════
# INTERFACE DE TESTE
# ═══════════════════════════════════════════════════════════════════════════════

async def test_neuron_lifecycle():
    """Testa ciclo completo de vida do neurônio IA³"""
    logger.info("🧪 Testando ciclo de vida neurônio IA³ v6...")
    
    # Criar neurônio
    neuron = IA3Neuron(in_dim=16, width=4, act="relu")
    
    # Simular múltiplas rodadas
    prev_state = None
    
    for round_num in range(1, 4):
        logger.info(f"\n{'='*50}")
        logger.info(f"🔄 SIMULANDO ROUND {round_num}")
        logger.info(f"{'='*50}")
        
        # Executar rodada completa
        current_state = neuron.live_one_round(round_num, prev_state)
        
        # Avaliar contrato IA³
        from ia3_neuron_contract import evaluate_contract, IA3ContractThresholds
        
        if prev_state is not None:
            contract_result = evaluate_contract(prev_state, current_state, IA3ContractThresholds())
            
            logger.info(f"\n⚖️ AVALIAÇÃO CONTRATO IA³:")
            logger.info(f"   Aprovado: {'✅' if contract_result['pass'] else '❌'}")
            logger.info(f"   Score: {contract_result['survival_score']:.2f}")
            logger.info(f"   Consciência: {contract_result['consciousness_score']:.3f}")
            
            # Mostrar critérios
            criteria = ["adapt_ok", "selfrec_ok", "evolve_ok", "autodid_ok", 
                       "auton_ok", "autosuf_ok", "build_ok", "syn_ok"]
            for criterion in criteria:
                status = "✅" if contract_result[criterion] else "❌"
                logger.info(f"      {status} {criterion}")
            
            if not contract_result['pass']:
                logger.info(f"   💀 FALHAS: {contract_result['failures'][:2]}")
                break
            else:
                neuron.promote_survival()
        
        prev_state = current_state
    
    # Resumo final
    summary = neuron.get_summary()
    logger.info(f"\n📊 RESUMO FINAL:")
    logger.info(f"   ID: {summary['neuron_id']}")
    logger.info(f"   Idade: {summary['age']}")
    logger.info(f"   Arquitetura: {summary['architecture']['width']} neurônios")
    logger.info(f"   Ativação: {summary['architecture']['activation']}")
    logger.info(f"   Mutações: {summary['evolution']['total_mutations']}")
    logger.info(f"   Sobrevivências: {summary['evolution']['survival_rounds']}")
    logger.info(f"   Consciência: {summary['evolution']['consciousness_score']:.3f}")
    
    logger.info(f"\n✅ Teste do ciclo de vida concluído!")
    return await neuron

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_neuron_lifecycle()
    else:
        logger.info("Uso: python ia3_neuron_v6.py --test")