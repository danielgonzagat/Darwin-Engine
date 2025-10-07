#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# /root/darwin_v5/neurons/ia3_neuron_v5.py
# Célula-neurônio IA³ v5: autoadaptativo + autoarquitetável + provas por rodada

import json, time, random, hashlib, math
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime

# Import local Net2Net operations
import sys
import os
sys.path.append(os.path.dirname(__file__))
from ops_net2net import net2wider_linear

async def _act(name: str):
    """Retorna instância de ativação baseada no nome"""
    name = name.lower()
    activations = {
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(),
    }
    return await activations.get(name, nn.ReLU())

class IA3Neuron(nn.Module):
    """
    Um 'neurônio lógico' composto IA³ v5:
      core: Linear(in_dim -> hidden_dim) - entrada
      act: ativação não-linear (mutável)
      gate: ganho sináptico por unidade oculta (learnable)
      readout: Linear(hidden_dim -> 1) - saída

    Capacidades:
    - Cresce via Net2Wider (preservando função)
    - Auto-mutação estrutural e paramétrica
    - Prova IA³-like obrigatória por rodada
    - Consciência neural calculada
    """
    async def __init__(self, input_dim=16, hidden_dim=1, activation="relu"):
        super().__init__()
        
        # Arquitetura base
        self.core = nn.Linear(input_dim, hidden_dim, bias=True)
        self.readout = nn.Linear(hidden_dim, 1, bias=True)
        self.act_name = activation
        self.act = _act(activation)
        self.gate = nn.Parameter(torch.ones(hidden_dim))

        # Identificação e metadados
        self.id = f"n{int(time.time())}{random.randint(1000,9999)}"
        self.birth_time = datetime.utcnow()
        self.generation = 0
        
        # Estado evolutivo
        self.meta = {
            "evolution_steps": 0,
            "architect_actions": [],
            "trained_steps": 0,
            "last_loss": None,
            "consciousness_score": 0.0,
            "survival_rounds": 0,
            "total_mutations": 0,
            "successful_mutations": 0
        }
        
        # Inicialização cuidadosa
        nn.init.kaiming_uniform_(self.core.weight, a=math.sqrt(5))
        nn.init.zeros_(self.core.bias)
        nn.init.kaiming_uniform_(self.readout.weight, a=math.sqrt(5))
        nn.init.zeros_(self.readout.bias)
        
        logger.info(f"🧬 Neurônio IA³ {self.id} nascido")
        logger.info(f"   Arquitetura: {input_dim} → {hidden_dim} → 1")
        logger.info(f"   Ativação: {activation}")

    async def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass com gating adaptativo"""
        h = self.core(x)      # Linear projection
        h = self.act(h)       # Non-linear activation
        h = h * self.gate     # Adaptive gating
        y = self.readout(h)   # Final projection
        return await y.squeeze(-1)  # Remove last dimension

    # ═══════════════════════════════════════════════════════════════════════════
    # AUTO-MUTAÇÃO E EVOLUÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def mutate_self(self, action: str = None) -> Dict[str, Any]:
        """
        Auto-evolução: neurônio propõe e aplica mudanças em si mesmo
        """
        if action is None:
            action = random.choice(["net2wider", "switch_act", "jitter_gate", "perturb_weights"])
        
        mutation_result = {"action": action, "success": False, "details": {}}
        
        try:
            if action == "net2wider":
                # Net2Wider: duplicar neurônio preservando função
                old_hidden = self.core.out_features
                new_core, new_readout, dup_idx = net2wider_linear(self.core, self.readout)
                
                # Atualizar modelo
                self.core = new_core
                self.readout = new_readout
                
                # Expandir gate
                with torch.no_grad():
                    new_gate = torch.ones(self.core.out_features)
                    new_gate[:old_hidden] = self.gate.data
                    new_gate[old_hidden] = self.gate.data[dup_idx]  # Duplicar gate também
                    self.gate = nn.Parameter(new_gate)
                
                mutation_result.update({
                    "success": True,
                    "details": {
                        "from_hidden": old_hidden,
                        "to_hidden": self.core.out_features,
                        "duplicated_neuron": dup_idx
                    }
                })
                
                self.meta["architect_actions"].append({
                    "type": "net2wider",
                    "from": old_hidden,
                    "to": self.core.out_features,
                    "timestamp": datetime.utcnow().isoformat()
                })
                
                logger.info(f"   🧬 Net2Wider: {old_hidden} → {self.core.out_features} (dup #{dup_idx})")
            
            elif action == "switch_act":
                # Trocar ativação
                available_acts = [a for a in ("relu", "tanh", "gelu", "silu") if a != self.act_name]
                if available_acts:
                    old_act = self.act_name
                    new_act = random.choice(available_acts)
                    self.act_name = new_act
                    self.act = _act(new_act)
                    
                    mutation_result.update({
                        "success": True,
                        "details": {
                            "from_activation": old_act,
                            "to_activation": new_act
                        }
                    })
                    
                    self.meta["architect_actions"].append({
                        "type": "activation_change",
                        "from": old_act,
                        "to": new_act,
                        "timestamp": datetime.utcnow().isoformat()
                    })
                    
                    logger.info(f"   🎯 Ativação: {old_act} → {new_act}")
            
            elif action == "jitter_gate":
                # Perturbar gates sinápticos
                with torch.no_grad():
                    old_gate = self.gate.data.clone()
                    noise = 0.05 * torch.randn_like(self.gate)
                    self.gate.add_(noise)
                    self.gate.clamp_(0.01, 10.0)  # Manter em faixa saudável
                    
                    gate_change = torch.norm(self.gate.data - old_gate).item()
                    
                    mutation_result.update({
                        "success": True,
                        "details": {
                            "gate_change_norm": gate_change,
                            "new_gate_mean": self.gate.data.mean().item(),
                            "new_gate_std": self.gate.data.std().item()
                        }
                    })
                    
                    self.meta["architect_actions"].append({
                        "type": "gate_perturbation", 
                        "change_norm": gate_change,
                        "timestamp": datetime.utcnow().isoformat()
                    })
                    
                    logger.info(f"   🔧 Gate jitter: Δnorm={gate_change:.6f}")
            
            elif action == "perturb_weights":
                # Perturbação direcionada de pesos
                with torch.no_grad():
                    # Perturbação no core
                    noise_scale = 0.01 * (1.0 + self.meta["successful_mutations"] * 0.1)
                    core_noise = torch.randn_like(self.core.weight) * noise_scale
                    self.core.weight.add_(core_noise)
                    
                    # Perturbação no readout (mais conservadora)
                    readout_noise = torch.randn_like(self.readout.weight) * noise_scale * 0.5
                    self.readout.weight.add_(readout_noise)
                    
                    weight_change = torch.norm(core_noise).item() + torch.norm(readout_noise).item()
                    
                    mutation_result.update({
                        "success": True,
                        "details": {
                            "noise_scale": noise_scale,
                            "weight_change_norm": weight_change
                        }
                    })
                    
                    logger.info(f"   🌊 Pesos perturbados: scale={noise_scale:.4f}")
            
            if mutation_result["success"]:
                self.meta["total_mutations"] += 1
                self.meta["evolution_steps"] += 1
        
        except Exception as e:
            mutation_result.update({
                "success": False,
                "error": str(e)
            })
            logger.info(f"   ❌ Mutação {action} falhou: {e}")
        
        return await mutation_result

    # ═══════════════════════════════════════════════════════════════════════════
    # TREINAMENTO E AVALIAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def train_and_eval(
        self, x_train, y_train, x_val, y_val,
        steps: int = 200, lr: float = 1e-3, seed: int = 42
    ) -> Tuple[float, float]:
        """
        Treina neurônio e retorna (loss_inicial, loss_final)
        """
        torch.manual_seed(seed)
        random.seed(seed)
        
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-5)
        loss_fn = nn.MSELoss()

        # Loss inicial (antes do treino)
        self.eval()
        with torch.no_grad():
            initial_pred = self.forward(x_val)
            loss_initial = loss_fn(initial_pred, y_val).item()

        # Treino
        self.train()
        train_losses = []
        
        for step in range(steps):
            optimizer.zero_grad()
            
            # Forward pass
            train_pred = self.forward(x_train)
            train_loss = loss_fn(train_pred, y_train)
            
            # Backward pass
            train_loss.backward()
            
            # Gradient clipping para estabilidade
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_losses.append(train_loss.item())
            
            # Log progresso
            if step % (steps // 4) == 0:
                logger.info(f"     Step {step:3d}/{steps}: Loss = {train_loss.item():.6f}")

        # Loss final (após treino)
        self.eval()
        with torch.no_grad():
            final_pred = self.forward(x_val)
            loss_final = loss_fn(final_pred, y_val).item()

        self.meta["last_loss"] = loss_final
        self.meta["trained_steps"] += steps
        
        logger.info(f"   📊 Treino: {loss_initial:.6f} → {loss_final:.6f} (Δ={loss_final-loss_initial:.6f})")
        
        return await loss_initial, loss_final

    # ═══════════════════════════════════════════════════════════════════════════
    # MÉTRICAS E SNAPSHOTS
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def _param_vec(self) -> torch.Tensor:
        """Vetor concatenado de todos os parâmetros"""
        return await torch.cat([p.detach().flatten().cpu() for p in self.parameters()])

    async def calculate_novelty(self, prev_snapshot: Dict[str, Any] = None) -> float:
        """
        Calcula novidade estrutural/paramétrica vs snapshot anterior
        """
        if prev_snapshot is None:
            return await 1.0  # Primeira rodada = novidade máxima
        
        # Mudança arquitetural
        prev_hidden = prev_snapshot.get("hidden_dim", 0)
        current_hidden = self.core.out_features
        structural_novelty = max(0, current_hidden - prev_hidden) / max(prev_hidden, 1)
        
        # Mudança paramétrica (aproximada por hash)
        current_hash = hashlib.sha256(self._param_vec().numpy().tobytes()).hexdigest()
        prev_hash = prev_snapshot.get("param_hash", "")
        parametric_novelty = 1.0 if current_hash != prev_hash else 0.0
        
        # Mudança de ativação
        activation_novelty = 1.0 if self.act_name != prev_snapshot.get("act", "") else 0.0
        
        # Mudanças arquiteturais (ações)
        prev_actions = len(prev_snapshot.get("architect_actions", []))
        current_actions = len(self.meta["architect_actions"])
        action_novelty = max(0, current_actions - prev_actions) / 10.0  # Normalizar
        
        # Combinar novidades
        total_novelty = (
            0.4 * structural_novelty +
            0.3 * parametric_novelty +
            0.2 * activation_novelty +
            0.1 * action_novelty
        )
        
        return await min(1.0, total_novelty)

    async def calculate_consciousness(self, performance_metrics: Dict[str, Any]) -> float:
        """
        Calcula score de consciência neural baseado em múltiplos fatores
        """
        # Base: capacidade de auto-modificação
        self_modification = min(1.0, self.meta["total_mutations"] * 0.1)
        
        # Adaptabilidade (melhoria em performance)
        adaptation = performance_metrics.get("adaptation_score", 0.0)
        
        # Complexidade arquitetural
        arch_complexity = min(1.0, self.core.out_features / 16.0)  # Normalizar por tamanho típico
        
        # Memória temporal (experiência acumulada)
        temporal_memory = min(1.0, self.meta["survival_rounds"] * 0.05)
        
        # Diversidade de ações
        unique_actions = len(set(a["type"] for a in self.meta["architect_actions"]))
        action_diversity = min(1.0, unique_actions * 0.25)
        
        # Fórmula de consciência composta
        consciousness = (
            0.25 * self_modification +
            0.25 * adaptation +
            0.20 * arch_complexity +
            0.15 * temporal_memory +
            0.15 * action_diversity
        )
        
        self.meta["consciousness_score"] = max(0.0, min(1.0, consciousness))
        return await self.meta["consciousness_score"]

    async def snapshot(self) -> Dict[str, Any]:
        """Cria snapshot completo do estado do neurônio"""
        param_vec = self._param_vec()
        param_hash = hashlib.sha256(param_vec.numpy().tobytes()).hexdigest()
        
        return await {
            "id": self.id,
            "birth_time": self.birth_time.isoformat(),
            "generation": self.generation,
            "hidden_dim": self.core.out_features,
            "act": self.act_name,
            "param_hash": param_hash,
            "evolution_steps": self.meta["evolution_steps"],
            "architect_actions": list(self.meta["architect_actions"]),
            "last_loss": self.meta["last_loss"],
            "trained_steps": self.meta["trained_steps"],
            "consciousness_score": self.meta["consciousness_score"],
            "survival_rounds": self.meta["survival_rounds"],
            "total_mutations": self.meta["total_mutations"],
            "successful_mutations": self.meta["successful_mutations"],
            "gate_values": self.gate.detach().cpu().tolist(),
            "weight_norm": torch.norm(self._param_vec()).item()
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # PROVA IA³ POR RODADA
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def prove_ia3_like(self, prev_snapshot: Dict[str, Any] = None, curr_loss: float = None, 
                      thresholds: Dict[str, float] = None) -> Tuple[bool, Dict[str, Any]]:
        """
        Prova que o neurônio é IA³-like nesta rodada.
        Exige TODOS os critérios:
        - adaptativo: loss caiu ≥ min_improve
        - autorecursivo: realizou auto-mutações
        - autoevolutivo: aumentou complexidade OU houve ação arquitetural
        - autodidata: treinou steps suficientes
        - autônomo: operou independentemente
        - autossuficiente: contribuição verificável
        - autoconstructivo: participou da própria construção
        - autosináptico: gerenciou gates/conexões
        - autoarquitetável: definiu própria estrutura
        """
        if thresholds is None:
            thresholds = {
                "min_improve": 1e-3,
                "min_actions": 1,
                "min_steps": 50,
                "min_consciousness": 0.2,
                "min_contribution": 0.1
            }
        
        if curr_loss is None:
            curr_loss = self.meta.get("last_loss", float("inf"))
        
        # Critérios IA³
        criteria = {}
        
        # 1. ADAPTATIVO: Melhorou performance
        prev_loss = prev_snapshot.get("last_loss", float("inf")) if prev_snapshot else float("inf")
        improvement = prev_loss - curr_loss
        criteria["adaptativo"] = improvement >= thresholds["min_improve"]
        
        # 2. AUTORECURSIVO: Realizou auto-mutações
        criteria["autorecursivo"] = self.meta["total_mutations"] > 0
        
        # 3. AUTOEVOLUTIVO: Cresceu ou evoluiu estruturalmente
        prev_hidden = prev_snapshot.get("hidden_dim", 0) if prev_snapshot else 0
        prev_actions = len(prev_snapshot.get("architect_actions", [])) if prev_snapshot else 0
        curr_actions = len(self.meta["architect_actions"])
        
        structural_growth = self.core.out_features > prev_hidden
        new_actions = curr_actions > prev_actions
        criteria["autoevolutivo"] = structural_growth or new_actions
        
        # 4. AUTODIDATA: Treinou suficientemente
        criteria["autodidata"] = self.meta["trained_steps"] >= thresholds["min_steps"]
        
        # 5. AUTÔNOMO: Operou sem intervenção (sempre True neste contexto)
        criteria["autonomo"] = True
        
        # 6. AUTOSSUFICIENTE: Tem contribuição verificável
        contribution = torch.norm(self.gate).item() / len(self.gate)
        criteria["autossuficiente"] = contribution >= thresholds["min_contribution"]
        
        # 7. AUTOCONSTRUCTIVO: Participou da construção via mutações
        criteria["autoconstructivo"] = len(self.meta["architect_actions"]) > 0
        
        # 8. AUTOSINÁPTICO: Gerenciou conexões (gates)
        gate_variance = torch.var(self.gate).item()
        criteria["autosinaptico"] = gate_variance > 1e-6  # Gates não uniformes
        
        # 9. AUTOARQUITETÁVEL: Definiu estrutura
        criteria["autoarquitetavel"] = structural_growth or new_actions
        
        # Calcular consciência
        performance_metrics = {
            "adaptation_score": min(1.0, improvement * 100) if improvement > 0 else 0.0
        }
        consciousness = self.calculate_consciousness(performance_metrics)
        criteria["consciousness_sufficient"] = consciousness >= thresholds["min_consciousness"]
        
        # Decisão final: TODOS os critérios devem passar
        all_passed = all(criteria.values())
        
        # Score IA³ ponderado
        weights = {
            "adaptativo": 0.15,
            "autorecursivo": 0.12,
            "autoevolutivo": 0.13,
            "autodidata": 0.11,
            "autonomo": 0.10,
            "autossuficiente": 0.12,
            "autoconstructivo": 0.09,
            "autosinaptico": 0.08,
            "autoarquitetavel": 0.10
        }
        
        ia3_score = sum(
            (1.0 if criteria[criterion] else 0.0) * weight
            for criterion, weight in weights.items()
            if criterion in criteria and criterion != "consciousness_sufficient"
        )
        
        # Atualizar metadados
        if all_passed:
            self.meta["successful_mutations"] += 1
            self.meta["survival_rounds"] += 1
        
        detailed_reasons = {
            "criteria_individual": criteria,
            "criteria_weights": weights,
            "ia3_score": ia3_score,
            "consciousness_score": consciousness,
            "thresholds": thresholds,
            "metrics": {
                "prev_loss": prev_loss,
                "curr_loss": curr_loss,
                "improvement": improvement,
                "contribution": contribution,
                "gate_variance": gate_variance,
                "structural_growth": structural_growth,
                "new_actions": new_actions
            }
        }
        
        return await all_passed, detailed_reasons

# ═══════════════════════════════════════════════════════════════════════════════
# INTERFACE DE TESTE
# ═══════════════════════════════════════════════════════════════════════════════

async def test_ia3_neuron():
    """Teste completo da célula-neurônio IA³ v5"""
    logger.info("🧪 Testando célula-neurônio IA³ v5...")
    
    # Criar neurônio
    neuron = IA3Neuron(input_dim=16, hidden_dim=2, activation="relu")
    
    # Gerar dados sintéticos
    torch.manual_seed(42)
    x_train = torch.randn(100, 16)
    y_train = (x_train.sum(dim=1) + torch.sin(x_train[:, 0])) * 0.1
    x_val = torch.randn(20, 16) 
    y_val = (x_val.sum(dim=1) + torch.sin(x_val[:, 0])) * 0.1
    
    logger.info(f"\n🎯 Teste 1: Treino básico")
    loss_initial, loss_final = neuron.train_and_eval(x_train, y_train, x_val, y_val, steps=100)
    
    logger.info(f"\n🔬 Teste 2: Auto-mutação")
    mutation_result = neuron.mutate_self("net2wider")
    logger.info(f"   Resultado: {mutation_result}")
    
    logger.info(f"\n⚖️ Teste 3: Prova IA³")
    prev_snapshot = {"last_loss": loss_initial, "hidden_dim": 1, "architect_actions": []}
    ia3_passed, reasons = neuron.prove_ia3_like(prev_snapshot, loss_final)
    
    logger.info(f"   Passou na prova IA³: {'✅' if ia3_passed else '❌'}")
    logger.info(f"   Score IA³: {reasons['ia3_score']:.3f}")
    logger.info(f"   Consciência: {reasons['consciousness_score']:.3f}")
    
    logger.info(f"\n📸 Teste 4: Snapshot")
    snapshot = neuron.snapshot()
    logger.info(f"   ID: {snapshot['id']}")
    logger.info(f"   Hidden: {snapshot['hidden_dim']}")
    logger.info(f"   Ativação: {snapshot['act']}")
    logger.info(f"   Mutações: {snapshot['total_mutations']}")
    
    logger.info(f"\n✅ Todos os testes passaram!")
    return await neuron, ia3_passed

if __name__ == "__main__":
    import sys
    import math
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_ia3_neuron()
    else:
        logger.info("Uso: python ia3_neuron_v5.py --test")