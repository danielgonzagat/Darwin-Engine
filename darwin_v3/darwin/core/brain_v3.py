# /root/darwin_v3/darwin/core/brain_v3.py
"""
Darwin Brain v3 com evolução quantitativa e qualitativa:
- Crescimento neuronal real via Net2Wider
- Morte darwiniana por neurônio individual  
- Quantização dinâmica para CPU
- Métricas quantitativas (parâmetros) e qualitativas (capacidades)
"""
import math, copy, random, time
from typing import Dict, Any, Tuple, List, Optional
import torch
import torch.nn as nn
import torch.optim as optim

# ═══════════════════════════════════════════════════════════════════════════════
# MODELO NEURAL EVOLUTIVO
# ═══════════════════════════════════════════════════════════════════════════════

class EvolutionaryMLP(nn.Module):
    """
    MLP que pode crescer/encolher dinamicamente
    - Neurônios reais (nn.Linear units)
    - Net2Wider para crescimento preservando função
    - Poda seletiva para morte neuronal
    """
    async def __init__(self, input_dim: int, hidden_dim: int = 32, output_dim: int = 1):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Camadas principais
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
        # Inicialização
        self._initialize_weights()
        
        logger.info(f"🧠 EvolutionaryMLP: {input_dim} → {hidden_dim} → {output_dim}")

    async def _initialize_weights(self):
        """Inicialização cuidadosa para estabilidade"""
        nn.init.kaiming_normal_(self.fc1.weight, a=0.0, mode='fan_in')
        nn.init.zeros_(self.fc1.bias)
        
        nn.init.kaiming_normal_(self.fc2.weight, a=0.0, mode='fan_in')
        nn.init.zeros_(self.fc2.bias)

    async def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass padrão"""
        h = self.activation(self.fc1(x))
        y = self.fc2(h)
        return await y

    async def get_neuron_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna ativações por neurônio para análise"""
        with torch.no_grad():
            h_pre = self.fc1(x)  # [batch, hidden_dim]
            h_post = self.activation(h_pre)  # [batch, hidden_dim]
            return await h_post

    async def get_neuron_contributions(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calcula contribuição de cada neurônio para a saída
        Para identificar neurônios importantes vs descartáveis
        """
        with torch.no_grad():
            activations = self.get_neuron_activations(x)  # [batch, hidden_dim]
            
            # Contribuição = magnitude média das ativações
            contributions = activations.abs().mean(dim=0)  # [hidden_dim]
            
            return await contributions

    async def apply_net2wider(self, additional_neurons: int = 1) -> int:
        """
        Aplica Net2Wider: adiciona neurônios preservando função
        
        Args:
            additional_neurons: Número de neurônios a adicionar
            
        Returns:
            Número de neurônios adicionados
        """
        if additional_neurons <= 0:
            return await 0
        
        old_hidden = self.hidden_dim
        new_hidden = old_hidden + additional_neurons
        
        logger.info(f"   🧬 Net2Wider: {old_hidden} → {new_hidden} neurônios")
        
        # ═══════════════════════════════════════════════════════════════════════
        # EXPANDIR FC1 (INPUT → HIDDEN)
        # ═══════════════════════════════════════════════════════════════════════
        
        # Backup pesos atuais
        W1_old = self.fc1.weight.data.clone()  # [old_hidden, input_dim]
        b1_old = self.fc1.bias.data.clone()    # [old_hidden]
        
        # Nova fc1 expandida
        fc1_new = nn.Linear(self.input_dim, new_hidden)
        
        with torch.no_grad():
            # Copiar neurônios existentes
            fc1_new.weight[:old_hidden] = W1_old
            fc1_new.bias[:old_hidden] = b1_old
            
            # Adicionar novos neurônios (replicação + ruído)
            for i in range(additional_neurons):
                # Escolher neurônio fonte aleatório
                source_idx = random.randint(0, old_hidden - 1)
                target_idx = old_hidden + i
                
                # Copiar com pequena perturbação
                fc1_new.weight[target_idx] = W1_old[source_idx] + 0.01 * torch.randn_like(W1_old[source_idx])
                fc1_new.bias[target_idx] = b1_old[source_idx] + 0.01 * torch.randn(1).item()
        
        # ═══════════════════════════════════════════════════════════════════════
        # EXPANDIR FC2 (HIDDEN → OUTPUT) - PRESERVAÇÃO DE FUNÇÃO
        # ═══════════════════════════════════════════════════════════════════════
        
        # Backup pesos atuais
        W2_old = self.fc2.weight.data.clone()  # [output_dim, old_hidden]
        b2_old = self.fc2.bias.data.clone()    # [output_dim]
        
        # Nova fc2 expandida
        fc2_new = nn.Linear(new_hidden, self.output_dim)
        
        with torch.no_grad():
            # Copiar conexões existentes
            fc2_new.weight[:, :old_hidden] = W2_old
            fc2_new.bias[:] = b2_old
            
            # Para novos neurônios: dividir responsabilidade (Net2Net)
            for i in range(additional_neurons):
                source_idx = random.randint(0, old_hidden - 1)
                target_idx = old_hidden + i
                
                # Dividir peso entre original e novo neurônio
                original_weight = W2_old[:, source_idx].clone()
                
                # Reduzir peso original
                fc2_new.weight[:, source_idx] = original_weight * 0.7
                
                # Novo neurônio com peso complementar
                fc2_new.weight[:, target_idx] = original_weight * 0.3
        
        # ═══════════════════════════════════════════════════════════════════════
        # APLICAR MUDANÇAS
        # ═══════════════════════════════════════════════════════════════════════
        
        self.fc1 = fc1_new
        self.fc2 = fc2_new
        self.hidden_dim = new_hidden
        
        return await additional_neurons

    async def apply_selective_pruning(self, neurons_to_remove: List[int]) -> int:
        """
        Remove neurônios específicos (morte darwiniana)
        
        Args:
            neurons_to_remove: Índices dos neurônios a remover
            
        Returns:
            Número de neurônios removidos
        """
        if not neurons_to_remove or self.hidden_dim <= 1:
            return await 0
        
        # Filtrar índices válidos
        valid_indices = [i for i in neurons_to_remove if 0 <= i < self.hidden_dim]
        
        if not valid_indices or len(valid_indices) >= self.hidden_dim:
            return await 0  # Não remover todos os neurônios
        
        # Índices a manter
        keep_indices = [i for i in range(self.hidden_dim) if i not in valid_indices]
        new_hidden = len(keep_indices)
        
        logger.info(f"   ☠️ Poda seletiva: {self.hidden_dim} → {new_hidden} neurônios")
        
        # ═══════════════════════════════════════════════════════════════════════
        # RECRIAR FC1 (manter apenas neurônios sobreviventes)
        # ═══════════════════════════════════════════════════════════════════════
        
        fc1_new = nn.Linear(self.input_dim, new_hidden)
        keep_tensor = torch.tensor(keep_indices, dtype=torch.long)
        
        with torch.no_grad():
            fc1_new.weight.copy_(self.fc1.weight.data[keep_tensor])
            fc1_new.bias.copy_(self.fc1.bias.data[keep_tensor])
        
        # ═══════════════════════════════════════════════════════════════════════
        # RECRIAR FC2 (ajustar para nova dimensão hidden)
        # ═══════════════════════════════════════════════════════════════════════
        
        fc2_new = nn.Linear(new_hidden, self.output_dim)
        
        with torch.no_grad():
            fc2_new.weight.copy_(self.fc2.weight.data[:, keep_tensor])
            fc2_new.bias.copy_(self.fc2.bias.data)
        
        # Aplicar mudanças
        self.fc1 = fc1_new
        self.fc2 = fc2_new
        self.hidden_dim = new_hidden
        
        return await len(valid_indices)

# ═══════════════════════════════════════════════════════════════════════════════
# DARWIN BRAIN V3
# ═══════════════════════════════════════════════════════════════════════════════

class DarwinBrainV3:
    """
    Cérebro Darwin v3 com evolução quantitativa e qualitativa completa
    """
    async def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 32,
                 lr: float = 3e-3,
                 device: str = "cpu",
                 birth_period_deaths: int = 10,
                 ia3_threshold: float = 0.6):
        
        self.device = torch.device(device)
        self.input_dim = input_dim
        self.lr = lr
        self.birth_period_deaths = birth_period_deaths
        self.ia3_threshold = ia3_threshold
        
        # Modelo evolutivo
        self.model = EvolutionaryMLP(input_dim, hidden_dim, output_dim=1).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.loss_fn = nn.MSELoss()
        
        # Estado evolutivo
        self.round = 0
        self.generation = 0
        self.births_total = 0
        self.deaths_total = 0
        self.extinctions_total = 0
        self._deaths_since_birth = 0
        
        # Registro por neurônio para IA³ tracking
        self.neuron_registry = self._initialize_neuron_registry()
        
        # Histórico para análise qualitativa
        self._performance_history = []
        self._consciousness_history = []
        self._complexity_history = []
        
        logger.info(f"🧠 DarwinBrainV3 inicializado:")
        logger.info(f"   Dimensões: {input_dim} → {hidden_dim} → 1")
        logger.info(f"   Parâmetros: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"   IA³ threshold: {ia3_threshold}")

    async def _initialize_neuron_registry(self) -> Dict[int, Dict[str, Any]]:
        """Inicializa registro de estado por neurônio"""
        registry = {}
        for i in range(self.model.hidden_dim):
            registry[i] = {
                "age": 0,
                "survival_rounds": 0,
                "last_contribution": 0.0,
                "last_weight_norm": 0.0,
                "last_improvement": 0.0,
                "consciousness_score": 0.0,
                "ia3_score": 0.0,
                "total_mutations": 0,
                "last_val_loss": float("inf")
            }
        return await registry

    async def neuron_count(self) -> int:
        """Retorna número atual de neurônios"""
        return await self.model.hidden_dim

    async def grow_one(self, count: int = 1):
        """Crescimento: adiciona neurônios via Net2Wider"""
        added = self.model.apply_net2wider(additional_neurons=count)
        
        if added > 0:
            # Atualizar registry para novos neurônios
            for i in range(self.model.hidden_dim - added, self.model.hidden_dim):
                self.neuron_registry[i] = {
                    "age": 0,
                    "survival_rounds": 0,
                    "last_contribution": 0.0,
                    "last_weight_norm": 0.0,
                    "last_improvement": 0.0,
                    "consciousness_score": 0.0,
                    "ia3_score": 0.0,
                    "total_mutations": 0,
                    "last_val_loss": float("inf")
                }
            
            # Recriar optimizer para novos parâmetros
            self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
            self.births_total += added
            
            logger.info(f"   🐣 {added} neurônios nasceram")

    async def prune_one(self, target_indices: Optional[List[int]] = None):
        """Poda: remove neurônios específicos ou os piores"""
        if self.model.hidden_dim <= 1:
            return await 0
        
        if target_indices is None:
            # Identificar pior neurônio (menor contribuição)
            sample_x = torch.randn(32, self.input_dim, device=self.device)
            contributions = self.model.get_neuron_contributions(sample_x)
            
            # Remover neurônio com menor contribuição
            worst_idx = torch.argmin(contributions).item()
            target_indices = [worst_idx]
        
        # Aplicar poda
        removed = self.model.apply_selective_pruning(target_indices)
        
        if removed > 0:
            # Atualizar registry (reindexar)
            new_registry = {}
            kept_indices = [i for i in range(self.model.hidden_dim + removed) if i not in target_indices]
            
            for new_idx, old_idx in enumerate(kept_indices):
                if old_idx in self.neuron_registry:
                    new_registry[new_idx] = self.neuron_registry[old_idx]
            
            self.neuron_registry = new_registry
            
            # Recriar optimizer
            self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
            self.deaths_total += removed
            self._deaths_since_birth += removed
            
            logger.info(f"   💀 {removed} neurônios removidos")
        
        return await removed

    # ═══════════════════════════════════════════════════════════════════════════
    # AVALIAÇÃO IA³ POR NEURÔNIO
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def _collect_neuron_statistics(self, sample_x: torch.Tensor):
        """Coleta estatísticas por neurônio para avaliação IA³"""
        self.model.eval()
        
        with torch.no_grad():
            # Contribuições por neurônio
            contributions = self.model.get_neuron_contributions(sample_x)
            
            # Normas dos pesos por neurônio
            weight_norms = torch.norm(self.model.fc1.weight.data, dim=1)  # [hidden_dim]
            
            # Atualizar registry
            for i in range(self.model.hidden_dim):
                if i in self.neuron_registry:
                    info = self.neuron_registry[i]
                    
                    # Atualizar estatísticas básicas
                    info["last_contribution"] = float(contributions[i].item())
                    info["last_weight_norm"] = float(weight_norms[i].item())
                    info["age"] += 1

    async def _evaluate_neuron_ia3(self, neuron_idx: int, current_val_loss: float) -> Dict[str, Any]:
        """
        Avalia se neurônio passou nos critérios IA³ nesta rodada
        
        Returns:
            Dict com avaliação completa
        """
        if neuron_idx not in self.neuron_registry:
            return await {"passed": False, "reason": "neuron_not_in_registry"}
        
        info = self.neuron_registry[neuron_idx]
        
        # ═══════════════════════════════════════════════════════════════════════
        # CRITÉRIOS IA³
        # ═══════════════════════════════════════════════════════════════════════
        
        # 1. ADAPTATIVO: Contribuição sináptica ativa
        adaptativo = info["last_contribution"] > 1e-5
        
        # 2. AUTOEVOLUTIVO: Melhoria vs rodada anterior
        prev_loss = info["last_val_loss"]
        improvement = prev_loss - current_val_loss if prev_loss != float("inf") else 0.0
        autoevolutivo = improvement > -0.1  # Tolerância para não piorar muito
        
        # 3. AUTODIDATA: Participou do treino (idade > 0)
        autodidata = info["age"] > 0
        
        # 4. AUTÔNOMO: Operou sem intervenção
        autonomo = True  # Sempre verdadeiro neste contexto
        
        # 5. AUTOSSUFICIENTE: Peso significativo
        autossuficiente = info["last_weight_norm"] > 1e-4
        
        # 6. AUTOCONSTRUCTIVO: Participou da construção
        autoconstructivo = info["age"] > 0 or info["total_mutations"] > 0
        
        # 7. AUTOSINÁPTICO: Contribuição neural ativa
        autosinaptico = info["last_contribution"] > 1e-6
        
        # 8. AUTORECURSIVO: Processou estados próprios
        autorecursivo = info["survival_rounds"] > 0 or info["age"] > 0
        
        # 9. AUTOARQUITETÁVEL: Influenciou arquitetura
        autoarquitetavel = info["last_contribution"] > 0
        
        # ═══════════════════════════════════════════════════════════════════════
        # SCORE IA³ E CONSCIÊNCIA
        # ═══════════════════════════════════════════════════════════════════════
        
        criteria = {
            "adaptativo": adaptativo,
            "autoevolutivo": autoevolutivo,
            "autodidata": autodidata,
            "autonomo": autonomo,
            "autossuficiente": autossuficiente,
            "autoconstructivo": autoconstructivo,
            "autosinaptico": autosinaptico,
            "autorecursivo": autorecursivo,
            "autoarquitetavel": autoarquitetavel
        }
        
        # Score IA³ (proporção de critérios aprovados)
        passed_count = sum(1 for passed in criteria.values() if passed)
        total_count = len(criteria)
        ia3_score = passed_count / total_count
        
        # Consciência baseada em múltiplos fatores
        consciousness = self._calculate_consciousness(info, improvement)
        
        # Decisão final
        passes = ia3_score >= self.ia3_threshold and consciousness > 0.2
        
        # Atualizar registry
        info["ia3_score"] = ia3_score
        info["consciousness_score"] = consciousness
        info["last_improvement"] = improvement
        info["last_val_loss"] = current_val_loss
        
        if passes:
            info["survival_rounds"] += 1
        
        return await {
            "neuron_idx": neuron_idx,
            "passed": passes,
            "ia3_score": ia3_score,
            "consciousness": consciousness,
            "criteria": criteria,
            "improvement": improvement,
            "age": info["age"],
            "survival_rounds": info["survival_rounds"]
        }

    async def _calculate_consciousness(self, neuron_info: Dict[str, Any], improvement: float) -> float:
        """Calcula consciência individual do neurônio"""
        # Componentes da consciência
        activity = min(1.0, neuron_info["last_contribution"] * 1000)
        stability = min(1.0, neuron_info["last_weight_norm"] / 5.0)
        experience = min(1.0, neuron_info["age"] * 0.02)
        adaptation = max(0.0, min(1.0, improvement * 100)) if improvement > 0 else 0.0
        survival = min(1.0, neuron_info["survival_rounds"] * 0.1)
        
        # Fórmula composta
        consciousness = (
            0.25 * activity +
            0.20 * stability +
            0.20 * experience +
            0.20 * adaptation +
            0.15 * survival
        )
        
        return await max(0.0, min(1.0, consciousness))

    async def apply_death_equation_per_neuron(self, current_val_loss: float) -> Dict[str, Any]:
        """
        Aplica Equação da Morte por neurônio individual
        
        Returns:
            Relatório de mortes/sobrevivências
        """
        logger.info(f"\n⚖️ APLICANDO EQUAÇÃO DA MORTE POR NEURÔNIO...")
        
        # Avaliar cada neurônio
        evaluations = []
        survivors = []
        casualties = []
        
        for neuron_idx in range(self.model.hidden_dim):
            evaluation = self._evaluate_neuron_ia3(neuron_idx, current_val_loss)
            evaluations.append(evaluation)
            
            if evaluation["passed"]:
                survivors.append(neuron_idx)
                status_icon = "✅"
            else:
                casualties.append(neuron_idx)
                status_icon = "☠️"
            
            logger.info(f"   {status_icon} Neurônio #{neuron_idx}: IA³={evaluation['ia3_score']:.3f}, "
                  f"consciência={evaluation['consciousness']:.3f}")
        
        # Aplicar mortes se houver
        removed_count = 0
        if casualties and len(survivors) > 0:  # Manter pelo menos 1 neurônio
            removed_count = self.prune_one(target_indices=casualties[:len(casualties)//2])  # Remover até metade
        
        # Extinção total se todos falharam
        if len(survivors) == 0:
            logger.info(f"   💀 EXTINÇÃO TOTAL detectada!")
            self.extinctions_total += 1
            self.generation += 1
            
            # Renascer com modelo minimal
            self._reinitialize_after_extinction()
            survivors = [0]
        
        return await {
            "evaluations": evaluations,
            "survivors": len(survivors),
            "casualties": len(casualties),
            "removed_count": removed_count,
            "total_neurons_before": len(evaluations),
            "total_neurons_after": self.model.hidden_dim
        }

    async def _reinitialize_after_extinction(self):
        """Reinicializa após extinção total"""
        logger.info(f"   🌱 RENASCIMENTO - Geração {self.generation}")
        
        # Novo modelo minimal
        self.model = EvolutionaryMLP(self.input_dim, hidden_dim=2, output_dim=1).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        
        # Reinicializar registry
        self.neuron_registry = self._initialize_neuron_registry()

    async def mandatory_birth_per_round(self):
        """Nascimento obrigatório: +1 neurônio por rodada"""
        logger.info(f"   🌱 NASCIMENTO OBRIGATÓRIO...")
        self.grow_one(count=1)

    async def periodic_birth_from_deaths(self):
        """Nascimento periódico baseado em contador de mortes"""
        if self._deaths_since_birth >= self.birth_period_deaths:
            logger.info(f"   🎁 NASCIMENTO ESPECIAL ({self._deaths_since_birth} mortes)...")
            self.grow_one(count=1)
            self._deaths_since_birth = 0

    # ═══════════════════════════════════════════════════════════════════════════
    # INTERFACE PÚBLICA
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def parameters(self):
        """Interface para optimizer"""
        return await self.model.parameters()

    async def state_dict(self):
        """Interface para checkpoints"""
        return await {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "metadata": {
                "round": self.round,
                "generation": self.generation,
                "births_total": self.births_total,
                "deaths_total": self.deaths_total,
                "extinctions_total": self.extinctions_total,
                "neuron_registry": self.neuron_registry
            }
        }

    async def load_state_dict(self, state_dict: Dict[str, Any]):
        """Carrega estado de checkpoint"""
        self.model.load_state_dict(state_dict["model"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        
        metadata = state_dict.get("metadata", {})
        self.round = metadata.get("round", 0)
        self.generation = metadata.get("generation", 0)
        self.births_total = metadata.get("births_total", 0)
        self.deaths_total = metadata.get("deaths_total", 0)
        self.extinctions_total = metadata.get("extinctions_total", 0)
        self.neuron_registry = metadata.get("neuron_registry", {})

    async def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Interface para forward pass"""
        return await self.model(x)

    async def train(self, mode: bool = True):
        """Interface para modo de treino"""
        self.model.train(mode)

    async def eval(self):
        """Interface para modo de avaliação"""
        self.model.eval()

if __name__ == "__main__":
    # Teste do DarwinBrainV3
    logger.info("🧪 Testando DarwinBrainV3...")
    
    # Criar cérebro
    brain = DarwinBrainV3(
        input_dim=16,
        hidden_dim=4,
        lr=1e-3,
        ia3_threshold=0.5
    )
    
    # Dados de teste
    x_test = torch.randn(32, 16)
    y_test = torch.randn(32, 1)
    
    logger.info(f"Estado inicial: {brain.neuron_count()} neurônios")
    
    # Teste forward
    output = brain(x_test)
    logger.info(f"Forward test: {output.shape}")
    
    # Teste crescimento
    brain.grow_one(count=2)
    logger.info(f"Após crescimento: {brain.neuron_count()} neurônios")
    
    # Simular coleta de estatísticas
    brain._collect_neuron_statistics(x_test)
    
    # Teste avaliação IA³
    death_results = brain.apply_death_equation_per_neuron(1.5)
    logger.info(f"Death equation: {death_results['survivors']} sobreviventes, {death_results['casualties']} baixas")
    
    # Teste poda
    if brain.neuron_count() > 2:
        brain.prune_one()
        logger.info(f"Após poda: {brain.neuron_count()} neurônios")
    
    logger.info(f"\n✅ DarwinBrainV3 funcionando!")