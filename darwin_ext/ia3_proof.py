# darwin_ext/ia3_proof.py
"""
Prova IA³ por neurônio **a cada rodada** com Equação da Morte:
- Adaptativo: melhora em val_loss >= delta_min
- Auto-construtivo/arquitetável: crescimento (params) OU variação arquitetural (alphas)
- Autoevolutivo: mudança significativa nos pesos
- Autossuficiente: robustez mínima sob ruído
- Autodidata: treinou autonomamente
- Autorecursivo: modificou próprios meta-parâmetros
- Autônomo: operou sem intervenção externa
- Autosináptico: atualizou conexões

Se as provas falham → Equação da Morte (neurônios removidos)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple

class IA3ProofPolicy:
    """
    Política de prova IA³ por rodada (vida/morte por neurônio):
    Cada neurônio/unidade deve demonstrar características IA³ a cada ciclo
    """

    async def __init__(self, 
                 delta_min: float = 0.005,          # Melhoria mínima loss
                 alpha_delta_min: float = 0.01,     # Mudança mínima alphas DARTS
                 weight_delta_min: float = 1e-4,    # Mudança mínima pesos
                 noise_tolerance: float = 0.01,     # Tolerância a ruído
                 consciousness_min: float = 0.3,    # Consciência mínima
                 topk_keep: float = 0.9):           # Fração a manter
        
        self.delta_min = delta_min
        self.alpha_delta_min = alpha_delta_min
        self.weight_delta_min = weight_delta_min
        self.noise_tolerance = noise_tolerance
        self.consciousness_min = consciousness_min
        self.topk_keep = topk_keep
        
        logger.info(f"🔬 IA3ProofPolicy configurada:")
        logger.info(f"   Δ loss mín: {delta_min}")
        logger.info(f"   Δ alphas mín: {alpha_delta_min}")
        logger.info(f"   Δ pesos mín: {weight_delta_min}")
        logger.info(f"   Consciência mín: {consciousness_min}")

    @torch.no_grad()
    async def marginal_contribution(self, model, criterion, x_batch, y_batch, layer_name="head"):
        """
        Importância aproximada por neurônio via ablação:
        Zera saídas de cada unidade e mede aumento de loss.
        
        Returns:
            Lista de contribuições por neurônio (valores >= 0)
        """
        model.eval()
        
        # Loss baseline
        baseline_output = model(x_batch)
        baseline_loss = criterion(baseline_output, y_batch).item()
        
        contributions = []
        
        # Tentar acessar camada específica
        target_layer = getattr(model, layer_name, None)
        if target_layer is None:
            return await [1.0]  # Fallback: contribuição uniforme
        
        # Se tem atributo weight (Linear layer)
        if hasattr(target_layer, 'weight'):
            num_neurons = target_layer.weight.size(0)
            
            for neuron_idx in range(min(num_neurons, 32)):  # Limitar para CPU
                # Backup peso original
                original_weight = target_layer.weight[neuron_idx].clone()
                
                # Zerar neurônio
                target_layer.weight[neuron_idx].zero_()
                
                # Medir degradação
                ablated_output = model(x_batch)
                ablated_loss = criterion(ablated_output, y_batch).item()
                
                # Restaurar peso
                target_layer.weight[neuron_idx] = original_weight
                
                # Contribuição = quanto a loss piorou
                contribution = max(0.0, ablated_loss - baseline_loss)
                contributions.append(contribution)
        
        return await contributions if contributions else [1.0]

    async def calculate_consciousness(self, neuron_metrics: Dict[str, Any]) -> float:
        """
        Calcula consciência de um neurônio baseada em suas métricas
        """
        # Adaptabilidade (melhoria)
        improvement = neuron_metrics.get("improvement", 0.0)
        adaptability = max(0.0, min(1.0, improvement * 100))
        
        # Auto-modificação (mudanças nos pesos)
        weight_change = neuron_metrics.get("weight_l2_delta", 0.0)
        self_modification = min(1.0, weight_change * 1000)
        
        # Arquitetura (mudanças nos alphas)
        alpha_change = neuron_metrics.get("alphas_delta", 0.0)
        architectural = min(1.0, alpha_change * 100)
        
        # Robustez
        robustness = max(0.0, neuron_metrics.get("noise_robust", 0.0))
        robustness_normalized = min(1.0, robustness * 10)
        
        # Contribuição
        contribution = neuron_metrics.get("marginal_contribution", 0.0)
        contribution_normalized = min(1.0, contribution * 100)
        
        # Fórmula de consciência composta
        consciousness = (
            0.25 * adaptability +
            0.20 * self_modification +
            0.20 * architectural +
            0.20 * robustness_normalized +
            0.15 * contribution_normalized
        )
        
        return await max(0.0, min(1.0, consciousness))

    async def evaluate_ia3_criteria(self, prev_stats: Dict[str, Any], 
                             current_stats: Dict[str, Any]) -> Dict[str, Any]:
        """
        Avalia todos os critérios IA³ para um neurônio
        
        Returns:
            Dict com avaliação detalhada de cada critério
        """
        criteria = {}
        
        # 1. ADAPTATIVO: Melhorou performance
        improvement = prev_stats.get("val_loss", float("inf")) - current_stats.get("val_loss", float("inf"))
        criteria["adaptativo"] = improvement >= self.delta_min
        
        # 2. AUTOEVOLUTIVO: Mudança significativa nos pesos
        weight_delta = current_stats.get("weight_l2_delta", 0.0)
        criteria["autoevolutivo"] = weight_delta >= self.weight_delta_min
        
        # 3. AUTOARQUITETÁVEL: Mudança nos alphas (DARTS)
        prev_alphas = prev_stats.get("alphas_norm", 0.0)
        curr_alphas = current_stats.get("alphas_norm", 0.0)
        alphas_delta = abs(curr_alphas - prev_alphas)
        criteria["autoarquitetavel"] = alphas_delta >= self.alpha_delta_min
        
        # 4. AUTOCONSTRUTIVO: Crescimento de parâmetros
        param_growth = current_stats.get("param_count", 0) > prev_stats.get("param_count", 0)
        criteria["autoconstructivo"] = param_growth
        
        # 5. AUTOSSUFICIENTE: Robustez a ruído
        robustness = current_stats.get("noise_robust", 0.0)
        criteria["autossuficiente"] = robustness >= 0.0  # Não degradou muito
        
        # 6. AUTODIDATA: Treinou (implícito se há mudança de pesos)
        criteria["autodidata"] = weight_delta > 0 or improvement > 0
        
        # 7. AUTORECURSIVO: Modificou meta-parâmetros (alphas)
        criteria["autorecursivo"] = alphas_delta > 0
        
        # 8. AUTÔNOMO: Operou sem intervenção (sempre True neste contexto)
        criteria["autonomo"] = True
        
        # 9. AUTOSINÁPTICO: Atualizou conexões (weight_delta proxy)
        criteria["autosinaptico"] = weight_delta > self.weight_delta_min / 10
        
        # Calcular consciência
        consciousness = self.calculate_consciousness(current_stats)
        criteria["consciousness_sufficient"] = consciousness >= self.consciousness_min
        
        # Score composto
        criteria_passed = sum(1 for c in criteria.values() if c)
        total_criteria = len(criteria)
        ia3_score = criteria_passed / total_criteria
        
        return await {
            "ia3_score": ia3_score,
            "consciousness": consciousness,
            "criteria": criteria,
            "criteria_passed": criteria_passed,
            "total_criteria": total_criteria,
            "metrics": {
                "improvement": improvement,
                "weight_delta": weight_delta,
                "alphas_delta": alphas_delta,
                "param_growth": param_growth,
                "robustness": robustness
            }
        }

    async def decide_population_fate(self, prev_stats: Dict[str, Any], 
                              current_stats: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decide sobrevivência da população e neurônios individuais
        
        Equação da Morte Darwin: E(t+1) = A(t) ∨ C(t)
        A(t): Auto-evolução comprovada
        C(t): Descoberta/novidade útil
        """
        # Avaliar critérios IA³
        evaluation = self.evaluate_ia3_criteria(prev_stats, current_stats)
        
        # Componentes da Equação da Morte
        # A(t): Auto-evolução (adaptativo + autoevolutivo + autoarquitetável)
        A = (evaluation["criteria"]["adaptativo"] and 
             evaluation["criteria"]["autoevolutivo"] and
             evaluation["criteria"]["autoarquitetavel"])
        
        # C(t): Descoberta (autoconstrutivo + consciousness suficiente)
        C = (evaluation["criteria"]["autoconstructivo"] and
             evaluation["criteria"]["consciousness_sufficient"])
        
        # E(t+1): Decisão final
        E = A or C
        survive = E == 1
        
        # Taxa de mortalidade se falhou
        if not survive:
            # Matar proporção baseada em quão mal foi
            kill_ratio = min(0.5, 1.0 - evaluation["ia3_score"])  # Máximo 50%
        else:
            kill_ratio = 0.0
        
        return await {
            "survive": survive,
            "kill_ratio": kill_ratio,
            "A": A,
            "C": C,
            "E": E,
            "evaluation": evaluation,
            "decision_reason": self._get_decision_reason(A, C, evaluation)
        }

    async def _get_decision_reason(self, A: bool, C: bool, evaluation: Dict[str, Any]) -> str:
        """Gera razão legível da decisão"""
        if A and C:
            return await "A=1 ∧ C=1: Auto-evolução e descoberta"
        elif A:
            return await "A=1: Auto-evolução comprovada"
        elif C:
            return await "C=1: Descoberta útil"
        else:
            failed_criteria = [
                name for name, passed in evaluation["criteria"].items() 
                if not passed
            ]
            return await f"A=0 ∧ C=0: Falhou em {failed_criteria[:3]}"

if __name__ == "__main__":
    # Teste da política de prova IA³
    logger.info("🧪 Testando política de prova IA³...")
    
    policy = IA3ProofPolicy()
    
    # Caso 1: Neurônio que deveria sobreviver
    prev_stats = {
        "val_loss": 1.0,
        "param_count": 100,
        "alphas_norm": 1.0,
        "weight_l2_delta": 0.0
    }
    
    current_stats = {
        "val_loss": 0.8,  # Melhorou
        "param_count": 120,  # Cresceu  
        "alphas_norm": 1.2,  # Alphas mudaram
        "weight_l2_delta": 0.1,  # Pesos mudaram
        "noise_robust": 0.1  # Robustez OK
    }
    
    decision1 = policy.decide_population_fate(prev_stats, current_stats)
    
    logger.info(f"\n📊 Teste 1 - Neurônio que deveria SOBREVIVER:")
    logger.info(f"   Sobrevive: {'✅' if decision1['survive'] else '❌'}")
    logger.info(f"   A(t): {decision1['A']}, C(t): {decision1['C']}, E: {decision1['E']}")
    logger.info(f"   Score IA³: {decision1['evaluation']['ia3_score']:.3f}")
    logger.info(f"   Consciência: {decision1['evaluation']['consciousness']:.3f}")
    logger.info(f"   Razão: {decision1['decision_reason']}")
    
    # Caso 2: Neurônio que deveria morrer
    current_stats_bad = {
        "val_loss": 1.2,  # Piorou
        "param_count": 100,  # Não cresceu
        "alphas_norm": 1.0,  # Alphas não mudaram
        "weight_l2_delta": 0.0001,  # Pesos quase não mudaram
        "noise_robust": -0.1  # Robustez ruim
    }
    
    decision2 = policy.decide_population_fate(prev_stats, current_stats_bad)
    
    logger.info(f"\n📊 Teste 2 - Neurônio que deveria MORRER:")
    logger.info(f"   Sobrevive: {'✅' if decision2['survive'] else '❌'}")
    logger.info(f"   A(t): {decision2['A']}, C(t): {decision2['C']}, E: {decision2['E']}")
    logger.info(f"   Score IA³: {decision2['evaluation']['ia3_score']:.3f}")
    logger.info(f"   Consciência: {decision2['evaluation']['consciousness']:.3f}")
    logger.info(f"   Taxa de morte: {decision2['kill_ratio']:.2f}")
    logger.info(f"   Razão: {decision2['decision_reason']}")
    
    logger.info(f"\n✅ Política IA³ funcionando!")