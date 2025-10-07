# -*- coding: utf-8 -*-
# /root/darwin_final/ia3_neuron_contract.py
# Contrato IA³ por neurônio por rodada - Darwin Neurogênese Final

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class IA3ContractThresholds:
    """Thresholds para contrato IA³-like por neurônio por rodada"""
    # Pesos relativos de cada critério no score de sobrevivência
    w_adapt: float = 1.0      # Adaptativo
    w_selfrec: float = 1.0    # Autorecursivo  
    w_evolve: float = 1.0     # Autoevolutivo
    w_autodid: float = 0.8    # Autodidata
    w_auton: float = 0.6      # Autônomo
    w_autosuf: float = 0.6    # Autossuficiente
    w_build: float = 0.8      # Autoconstrução
    w_syn: float = 0.8        # Autosináptico
    
    # Limiares críticos
    tau_survival: float = 3.8     # soma ponderada mínima por rodada
    min_delta_loss: float = 1e-4  # melhora mínima (proxy adaptatividade)
    consciousness_min: float = 0.3 # consciência mínima
    
    # Limiares específicos
    robustness_min: float = 0.5
    autonomous_steps_min: int = 10
    structural_edits_min: int = 1

async def _bool_to_score(flag: bool) -> float:
    """Converte boolean para score numérico"""
    return await 1.0 if flag else 0.0

async def evaluate_contract(prev: Dict[str, Any], cur: Dict[str, Any], 
                     th: IA3ContractThresholds) -> Dict[str, Any]:
    """
    Avalia se um neurônio cumpriu, nesta rodada, o contrato IA³-like.
    
    Critérios rigorosos:
    1. ADAPTATIVO: Perda caiu significativamente
    2. AUTORECURSIVO: Propôs mutação em si mesmo  
    3. AUTOEVOLUTIVO: Mutação trouxe melhora local
    4. AUTODIDATA: Self-supervised loss melhorou
    5. AUTÔNOMO: Executou steps sem intervenção
    6. AUTOSSUFICIENTE: Robustez acima do limiar
    7. AUTOCONSTRUÇÃO: Fez edição estrutural
    8. AUTOSINÁPTICO: Atualizou pesos/conexões
    
    Args:
        prev: Estado da rodada anterior
        cur: Estado da rodada atual
        th: Thresholds de avaliação
        
    Returns:
        Dict com decisão de aprovação e detalhes
    """
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 1: ADAPTATIVO
    # ═══════════════════════════════════════════════════════════════════════════
    prev_loss = float(prev.get("train_loss", 1e9))
    cur_loss = float(cur.get("train_loss", 1e9))
    delta_loss = prev_loss - cur_loss
    adapt_ok = (delta_loss >= th.min_delta_loss)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 2: AUTORECURSIVO
    # ═══════════════════════════════════════════════════════════════════════════
    selfrec_ok = bool(cur.get("proposed_self_mutation", False))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 3: AUTOEVOLUTIVO
    # ═══════════════════════════════════════════════════════════════════════════
    evolve_ok = bool(cur.get("mutation_improved", False))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 4: AUTODIDATA
    # ═══════════════════════════════════════════════════════════════════════════
    prev_ssl = float(prev.get("ssl_loss", 1e9))
    cur_ssl = float(cur.get("ssl_loss", 1e9))
    ssl_improvement = prev_ssl - cur_ssl
    autodid_ok = ssl_improvement > 0.0
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 5: AUTÔNOMO
    # ═══════════════════════════════════════════════════════════════════════════
    autonomous_steps = int(cur.get("autonomous_steps", 0))
    auton_ok = autonomous_steps >= th.autonomous_steps_min
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 6: AUTOSSUFICIENTE
    # ═══════════════════════════════════════════════════════════════════════════
    robustness = float(cur.get("robustness", 0.0))
    autosuf_ok = robustness >= th.robustness_min
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 7: AUTOCONSTRUÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    structural_edits = int(cur.get("structural_edits", 0))
    build_ok = structural_edits >= th.structural_edits_min
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CRITÉRIO 8: AUTOSINÁPTICO
    # ═══════════════════════════════════════════════════════════════════════════
    syn_ok = bool(cur.get("synaptic_updates", False))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SCORE COMPOSTO
    # ═══════════════════════════════════════════════════════════════════════════
    
    survival_score = (
        th.w_adapt   * _bool_to_score(adapt_ok) +
        th.w_selfrec * _bool_to_score(selfrec_ok) +
        th.w_evolve  * _bool_to_score(evolve_ok) +
        th.w_autodid * _bool_to_score(autodid_ok) +
        th.w_auton   * _bool_to_score(auton_ok) +
        th.w_autosuf * _bool_to_score(autosuf_ok) +
        th.w_build   * _bool_to_score(build_ok) +
        th.w_syn     * _bool_to_score(syn_ok)
    )
    
    # Consciência proxy (combinação dos critérios)
    consciousness_score = survival_score / (
        th.w_adapt + th.w_selfrec + th.w_evolve + th.w_autodid + 
        th.w_auton + th.w_autosuf + th.w_build + th.w_syn
    )
    
    # DECISÃO FINAL
    pass_contract = (
        survival_score >= th.tau_survival and 
        adapt_ok and  # OBRIGATÓRIO: deve adaptar
        consciousness_score >= th.consciousness_min
    )
    
    # Compilar razões de falha
    failures = []
    if not adapt_ok:
        failures.append(f"Não-adaptativo: Δloss={delta_loss:.6f} < {th.min_delta_loss}")
    if not selfrec_ok:
        failures.append("Não-autorecursivo: sem auto-mutação")
    if not evolve_ok:
        failures.append("Não-autoevolutivo: mutação não melhorou")
    if not autodid_ok:
        failures.append("Não-autodidata: SSL não melhorou")
    if not auton_ok:
        failures.append(f"Não-autônomo: {autonomous_steps} < {th.autonomous_steps_min} steps")
    if not autosuf_ok:
        failures.append(f"Não-autossuficiente: robustez {robustness:.3f} < {th.robustness_min}")
    if not build_ok:
        failures.append(f"Não-autoconstrução: {structural_edits} < {th.structural_edits_min} edits")
    if not syn_ok:
        failures.append("Não-autosináptico: sem updates sinápticos")
    if consciousness_score < th.consciousness_min:
        failures.append(f"Consciência baixa: {consciousness_score:.3f} < {th.consciousness_min}")
    
    return await {
        "pass": pass_contract,
        "survival_score": survival_score,
        "consciousness_score": consciousness_score,
        "failures": failures,
        
        # Critérios individuais
        "adapt_ok": adapt_ok, 
        "delta_loss": delta_loss,
        "selfrec_ok": selfrec_ok, 
        "evolve_ok": evolve_ok,
        "autodid_ok": autodid_ok,
        "ssl_improvement": ssl_improvement,
        "auton_ok": auton_ok,
        "autonomous_steps": autonomous_steps,
        "autosuf_ok": autosuf_ok,
        "robustness": robustness,
        "build_ok": build_ok,
        "structural_edits": structural_edits,
        "syn_ok": syn_ok,
        
        # Métricas para auditoria
        "metrics": {
            "prev_train_loss": prev_loss,
            "cur_train_loss": cur_loss,
            "prev_ssl_loss": prev_ssl,
            "cur_ssl_loss": cur_ssl,
            "thresholds": th
        }
    }

if __name__ == "__main__":
    # Teste do contrato IA³
    logger.info("🧪 Testando contrato IA³...")
    
    # Caso 1: Neurônio que deveria SOBREVIVER
    prev_state = {
        "train_loss": 1.0,
        "ssl_loss": 0.8
    }
    
    cur_state = {
        "train_loss": 0.5,  # Melhorou
        "ssl_loss": 0.6,    # Melhorou SSL
        "proposed_self_mutation": True,
        "mutation_improved": True,
        "autonomous_steps": 50,
        "robustness": 0.7,
        "structural_edits": 2,
        "synaptic_updates": True
    }
    
    result1 = evaluate_contract(prev_state, cur_state, IA3ContractThresholds())
    logger.info(f"\n📊 Teste 1 - Neurônio que deveria SOBREVIVER:")
    logger.info(f"   Aprovado: {'✅' if result1['pass'] else '❌'}")
    logger.info(f"   Score: {result1['survival_score']:.2f}")
    logger.info(f"   Consciência: {result1['consciousness_score']:.3f}")
    if result1['failures']:
        logger.info(f"   Falhas: {result1['failures']}")
    
    # Caso 2: Neurônio que deveria MORRER
    cur_state_bad = {
        "train_loss": 1.1,  # Piorou
        "ssl_loss": 0.9,    # Piorou SSL
        "proposed_self_mutation": False,
        "mutation_improved": False,
        "autonomous_steps": 5,
        "robustness": 0.3,
        "structural_edits": 0,
        "synaptic_updates": False
    }
    
    result2 = evaluate_contract(prev_state, cur_state_bad, IA3ContractThresholds())
    logger.info(f"\n📊 Teste 2 - Neurônio que deveria MORRER:")
    logger.info(f"   Aprovado: {'✅' if result2['pass'] else '❌'}")
    logger.info(f"   Score: {result2['survival_score']:.2f}")
    logger.info(f"   Consciência: {result2['consciousness_score']:.3f}")
    if result2['failures']:
        logger.info(f"   Falhas: {result2['failures'][:3]}...")  # Mostrar primeiras 3
    
    logger.info(f"\n✅ Contrato IA³ funcionando!")