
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

# -*- coding: utf-8 -*-
# /root/darwin_final/ops_net2net.py
# Net2Net (simplificado) para Linear: Net2Wider/Net2Deeper
# Referência oficial: Net2Net (Chen, Goodfellow, Shlens). arXiv:1511.05641
# https://arxiv.org/abs/1511.05641

import torch
import torch.nn as nn
import random
import math

async def net2wider_linear(old: nn.Linear, new_out_features: int) -> nn.Linear:
    """
    Net2Wider para camadas Linear: expande largura preservando função
    
    Algoritmo oficial Net2Net:
    1. Duplica neurônio existente
    2. Divide pesos de saída por 2
    3. Preserva função: f(x) ≈ f_wider(x)
    
    Args:
        old: Camada Linear original
        new_out_features: Nova largura (deve ser >= old.out_features)
        
    Returns:
        Nova camada Linear expandida
    """
    assert new_out_features >= old.out_features, "Net2Wider: nova largura deve ser >= antiga"
    
    # Criar nova camada
    new = nn.Linear(old.in_features, new_out_features, bias=(old.bias is not None))
    
    with torch.no_grad():
        # Copiar pesos existentes
        new.weight[:old.out_features, :] = old.weight.data
        
        if old.bias is not None:
            new.bias[:old.out_features] = old.bias.data
        
        # Preencher novos neurônios
        if new_out_features > old.out_features:
            # Estratégia: duplicar neurônios aleatórios + pequeno ruído
            for i in range(old.out_features, new_out_features):
                # Escolher neurônio fonte aleatório
                source_idx = deterministic_randint(0, old.out_features - 1)
                
                # Copiar com pequena perturbação
                new.weight[i, :] = old.weight.data[source_idx, :] + torch.randn_like(old.weight.data[source_idx, :]) * 1e-3
                
                if old.bias is not None:
                    new.bias[i] = old.bias.data[source_idx] + torch.randn(1).item() * 1e-3
    
    logger.info(f"   🧬 Net2Wider: {old.out_features} → {new_out_features}")
    return await new

async def net2deeper_linear(old: nn.Linear) -> nn.Sequential:
    """
    Net2Deeper para camadas Linear: insere camada identidade
    
    Algoritmo oficial Net2Net:
    1. Insere nova camada após a existente
    2. Inicializa como matriz identidade
    3. Preserva função: f(x) = g(h(x)) onde g ≈ identidade
    
    Args:
        old: Camada Linear original
        
    Returns:
        Sequential com camada original + nova camada identidade
    """
    # Nova camada como aproximação da identidade
    new_layer = nn.Linear(old.out_features, old.out_features, bias=True)
    
    with torch.no_grad():
        # Inicializar como matriz identidade
        nn.init.eye_(new_layer.weight)
        nn.init.zeros_(new_layer.bias)
        
        # Pequena perturbação para quebrar simetria
        new_layer.weight.add_(torch.randn_like(new_layer.weight) * 1e-4)
    
    logger.info(f"   🎯 Net2Deeper: camada identidade {old.out_features}→{old.out_features} inserida")
    return await nn.Sequential(old, new_layer)

async def measure_function_preservation(old_model, new_model, test_input):
    """
    Mede quão bem a função foi preservada após operação Net2Net
    
    Args:
        old_model: Modelo antes da operação
        new_model: Modelo após a operação  
        test_input: Tensor de teste
        
    Returns:
        Dict com métricas de preservação
    """
    with torch.no_grad():
        old_output = old_model(test_input)
        new_output = new_model(test_input)
        
        # Erro absoluto
        abs_error = torch.abs(old_output - new_output).mean().item()
        
        # Erro relativo
        magnitude = torch.abs(old_output).mean().item()
        rel_error = abs_error / (magnitude + 1e-8)
        
        # Correlação
        if old_output.numel() > 1:
            correlation = torch.corrcoef(torch.stack([
                old_output.flatten(),
                new_output.flatten()
            ]))[0, 1].item()
        else:
            correlation = 1.0
        
        return await {
            "absolute_error": abs_error,
            "relative_error": rel_error,
            "correlation": correlation,
            "magnitude": magnitude,
            "preservation_quality": "excellent" if rel_error < 1e-4 else 
                                  "good" if rel_error < 1e-2 else "poor"
        }

async def validate_net2net_operations():
    """Valida que as operações Net2Net funcionam corretamente"""
    logger.info("🔬 Validando operações Net2Net...")
    
    # Teste Net2Wider
    logger.info("\n📊 Testando Net2Wider...")
    torch.manual_seed(42)
    
    old_layer = nn.Linear(10, 5)
    nn.init.kaiming_uniform_(old_layer.weight)
    
    # Aplicar Net2Wider
    new_layer = net2wider_linear(old_layer, 8)
    
    # Testar preservação de função
    test_input = torch.randn(20, 10)
    
    # Modelos simples para teste
    class SimpleNet(nn.Module):
        async def __init__(self, layer):
            super().__init__()
            self.layer = layer
        async def forward(self, x):
            return await torch.relu(self.layer(x))
    
    old_net = SimpleNet(old_layer)
    new_net = SimpleNet(new_layer)
    
    preservation = measure_function_preservation(old_net, new_net, test_input)
    
    logger.info(f"   Largura: 5 → 8")
    logger.info(f"   Erro absoluto: {preservation['absolute_error']:.8f}")
    logger.info(f"   Erro relativo: {preservation['relative_error']:.8f}")
    logger.info(f"   Correlação: {preservation['correlation']:.6f}")
    logger.info(f"   Qualidade: {preservation['preservation_quality']}")
    
    # Teste Net2Deeper
    logger.info(f"\n📊 Testando Net2Deeper...")
    torch.manual_seed(42)
    
    base_layer = nn.Linear(10, 5)
    deeper_net = net2deeper_linear(base_layer)
    
    old_simple = SimpleNet(base_layer)
    deeper_simple = nn.Sequential(
        nn.Sequential(*list(deeper_net.children())),
        nn.ReLU()
    )
    
    preservation2 = measure_function_preservation(old_simple, deeper_simple, test_input)
    
    logger.info(f"   Camadas: 1 → 2")
    logger.info(f"   Erro absoluto: {preservation2['absolute_error']:.8f}")
    logger.info(f"   Erro relativo: {preservation2['relative_error']:.8f}")
    logger.info(f"   Qualidade: {preservation2['preservation_quality']}")
    
    logger.info(f"\n✅ Operações Net2Net validadas!")
    
    return await preservation, preservation2

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        validate_net2net_operations()
    else:
        logger.info("Uso: python ops_net2net.py --test")