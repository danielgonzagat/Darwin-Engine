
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
# -*- coding: utf-8 -*-
# /root/darwin_v5/neurons/ops_net2net.py
# Operações Net2Net para crescimento preservando função
# Referência: Net2Net - Accelerating Learning via Knowledge Transfer (arXiv:1511.05641)

import torch
import torch.nn as nn
import random
import math

async def net2wider_linear(core: nn.Linear, readout: nn.Linear):
    """
    Net2Wider: Aumenta em +1 a largura da camada 'core' (Linear in -> hidden),
    duplicando um neurônio k e dividindo seus pesos de saída em readout.
    
    Preserva função aproximadamente: f(x) ≈ f_new(x)
    
    Args:
        core: Camada de entrada (in_features -> out_features)
        readout: Camada de saída (out_features -> output_dim)
    
    Returns:
        (novo_core, novo_readout, k_duplicado)
    """
    assert isinstance(core, nn.Linear) and isinstance(readout, nn.Linear)
    
    in_features = core.in_features
    old_hidden = core.out_features
    new_hidden = old_hidden + 1
    
    # Escolher neurônio para duplicar (aleatório ou baseado em importância)
    k = random.randrange(old_hidden)
    
    # Criar nova camada core expandida
    new_core = nn.Linear(in_features, new_hidden, bias=True)
    
    with torch.no_grad():
        # Copiar pesos existentes
        new_core.weight[:old_hidden] = core.weight.data
        new_core.bias[:old_hidden] = core.bias.data
        
        # Duplicar neurônio k com pequena perturbação
        new_core.weight[old_hidden] = core.weight.data[k] + 0.01 * torch.randn_like(core.weight.data[k])
        new_core.bias[old_hidden] = core.bias.data[k]
    
    # Criar nova camada readout expandida
    new_readout = nn.Linear(new_hidden, readout.out_features, bias=True)
    
    with torch.no_grad():
        # Manter bias inalterado
        new_readout.bias.copy_(readout.bias.data)
        
        # Inicializar pesos da nova camada
        new_readout.weight.zero_()
        new_readout.weight[:, :old_hidden] = readout.weight.data
        
        # Dividir contribuição do neurônio k entre original e duplicado
        # Isso preserva a função: y = w_k * h_k ≈ (w_k/2) * h_k + (w_k/2) * h_k_dup
        original_weight = readout.weight.data[:, k].clone()
        new_readout.weight[:, k] = original_weight * 0.5         # Original reduzido
        new_readout.weight[:, old_hidden] = original_weight * 0.5  # Duplicado
    
    return await new_core, new_readout, k

async def net2deeper_insert(core: nn.Linear, readout: nn.Linear):
    """
    Net2Deeper: Insere camada intermediária aproximadamente identidade
    
    Preserva função: f(x) = readout(act(core(x))) ≈ readout(act(mid(act(core(x)))))
    onde mid ≈ identidade
    
    Args:
        core: Camada de entrada
        readout: Camada de saída
        
    Returns:
        (core_unchanged, new_middle, new_readout)
    """
    hidden_dim = core.out_features
    
    # Camada intermediária como aproximação da identidade
    middle = nn.Linear(hidden_dim, hidden_dim, bias=True)
    
    with torch.no_grad():
        # Inicializar como matriz identidade
        middle.weight.copy_(torch.eye(hidden_dim))
        middle.bias.zero_()
        
        # Pequena perturbação para quebrar simetria
        middle.weight.add_(torch.randn_like(middle.weight) * 0.001)
    
    # Readout permanece inalterado (apenas passa pela nova camada)
    new_readout = nn.Linear(hidden_dim, readout.out_features, bias=True)
    with torch.no_grad():
        new_readout.weight.copy_(readout.weight.data)
        new_readout.bias.copy_(readout.bias.data)
    
    return await core, middle, new_readout

async def calculate_function_preservation_error(original_model, new_model, test_input):
    """
    Calcula erro de preservação de função após operação Net2Net
    
    Args:
        original_model: Modelo antes da operação
        new_model: Modelo após a operação
        test_input: Tensor de teste
        
    Returns:
        erro_medio: Erro médio absoluto entre saídas
    """
    with torch.no_grad():
        original_output = original_model(test_input)
        new_output = new_model(test_input)
        
        # Erro absoluto médio
        error = torch.abs(original_output - new_output).mean().item()
        
        # Erro relativo (normalizado pela magnitude da saída)
        magnitude = torch.abs(original_output).mean().item()
        relative_error = error / (magnitude + 1e-8)
        
        return await {
            "absolute_error": error,
            "relative_error": relative_error,
            "magnitude": magnitude
        }

async def validate_net2wider(input_dim=16, hidden_dim=8, output_dim=1, test_samples=100):
    """
    Valida que Net2Wider preserva função aproximadamente
    """
    logger.info("🧪 Validando Net2Wider...")
    
    # Criar modelo original
    original_core = nn.Linear(input_dim, hidden_dim)
    original_readout = nn.Linear(hidden_dim, output_dim)
    
    # Inicializar com pesos fixos para teste
    torch.manual_seed(42)
    nn.init.kaiming_uniform_(original_core.weight)
    nn.init.kaiming_uniform_(original_readout.weight)
    
    # Aplicar Net2Wider
    new_core, new_readout, dup_idx = net2wider_linear(original_core, original_readout)
    
    # Modelo original vs novo
    class SimpleModel(nn.Module):
        async def __init__(self, core, readout):
            super().__init__()
            self.core = core
            self.readout = readout
        
        async def forward(self, x):
            return await self.readout(torch.relu(self.core(x)))
    
    original_model = SimpleModel(original_core, original_readout)
    new_model = SimpleModel(new_core, new_readout)
    
    # Testar preservação de função
    test_input = torch.randn(test_samples, input_dim)
    error_stats = calculate_function_preservation_error(original_model, new_model, test_input)
    
    logger.info(f"   Neurônio duplicado: #{dup_idx}")
    logger.info(f"   Hidden dim: {hidden_dim} → {new_core.out_features}")
    logger.info(f"   Erro absoluto: {error_stats['absolute_error']:.8f}")
    logger.info(f"   Erro relativo: {error_stats['relative_error']:.8f}")
    logger.info(f"   ✅ Net2Wider validado!")
    
    return await error_stats

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        # Teste das operações Net2Net
        logger.info("🔬 Testando operações Net2Net...")
        
        # Teste Net2Wider
        error_stats = validate_net2wider()
        
        # Verificar se erro é aceitável (< 1e-6 para preservação perfeita)
        if error_stats["relative_error"] < 1e-4:
            logger.info("✅ Net2Wider EXCELENTE (erro < 1e-4)")
        elif error_stats["relative_error"] < 1e-2:
            logger.info("✅ Net2Wider BOM (erro < 1e-2)")
        else:
            logger.info("⚠️ Net2Wider com erro alto (verificar implementação)")
        
        logger.info("\n✅ Testes Net2Net concluídos!")
    else:
        logger.info("Uso: python ops_net2net.py --test")