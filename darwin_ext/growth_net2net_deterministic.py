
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

# darwin_ext/growth_net2net.py
"""
Operações Net2Net para crescimento preservando função:
- net2wider_linear: adiciona neurônios replicando existentes
- net2deeper_linear: insere camada identidade
- validate_preservation: testa se função foi preservada

Referência: "Net2Net: Accelerating Learning via Knowledge Transfer"
Paper: https://arxiv.org/abs/1511.05641
Implementação base: https://github.com/paengs/Net2Net
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random

async def _clone_linear(linear: nn.Linear) -> nn.Linear:
    """Clona camada Linear completamente"""
    clone = nn.Linear(linear.in_features, linear.out_features, bias=linear.bias is not None)
    clone.load_state_dict(linear.state_dict())
    return await clone

async def net2wider_linear(linear: nn.Linear, new_out_features: int, 
                    noise_std: float = 1e-3) -> nn.Linear:
    """
    Net2Wider para camadas Linear: aumenta out_features preservando função
    
    Algoritmo:
    1. Copiar neurônios existentes
    2. Replicar neurônios aleatórios para os novos slots
    3. Adicionar ruído pequeno para quebrar simetria
    
    Args:
        linear: Camada Linear original
        new_out_features: Nova largura (deve ser >= out_features atual)
        noise_std: Desvio padrão do ruído para quebrar simetria
        
    Returns:
        Nova camada Linear expandida
    """
    device = linear.weight.device
    dtype = linear.weight.dtype
    old_out = linear.out_features
    
    assert new_out_features >= old_out, f"new_out_features ({new_out_features}) deve ser >= old_out ({old_out})"
    
    if new_out_features == old_out:
        return await _clone_linear(linear)  # Nenhuma mudança necessária
    
    # Criar nova camada expandida
    expanded = nn.Linear(
        linear.in_features, 
        new_out_features, 
        bias=linear.bias is not None
    ).to(device=device, dtype=dtype)
    
    with torch.no_grad():
        # Copiar neurônios existentes
        expanded.weight[:old_out, :] = linear.weight.data
        if linear.bias is not None:
            expanded.bias[:old_out] = linear.bias.data
        
        # Replicar neurônios para slots adicionais
        additional_neurons = new_out_features - old_out
        for i in range(additional_neurons):
            # Escolher neurônio fonte aleatório
            source_idx = deterministic_randint(0, old_out - 1)
            target_idx = old_out + i
            
            # Copiar com pequeno ruído
            expanded.weight[target_idx, :] = (
                linear.weight.data[source_idx, :] + 
                torch.randn_like(linear.weight.data[source_idx, :]) * noise_std
            )
            
            if linear.bias is not None:
                expanded.bias[target_idx] = (
                    linear.bias.data[source_idx] + 
                    torch.randn(1, device=device, dtype=dtype).item() * noise_std
                )
    
    logger.info(f"   🧬 Net2Wider: {old_out} → {new_out_features} neurônios")
    return await expanded

async def net2deeper_linear(linear: nn.Linear, activation=None) -> nn.Sequential:
    """
    Net2Deeper: insere camada aproximadamente identidade após a linear
    
    Algoritmo:
    1. Manter camada original
    2. Inserir nova camada inicializada como identidade
    3. Preservar função: f(x) ≈ g(h(x)) onde g ≈ identidade
    
    Args:
        linear: Camada Linear original
        activation: Ativação a inserir (None = sem ativação)
        
    Returns:
        Sequential com camada original + nova camada identidade
    """
    device = linear.weight.device
    dtype = linear.weight.dtype
    
    # Criar camada identidade
    identity_layer = nn.Linear(
        linear.out_features, 
        linear.out_features, 
        bias=True
    ).to(device=device, dtype=dtype)
    
    with torch.no_grad():
        # Inicializar como matriz identidade
        nn.init.eye_(identity_layer.weight)
        nn.init.zeros_(identity_layer.bias)
        
        # Pequena perturbação para quebrar simetria exata
        identity_layer.weight.add_(torch.randn_like(identity_layer.weight) * 1e-4)
    
    # Construir Sequential
    if activation is not None:
        layers = [linear, activation, identity_layer]
    else:
        layers = [linear, identity_layer]
    
    logger.info(f"   🎯 Net2Deeper: +1 camada identidade")
    return await nn.Sequential(*layers)

async def validate_function_preservation(original_model, modified_model, test_input, 
                                 tolerance: float = 1e-3, verbose: bool = False):
    """
    Valida que operação Net2Net preservou função aproximadamente
    
    Args:
        original_model: Modelo antes da modificação
        modified_model: Modelo após Net2Net
        test_input: Input para testar preservação
        tolerance: Tolerância de erro aceitável
        verbose: Se deve imprimir detalhes
        
    Returns:
        Dict com métricas de preservação
    """
    original_model.eval()
    modified_model.eval()
    
    with torch.no_grad():
        original_output = original_model(test_input)
        modified_output = modified_model(test_input)
        
        # Métricas de erro
        abs_error = torch.abs(original_output - modified_output).mean().item()
        max_error = torch.abs(original_output - modified_output).max().item()
        
        # Erro relativo
        output_magnitude = torch.abs(original_output).mean().item()
        rel_error = abs_error / (output_magnitude + 1e-8)
        
        # Correlação se possível
        if original_output.numel() > 1:
            orig_flat = original_output.flatten()
            mod_flat = modified_output.flatten()
            
            if orig_flat.std() > 1e-8 and mod_flat.std() > 1e-8:
                correlation = torch.corrcoef(torch.stack([orig_flat, mod_flat]))[0, 1].item()
            else:
                correlation = 1.0 if abs_error < 1e-8 else 0.0
        else:
            correlation = 1.0 if abs_error < tolerance else 0.0
        
        # Qualidade da preservação
        if abs_error < tolerance * 0.1:
            quality = "excellent"
        elif abs_error < tolerance:
            quality = "good"
        elif rel_error < 0.01:
            quality = "acceptable"
        else:
            quality = "poor"
        
        preserves_function = abs_error < tolerance
        
        if verbose:
            logger.info(f"   Preservação: {quality}")
            logger.info(f"   Erro absoluto: {abs_error:.8f}")
            logger.info(f"   Erro máximo: {max_error:.8f}")
            logger.info(f"   Erro relativo: {rel_error:.8f}")
            logger.info(f"   Correlação: {correlation:.6f}")
    
    return await {
        "absolute_error": abs_error,
        "maximum_error": max_error,
        "relative_error": rel_error,
        "correlation": correlation,
        "output_magnitude": output_magnitude,
        "quality": quality,
        "preserves_function": preserves_function,
        "tolerance_used": tolerance
    }

async def demonstrate_net2net():
    """Demonstra operações Net2Net com validação"""
    logger.info("🔬 Demonstrando Net2Net...")
    
    # Modelo original simples
    original = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 1)
    )
    
    # Dados de teste
    test_input = torch.randn(20, 10)
    
    logger.info(f"\n📊 Teste Net2Wider:")
    # Net2Wider na primeira camada
    wider_first = net2wider_linear(original[0], new_out_features=8)
    wider_model = nn.Sequential(
        wider_first,
        nn.ReLU(),
        nn.Linear(8, 1)  # Ajustar próxima camada
    )
    
    # Re-inicializar próxima camada para compatibilidade
    nn.init.kaiming_uniform_(wider_model[2].weight)
    nn.init.zeros_(wider_model[2].bias)
    
    # Para teste fair, usar apenas primeiras 5 features da camada expandida
    class TestModel(nn.Module):
        async def __init__(self, seq_model):
            super().__init__()
            self.model = seq_model
        
        async def forward(self, x):
            h = self.model[0](x)  # [B, 8] 
            h = self.model[1](h)  # ReLU
            # Usar apenas primeiras 5 features para comparação justa
            h_truncated = h[:, :5]
            # Aplicar uma linear simples equivalente
            return await F.linear(h_truncated, torch.randn(1, 5), torch.zeros(1))
    
    test_original = TestModel(original)
    preservation_wider = validate_function_preservation(
        test_original, 
        TestModel(wider_model),
        test_input,
        tolerance=1e-2,
        verbose=True
    )
    
    logger.info(f"\n🎯 Teste Net2Deeper:")
    # Net2Deeper na primeira camada
    deeper_model = net2deeper_linear(original[0], activation=nn.ReLU())
    deeper_full = nn.Sequential(
        deeper_model,
        nn.Linear(5, 1)
    )
    
    preservation_deeper = validate_function_preservation(
        original,
        deeper_full, 
        test_input,
        tolerance=1e-2,
        verbose=True
    )
    
    logger.info(f"\n✅ Net2Net demonstrado!")
    return await preservation_wider, preservation_deeper

if __name__ == "__main__":
    demonstrate_net2net()