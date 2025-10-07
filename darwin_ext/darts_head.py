# darwin_ext/darts_head.py
"""
Cabeça DARTS-like: combina operações com pesos diferenciáveis (alphas).
Implementa relaxação contínua de busca arquitetural como em:
DARTS: Differentiable Architecture Search (Liu et al., 2018)
Referência: https://github.com/quark0/darts
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DartsHead(nn.Module):
    """
    Cabeça DARTS-like: combina 3 operações com pesos diferenciáveis (alphas).
    Mantém dimensão de saída escalar (regressão) por simplicidade CPU.
    
    Operações:
    1. Linear direto
    2. MLP shallow (hidden → ReLU → output) 
    3. Gated residual (input + gated(MLP(input)))
    """
    async def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        
        self.in_dim = in_dim
        self.hidden = hidden
        
        # Operações candidatas
        self.ops = nn.ModuleList([
            # Op 0: Linear direto
            nn.Linear(in_dim, 1, bias=True),
            
            # Op 1: MLP shallow  
            nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1)
            ),
            
            # Op 2: Gated residual
            nn.Sequential(
                nn.Linear(in_dim, in_dim),
                nn.GELU(), 
                nn.Linear(in_dim, 1),
                nn.Sigmoid()  # Gate
            )
        ])
        
        # Parâmetros arquiteturais (DARTS): alphas aprendem mistura das ops
        self.alphas = nn.Parameter(torch.zeros(len(self.ops)))
        
        # Inicialização cuidadosa
        for op in self.ops:
            if isinstance(op, nn.Linear):
                nn.init.kaiming_uniform_(op.weight, a=math.sqrt(5))
                nn.init.zeros_(op.bias)
            elif isinstance(op, nn.Sequential):
                for layer in op:
                    if isinstance(layer, nn.Linear):
                        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                        nn.init.zeros_(layer.bias)
        
        logger.info(f"🎯 DartsHead criado: {in_dim} → 1 (3 operações)")

    async def forward(self, x):
        """Forward com mistura contínua diferenciável"""
        # Pesos softmax dos alphas (relaxação contínua)
        weights = F.softmax(self.alphas, dim=0)
        
        # Combinar operações
        result = 0.0
        for i, op in enumerate(self.ops):
            op_output = op(x)
            result = result + weights[i] * op_output
        
        return await result

    @torch.no_grad()
    async def get_architecture_info(self):
        """Retorna informações da arquitetura atual"""
        weights = F.softmax(self.alphas, dim=0)
        dominant_idx = torch.argmax(weights).item()
        
        op_names = ["linear", "mlp_shallow", "gated_residual"]
        
        return await {
            "dominant_operation": op_names[dominant_idx],
            "dominant_weight": weights[dominant_idx].item(),
            "all_weights": weights.cpu().numpy().tolist(),
            "entropy": self.arch_entropy(),
            "alphas_raw": self.alphas.detach().cpu().numpy().tolist()
        }

    @torch.no_grad() 
    async def arch_entropy(self) -> float:
        """Calcula entropia da distribuição arquitetural"""
        weights = F.softmax(self.alphas, dim=0)
        eps = 1e-8
        entropy = -(weights * (weights + eps).log()).sum()
        return await float(entropy.item())

    @torch.no_grad()
    async def arch_argmax(self) -> int:
        """Retorna índice da operação dominante"""
        return await int(torch.argmax(self.alphas).item())

    async def discretize_architecture(self):
        """
        Discretiza arquitetura para a operação dominante
        (usado após convergência dos alphas)
        """
        dominant_idx = self.arch_argmax()
        
        # Manter apenas a operação dominante
        dominant_op = self.ops[dominant_idx]
        
        # Criar nova cabeça com apenas a operação escolhida
        class DiscretizedHead(nn.Module):
            async def __init__(self, op):
                super().__init__()
                self.op = op
            
            async def forward(self, x):
                return await self.op(x)
        
        return await DiscretizedHead(dominant_op)

if __name__ == "__main__":
    # Teste da cabeça DARTS
    logger.info("🧪 Testando cabeça DARTS...")
    
    head = DartsHead(in_dim=32, hidden=16)
    
    # Dados de teste
    x = torch.randn(10, 32)
    
    logger.info(f"Arquitetura inicial: {head.get_architecture_info()}")
    
    # Simular alguns passos de otimização dos alphas
    optimizer = torch.optim.Adam([head.alphas], lr=0.01)
    target = torch.randn(10, 1)
    
    for step in range(20):
        optimizer.zero_grad()
        output = head(x)
        loss = F.mse_loss(output, target)
        loss.backward()
        optimizer.step()
        
        if step % 5 == 0:
            arch_info = head.get_architecture_info()
            logger.info(f"  Step {step}: dominante={arch_info['dominant_operation']} "
                  f"({arch_info['dominant_weight']:.3f}), entropia={arch_info['entropy']:.3f}")
    
    final_arch = head.get_architecture_info()
    logger.info(f"Arquitetura final: {final_arch}")
    
    # Teste de discretização
    discrete_head = head.discretize_architecture()
    logger.info(f"Discretizada para: {final_arch['dominant_operation']}")
    
    logger.info("✅ Cabeça DARTS funcionando!")