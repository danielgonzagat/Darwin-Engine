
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

# darwin_ext/datasets_synth.py
"""
Datasets sintéticos otimizados para CPU:
- Regressão não-linear determinística
- Splits treino/validação reprodutíveis
- Suporte a TinyStories (futuro)
"""
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import math
import random

async def make_synthetic_regression(n: int = 4096, d: int = 64, train_frac: float = 0.8, 
                            seed: int = 42, noise: float = 0.05, complexity: int = 2):
    """
    Cria dataset sintético de regressão não-linear
    
    Args:
        n: Número de amostras
        d: Dimensionalidade
        train_frac: Fração para treino
        seed: Seed para reprodutibilidade
        noise: Nível de ruído
        complexity: Nível de complexidade (1=linear, 2=não-linear, 3=muito complexo)
        
    Returns:
        (train_dataset, val_dataset)
    """
    logger.info(f"📊 Gerando dataset sintético: {n} amostras, {d}D, complexidade {complexity}")
    
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    
    if complexity == 1:
        # Nível 1: Regressão linear com ruído
        w_true = torch.randn(d, 1, generator=g) * 0.5
        y = X @ w_true
        
    elif complexity == 2:
        # Nível 2: Não-linear com componentes trigonométricas
        w_true = torch.randn(d, 1, generator=g) * 0.3
        y = X @ w_true + 0.5 * torch.sin(X.sum(dim=1, keepdim=True))
        
        # Componente de interação
        if d >= 2:
            y += 0.2 * torch.tanh(X[:, 0:1] * X[:, 1:2])
    
    else:
        # Nível 3: Muito complexo (multimodal)
        w1 = torch.randn(d, 1, generator=g) * 0.2
        w2 = torch.randn(d, 1, generator=g) * 0.2
        
        # Múltiplas componentes não-lineares
        y1 = torch.sin(X @ w1)
        y2 = torch.cos(X @ w2) 
        y3 = torch.tanh(X.sum(dim=1, keepdim=True) / math.sqrt(d))
        
        # Interações complexas
        if d >= 4:
            y4 = torch.log(torch.abs(X[:, :4]).sum(dim=1, keepdim=True) + 1)
            y = (y1 + y2 + y3 + y4) / 4
        else:
            y = (y1 + y2 + y3) / 3
    
    # Adicionar ruído
    torch.manual_seed(g.initial_seed())
    y = y + noise * torch.randn_like(y)
    
    # Normalizar para estabilidade
    y = (y - y.mean()) / (y.std() + 1e-6)
    
    # Criar dataset
    dataset = TensorDataset(X, y)
    
    # Split treino/validação
    n_train = int(n * train_frac)
    n_val = n - n_train
    
    train_dataset, val_dataset = random_split(
        dataset, [n_train, n_val], generator=g
    )
    
    logger.info(f"   ✅ Train: {n_train}, Val: {n_val}")
    logger.info(f"   Target range: [{y.min().item():.3f}, {y.max().item():.3f}]")
    
    return await train_dataset, val_dataset

async def loaders_from_dataset(train_dataset, val_dataset, batch_size: int = 64, 
                        num_workers: int = 0, pin_memory: bool = False):
    """
    Cria DataLoaders otimizados para CPU
    
    Args:
        train_dataset: Dataset de treino
        val_dataset: Dataset de validação
        batch_size: Tamanho do batch
        num_workers: Workers para DataLoader (0 para CPU single-thread)
        pin_memory: Pin memory (False para CPU)
        
    Returns:
        (train_loader, val_loader)
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # Para estabilidade do batch size
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    return await train_loader, val_loader

async def create_ood_dataset(original_dataset, shift_factor: float = 0.2, seed: int = 42):
    """
    Cria dataset Out-of-Distribution para teste de robustez
    
    Args:
        original_dataset: Dataset original
        shift_factor: Intensidade do shift (0.0 = identical, 1.0 = very different)
        seed: Seed para reprodutibilidade
        
    Returns:
        Dataset OOD
    """
    torch.manual_seed(seed)
    
    # Extrair dados originais
    original_data = []
    for x, y in original_dataset:
        original_data.append((x, y))
    
    # Aplicar shifts
    ood_data = []
    for x, y in original_data:
        # Shift na distribuição de entrada
        x_ood = x + shift_factor * torch.randn_like(x)
        
        # Rotação leve se multidimensional
        if x.dim() >= 1 and x.size(0) >= 2:
            angle = shift_factor * 0.1
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            x0, x1 = x_ood[0].clone(), x_ood[1].clone()
            x_ood[0] = cos_a * x0 - sin_a * x1
            x_ood[1] = sin_a * x0 + cos_a * x1
        
        # Target com shift proporcional
        y_ood = y + shift_factor * 0.1 * torch.randn_like(y)
        
        ood_data.append((x_ood, y_ood))
    
    return await TensorDataset(*zip(*ood_data))

async def benchmark_dataset_speed(dataset, batch_size: int = 64, num_batches: int = 100):
    """Benchmark de velocidade do dataset"""
    import time
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Aquecimento
    for i, (x, y) in enumerate(loader):
        if i >= 5:
            break
    
    # Timing
    start_time = time.time()
    total_samples = 0
    
    for i, (x, y) in enumerate(loader):
        if i >= num_batches:
            break
        total_samples += x.size(0)
    
    elapsed = time.time() - start_time
    throughput = total_samples / elapsed if elapsed > 0 else 0
    
    return await {
        "elapsed_seconds": elapsed,
        "total_samples": total_samples,
        "throughput_samples_per_sec": throughput,
        "avg_batch_time_ms": (elapsed / num_batches) * 1000 if num_batches > 0 else 0
    }

if __name__ == "__main__":
    # Teste dos datasets
    logger.info("🧪 Testando datasets sintéticos...")
    
    # Teste diferentes complexidades
    for complexity in [1, 2, 3]:
        logger.info(f"\n📊 Complexidade {complexity}:")
        
        train_ds, val_ds = make_synthetic_regression(
            n=1000, d=32, complexity=complexity, seed=42
        )
        
        # Amostra dos dados
        x_sample, y_sample = train_ds[0]
        logger.info(f"   Sample X shape: {x_sample.shape}")
        logger.info(f"   Sample Y: {y_sample.item():.4f}")
        
        # Benchmark velocidade
        perf = benchmark_dataset_speed(train_ds, batch_size=32, num_batches=20)
        logger.info(f"   Throughput: {perf['throughput_samples_per_sec']:.0f} samples/sec")
    
    # Teste OOD
    logger.info(f"\n🌊 Testando dataset OOD...")
    train_ds, _ = make_synthetic_regression(n=500, d=16, seed=42)
    ood_ds = create_ood_dataset(train_ds, shift_factor=0.3, seed=123)
    
    # Comparar distribuições
    orig_x, orig_y = train_ds[0]
    ood_x, ood_y = ood_ds[0]
    
    logger.info(f"   Original X mean: {orig_x.mean():.4f}")
    logger.info(f"   OOD X mean: {ood_x.mean():.4f}")
    logger.info(f"   X shift: {torch.abs(orig_x - ood_x).mean():.4f}")
    
    logger.info(f"\n✅ Datasets testados!")