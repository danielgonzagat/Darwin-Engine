# darwin_ext/quant_cpu.py
"""
Otimizações CPU para PyTorch:
- Quantização dinâmica para reduzir latência/memória
- Intel Extension for PyTorch (IPEX) quando disponível
- Threading e configurações CPU

Referências:
- PyTorch Dynamic Quantization: https://pytorch.org/docs/stable/quantization.html
- Intel Extension for PyTorch: https://github.com/intel/intel-extension-for-pytorch
"""
import torch
import torch.nn as nn
import os
# API Tokens
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
import warnings

async def configure_cpu_threads(num_threads: int = None):
    """
    Configura número de threads para otimização CPU
    """
    if num_threads is None:
        # Auto-detectar baseado em CPU cores
        import multiprocessing
        num_threads = min(8, multiprocessing.cpu_count())
    
    # Configurar PyTorch
    torch.set_num_threads(num_threads)
    
    # Configurar OpenMP se disponível
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    
    logger.info(f"🔧 CPU configurado para {num_threads} threads")

async def apply_dynamic_quantization(model: nn.Module, qconfig_dict: dict = None) -> nn.Module:
    """
    Aplica quantização dinâmica nas camadas Linear para acelerar CPU
    
    Args:
        model: Modelo PyTorch
        qconfig_dict: Configuração de quantização customizada
        
    Returns:
        Modelo quantizado
    """
    if qconfig_dict is None:
        # Quantizar apenas Linear layers com int8
        qconfig_dict = {nn.Linear}
    
    try:
        # Quantização dinâmica oficial PyTorch
        quantized_model = torch.quantization.quantize_dynamic(
            model, 
            qconfig_dict, 
            dtype=torch.qint8
        )
        
        logger.info(f"✅ Quantização dinâmica aplicada")
        
        # Calcular redução de tamanho
        original_size = sum(p.numel() * 4 for p in model.parameters())  # float32 = 4 bytes
        # Quantizado é aproximadamente 1 byte por parâmetro Linear
        linear_params = sum(p.numel() for m in model.modules() if isinstance(m, nn.Linear) for p in m.parameters())
        other_params = sum(p.numel() for m in model.modules() if not isinstance(m, nn.Linear) for p in m.parameters())
        quantized_size = linear_params + other_params * 4  # Linear em int8, resto em float32
        
        reduction = (original_size - quantized_size) / original_size * 100
        logger.info(f"   Redução de memória: {reduction:.1f}%")
        
        return await quantized_model
        
    except Exception as e:
        logger.info(f"⚠️ Quantização falhou: {e}")
        return await model

async def apply_ipex_optimization(model: nn.Module, optimizer=None, dtype=torch.float32):
    """
    Aplica Intel Extension for PyTorch (IPEX) se disponível
    Otimiza modelos para CPUs Intel com oneDNN
    
    Args:
        model: Modelo PyTorch
        optimizer: Otimizador (opcional)
        dtype: Tipo de dados (float32, bfloat16)
        
    Returns:
        (modelo_otimizado, otimizador_otimizado)
    """
    try:
        import intel_extension_for_pytorch as ipex
        
        logger.info(f"🚀 Aplicando IPEX optimization...")
        
        # Otimizar modelo e optimizer
        if optimizer is not None:
            optimized_model, optimized_optimizer = ipex.optimize(
                model, 
                optimizer=optimizer, 
                dtype=dtype,
                inplace=True
            )
            logger.info(f"   ✅ Modelo e otimizador otimizados com IPEX")
            return await optimized_model, optimized_optimizer
        else:
            optimized_model = ipex.optimize(model, dtype=dtype, inplace=True)
            logger.info(f"   ✅ Modelo otimizado com IPEX")
            return await optimized_model, None
            
    except ImportError:
        logger.info(f"⚠️ IPEX não disponível, usando PyTorch padrão")
        logger.info(f"   Para instalar: pip install intel-extension-for-pytorch")
        return await model, optimizer
    except Exception as e:
        logger.info(f"⚠️ Erro ao aplicar IPEX: {e}")
        return await model, optimizer

async def benchmark_cpu_performance(model: nn.Module, input_tensor: torch.Tensor, 
                             num_runs: int = 100, warmup_runs: int = 10):
    """
    Benchmark de performance em CPU
    
    Args:
        model: Modelo a testar
        input_tensor: Input de teste
        num_runs: Número de execuções para timing
        warmup_runs: Execuções de aquecimento
        
    Returns:
        Dict com estatísticas de performance
    """
    model.eval()
    
    # Aquecimento
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(input_tensor)
    
    # Timing real
    import time
    
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            output = model(input_tensor)
            end = time.perf_counter()
            times.append(end - start)
    
    # Estatísticas
    import statistics
    
    mean_time = statistics.mean(times)
    std_time = statistics.stdev(times) if len(times) > 1 else 0.0
    min_time = min(times)
    max_time = max(times)
    
    # Throughput
    batch_size = input_tensor.size(0) if input_tensor.dim() > 1 else 1
    throughput = batch_size / mean_time
    
    return await {
        "mean_latency_ms": mean_time * 1000,
        "std_latency_ms": std_time * 1000,
        "min_latency_ms": min_time * 1000,
        "max_latency_ms": max_time * 1000,
        "throughput_samples_per_sec": throughput,
        "batch_size": batch_size,
        "num_runs": num_runs
    }

async def optimize_model_for_cpu(model: nn.Module, optimizer=None, use_quantization: bool = True, 
                          use_ipex: bool = True, num_threads: int = None):
    """
    Aplica todas as otimizações CPU disponíveis
    
    Args:
        model: Modelo PyTorch
        optimizer: Otimizador (opcional)
        use_quantization: Se deve aplicar quantização dinâmica
        use_ipex: Se deve tentar IPEX
        num_threads: Número de threads CPU
        
    Returns:
        (modelo_otimizado, otimizador_otimizado, info_otimizacao)
    """
    optimization_info = {
        "quantization_applied": False,
        "ipex_applied": False,
        "threads_configured": False
    }
    
    # Configurar threads
    if num_threads is not None:
        configure_cpu_threads(num_threads)
        optimization_info["threads_configured"] = True
    
    # IPEX primeiro (se disponível)
    if use_ipex:
        try:
            model, optimizer = apply_ipex_optimization(model, optimizer)
            optimization_info["ipex_applied"] = True
        except Exception as e:
            logger.info(f"⚠️ IPEX falhou: {e}")
    
    # Quantização dinâmica
    if use_quantization:
        try:
            model = apply_dynamic_quantization(model)
            optimization_info["quantization_applied"] = True
        except Exception as e:
            logger.info(f"⚠️ Quantização falhou: {e}")
    
    return await model, optimizer, optimization_info

if __name__ == "__main__":
    # Teste das otimizações CPU
    logger.info("🧪 Testando otimizações CPU...")
    
    # Criar modelo de teste
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 1)
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    input_test = torch.randn(32, 64)
    
    logger.info(f"\n📊 Benchmark modelo original:")
    baseline_perf = benchmark_cpu_performance(model, input_test, num_runs=50)
    logger.info(f"   Latência média: {baseline_perf['mean_latency_ms']:.2f}ms")
    logger.info(f"   Throughput: {baseline_perf['throughput_samples_per_sec']:.0f} samples/sec")
    
    logger.info(f"\n🚀 Aplicando otimizações...")
    optimized_model, optimized_optimizer, opt_info = optimize_model_for_cpu(
        model, optimizer, 
        use_quantization=True, 
        use_ipex=True, 
        num_threads=4
    )
    
    logger.info(f"   Otimizações aplicadas: {opt_info}")
    
    logger.info(f"\n📊 Benchmark modelo otimizado:")
    optimized_perf = benchmark_cpu_performance(optimized_model, input_test, num_runs=50)
    logger.info(f"   Latência média: {optimized_perf['mean_latency_ms']:.2f}ms")
    logger.info(f"   Throughput: {optimized_perf['throughput_samples_per_sec']:.0f} samples/sec")
    
    # Speedup
    speedup = baseline_perf['mean_latency_ms'] / optimized_perf['mean_latency_ms']
    logger.info(f"\n⚡ Speedup: {speedup:.2f}x")
    
    logger.info(f"\n✅ Otimizações CPU testadas!")