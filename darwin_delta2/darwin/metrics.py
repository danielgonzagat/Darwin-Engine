# darwin/metrics.py
"""
Sistema de métricas Prometheus para Darwin Δ2
Foco em escala quantitativa (parâmetros, neurônios) e qualitativa (capacidades)
"""
from prometheus_client import Gauge, Counter, Histogram, start_http_server
import threading
import time

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO GLOBAL
# ═══════════════════════════════════════════════════════════════════════════════

_DARWIN_PORT = 9091
_started = False
_lock = threading.Lock()

# ═══════════════════════════════════════════════════════════════════════════════
# MÉTRICAS QUANTITATIVAS (ESCALA)
# ═══════════════════════════════════════════════════════════════════════════════

# Escala de parâmetros
darwin_total_params = Gauge("darwin_total_params", "Total de parâmetros na rede")
darwin_neurons_count = Gauge("darwin_neurons_count", "Número de neurônios (hidden units)")
darwin_model_width = Gauge("darwin_model_width", "Largura máxima do modelo")
darwin_model_depth = Gauge("darwin_model_depth", "Profundidade do modelo (camadas)")

# Crescimento quantitativo
darwin_params_growth_rate = Gauge("darwin_params_growth_rate", "Taxa de crescimento de parâmetros")
darwin_neurons_birth_rate = Gauge("darwin_neurons_birth_rate", "Taxa de nascimento de neurônios")
darwin_neurons_death_rate = Gauge("darwin_neurons_death_rate", "Taxa de morte de neurônios")

# ═══════════════════════════════════════════════════════════════════════════════
# MÉTRICAS QUALITATIVAS (CAPACIDADES)
# ═══════════════════════════════════════════════════════════════════════════════

# Performance e capacidades
darwin_loss_train = Gauge("darwin_loss_train", "Loss de treino atual")
darwin_loss_val = Gauge("darwin_loss_val", "Loss de validação atual") 
darwin_perplexity = Gauge("darwin_perplexity", "Perplexidade em texto")
darwin_accuracy = Gauge("darwin_accuracy", "Acurácia em predição de próximo char")

# Qualidade de evolução
darwin_evolution_quality = Gauge("darwin_evolution_quality", "Qualidade da evolução (0-1)")
darwin_adaptation_speed = Gauge("darwin_adaptation_speed", "Velocidade de adaptação")
darwin_learning_efficiency = Gauge("darwin_learning_efficiency", "Eficiência de aprendizado")

# ═══════════════════════════════════════════════════════════════════════════════
# MÉTRICAS DARWIN CORE
# ═══════════════════════════════════════════════════════════════════════════════

# Eventos básicos
darwin_round = Gauge("darwin_round", "Rodada Darwin atual")
darwin_births_total = Counter("darwin_births_total", "Total de nascimentos")
darwin_deaths_total = Counter("darwin_deaths_total", "Total de mortes")
darwin_extinctions_total = Counter("darwin_extinctions_total", "Extinções totais")

# Seleção natural
darwin_selection_pressure = Gauge("darwin_selection_pressure", "Pressão seletiva atual")
darwin_fitness_variance = Gauge("darwin_fitness_variance", "Variância de fitness na população")
darwin_diversity_index = Gauge("darwin_diversity_index", "Índice de diversidade genética")

# ═══════════════════════════════════════════════════════════════════════════════
# MÉTRICAS TEIS (PROXIES)
# ═══════════════════════════════════════════════════════════════════════════════

darwin_integrity = Gauge("darwin_integrity", "Integridade I (TEIS)")
darwin_delta_linf = Gauge("darwin_delta_linf", "ΔL∞ medido")
darwin_caos_ratio = Gauge("darwin_caos_ratio", "CAOS ratio")  
darwin_novelty = Gauge("darwin_novelty", "Novidade medida")
darwin_lemni_P = Gauge("darwin_lemni_P", "P = ∞(E+N−iN)")

# ═══════════════════════════════════════════════════════════════════════════════
# MÉTRICAS IA³ POR NEURÔNIO
# ═══════════════════════════════════════════════════════════════════════════════

darwin_ia3_score_avg = Gauge("darwin_ia3_score_avg", "Score IA³ médio da população")
darwin_consciousness_avg = Gauge("darwin_consciousness_avg", "Consciência média")
darwin_adaptativo_rate = Gauge("darwin_adaptativo_rate", "Taxa de neurônios adaptativos")
darwin_autoevolutivo_rate = Gauge("darwin_autoevolutivo_rate", "Taxa de neurônios autoevolutivos")
darwin_autosinaptico_rate = Gauge("darwin_autosinaptico_rate", "Taxa de neurônios autosinápticos")

# ═══════════════════════════════════════════════════════════════════════════════
# DISTRIBUIÇÕES (HISTOGRAMAS)
# ═══════════════════════════════════════════════════════════════════════════════

darwin_loss_histogram = Histogram(
    "darwin_loss_histogram",
    "Distribuição de losses",
    buckets=(0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
)

darwin_neuron_age_histogram = Histogram(
    "darwin_neuron_age_histogram", 
    "Distribuição de idades dos neurônios",
    buckets=(1, 2, 5, 10, 20, 50, 100)
)

darwin_consciousness_histogram = Histogram(
    "darwin_consciousness_histogram",
    "Distribuição de consciência",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
)

# ═══════════════════════════════════════════════════════════════════════════════
# INTERFACE PÚBLICA
# ═══════════════════════════════════════════════════════════════════════════════

async def ensure_metrics_server(port: int = _DARWIN_PORT):
    """Garante que servidor Prometheus está ativo"""
    global _started
    with _lock:
        if not _started:
            try:
                start_http_server(port)
                _started = True
                logger.info(f"✅ Métricas Prometheus ativas em :{port}")
                logger.info(f"   URL: http://localhost:{port}/metrics")
                logger.info(f"   Prefixo: darwin_*")
            except OSError as e:
                logger.info(f"⚠️ Erro ao iniciar servidor: {e}")

async def update_quantitative_metrics(params: int, neurons: int, width: int, depth: int):
    """Atualiza métricas quantitativas de escala"""
    darwin_total_params.set(params)
    darwin_neurons_count.set(neurons)
    darwin_model_width.set(width)
    darwin_model_depth.set(depth)

async def update_qualitative_metrics(loss_train: float, loss_val: float, 
                              perplexity: float, accuracy: float):
    """Atualiza métricas qualitativas de capacidade"""
    darwin_loss_train.set(loss_train)
    darwin_loss_val.set(loss_val)
    darwin_perplexity.set(perplexity)
    darwin_accuracy.set(accuracy)
    
    # Histograma de loss
    darwin_loss_histogram.observe(loss_val)

async def update_darwin_core_metrics(round_num: int, births: int, deaths: int, extinctions: int):
    """Atualiza métricas core Darwin"""
    darwin_round.set(round_num)
    # Note: Counters são incrementais, não absolutos
    
async def update_teis_proxies(I: float, delta_linf: float, caos_ratio: float, 
                       novelty: float, P: float):
    """Atualiza proxies TEIS"""
    darwin_integrity.set(I)
    darwin_delta_linf.set(delta_linf)
    darwin_caos_ratio.set(caos_ratio)
    darwin_novelty.set(novelty)
    darwin_lemni_P.set(P)

async def update_ia3_population_metrics(ia3_scores: list, consciousness_scores: list,
                                 adaptativo_count: int, autoevolutivo_count: int,
                                 autosinaptico_count: int, total_neurons: int):
    """Atualiza métricas IA³ da população"""
    if ia3_scores:
        darwin_ia3_score_avg.set(sum(ia3_scores) / len(ia3_scores))
    
    if consciousness_scores:
        avg_consciousness = sum(consciousness_scores) / len(consciousness_scores)
        darwin_consciousness_avg.set(avg_consciousness)
        
        # Histograma de consciência
        for score in consciousness_scores:
            darwin_consciousness_histogram.observe(score)
    
    # Taxas de critérios por neurônio
    if total_neurons > 0:
        darwin_adaptativo_rate.set(adaptativo_count / total_neurons)
        darwin_autoevolutivo_rate.set(autoevolutivo_count / total_neurons)
        darwin_autosinaptico_rate.set(autosinaptico_count / total_neurons)

async def increment_birth():
    """Incrementa contador de nascimentos"""
    darwin_births_total.inc()

async def increment_death():
    """Incrementa contador de mortes"""
    darwin_deaths_total.inc()

async def increment_extinction():
    """Incrementa contador de extinções"""
    darwin_extinctions_total.inc()

if __name__ == "__main__":
    # Teste do sistema de métricas
    logger.info("🧪 Testando métricas Darwin Δ2...")
    
    ensure_metrics_server(9092)  # Porta diferente para teste
    
    # Simular evolução quantitativa
    for i in range(10):
        update_quantitative_metrics(
            params=100 + i * 50,
            neurons=5 + i * 2, 
            width=32 + i * 8,
            depth=3 + i // 3
        )
        
        update_qualitative_metrics(
            loss_train=2.0 - i * 0.15,
            loss_val=2.2 - i * 0.12,
            perplexity=math.exp(2.2 - i * 0.12),
            accuracy=0.3 + i * 0.05
        )
        
        update_ia3_population_metrics(
            ia3_scores=[0.6 + i * 0.03, 0.7 + i * 0.02],
            consciousness_scores=[0.4 + i * 0.04, 0.5 + i * 0.03],
            adaptativo_count=i + 1,
            autoevolutivo_count=i,
            autosinaptico_count=i + 2,
            total_neurons=5 + i * 2
        )
        
        if i % 3 == 0:
            increment_birth()
        if i % 5 == 0:
            increment_death()
        
        time.sleep(0.1)
    
    logger.info(f"✅ Métricas simuladas. Acesse: http://localhost:9092/metrics")
    logger.info("   Procure por: darwin_*")