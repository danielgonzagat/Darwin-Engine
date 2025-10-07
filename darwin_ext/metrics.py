# darwin_ext/metrics.py
"""
Sistema de métricas Prometheus para Darwin IA³ avançado
Inclui métricas específicas para DARTS, Net2Net, IA³ e performance CPU
"""
from prometheus_client import Gauge, Counter, Histogram, Summary, start_http_server
import threading
import time
from typing import Dict, Any

class DarwinMetrics:
    """
    Sistema centralizado de métricas Darwin IA³
    """
    async def __init__(self, port: int = 9091):
        self.port = port
        self._server_started = False
        self._init_metrics()
        self._start_server()

    async def _init_metrics(self):
        """Inicializa todas as métricas"""
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS BÁSICAS DARWIN
        # ═══════════════════════════════════════════════════════════════════════
        
        # Counters de eventos
        self.cycles = Counter("darwin_cycles_total", "Ciclos Darwin executados")
        self.births = Counter("darwin_births_total", "Neurônios nascidos")
        self.deaths = Counter("darwin_deaths_total", "Neurônios mortos")
        self.promotions = Counter("darwin_promotions_total", "Promoções aprovadas")
        self.ia3_tests = Counter("darwin_ia3_tests_total", "Testes IA³ executados")
        self.ia3_failures = Counter("darwin_ia3_failures_total", "Falhas IA³")
        
        # Gauges de estado
        self.neurons_alive = Gauge("darwin_neurons_alive", "Neurônios vivos")
        self.population_consciousness = Gauge("darwin_population_consciousness", "Consciência coletiva")
        self.survival_rate = Gauge("darwin_survival_rate", "Taxa de sobrevivência última rodada")
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS DE PERFORMANCE
        # ═══════════════════════════════════════════════════════════════════════
        
        self.loss_train = Gauge("darwin_loss_train", "Loss de treino atual")
        self.loss_val = Gauge("darwin_loss_val", "Loss de validação atual")
        self.loss_improvement = Gauge("darwin_loss_improvement", "Melhoria de loss na rodada")
        
        # Histogramas de distribuições
        self.loss_distribution = Histogram(
            "darwin_loss_distribution",
            "Distribuição de losses",
            buckets=(0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
        )
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS DARTS
        # ═══════════════════════════════════════════════════════════════════════
        
        self.alphas_norm = Gauge("darwin_alphas_norm", "Norma L2 dos alphas DARTS")
        self.arch_entropy = Gauge("darwin_architecture_entropy", "Entropia arquitetural DARTS")
        self.dominant_operation = Gauge("darwin_dominant_operation", "Operação dominante (índice)")
        self.dominant_weight = Gauge("darwin_dominant_weight", "Peso da operação dominante")
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS NET2NET
        # ═══════════════════════════════════════════════════════════════════════
        
        self.param_count = Gauge("darwin_param_count", "Número total de parâmetros")
        self.model_width = Gauge("darwin_model_width", "Largura do modelo")
        self.model_depth = Gauge("darwin_model_depth", "Profundidade do modelo")
        self.growth_events = Counter("darwin_growth_events_total", "Eventos de crescimento Net2Net")
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS IA³ ESPECÍFICAS
        # ═══════════════════════════════════════════════════════════════════════
        
        self.ia3_score_avg = Gauge("darwin_ia3_score_avg", "Score IA³ médio da população")
        self.adaptativo_rate = Gauge("darwin_adaptativo_rate", "Taxa de neurônios adaptativos")
        self.autoevolutivo_rate = Gauge("darwin_autoevolutivo_rate", "Taxa de neurônios autoevolutivos")
        self.autoarquitetavel_rate = Gauge("darwin_autoarquitetavel_rate", "Taxa de neurônios autoarquitetáveis")
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS DE PERFORMANCE CPU
        # ═══════════════════════════════════════════════════════════════════════
        
        self.cycle_duration = Summary("darwin_cycle_duration_seconds", "Duração dos ciclos")
        self.training_duration = Summary("darwin_training_duration_seconds", "Duração do treino")
        self.evaluation_duration = Summary("darwin_evaluation_duration_seconds", "Duração da avaliação")
        
        # ═══════════════════════════════════════════════════════════════════════
        # MÉTRICAS TEIS (PROXIES)
        # ═══════════════════════════════════════════════════════════════════════
        
        self.integrity_I = Gauge("darwin_integrity_I", "Integridade I (TEIS)")
        self.delta_linf = Gauge("darwin_delta_linf", "ΔL∞ medido")
        self.caos_ratio = Gauge("darwin_caos_ratio", "CAOS ratio")
        self.lemni_P = Gauge("darwin_lemni_P", "P = ∞(E+N−iN)")
        self.oci = Gauge("darwin_oci", "Operational Closure Index")
        self.ece = Gauge("darwin_ece", "Expected Calibration Error")
        self.rho = Gauge("darwin_rho", "Contratividade ρ")

    async def _start_server(self):
        """Inicia servidor Prometheus em thread separada"""
        if self._server_started:
            return
        
        async def start_server():
            try:
                start_http_server(self.port)
                self._server_started = True
                logger.info(f"✅ Servidor Prometheus ativo em :{self.port}")
                logger.info(f"   URL: http://localhost:{self.port}/metrics")
            except OSError as e:
                logger.info(f"⚠️ Erro ao iniciar servidor: {e}")
        
        threading.Thread(target=start_server, daemon=True).start()
        time.sleep(0.5)  # Dar tempo para servidor subir

    async def update_cycle_metrics(self, cycle_data: Dict[str, Any]):
        """Atualiza métricas de ciclo"""
        self.cycles.inc()
        
        if "neurons_alive" in cycle_data:
            self.neurons_alive.set(cycle_data["neurons_alive"])
        
        if "consciousness" in cycle_data:
            self.population_consciousness.set(cycle_data["consciousness"])
        
        if "cycle_time" in cycle_data:
            self.cycle_duration.observe(cycle_data["cycle_time"])

    async def update_performance_metrics(self, performance_data: Dict[str, Any]):
        """Atualiza métricas de performance"""
        if "train_loss" in performance_data:
            self.loss_train.set(performance_data["train_loss"])
            self.loss_distribution.observe(performance_data["train_loss"])
        
        if "val_loss" in performance_data:
            self.loss_val.set(performance_data["val_loss"])
        
        if "improvement" in performance_data:
            self.loss_improvement.set(performance_data["improvement"])
        
        if "training_time" in performance_data:
            self.training_duration.observe(performance_data["training_time"])

    async def update_darts_metrics(self, darts_data: Dict[str, Any]):
        """Atualiza métricas DARTS"""
        if "alphas_norm" in darts_data:
            self.alphas_norm.set(darts_data["alphas_norm"])
        
        if "entropy" in darts_data:
            self.arch_entropy.set(darts_data["entropy"])
        
        if "dominant_operation" in darts_data:
            self.dominant_operation.set(darts_data["dominant_operation"])
        
        if "dominant_weight" in darts_data:
            self.dominant_weight.set(darts_data["dominant_weight"])

    async def update_net2net_metrics(self, net2net_data: Dict[str, Any]):
        """Atualiza métricas Net2Net"""
        if "param_count" in net2net_data:
            self.param_count.set(net2net_data["param_count"])
        
        if "model_width" in net2net_data:
            self.model_width.set(net2net_data["model_width"])
        
        if "model_depth" in net2net_data:
            self.model_depth.set(net2net_data["model_depth"])
        
        if "growth_occurred" in net2net_data and net2net_data["growth_occurred"]:
            self.growth_events.inc()

    async def update_ia3_metrics(self, ia3_data: Dict[str, Any]):
        """Atualiza métricas IA³"""
        if "ia3_score" in ia3_data:
            self.ia3_score_avg.set(ia3_data["ia3_score"])
        
        if "survival_rate" in ia3_data:
            self.survival_rate.set(ia3_data["survival_rate"])
        
        # Taxas de critérios específicos
        criteria_rates = ia3_data.get("criteria_rates", {})
        
        if "adaptativo" in criteria_rates:
            self.adaptativo_rate.set(criteria_rates["adaptativo"])
        
        if "autoevolutivo" in criteria_rates:
            self.autoevolutivo_rate.set(criteria_rates["autoevolutivo"])
        
        if "autoarquitetavel" in criteria_rates:
            self.autoarquitetavel_rate.set(criteria_rates["autoarquitetavel"])
        
        # Contadores de eventos IA³
        if "tests_executed" in ia3_data:
            # Note: incrementar apenas a diferença
            pass  # Incrementos feitos nos pontos específicos
        
        if "failures" in ia3_data:
            self.ia3_failures.inc(ia3_data["failures"])

    async def update_teis_proxies(self, teis_data: Dict[str, Any]):
        """Atualiza proxies TEIS"""
        if "I" in teis_data:
            self.integrity_I.set(teis_data["I"])
        
        if "delta_linf" in teis_data:
            self.delta_linf.set(teis_data["delta_linf"])
        
        if "caos_ratio" in teis_data:
            self.caos_ratio.set(teis_data["caos_ratio"])
        
        if "P" in teis_data:
            self.lemni_P.set(teis_data["P"])
        
        if "oci" in teis_data:
            self.oci.set(teis_data["oci"])
        
        if "ece" in teis_data:
            self.ece.set(teis_data["ece"])
        
        if "rho" in teis_data:
            self.rho.set(teis_data["rho"])

    async def get_metrics_summary(self) -> Dict[str, Any]:
        """Retorna resumo das métricas atuais"""
        try:
            import urllib.request
            
            url = f"http://localhost:{self.port}/metrics"
            with urllib.request.urlopen(url, timeout=5) as response:
                content = response.read().decode('utf-8')
            
            # Parse simples das métricas
            metrics = {}
            for line in content.split('\n'):
                if line.startswith('darwin_') and not line.startswith('#'):
                    parts = line.split()
                    if len(parts) >= 2:
                        key = parts[0]
                        try:
                            value = float(parts[1])
                            metrics[key] = value
                        except ValueError:
                            pass
            
            return await {
                "status": "ok",
                "total_metrics": len(metrics),
                "metrics": metrics
            }
        
        except Exception as e:
            return await {
                "status": "error",
                "error": str(e)
            }

if __name__ == "__main__":
    # Teste do sistema de métricas
    logger.info("🧪 Testando sistema de métricas Darwin IA³...")
    
    metrics = DarwinMetrics(port=9092)  # Porta diferente para teste
    
    # Simular métricas de ciclo
    metrics.update_cycle_metrics({
        "neurons_alive": 5,
        "consciousness": 0.7,
        "cycle_time": 1.5
    })
    
    # Simular métricas de performance
    metrics.update_performance_metrics({
        "train_loss": 0.5,
        "val_loss": 0.6,
        "improvement": 0.1,
        "training_time": 2.0
    })
    
    # Simular métricas DARTS
    metrics.update_darts_metrics({
        "alphas_norm": 2.3,
        "entropy": 1.2,
        "dominant_operation": 1,
        "dominant_weight": 0.6
    })
    
    # Simular métricas Net2Net
    metrics.update_net2net_metrics({
        "param_count": 1024,
        "model_width": 64,
        "model_depth": 3,
        "growth_occurred": True
    })
    
    # Simular métricas IA³
    metrics.update_ia3_metrics({
        "ia3_score": 0.85,
        "survival_rate": 0.8,
        "criteria_rates": {
            "adaptativo": 0.9,
            "autoevolutivo": 0.7,
            "autoarquitetavel": 0.6
        },
        "failures": 1
    })
    
    # Simular proxies TEIS
    metrics.update_teis_proxies({
        "I": 0.65,
        "delta_linf": 0.05,
        "caos_ratio": 1.1,
        "P": 0.02,
        "oci": 0.67,
        "ece": 0.03,
        "rho": 0.85
    })
    
    logger.info(f"✅ Métricas simuladas")
    
    # Tentar buscar resumo
    time.sleep(1)
    summary = metrics.get_metrics_summary()
    
    if summary["status"] == "ok":
        logger.info(f"📊 {summary['total_metrics']} métricas coletadas")
        logger.info(f"   Exemplo: darwin_cycles_total = {summary['metrics'].get('darwin_cycles_total', 'N/A')}")
    else:
        logger.info(f"⚠️ {summary['error']}")
    
    logger.info(f"\n🔗 Acesse: http://localhost:{metrics.port}/metrics")
    logger.info("✅ Sistema de métricas funcionando!")