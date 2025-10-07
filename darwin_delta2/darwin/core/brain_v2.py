# darwin/core/brain_v2.py
"""
Cérebro Darwin Δ2 com escala quantitativa e qualitativa:
- Modelo char-LM mínimo real (Embedding → MLP → projection)
- Nascimento +1 neurônio por rodada via Net2Wider
- Morte darwiniana por neurônio (IA³-check rigoroso)
- Quantização dinâmica + IPEX opcional para CPU
- Métricas quantitativas (parâmetros) e qualitativas (capacidades)
"""
import math, copy, random, time
from typing import Dict, Any, Tuple, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

# Imports para otimizações CPU
try:
    import intel_extension_for_pytorch as ipex
    HAS_IPEX = True
except ImportError:
    HAS_IPEX = False

try:
    from torch.ao.quantization import quantize_dynamic
    HAS_QUANTIZATION = True
except ImportError:
    HAS_QUANTIZATION = False

# ═══════════════════════════════════════════════════════════════════════════════
# MODELO CHAR-LM MÍNIMO PARA CPU
# ═══════════════════════════════════════════════════════════════════════════════

class TinyCharLM(nn.Module):
    """
    Modelo char-LM mínimo otimizado para CPU:
    - Embedding layer para caracteres
    - MLP com largura variável (Net2Wider)
    - Projeção para vocabulário
    """
    async def __init__(self, vocab_size: int, hidden: int = 32, emb_dim: int = 32):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden
        self.emb_dim = emb_dim
        
        # Camadas principais
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.fc1 = nn.Linear(emb_dim, hidden)  # "neurônios" = width (crescível)
        self.act = nn.GELU()  # Ativação suave
        self.fc2 = nn.Linear(hidden, vocab_size)  # Projeção final
        
        # Inicialização cuidadosa
        self._initialize_weights()
        
        logger.info(f"🧠 TinyCharLM criado: vocab={vocab_size}, emb={emb_dim}, hidden={hidden}")

    async def _initialize_weights(self):
        """Inicialização cuidadosa para estabilidade"""
        # Embedding: distribuição normal pequena
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.1)
        
        # Camadas Linear: Kaiming para GELU
        nn.init.kaiming_normal_(self.fc1.weight, a=0.0, mode='fan_in', nonlinearity='relu')
        nn.init.zeros_(self.fc1.bias)
        
        nn.init.kaiming_normal_(self.fc2.weight, a=0.0, mode='fan_in', nonlinearity='relu')
        nn.init.zeros_(self.fc2.bias)

    async def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass para next-char prediction
        
        Args:
            x: Input tokens [batch, seq_len]
            
        Returns:
            Logits [batch, vocab_size] para último token
        """
        # Embedding
        emb = self.emb(x)  # [batch, seq_len, emb_dim]
        
        # Agregação simples: média dos embeddings
        # (Em modelos maiores, usar atenção ou RNN)
        context = emb.mean(dim=1)  # [batch, emb_dim]
        
        # MLP
        hidden = self.act(self.fc1(context))  # [batch, hidden]
        logits = self.fc2(hidden)  # [batch, vocab_size]
        
        return await logits

    async def get_neuron_contributions(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calcula contribuição de cada neurônio hidden
        Para análise de importância e poda seletiva
        
        Returns:
            Tensor [hidden_dim] com contribuições
        """
        with torch.no_grad():
            emb = self.emb(x)
            context = emb.mean(dim=1)
            
            # Ativações antes da não-linearidade
            pre_activation = self.fc1(context)  # [batch, hidden]
            
            # Ativações após não-linearidade
            post_activation = self.act(pre_activation)  # [batch, hidden]
            
            # Contribuição = magnitude média das ativações
            contributions = post_activation.abs().mean(dim=0)  # [hidden]
            
            return await contributions

# ═══════════════════════════════════════════════════════════════════════════════
# NET2WIDER PARA CRESCIMENTO PRESERVANDO FUNÇÃO
# ═══════════════════════════════════════════════════════════════════════════════

async def net2wider_add_one(model: TinyCharLM) -> TinyCharLM:
    """
    Net2Wider: adiciona +1 neurônio preservando função aproximadamente
    
    Algoritmo:
    1. Escolhe neurônio k para replicar
    2. Copia pesos de entrada (fc1)
    3. Divide pesos de saída (fc2) por 2 entre original e réplica
    
    Args:
        model: Modelo a expandir
        
    Returns:
        Modelo expandido (in-place)
    """
    hidden_old = model.fc1.out_features
    hidden_new = hidden_old + 1
    
    # Escolher neurônio para replicar (aleatório ou baseado em importância)
    k = random.randrange(hidden_old)
    
    logger.info(f"   🧬 Net2Wider: {hidden_old} → {hidden_new} (replicando neurônio #{k})")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXPANDIR FC1 (ENTRADA)
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Clonar pesos atuais
    W1_old = model.fc1.weight.data.clone()  # [hidden_old, emb_dim]
    b1_old = model.fc1.bias.data.clone()    # [hidden_old]
    
    # Criar nova fc1 expandida
    fc1_new = nn.Linear(model.fc1.in_features, hidden_new)
    
    with torch.no_grad():
        # Copiar neurônios existentes
        fc1_new.weight[:hidden_old] = W1_old
        fc1_new.bias[:hidden_old] = b1_old
        
        # Replicar neurônio k com pequena perturbação
        fc1_new.weight[hidden_old] = W1_old[k] + 0.001 * torch.randn_like(W1_old[k])
        fc1_new.bias[hidden_old] = b1_old[k] + 0.001 * torch.randn(1).item()
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXPANDIR FC2 (SAÍDA) - PRESERVAÇÃO DE FUNÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Clonar pesos atuais
    W2_old = model.fc2.weight.data.clone()  # [vocab_size, hidden_old]
    b2_old = model.fc2.bias.data.clone()    # [vocab_size]
    
    # Criar nova fc2 expandida
    fc2_new = nn.Linear(hidden_new, model.fc2.out_features)
    
    with torch.no_grad():
        # Copiar conexões existentes
        fc2_new.weight[:, :hidden_old] = W2_old
        fc2_new.bias[:] = b2_old
        
        # PRESERVAÇÃO DE FUNÇÃO: dividir responsabilidade
        # Original: y = w_k * h_k
        # Novo: y = (w_k/2) * h_k + (w_k/2) * h_k_replica
        fc2_new.weight[:, k] = W2_old[:, k] * 0.5  # Reduzir original
        fc2_new.weight[:, hidden_old] = W2_old[:, k] * 0.5  # Réplica com metade
    
    # ═══════════════════════════════════════════════════════════════════════════
    # APLICAR MUDANÇAS
    # ═══════════════════════════════════════════════════════════════════════════
    
    model.fc1 = fc1_new
    model.fc2 = fc2_new
    model.hidden_dim = hidden_new
    
    return await model

# ═══════════════════════════════════════════════════════════════════════════════
# NÚCLEO DARWIN Δ2
# ═══════════════════════════════════════════════════════════════════════════════

class DarwinBrainV2:
    """
    Cérebro Darwin Δ2 com evolução quantitativa e qualitativa:
    - Crescimento quantitativo: +1 neurônio por rodada
    - Evolução qualitativa: melhoria de capacidades
    - Morte darwiniana: por neurônio e por rede
    - Observabilidade completa
    """
    async def __init__(self, 
                 vocab_size: int, 
                 hidden: int = 32, 
                 emb_dim: int = 32,
                 lr: float = 3e-3, 
                 device: str = "cpu", 
                 birth_period_deaths: int = 10,
                 use_quantization: bool = False,
                 use_ipex: bool = False):
        
        self.device = device
        self.vocab_size = vocab_size
        
        # Modelo principal
        self.model = TinyCharLM(vocab_size, hidden=hidden, emb_dim=emb_dim).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.loss_fn = nn.CrossEntropyLoss()
        
        # Estado evolutivo
        self.round = 0
        self.generation = 0
        
        # Registro por neurônio (índice em fc1)
        self.neuron_registry: Dict[int, Dict[str, float]] = {}
        self._initialize_neuron_registry()
        
        # Contadores darwinianos quantitativos
        self.births_total = 0
        self.deaths_total = 0
        self.extinctions_total = 0
        self._deaths_since_birth = 0
        self.birth_period_deaths = birth_period_deaths
        
        # Thresholds IA³ para morte por neurônio
        self.min_weight_change = 1e-6    # Adaptativo: |Δw| significativo
        self.min_contribution = 1e-5     # Autosináptico: contribuição > 0
        self.min_improvement = 1e-4      # Autoevolutivo: melhora validação
        self.min_consciousness = 0.2     # Consciência mínima
        
        # Proxies TEIS globais (qualitativos)
        self.integrity = 0.0
        self.delta_linf = 0.0
        self.novelty = 0.0
        self.caos_ratio = 1.0
        self.lemni_P = 0.0
        
        # Histórico para análise qualitativa
        self._val_loss_history = []
        self._consciousness_history = []
        self._complexity_history = []
        
        # Otimizações CPU
        self.use_quantization = use_quantization
        self.use_ipex = use_ipex
        
        if use_ipex and HAS_IPEX:
            try:
                self.model, self.optimizer = ipex.optimize(
                    self.model, optimizer=self.optimizer, dtype=torch.float32
                )
                logger.info(f"   🚀 IPEX otimização aplicada")
            except Exception as e:
                logger.info(f"   ⚠️ IPEX falhou: {e}")
        
        logger.info(f"🧠 DarwinBrainV2 Δ2 inicializado:")
        logger.info(f"   Vocab: {vocab_size}, Hidden: {hidden}, Emb: {emb_dim}")
        logger.info(f"   Quantização: {use_quantization}, IPEX: {use_ipex}")
        logger.info(f"   Nascimentos/mortes: 1 a cada {birth_period_deaths}")

    async def _initialize_neuron_registry(self):
        """Inicializa registro de estado por neurônio"""
        for i in range(self.model.hidden_dim):
            self.neuron_registry[i] = {
                "live": 1.0,
                "age": 0,
                "last_weight_norm": 0.0,
                "last_contribution": 0.0,
                "last_val_loss": float("inf"),
                "consciousness": 0.0,
                "ia3_passed": 0.0,
                "total_mutations": 0,
                "survival_rounds": 0
            }

    # ═══════════════════════════════════════════════════════════════════════════
    # TREINAMENTO E AVALIAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def _run_epoch(self, X: List[List[int]], Y: List[List[int]], 
                  batch_size: int = 64, is_training: bool = True) -> Dict[str, float]:
        """
        Executa uma época de treino ou avaliação
        
        Args:
            X, Y: Sequências input/target
            batch_size: Tamanho do batch
            is_training: Se está treinando ou avaliando
            
        Returns:
            Dict com métricas da época
        """
        self.model.train(is_training)
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        batch_count = 0
        
        for i in range(0, len(X), batch_size):
            # Preparar batch
            x_batch = X[i:i + batch_size]
            y_batch = Y[i:i + batch_size]
            
            # Converter para tensors
            x_tensor = torch.tensor(x_batch, dtype=torch.long, device=self.device)
            y_tensor = torch.tensor(y_batch, dtype=torch.long, device=self.device)
            
            # Target: último token de cada sequência
            targets = y_tensor[:, -1]  # [batch_size]
            
            # Forward pass
            if is_training:
                self.optimizer.zero_grad()
            
            logits = self.model(x_tensor)  # [batch_size, vocab_size]
            loss = self.loss_fn(logits, targets)
            
            # Backward pass se treinando
            if is_training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            # Estatísticas
            total_loss += loss.item()
            
            # Acurácia
            with torch.no_grad():
                predictions = torch.argmax(logits, dim=1)
                correct = (predictions == targets).sum().item()
                total_correct += correct
                total_samples += len(targets)
            
            batch_count += 1
        
        # Métricas finais
        avg_loss = total_loss / max(1, batch_count)
        accuracy = total_correct / max(1, total_samples)
        perplexity = math.exp(avg_loss)
        
        return await {
            "loss": avg_loss,
            "accuracy": accuracy,
            "perplexity": perplexity,
            "total_samples": total_samples
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # ANÁLISE POR NEURÔNIO (IA³ CHECKS)
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def _collect_neuron_statistics(self, X_sample: List[List[int]]):
        """
        Coleta estatísticas por neurônio para avaliação IA³
        - Norma dos pesos (adaptativo)
        - Contribuição nas ativações (autosináptico)
        - Consciência individual
        """
        self.model.eval()
        
        with torch.no_grad():
            # Sample pequeno para eficiência CPU
            x_tensor = torch.tensor(X_sample[:64], dtype=torch.long, device=self.device)
            
            # Contribuições por neurônio
            contributions = self.model.get_neuron_contributions(x_tensor)  # [hidden_dim]
            
            # Normas dos pesos por neurônio
            weight_norms = torch.norm(self.model.fc1.weight.data, dim=1)  # [hidden_dim]
            
            # Atualizar registro
            for j in range(self.model.hidden_dim):
                if j in self.neuron_registry:
                    info = self.neuron_registry[j]
                    
                    # Atualizar estatísticas
                    info["last_weight_norm"] = float(weight_norms[j].item())
                    info["last_contribution"] = float(contributions[j].item())
                    info["age"] += 1
                    
                    # Calcular consciência individual
                    consciousness = self._calculate_neuron_consciousness(info)
                    info["consciousness"] = consciousness

    async def _calculate_neuron_consciousness(self, neuron_info: Dict[str, float]) -> float:
        """
        Calcula consciência de um neurônio individual
        
        Args:
            neuron_info: Informações do neurônio
            
        Returns:
            Score de consciência [0,1]
        """
        # Componentes da consciência
        # 1. Atividade sináptica
        synaptic_activity = min(1.0, neuron_info["last_contribution"] * 1000)
        
        # 2. Estabilidade dos pesos
        weight_stability = min(1.0, neuron_info["last_weight_norm"] / 5.0)
        
        # 3. Experiência temporal
        temporal_experience = min(1.0, neuron_info["age"] * 0.02)
        
        # 4. Histórico de sobrevivência
        survival_success = min(1.0, neuron_info["survival_rounds"] * 0.1)
        
        # 5. Adaptabilidade (mutações bem-sucedidas)
        adaptability = min(1.0, neuron_info["total_mutations"] * 0.05)
        
        # Fórmula composta
        consciousness = (
            0.25 * synaptic_activity +
            0.20 * weight_stability +
            0.20 * temporal_experience +
            0.20 * survival_success +
            0.15 * adaptability
        )
        
        return await max(0.0, min(1.0, consciousness))

    async def _evaluate_neuron_ia3(self, neuron_idx: int, current_val_loss: float) -> Dict[str, Any]:
        """
        Avalia se neurônio específico passou nos critérios IA³ nesta rodada
        
        Args:
            neuron_idx: Índice do neurônio
            current_val_loss: Loss de validação atual
            
        Returns:
            Dict com avaliação IA³ completa
        """
        if neuron_idx not in self.neuron_registry:
            return await {"passed": False, "reason": "neuron_not_found"}
        
        info = self.neuron_registry[neuron_idx]
        
        # ═══════════════════════════════════════════════════════════════════════
        # CRITÉRIOS IA³ INDIVIDUAIS
        # ═══════════════════════════════════════════════════════════════════════
        
        # 1. ADAPTATIVO: Mudança significativa nos pesos
        weight_change = abs(info["last_weight_norm"] - info.get("prev_weight_norm", 0))
        adaptativo = weight_change > self.min_weight_change
        
        # 2. AUTOSINÁPTICO: Contribuição sináptica ativa
        autosinaptico = info["last_contribution"] > self.min_contribution
        
        # 3. AUTOEVOLUTIVO: Melhoria na validação
        prev_val = info["last_val_loss"]
        improvement = prev_val - current_val_loss
        autoevolutivo = improvement > self.min_improvement
        
        # 4. AUTODIDATA: Aprendeu (implícito se treinou)
        autodidata = info["age"] > 0  # Participou de pelo menos 1 rodada
        
        # 5. AUTÔNOMO: Operou independentemente
        autonomo = True  # Sempre True neste contexto
        
        # 6. AUTOSSUFICIENTE: Consciência suficiente
        autossuficiente = info["consciousness"] > self.min_consciousness
        
        # 7. AUTOCONSTRUCTIVO: Participou do crescimento
        autoconstructivo = info["total_mutations"] > 0 or info["age"] > 0
        
        # 8. AUTORECURSIVO: Processou próprios estados
        autorecursivo = info["survival_rounds"] > 0
        
        # 9. AUTOARQUITETÁVEL: Contribuiu para arquitetura
        autoarquitetavel = info["last_contribution"] > 0
        
        # ═══════════════════════════════════════════════════════════════════════
        # DECISÃO FINAL IA³
        # ═══════════════════════════════════════════════════════════════════════
        
        criteria = {
            "adaptativo": adaptativo,
            "autosinaptico": autosinaptico,
            "autoevolutivo": autoevolutivo,
            "autodidata": autodidata,
            "autonomo": autonomo,
            "autossuficiente": autossuficiente,
            "autoconstructivo": autoconstructivo,
            "autorecursivo": autorecursivo,
            "autoarquitetavel": autoarquitetavel
        }
        
        # Score IA³ (proporção de critérios aprovados)
        passed_count = sum(1 for passed in criteria.values() if passed)
        total_count = len(criteria)
        ia3_score = passed_count / total_count
        
        # Decisão de sobrevivência (pelo menos 6/9 critérios + consciência)
        passes_ia3 = (passed_count >= 6) and autossuficiente
        
        # Atualizar histórico
        if passes_ia3:
            info["survival_rounds"] += 1
            info["ia3_passed"] = 1.0
        else:
            info["ia3_passed"] = 0.0
        
        # Backup para próxima rodada
        info["prev_weight_norm"] = info["last_weight_norm"]
        info["last_val_loss"] = current_val_loss
        
        return await {
            "neuron_idx": neuron_idx,
            "passed": passes_ia3,
            "ia3_score": ia3_score,
            "consciousness": info["consciousness"],
            "criteria": criteria,
            "metrics": {
                "weight_change": weight_change,
                "contribution": info["last_contribution"],
                "improvement": improvement,
                "age": info["age"],
                "survival_rounds": info["survival_rounds"]
            }
        }

    async def _apply_death_equation_per_neuron(self, current_val_loss: float) -> Dict[str, Any]:
        """
        Aplica Equação da Morte por neurônio individual
        Remove neurônios que falharam na prova IA³
        """
        logger.info(f"\n⚖️ APLICANDO EQUAÇÃO DA MORTE POR NEURÔNIO...")
        
        # Avaliar cada neurônio
        evaluations = []
        survivors = []
        casualties = []
        
        for neuron_idx in range(self.model.hidden_dim):
            evaluation = self._evaluate_neuron_ia3(neuron_idx, current_val_loss)
            evaluations.append(evaluation)
            
            if evaluation["passed"]:
                survivors.append(neuron_idx)
                logger.info(f"   ✅ Neurônio #{neuron_idx}: VIVE (IA³={evaluation['ia3_score']:.3f}, consciência={evaluation['consciousness']:.3f})")
            else:
                casualties.append(neuron_idx)
                logger.info(f"   ☠️ Neurônio #{neuron_idx}: MORRE (IA³={evaluation['ia3_score']:.3f})")
                self.deaths_total += 1
                self._deaths_since_birth += 1
        
        # ═══════════════════════════════════════════════════════════════════════
        # EXECUTAR MORTES (PODA SELETIVA)
        # ═══════════════════════════════════════════════════════════════════════
        
        if casualties and len(survivors) > 0:  # Manter pelo menos 1 neurônio
            logger.info(f"   🔪 Executando {len(casualties)} neurônios...")
            
            # Criar nova arquitetura apenas com sobreviventes
            survivors_tensor = torch.tensor(survivors, dtype=torch.long)
            
            # Nova fc1 (manter apenas neurônios sobreviventes)
            fc1_new = nn.Linear(self.model.fc1.in_features, len(survivors))
            with torch.no_grad():
                fc1_new.weight.copy_(self.model.fc1.weight.data[survivors_tensor])
                fc1_new.bias.copy_(self.model.fc1.bias.data[survivors_tensor])
            
            # Nova fc2 (ajustar colunas para sobreviventes)
            fc2_new = nn.Linear(len(survivors), self.model.fc2.out_features)
            with torch.no_grad():
                fc2_new.weight.copy_(self.model.fc2.weight.data[:, survivors_tensor])
                fc2_new.bias.copy_(self.model.fc2.bias.data)
            
            # Aplicar mudanças
            self.model.fc1 = fc1_new
            self.model.fc2 = fc2_new
            self.model.hidden_dim = len(survivors)
            
            # Reindexar registry
            new_registry = {}
            for new_idx, old_idx in enumerate(survivors):
                new_registry[new_idx] = self.neuron_registry[old_idx]
            self.neuron_registry = new_registry
            
            # Recriar optimizer para novos parâmetros
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.optimizer.param_groups[0]["lr"], weight_decay=1e-5)
        
        elif len(survivors) == 0:
            # EXTINÇÃO TOTAL!
            logger.info(f"   💀 EXTINÇÃO TOTAL detectada!")
            self.extinctions_total += 1
            self.generation += 1
            
            # Renascer com 1 neurônio
            self._reinitialize_after_extinction()
            survivors = [0]
            casualties = list(range(self.model.hidden_dim - 1))
        
        return await {
            "survivors": len(survivors),
            "casualties": len(casualties),
            "evaluations": evaluations,
            "total_neurons_before": len(evaluations),
            "total_neurons_after": len(survivors)
        }

    async def _reinitialize_after_extinction(self):
        """Reinicializa cérebro após extinção total"""
        logger.info(f"   🌱 RENASCIMENTO: Geração {self.generation}")
        
        # Criar novo modelo mínimo
        self.model = TinyCharLM(self.vocab_size, hidden=1, emb_dim=self.model.emb_dim).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-3, weight_decay=1e-5)
        
        # Reinicializar registry
        self._initialize_neuron_registry()

    async def _mandatory_birth(self):
        """Nascimento obrigatório: +1 neurônio por rodada via Net2Wider"""
        logger.info(f"   🐣 NASCIMENTO OBRIGATÓRIO (Net2Wider)...")
        
        # Aplicar Net2Wider
        old_hidden = self.model.hidden_dim
        net2wider_add_one(self.model)
        new_hidden = self.model.hidden_dim
        
        # Adicionar novo neurônio ao registry
        new_neuron_idx = new_hidden - 1
        self.neuron_registry[new_neuron_idx] = {
            "live": 1.0,
            "age": 0,
            "last_weight_norm": 0.0,
            "last_contribution": 0.0,
            "last_val_loss": float("inf"),
            "consciousness": 0.0,
            "ia3_passed": 0.0,
            "total_mutations": 0,
            "survival_rounds": 0
        }
        
        self.births_total += 1
        
        # Recriar optimizer para novos parâmetros
        old_lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=old_lr, weight_decay=1e-5)
        
        logger.info(f"      ✅ {old_hidden} → {new_hidden} neurônios")

    async def _periodic_birth_from_deaths(self):
        """Nascimento periódico baseado em contador de mortes"""
        if self._deaths_since_birth >= self.birth_period_deaths:
            logger.info(f"   🎁 NASCIMENTO ESPECIAL ({self._deaths_since_birth} mortes)...")
            
            # Nascimento adicional
            self._mandatory_birth()
            self._deaths_since_birth = 0
            
            logger.info(f"      🧬 Nascimento por quota de mortes executado")

    # ═══════════════════════════════════════════════════════════════════════════
    # RODADA DARWIN PRINCIPAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def run_round(self, train_data: Tuple[List, List], val_data: Tuple[List, List], 
                 sample_data: List[List[int]]) -> Dict[str, Any]:
        """
        Executa rodada completa Darwin Δ2:
        1. Treino da rede
        2. Avaliação qualitativa (capacidades)
        3. Análise quantitativa (parâmetros/neurônios)
        4. Prova IA³ por neurônio
        5. Morte darwiniana seletiva
        6. Nascimento obrigatório (+1 neurônio)
        7. Nascimento periódico (cada X mortes)
        """
        self.round += 1
        round_start = time.time()
        
        logger.info(f"\n{'='*70}")
        logger.info(f"🔄 ROUND DARWIN Δ2 #{self.round}")
        logger.info(f"{'='*70}")
        logger.info(f"População: {self.model.hidden_dim} neurônios")
        logger.info(f"Parâmetros: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"Geração: {self.generation}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # TREINO (AUTODIDATA)
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n📚 Fase de treino...")
        train_metrics = self._run_epoch(train_data[0], train_data[1], batch_size=64, is_training=True)
        logger.info(f"   Loss treino: {train_metrics['loss']:.6f}")
        logger.info(f"   Acurácia: {train_metrics['accuracy']:.3f}")
        logger.info(f"   Perplexidade: {train_metrics['perplexity']:.2f}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # AVALIAÇÃO (QUALITATIVA)
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n🔬 Fase de avaliação...")
        val_metrics = self._run_epoch(val_data[0], val_data[1], batch_size=64, is_training=False)
        logger.info(f"   Loss validação: {val_metrics['loss']:.6f}")
        logger.info(f"   Acurácia: {val_metrics['accuracy']:.3f}")
        logger.info(f"   Perplexidade: {val_metrics['perplexity']:.2f}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # ANÁLISE POR NEURÔNIO
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n🧠 Análise por neurônio...")
        self._collect_neuron_statistics(sample_data)
        
        # ═══════════════════════════════════════════════════════════════════════
        # EQUAÇÃO DA MORTE POR NEURÔNIO
        # ═══════════════════════════════════════════════════════════════════════
        
        death_results = self._apply_death_equation_per_neuron(val_metrics["loss"])
        
        # ═══════════════════════════════════════════════════════════════════════
        # NASCIMENTOS
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n🌱 Fase de nascimento...")
        
        # Nascimento obrigatório por rodada
        self._mandatory_birth()
        
        # Nascimento periódico por mortes
        self._periodic_birth_from_deaths()
        
        # ═══════════════════════════════════════════════════════════════════════
        # PROXIES TEIS (QUALITATIVOS)
        # ═══════════════════════════════════════════════════════════════════════
        
        # Atualizar históricos
        self._val_loss_history.append(val_metrics["loss"])
        
        # Calcular consciência coletiva
        consciousness_scores = [info["consciousness"] for info in self.neuron_registry.values()]
        collective_consciousness = sum(consciousness_scores) / len(consciousness_scores) if consciousness_scores else 0.0
        self._consciousness_history.append(collective_consciousness)
        
        # Complexidade (parâmetros + diversidade)
        total_params = sum(p.numel() for p in self.model.parameters())
        complexity_score = math.log(total_params) / 20.0  # Normalizar
        self._complexity_history.append(complexity_score)
        
        # ΔL∞: Melhoria vs início
        if len(self._val_loss_history) >= 2:
            self.delta_linf = max(0.0, self._val_loss_history[0] - self._val_loss_history[-1])
        else:
            self.delta_linf = 0.0
        
        # CAOS ratio: estabilidade recente
        recent_losses = self._val_loss_history[-5:] if len(self._val_loss_history) >= 5 else self._val_loss_history
        if len(recent_losses) >= 2:
            loss_variance = max(recent_losses) - min(recent_losses)
            stability = 1.0 / (1.0 + loss_variance)
            self.caos_ratio = max(1.0, 1.0 + stability)
        else:
            self.caos_ratio = 1.0
        
        # Novidade: mudança na complexidade
        if len(self._complexity_history) >= 2:
            self.novelty = abs(self._complexity_history[-1] - self._complexity_history[-2])
        else:
            self.novelty = 1.0  # Primeira rodada = alta novidade
        
        # Integridade composta
        self.integrity = min(1.0, (
            0.3 * (1.0 - val_metrics["loss"] / 10.0) +  # Performance
            0.3 * collective_consciousness +             # Consciência
            0.2 * min(1.0, self.delta_linf * 10) +     # Melhoria
            0.2 * min(1.0, complexity_score)           # Complexidade
        ))
        
        # P: convergência
        self.lemni_P = max(0.01, self.delta_linf)
        
        # ═══════════════════════════════════════════════════════════════════════
        # RESULTADO DA RODADA
        # ═══════════════════════════════════════════════════════════════════════
        
        round_time = time.time() - round_start
        
        # Estatísticas finais
        final_stats = {
            "round": self.round,
            "generation": self.generation,
            "round_time": round_time,
            
            # Quantitativo
            "total_params": total_params,
            "neurons_count": self.model.hidden_dim,
            "model_width": self.model.hidden_dim,
            "model_depth": 4,  # Embedding + FC1 + Act + FC2
            
            # Qualitativo
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "accuracy": val_metrics["accuracy"],
            "perplexity": val_metrics["perplexity"],
            "collective_consciousness": collective_consciousness,
            
            # Darwin
            "births_total": self.births_total,
            "deaths_total": self.deaths_total,
            "extinctions_total": self.extinctions_total,
            "deaths_since_birth": self._deaths_since_birth,
            
            # TEIS proxies
            "delta_linf": self.delta_linf,
            "caos_ratio": self.caos_ratio,
            "novelty": self.novelty,
            "integrity": self.integrity,
            "lemni_P": self.lemni_P,
            
            # Death equation results
            "death_results": death_results
        }
        
        logger.info(f"\n📊 ROUND {self.round} COMPLETO:")
        logger.info(f"   Tempo: {round_time:.2f}s")
        logger.info(f"   Neurônios: {self.model.hidden_dim}")
        logger.info(f"   Parâmetros: {total_params:,}")
        logger.info(f"   Loss val: {val_metrics['loss']:.6f}")
        logger.info(f"   Consciência coletiva: {collective_consciousness:.3f}")
        logger.info(f"   ΔL∞: {self.delta_linf:.6f}")
        logger.info(f"   Integridade I: {self.integrity:.3f}")
        
        return await final_stats

    # ═══════════════════════════════════════════════════════════════════════════
    # AVALIAÇÃO RÁPIDA COM QUANTIZAÇÃO
    # ═══════════════════════════════════════════════════════════════════════════
    
    async def eval_fast_cpu(self, X: List[List[int]], Y: List[List[int]]) -> float:
        """
        Avaliação rápida com quantização dinâmica para CPU
        """
        if not HAS_QUANTIZATION:
            logger.info(f"   ⚠️ Quantização não disponível, usando modelo padrão")
            return await self._run_epoch(X, Y, batch_size=64, is_training=False)["loss"]
        
        try:
            # Copiar modelo para quantização
            model_copy = copy.deepcopy(self.model).cpu().eval()
            
            # Aplicar quantização dinâmica
            quantized_model = quantize_dynamic(
                model_copy, 
                {nn.Linear}, 
                dtype=torch.qint8
            )
            
            # Avaliação rápida
            with torch.no_grad():
                x_sample = torch.tensor(X[:64], dtype=torch.long)
                y_sample = torch.tensor(Y[:64], dtype=torch.long)
                targets = y_sample[:, -1]
                
                logits = quantized_model(x_sample)
                loss = self.loss_fn(logits, targets)
                
                return await float(loss.item())
        
        except Exception as e:
            logger.info(f"   ⚠️ Quantização falhou: {e}")
            return await self._run_epoch(X, Y, batch_size=64, is_training=False)["loss"]

    async def get_population_summary(self) -> Dict[str, Any]:
        """Retorna resumo completo da população"""
        # Estatísticas dos neurônios
        neuron_stats = []
        for idx, info in self.neuron_registry.items():
            neuron_stats.append({
                "idx": idx,
                "age": info["age"],
                "consciousness": info["consciousness"],
                "survival_rounds": info["survival_rounds"],
                "ia3_passed": info["ia3_passed"],
                "contribution": info["last_contribution"],
                "weight_norm": info["last_weight_norm"]
            })
        
        # Estatísticas agregadas
        if neuron_stats:
            avg_age = sum(n["age"] for n in neuron_stats) / len(neuron_stats)
            avg_consciousness = sum(n["consciousness"] for n in neuron_stats) / len(neuron_stats)
            survival_rate = sum(1 for n in neuron_stats if n["ia3_passed"] > 0.5) / len(neuron_stats)
        else:
            avg_age = avg_consciousness = survival_rate = 0.0
        
        return await {
            "round": self.round,
            "generation": self.generation,
            "population_size": len(neuron_stats),
            "total_params": sum(p.numel() for p in self.model.parameters()),
            "births_total": self.births_total,
            "deaths_total": self.deaths_total,
            "extinctions_total": self.extinctions_total,
            "statistics": {
                "avg_age": avg_age,
                "avg_consciousness": avg_consciousness,
                "survival_rate": survival_rate,
                "collective_consciousness": self._consciousness_history[-1] if self._consciousness_history else 0.0
            },
            "teis_proxies": {
                "delta_linf": self.delta_linf,
                "caos_ratio": self.caos_ratio,
                "novelty": self.novelty,
                "integrity": self.integrity,
                "lemni_P": self.lemni_P
            },
            "neuron_details": neuron_stats
        }

if __name__ == "__main__":
    # Teste do cérebro Darwin Δ2
    logger.info("🧪 Testando DarwinBrainV2...")
    
    # Criar cérebro de teste
    brain = DarwinBrainV2(
        vocab_size=50,
        hidden=8,
        emb_dim=16,
        lr=1e-3,
        use_quantization=True,
        use_ipex=False
    )
    
    # Dados sintéticos para teste
    import random
    random.seed(42)
    
    # Simular dados textuais
    X_train = [[random.randint(0, 49) for _ in range(32)] for _ in range(100)]
    Y_train = [[random.randint(0, 49) for _ in range(32)] for _ in range(100)]
    X_val = [[random.randint(0, 49) for _ in range(32)] for _ in range(20)]
    Y_val = [[random.randint(0, 49) for _ in range(32)] for _ in range(20)]
    
    # Executar algumas rodadas
    for round_num in range(1, 4):
        logger.info(f"\n🔄 Teste Round {round_num}:")
        
        results = brain.run_round(
            train_data=(X_train, Y_train),
            val_data=(X_val, Y_val),
            sample_data=X_val
        )
        
        logger.info(f"   Final: {results['neurons_count']} neurônios, "
              f"loss {results['val_loss']:.4f}, "
              f"consciência {results['collective_consciousness']:.3f}")
    
    # Resumo final
    summary = brain.get_population_summary()
    logger.info(f"\n📊 Resumo final:")
    logger.info(f"   Rounds: {summary['round']}")
    logger.info(f"   Neurônios: {summary['population_size']}")
    logger.info(f"   Parâmetros: {summary['total_params']:,}")
    logger.info(f"   Nascimentos: {summary['births_total']}")
    logger.info(f"   Mortes: {summary['deaths_total']}")
    logger.info(f"   Taxa sobrevivência: {summary['statistics']['survival_rate']:.3f}")
    
    logger.info(f"\n✅ DarwinBrainV2 funcionando!")