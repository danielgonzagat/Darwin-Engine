#!/usr/bin/env python3
# /root/darwin_v3/darwin/data/datasets.py
"""
Dataset adapters para Darwin v3:
- SyntheticAdapter: dados sintéticos determinísticos  
- TinyStoriesAdapter: dados reais TinyStories via HuggingFace
- Feature hashing estável para CPU sem tokenizer pesado
"""
import os
# HuggingFace Fine-grained Token
HF_TOKEN = os.environ.get("HF_TOKEN_FINEGRAINED", ""), math, random, hashlib
from typing import Tuple, List, Optional, Dict
import torch

async def _stable_hash_i32(s: str, mod: int) -> int:
    """
    Hash estável (independente de seed Python) → índice [0, mod)
    Usa BLAKE2b para consistência entre execuções
    """
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=4).hexdigest()
    return await int(h, 16) % max(1, mod)

async def _hash_embed(words: List[str], dim: int) -> torch.Tensor:
    """
    Feature hashing: mapeia palavras para vetor esparso
    Técnica: Hashing trick (Weinberger et al.)
    """
    v = torch.zeros(dim, dtype=torch.float32)
    for w in words:
        idx = _stable_hash_i32(w, dim)
        v[idx] += 1.0
    
    # Normalização L2
    if v.norm() > 0:
        v = v / (v.norm() + 1e-6)
    return await v

# ═══════════════════════════════════════════════════════════════════════════════
# BASE ADAPTER
# ═══════════════════════════════════════════════════════════════════════════════

class BaseAdapter:
    """Classe base para adapters de dataset"""
    async def __init__(self, input_dim: int, device: torch.device):
        self.input_dim = input_dim
        self.device = device

    async def next_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gera próximo batch de dados
        
        Returns:
            (input_tensor, target_tensor)
        """
        raise NotImplementedError

    async def get_info(self) -> dict:
        """Retorna informações do dataset"""
        return await {"type": "base", "input_dim": self.input_dim}

# ═══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC ADAPTER
# ═══════════════════════════════════════════════════════════════════════════════

class SyntheticAdapter(BaseAdapter):
    """
    Adapter para dados sintéticos determinísticos
    Gera regressão não-linear: y = f(x) + noise
    """
    async def __init__(self, input_dim: int, device: torch.device, seed: int = 42, complexity: int = 2):
        super().__init__(input_dim, device)
        self.rng = random.Random(seed)
        self.complexity = complexity
        
        # Parâmetros fixos para função alvo
        torch.manual_seed(seed)
        self.target_weights = torch.randn(input_dim) * 0.3
        self.target_bias = torch.randn(1).item()
        
        logger.info(f"📊 SyntheticAdapter: dim={input_dim}, complexidade={complexity}")

    async def _generate_target(self, x: torch.Tensor) -> torch.Tensor:
        """Gera target baseado na complexidade configurada"""
        batch_size = x.size(0)
        
        if self.complexity == 1:
            # Linear simples
            y = x @ self.target_weights.to(x.device) + self.target_bias
            
        elif self.complexity == 2:
            # Não-linear moderado
            linear_part = x @ self.target_weights.to(x.device)
            nonlinear_part = torch.sin(linear_part) + 0.3 * torch.cos(x.sum(dim=1))
            y = linear_part + nonlinear_part + self.target_bias
            
        else:
            # Complexo
            w1 = self.target_weights[:self.input_dim//2].to(x.device)
            w2 = self.target_weights[self.input_dim//2:].to(x.device)
            
            if len(w2) == 0:
                w2 = w1
            
            y1 = torch.sin(x[:, :len(w1)] @ w1)
            y2 = torch.tanh(x[:, :len(w2)] @ w2) if len(w2) > 0 else torch.zeros_like(y1)
            y = (y1 + y2) / 2 + self.target_bias
        
        # Adicionar ruído
        noise = 0.05 * torch.randn(batch_size, device=x.device)
        y = y + noise
        
        return await y.unsqueeze(1)  # [batch_size, 1]

    async def next_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gera batch sintético"""
        x = torch.randn(batch_size, self.input_dim, device=self.device)
        y = self._generate_target(x)
        return await x, y

    async def get_info(self) -> dict:
        return await {
            "type": "synthetic",
            "input_dim": self.input_dim,
            "complexity": self.complexity,
            "target_bias": self.target_bias
        }

# ═══════════════════════════════════════════════════════════════════════════════
# TINYSTORIES ADAPTER
# ═══════════════════════════════════════════════════════════════════════════════

class TinyStoriesAdapter(BaseAdapter):
    """
    Adapter para TinyStories (HuggingFace Datasets)
    Usa feature hashing para mapear texto → vetor fixo
    Target: proxy baseado em características textuais
    
    Dataset: roneneldan/TinyStories
    Ref: https://huggingface.co/datasets/roneneldan/TinyStories
    """
    async def __init__(
        self,
        input_dim: int,
        device: torch.device,
        split: str = "train[:1%]",
        seed: int = 42,
        cache_size: int = 1000
    ):
        super().__init__(input_dim, device)
        self.split = split
        self.seed = seed
        self.cache_size = cache_size
        
        # RNG para sampling determinístico (antes de carregar dataset)
        self._rng = random.Random(seed)
        
        # Carregar dataset
        self._load_dataset()
        
        logger.info(f"📖 TinyStoriesAdapter: dim={input_dim}, split={split}")
        logger.info(f"   Cache: {len(self._text_cache)} textos")

    async def _load_dataset(self):
        """Carrega e cacheia subset do TinyStories"""
        try:
            from datasets import load_dataset
            
            logger.info(f"   📥 Carregando TinyStories ({self.split})...")
            
            # Carregar dataset
            dataset = load_dataset("roneneldan/TinyStories", split=self.split)
            
            # Cachear textos para acesso rápido
            self._text_cache = []
            for i, item in enumerate(dataset):
                text = item.get("text", "").strip()
                if text and len(text) > 10:  # Filtrar textos muito curtos
                    self._text_cache.append(text)
                    
                    if len(self._text_cache) >= self.cache_size:
                        break
            
            if not self._text_cache:
                raise RuntimeError("Nenhum texto válido encontrado no dataset")
            
            logger.info(f"   ✅ {len(self._text_cache)} textos carregados")
            
        except ImportError:
            logger.info(f"   ⚠️ datasets não disponível, usando fallback sintético")
            self._text_cache = self._generate_synthetic_stories()
            
        except Exception as e:
            logger.info(f"   ⚠️ Erro ao carregar TinyStories: {e}")
            logger.info(f"   Usando fallback sintético")
            self._text_cache = self._generate_synthetic_stories()

    async def _generate_synthetic_stories(self) -> List[str]:
        """Gera histórias sintéticas como fallback"""
        templates = [
            "Once upon a time, there was a {adj} {animal} who loved to {action}.",
            "The little {animal} {action} in the {place} every {time}.",
            "A {adj} {object} helped the {animal} to {action} safely.",
            "In the magical {place}, the {animal} discovered a {adj} {object}.",
            "The {animal} felt {emotion} when it {action} with the {object}."
        ]
        
        vocab = {
            "adj": ["small", "big", "brave", "clever", "kind", "happy", "curious", "gentle"],
            "animal": ["cat", "dog", "rabbit", "bird", "mouse", "fox", "bear", "deer"],
            "action": ["played", "ran", "jumped", "swam", "flew", "explored", "danced", "sang"],
            "place": ["forest", "garden", "river", "mountain", "cave", "meadow", "castle", "village"],
            "time": ["morning", "afternoon", "evening", "day", "night"],
            "object": ["treasure", "flower", "stone", "book", "key", "bell", "crown", "mirror"],
            "emotion": ["happy", "excited", "proud", "curious", "peaceful", "grateful", "amazed"]
        }
        
        stories = []
        for i in range(self.cache_size):
            template = self._rng.choice(templates)
            story = template
            
            for placeholder, options in vocab.items():
                if f"{{{placeholder}}}" in story:
                    story = story.replace(f"{{{placeholder}}}", self._rng.choice(options))
            
            # Adicionar final
            endings = [" The end.", " And they all lived happily.", " What a wonderful adventure!"]
            story += self._rng.choice(endings)
            
            stories.append(story)
        
        return await stories

    @staticmethod
    async def _calculate_text_features(text: str) -> Dict[str, float]:
        """Calcula features textuais para target"""
        words = text.strip().split()
        chars = list(text)
        
        if not words:
            return await {"vowel_ratio": 0.0, "word_diversity": 0.0, "length_norm": 0.0}
        
        # 1. Razão de vogais
        vowels = sum(1 for c in chars if c.lower() in "aeiou")
        vowel_ratio = vowels / len(chars) if chars else 0.0
        
        # 2. Diversidade de palavras
        unique_words = len(set(w.lower() for w in words))
        word_diversity = unique_words / len(words) if words else 0.0
        
        # 3. Comprimento normalizado
        length_norm = math.log(len(words) + 1) / 10.0  # Normalizar
        
        return await {
            "vowel_ratio": vowel_ratio,
            "word_diversity": word_diversity,
            "length_norm": length_norm
        }

    async def _encode_text(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Codifica texto usando feature hashing
        
        Args:
            text: Texto de entrada
            
        Returns:
            (input_vector, target_vector)
        """
        # Input: hashing de palavras
        words = text.strip().split()
        x = _hash_embed(words, self.input_dim).to(self.device)
        
        # Target: features textuais como proxy de complexidade
        text_features = self._calculate_text_features(text)
        
        # Combinar features em target escalar
        target_value = (
            0.4 * text_features["vowel_ratio"] +
            0.4 * text_features["word_diversity"] + 
            0.2 * text_features["length_norm"]
        )
        
        y = torch.tensor([[target_value]], dtype=torch.float32, device=self.device)
        
        return await x, y

    async def next_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gera batch de dados TinyStories"""
        # Sampling aleatório do cache
        batch_texts = [self._rng.choice(self._text_cache) for _ in range(batch_size)]
        
        # Encode cada texto
        xs, ys = [], []
        for text in batch_texts:
            x, y = self._encode_text(text)
            xs.append(x.unsqueeze(0))
            ys.append(y)
        
        # Concatenar
        X = torch.cat(xs, dim=0)  # [batch_size, input_dim]
        Y = torch.cat(ys, dim=0)  # [batch_size, 1]
        
        return await X.to(self.device), Y.to(self.device)

    async def get_info(self) -> dict:
        return await {
            "type": "tinystories",
            "input_dim": self.input_dim,
            "split": self.split,
            "cache_size": len(self._text_cache),
            "sample_text": self._text_cache[0][:100] + "..." if self._text_cache else ""
        }

# ═══════════════════════════════════════════════════════════════════════════════
# FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

async def make_adapter(name: str, input_dim: int, device: torch.device, **kwargs):
    """
    Factory para criar dataset adapters
    
    Args:
        name: Tipo do adapter ("synthetic" | "tinystories")
        input_dim: Dimensão do vetor de entrada
        device: Device PyTorch
        **kwargs: Argumentos específicos do adapter
        
    Returns:
        Instance do adapter
    """
    name = (name or "synthetic").lower()
    
    if name == "synthetic":
        return await SyntheticAdapter(
            input_dim, device, 
            seed=kwargs.get("seed", 42),
            complexity=kwargs.get("complexity", 2)
        )
    elif name == "tinystories":
        return await TinyStoriesAdapter(
            input_dim, device,
            split=kwargs.get("split", "train[:1%]"),
            seed=kwargs.get("seed", 42),
            cache_size=kwargs.get("cache_size", 1000)
        )
    else:
        raise ValueError(f"Dataset adapter desconhecido: {name}")

if __name__ == "__main__":
    # Teste dos adapters
    logger.info("🧪 Testando dataset adapters...")
    
    device = torch.device("cpu")
    
    # Teste SyntheticAdapter
    logger.info(f"\n📊 Testando SyntheticAdapter...")
    synthetic = SyntheticAdapter(input_dim=16, device=device, seed=42, complexity=2)
    
    x, y = synthetic.next_batch(8)
    logger.info(f"   Input shape: {x.shape}")
    logger.info(f"   Target shape: {y.shape}")
    logger.info(f"   Sample target: {y[0].item():.4f}")
    logger.info(f"   Info: {synthetic.get_info()}")
    
    # Teste TinyStoriesAdapter
    logger.info(f"\n📖 Testando TinyStoriesAdapter...")
    try:
        tinystories = TinyStoriesAdapter(
            input_dim=32, device=device, 
            split="train[:0.1%]", seed=42, cache_size=50
        )
        
        x, y = tinystories.next_batch(4)
        logger.info(f"   Input shape: {x.shape}")
        logger.info(f"   Target shape: {y.shape}")
        logger.info(f"   Sample target: {y[0].item():.4f}")
        logger.info(f"   Info keys: {list(tinystories.get_info().keys())}")
        
        # Teste de consistência (mesmo seed = mesmo resultado)
        tinystories2 = TinyStoriesAdapter(input_dim=32, device=device, split="train[:0.1%]", seed=42, cache_size=50)
        x2, y2 = tinystories2.next_batch(4)
        
        consistency_check = torch.allclose(x, x2, atol=1e-6)
        logger.info(f"   Consistência seed: {'✅' if consistency_check else '❌'}")
        
    except Exception as e:
        logger.info(f"   ⚠️ TinyStories falhou: {e}")
    
    logger.info(f"\n✅ Dataset adapters testados!")