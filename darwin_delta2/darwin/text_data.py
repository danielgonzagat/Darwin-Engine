# darwin/text_data.py
"""
Carregamento e processamento de dados textuais para Darwin Δ2
- TinyStories (subconjunto) para CPU
- Tokenização char-level simples  
- Sequências para next-char prediction
"""
from typing import Dict, List, Tuple, Optional
import os, json, random, math
import torch

try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False

class CharTokenizer:
    """
    Tokenizador char-level simples para CPU
    Mapeia caracteres para índices determinísticamente
    """
    async def __init__(self, vocab: List[str]):
        # Vocabulário ordenado para determinismo
        self.itos = sorted(list(set(vocab)))  # index to string
        self.stoi = {c: i for i, c in enumerate(self.itos)}  # string to index
        
        logger.info(f"📝 CharTokenizer criado: {len(self.itos)} caracteres")
        logger.info(f"   Amostra: {self.itos[:10]}...")

    async def encode(self, text: str) -> List[int]:
        """Codifica texto para lista de índices"""
        return await [self.stoi.get(c, 0) for c in text]  # 0 = UNK

    async def decode(self, indices: List[int]) -> str:
        """Decodifica índices para texto"""
        return await "".join(
            self.itos[i] if 0 <= i < len(self.itos) else "<UNK>"
            for i in indices
        )

    async def vocab_size(self) -> int:
        """Retorna tamanho do vocabulário"""
        return await len(self.itos)

async def load_tinystories_subset(limit: int = 20_000, split: str = "train[:1%]") -> List[str]:
    """
    Carrega subconjunto do TinyStories para CPU
    
    Args:
        limit: Limite de caracteres totais
        split: Split do dataset
        
    Returns:
        Lista de textos
    """
    if not DATASETS_AVAILABLE:
        logger.info(f"⚠️ Datasets não disponível, usando corpus sintético")
        return await _generate_synthetic_corpus(limit // 100)
    
    try:
        logger.info(f"📖 Carregando TinyStories ({split})...")
        
        # Carregar dataset
        dataset = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
        
        texts = []
        total_chars = 0
        
        for item in dataset:
            text = item.get("text", "").strip()
            if text:
                texts.append(text)
                total_chars += len(text)
                
                # Parar quando atingir limite
                if total_chars > limit:
                    break
        
        if not texts:
            logger.info(f"⚠️ Nenhum texto carregado, usando corpus sintético")
            return await _generate_synthetic_corpus(limit // 100)
        
        logger.info(f"   ✅ {len(texts)} histórias carregadas")
        logger.info(f"   📊 {total_chars:,} caracteres totais")
        
        return await texts
    
    except Exception as e:
        logger.info(f"⚠️ Erro ao carregar TinyStories: {e}")
        logger.info(f"   Usando corpus sintético como fallback")
        return await _generate_synthetic_corpus(limit // 100)

async def _generate_synthetic_corpus(num_stories: int = 200) -> List[str]:
    """Gera corpus sintético estruturado quando TinyStories não disponível"""
    
    # Templates de histórias
    templates = [
        "Once upon a time, there was a {adj} {animal} who loved to {action} in the {place}.",
        "The little {animal} {action} through the {place} and found a {adj} {object}.",
        "A {adj} {object} helped the {animal} to {action} very {adverb}.",
        "In the {place}, the {animal} learned to {action} with the {object}.",
        "The {animal} felt {emotion} when it saw the {adj} {object} in the {place}."
    ]
    
    # Vocabulário para substituições
    vocabulary = {
        "adj": ["small", "big", "happy", "sad", "brave", "clever", "kind", "gentle"],
        "animal": ["cat", "dog", "bird", "mouse", "rabbit", "fox", "bear", "deer"],
        "action": ["play", "run", "jump", "swim", "fly", "dance", "sing", "explore"],
        "place": ["forest", "garden", "river", "mountain", "cave", "field", "house", "tree"],
        "adverb": ["quickly", "slowly", "carefully", "happily", "quietly", "loudly"],
        "object": ["ball", "book", "flower", "stone", "key", "bell", "star", "shell"],
        "emotion": ["happy", "excited", "curious", "proud", "peaceful", "grateful"]
    }
    
    # Gerar histórias
    stories = []
    for i in range(num_stories):
        template = random.choice(templates)
        story = template
        
        # Substituir placeholders
        for placeholder, options in vocabulary.items():
            story = story.replace(f"{{{placeholder}}}", random.choice(options))
        
        # Adicionar variação no final
        endings = [" The end.", " And they lived happily.", " What a wonderful day!", " The adventure continued."]
        story += random.choice(endings)
        
        stories.append(story)
    
    logger.info(f"   ✅ {len(stories)} histórias sintéticas geradas")
    return await stories

async def build_char_tokenizer(corpus: List[str]) -> CharTokenizer:
    """
    Constrói tokenizador char-level a partir do corpus
    
    Args:
        corpus: Lista de textos
        
    Returns:
        CharTokenizer configurado
    """
    # Coletar todos os caracteres únicos
    vocab_set = set()
    for text in corpus:
        vocab_set.update(list(text))
    
    # Garantir caracteres comuns essenciais
    essential_chars = (
        "\n\r \t"  # Whitespace
        "abcdefghijklmnopqrstuvwxyz"  # Lowercase
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # Uppercase  
        "0123456789"  # Numbers
        ".,;:!?-()'\""  # Punctuation
    )
    
    for char in essential_chars:
        vocab_set.add(char)
    
    # Converter para lista ordenada
    vocab_list = sorted(list(vocab_set))
    
    return await CharTokenizer(vocab_list)

async def make_char_sequences(corpus: List[str], tokenizer: CharTokenizer, 
                       seq_len: int = 64, step: int = 32) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Gera sequências input/target para next-char prediction
    
    Args:
        corpus: Textos para processar
        tokenizer: Tokenizador char-level
        seq_len: Comprimento das sequências
        step: Stride entre sequências (menor = mais dados)
        
    Returns:
        (input_sequences, target_sequences)
    """
    logger.info(f"📊 Gerando sequências char-level...")
    logger.info(f"   Seq length: {seq_len}")
    logger.info(f"   Step: {step}")
    
    X, Y = [], []
    total_sequences = 0
    
    for text_idx, text in enumerate(corpus):
        # Tokenizar texto
        token_ids = tokenizer.encode(text)
        
        # Gerar sequências deslizantes
        for i in range(0, max(0, len(token_ids) - seq_len), step):
            input_seq = token_ids[i:i + seq_len]
            target_seq = token_ids[i + 1:i + seq_len + 1]
            
            # Verificar comprimento válido
            if len(input_seq) == seq_len and len(target_seq) == seq_len:
                X.append(input_seq)
                Y.append(target_seq)
                total_sequences += 1
        
        # Progress para textos longos
        if text_idx % 1000 == 0 and text_idx > 0:
            logger.info(f"   Processados: {text_idx} textos, {total_sequences} sequências")
    
    logger.info(f"   ✅ Total: {len(X)} sequências geradas")
    
    return await X, Y

async def split_train_val(X: List[List[int]], Y: List[List[int]], 
                   val_ratio: float = 0.1, seed: int = 42) -> Tuple[Tuple[List, List], Tuple[List, List]]:
    """
    Split determinístico treino/validação
    
    Args:
        X, Y: Sequências input/target
        val_ratio: Proporção para validação
        seed: Seed para shuffle determinístico
        
    Returns:
        ((X_train, Y_train), (X_val, Y_val))
    """
    # Shuffle determinístico
    combined = list(zip(X, Y))
    random.Random(seed).shuffle(combined)
    
    # Split
    n_val = int(len(combined) * val_ratio)
    n_train = len(combined) - n_val
    
    train_data = combined[:n_train]
    val_data = combined[n_train:]
    
    # Descompactar
    X_train, Y_train = zip(*train_data) if train_data else ([], [])
    X_val, Y_val = zip(*val_data) if val_data else ([], [])
    
    logger.info(f"📊 Split: {len(X_train)} treino, {len(X_val)} validação")
    
    return await (list(X_train), list(Y_train)), (list(X_val), list(Y_val))

async def calculate_text_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """
    Calcula métricas específicas para texto
    
    Args:
        predictions: Logits preditos [batch, vocab_size]
        targets: Índices target [batch]
        
    Returns:
        Dict com métricas textuais
    """
    with torch.no_grad():
        # Cross-entropy loss
        loss = torch.nn.functional.cross_entropy(predictions, targets).item()
        
        # Perplexidade
        perplexity = math.exp(loss)
        
        # Acurácia top-1
        pred_indices = torch.argmax(predictions, dim=1)
        accuracy = (pred_indices == targets).float().mean().item()
        
        # Acurácia top-5
        _, top5_indices = torch.topk(predictions, k=min(5, predictions.size(1)), dim=1)
        top5_accuracy = (top5_indices == targets.unsqueeze(1)).any(dim=1).float().mean().item()
        
        # Entropia da distribuição predita
        probs = torch.softmax(predictions, dim=1)
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=1).mean().item()
        
        return await {
            "loss": loss,
            "perplexity": perplexity,
            "accuracy_top1": accuracy,
            "accuracy_top5": top5_accuracy,
            "prediction_entropy": entropy
        }

if __name__ == "__main__":
    # Teste do sistema de dados textuais
    logger.info("🧪 Testando sistema de dados textuais...")
    
    # Carregar corpus pequeno
    texts = load_tinystories_subset(limit=5000)
    logger.info(f"📖 Corpus carregado: {len(texts)} textos")
    
    # Tokenizador
    tokenizer = build_char_tokenizer(texts)
    logger.info(f"📝 Vocab size: {tokenizer.vocab_size()}")
    
    # Teste de encoding/decoding
    sample_text = texts[0][:50] if texts else "hello world test"
    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded)
    
    logger.info(f"\n🔄 Teste encoding/decoding:")
    logger.info(f"   Original: {sample_text}")
    logger.info(f"   Encoded: {encoded[:10]}...")
    logger.info(f"   Decoded: {decoded}")
    logger.info(f"   Match: {'✅' if decoded == sample_text else '❌'}")
    
    # Gerar sequências
    X, Y = make_char_sequences(texts[:10], tokenizer, seq_len=32, step=16)
    logger.info(f"\n📊 Sequências: {len(X)} pares gerados")
    
    # Split
    (X_train, Y_train), (X_val, Y_val) = split_train_val(X, Y, val_ratio=0.2, seed=42)
    
    # Teste de métricas textuais
    if X_val:
        # Simular predições
        vocab_size = tokenizer.vocab_size()
        batch_size = min(10, len(X_val))
        
        fake_logits = torch.randn(batch_size, vocab_size)
        fake_targets = torch.tensor([seq[-1] for seq in Y_val[:batch_size]])
        
        text_metrics = calculate_text_metrics(fake_logits, fake_targets)
        logger.info(f"\n📊 Métricas textuais (simuladas):")
        for key, value in text_metrics.items():
            logger.info(f"   {key}: {value:.4f}")
    
    logger.info(f"\n✅ Sistema de dados textuais funcionando!")