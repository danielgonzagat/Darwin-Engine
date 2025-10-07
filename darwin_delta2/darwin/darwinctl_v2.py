#!/usr/bin/env python3
# darwin/darwinctl_v2.py
"""
Darwin Δ2 - Controlador principal com evolução quantitativa e qualitativa
- Nascimento +1 neurônio por rodada
- Morte darwiniana por não-evolução (por neurônio)
- Métricas auditáveis Prometheus
- WORM log criptográfico
- TinyStories real + fallback sintético
"""
import argparse, os, json, time, random, math
from typing import Any, Dict
import torch

# Imports locais
import sys
sys.path.append(os.path.dirname(__file__))

from metrics import (ensure_metrics_server, update_quantitative_metrics, update_qualitative_metrics,
                    update_darwin_core_metrics, update_teis_proxies, update_ia3_population_metrics,
                    increment_birth, increment_death, increment_extinction)
from worm import WormLogger
from text_data import load_tinystories_subset, build_char_tokenizer, make_char_sequences, split_train_val, calculate_text_metrics
from core.brain_v2 import DarwinBrainV2

async def seed_everything(seed: int):
    """Setup determinístico completo"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

async def main():
    """CLI principal Darwin Δ2"""
    parser = argparse.ArgumentParser(
        description="🧬 Darwin Δ2 - Evolução Quantitativa e Qualitativa em CPU",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Configuração de execução
    parser.add_argument("--rounds", type=int, default=30, 
                       help="Número de rounds Darwin")
    parser.add_argument("--seq-len", type=int, default=64,
                       help="Comprimento das sequências")
    parser.add_argument("--birth-period-deaths", type=int, default=10,
                       help="Nascimentos especiais a cada X mortes")
    parser.add_argument("--lr", type=float, default=3e-3,
                       help="Learning rate")
    parser.add_argument("--seed", type=int, default=42,
                       help="Seed para reprodutibilidade")
    
    # Configuração de observabilidade
    parser.add_argument("--metrics-port", type=int, default=9091,
                       help="Porta servidor Prometheus")
    parser.add_argument("--worm", type=str, default="./worm.log",
                       help="Caminho WORM log")
    parser.add_argument("--device", type=str, default="cpu",
                       help="Device PyTorch")
    
    # Configuração de dados
    parser.add_argument("--data-limit", type=int, default=20000,
                       help="Limite de caracteres TinyStories")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Batch size para treino")
    
    # Configuração de modelo
    parser.add_argument("--hidden-dim", type=int, default=32,
                       help="Dimensão hidden inicial")
    parser.add_argument("--emb-dim", type=int, default=32,
                       help="Dimensão embedding")
    
    # Otimizações CPU
    parser.add_argument("--use-quantization", action="store_true",
                       help="Usar quantização dinâmica")
    parser.add_argument("--use-ipex", action="store_true",
                       help="Usar Intel IPEX")
    parser.add_argument("--cpu-threads", type=int, default=8,
                       help="Threads CPU")
    
    args = parser.parse_args()
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SETUP INICIAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n{'='*80}")
    logger.info(f"🧬 DARWIN Δ2 - EVOLUÇÃO QUANTITATIVA E QUALITATIVA")
    logger.info(f"{'='*80}")
    logger.info(f"Configuração:")
    logger.info(f"   Rounds: {args.rounds}")
    logger.info(f"   Seq length: {args.seq_len}")
    logger.info(f"   Hidden dim inicial: {args.hidden_dim}")
    logger.info(f"   Learning rate: {args.lr}")
    logger.info(f"   Seed: {args.seed}")
    logger.info(f"   Quantização: {args.use_quantization}")
    logger.info(f"   IPEX: {args.use_ipex}")
    
    # Configurar CPU
    torch.set_num_threads(args.cpu_threads)
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    
    # Setup determinístico
    seed_everything(args.seed)
    
    # Inicializar observabilidade
    ensure_metrics_server(args.metrics_port)
    worm = WormLogger(args.worm)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # DADOS TEXTUAIS
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n📖 Carregando dados textuais...")
    
    # Carregar TinyStories ou fallback
    texts = load_tinystories_subset(limit=args.data_limit)
    
    # Tokenizador char-level
    tokenizer = build_char_tokenizer(texts)
    vocab_size = tokenizer.vocab_size()
    
    logger.info(f"   Vocabulário: {vocab_size} caracteres")
    
    # Gerar sequências
    X, Y = make_char_sequences(texts, tokenizer, seq_len=args.seq_len, step=args.seq_len//2)
    
    # Split treino/validação
    (X_train, Y_train), (X_val, Y_val) = split_train_val(X, Y, val_ratio=0.2, seed=args.seed)
    
    # Sample para análise de neurônios
    X_sample = X_val[:100] if len(X_val) >= 100 else X_val
    
    logger.info(f"   Treino: {len(X_train)} sequências")
    logger.info(f"   Validação: {len(X_val)} sequências")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CÉREBRO DARWIN Δ2
    # ═══════════════════════════════════════════════════════════════════════════
    
    logger.info(f"\n🧠 Inicializando cérebro Darwin Δ2...")
    
    brain = DarwinBrainV2(
        vocab_size=vocab_size,
        hidden=args.hidden_dim,
        emb_dim=args.emb_dim,
        lr=args.lr,
        device=args.device,
        birth_period_deaths=args.birth_period_deaths,
        use_quantization=args.use_quantization,
        use_ipex=args.use_ipex
    )
    
    # Log inicial no WORM
    worm.append({
        "event": "darwin_delta2_genesis",
        "config": vars(args),
        "vocab_size": vocab_size,
        "initial_params": sum(p.numel() for p in brain.model.parameters()),
        "texts_loaded": len(texts),
        "sequences_generated": len(X)
    })
    
    # ═══════════════════════════════════════════════════════════════════════════
    # LOOP PRINCIPAL DARWIN Δ2
    # ═══════════════════════════════════════════════════════════════════════════
    
    session_start = time.time()
    all_results = []
    
    try:
        for round_num in range(1, args.rounds + 1):
            # Executar round completo
            round_results = brain.run_round(
                train_data=(X_train, Y_train),
                val_data=(X_val, Y_val), 
                sample_data=X_sample
            )
            
            all_results.append(round_results)
            
            # ═══════════════════════════════════════════════════════════════════
            # ATUALIZAR MÉTRICAS PROMETHEUS
            # ═══════════════════════════════════════════════════════════════════
            
            # Quantitativas
            update_quantitative_metrics(
                params=round_results["total_params"],
                neurons=round_results["neurons_count"],
                width=round_results["model_width"],
                depth=round_results["model_depth"]
            )
            
            # Qualitativas
            update_qualitative_metrics(
                loss_train=round_results["train_loss"],
                loss_val=round_results["val_loss"],
                perplexity=round_results["perplexity"],
                accuracy=round_results["accuracy"]
            )
            
            # TEIS proxies
            update_teis_proxies(
                I=round_results["integrity"],
                delta_linf=round_results["delta_linf"],
                caos_ratio=round_results["caos_ratio"],
                novelty=round_results["novelty"],
                P=round_results["lemni_P"]
            )
            
            # IA³ população
            death_results = round_results["death_results"]
            evaluations = death_results["evaluations"]
            
            if evaluations:
                ia3_scores = [e["ia3_score"] for e in evaluations]
                consciousness_scores = [e["consciousness"] for e in evaluations]
                adaptativo_count = sum(1 for e in evaluations if e["criteria"]["adaptativo"])
                autoevolutivo_count = sum(1 for e in evaluations if e["criteria"]["autoevolutivo"])
                autosinaptico_count = sum(1 for e in evaluations if e["criteria"]["autosinaptico"])
                
                update_ia3_population_metrics(
                    ia3_scores=ia3_scores,
                    consciousness_scores=consciousness_scores,
                    adaptativo_count=adaptativo_count,
                    autoevolutivo_count=autoevolutivo_count,
                    autosinaptico_count=autosinaptico_count,
                    total_neurons=len(evaluations)
                )
            
            # Contadores de eventos
            if round_num == 1 or round_results["births_total"] > all_results[-2]["births_total"] if len(all_results) > 1 else False:
                increment_birth()
            
            if round_num > 1 and round_results["deaths_total"] > all_results[-2]["deaths_total"]:
                increment_death()
            
            if round_num > 1 and round_results["extinctions_total"] > all_results[-2]["extinctions_total"]:
                increment_extinction()
            
            # ═══════════════════════════════════════════════════════════════════
            # WORM LOG
            # ═══════════════════════════════════════════════════════════════════
            
            worm.append({
                "event": "round_completed",
                "round": round_num,
                "results": round_results
            })
            
            # Pausa para observabilidade
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        logger.info(f"\n🛑 Rounds interrompidos no round {round_num}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RELATÓRIO FINAL
    # ═══════════════════════════════════════════════════════════════════════════
    
    session_time = time.time() - session_start
    final_summary = brain.get_population_summary()
    
    logger.info(f"\n{'='*80}")
    logger.info(f"🏁 DARWIN Δ2 FINALIZADO")
    logger.info(f"{'='*80}")
    logger.info(f"Tempo total: {session_time:.2f}s")
    logger.info(f"Rounds executados: {round_num}")
    logger.info(f"Vocabulário: {vocab_size} caracteres")
    logger.info(f"População final: {final_summary['population_size']} neurônios")
    logger.info(f"Parâmetros finais: {final_summary['total_params']:,}")
    logger.info(f"Total nascimentos: {final_summary['births_total']}")
    logger.info(f"Total mortes: {final_summary['deaths_total']}")
    logger.info(f"Extinções: {final_summary['extinctions_total']}")
    logger.info(f"Consciência coletiva: {final_summary['statistics']['collective_consciousness']:.3f}")
    logger.info(f"Taxa sobrevivência: {final_summary['statistics']['survival_rate']:.3f}")
    
    # TEIS finais
    teis = final_summary['teis_proxies']
    logger.info(f"\n📈 TEIS Proxies Finais:")
    logger.info(f"   ΔL∞: {teis['delta_linf']:.6f}")
    logger.info(f"   CAOS ratio: {teis['caos_ratio']:.3f}")
    logger.info(f"   Integridade I: {teis['integrity']:.3f}")
    logger.info(f"   Novidade: {teis['novelty']:.6f}")
    logger.info(f"   P: {teis['lemni_P']:.6f}")
    
    # Avaliação rápida quantizada
    if args.use_quantization:
        logger.info(f"\n⚡ Avaliação rápida (quantizada)...")
        fast_loss = brain.eval_fast_cpu(X_val, Y_val)
        logger.info(f"   Loss quantizada: {fast_loss:.6f}")
    
    # WORM final
    worm.append({
        "event": "session_completed",
        "total_rounds": round_num,
        "session_time": session_time,
        "final_summary": final_summary,
        "config": vars(args)
    })
    
    # Verificar integridade WORM
    is_valid, msg, count = worm.verify_integrity()
    logger.info(f"\n📜 WORM: {count} eventos, integridade {'✅' if is_valid else '❌'}")
    if not is_valid:
        logger.info(f"   ⚠️ {msg}")
    
    # Instruções finais
    logger.info(f"\n🔗 Observabilidade:")
    logger.info(f"   Métricas: http://localhost:{args.metrics_port}/metrics")
    logger.info(f"   WORM log: {args.worm}")
    logger.info(f"   Procure por: darwin_*")
    
    logger.info(f"\n✅ Darwin Δ2 executado com sucesso!")
    
    # Retornar código de saída baseado no sucesso
    if final_summary['statistics']['survival_rate'] > 0.1:  # Pelo menos 10% sobrevivência
        return await 0
    else:
        logger.info(f"⚠️ Taxa de sobrevivência baixa: {final_summary['statistics']['survival_rate']:.3f}")
        return await 1

if __name__ == "__main__":
    import sys
    sys.exit(main())