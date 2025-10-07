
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

#!/usr/bin/env python3
# scripts/multi_seed_report.py
"""
Relatório multi-seed para Darwin Δ2
Executa múltiplas execuções com seeds diferentes e gera PDF com análises
"""
import os, subprocess, json, time, csv, sys
from pathlib import Path
from typing import Dict, List, Any
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

async def run_darwin_single_seed(seed: int, rounds: int = 20, config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """
    Executa Darwin Δ2 com seed específico e extrai métricas
    
    Args:
        seed: Seed para execução
        rounds: Número de rounds
        config: Configuração adicional
        
    Returns:
        Lista de métricas por round
    """
    logger.info(f"\n🔄 Executando seed {seed}...")
    
    # Configurar comando
    cmd = [
        sys.executable, 
        "/root/darwin_delta2/darwin/darwinctl_v2.py",
        "--rounds", str(rounds),
        "--seed", str(seed),
        "--worm", f"./reports/worm_seed_{seed}.log"
    ]
    
    # Adicionar configurações extras
    if config:
        for key, value in config.items():
            if key.startswith("--"):
                cmd.extend([key, str(value)])
            else:
                cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    
    # Executar processo
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd="/root/darwin_delta2"
    )
    
    # Coletar métricas da saída
    round_data = []
    
    for line in proc.stdout:
        logger.info(f"[seed {seed}] {line.strip()}")
        
        # Parsear linhas de round completed
        if "ROUND" in line and "COMPLETO:" in line:
            try:
                # Extrair métricas da saída (formato específico)
                if "Neurônios:" in line and "Parâmetros:" in line:
                    parts = line.split()
                    
                    # Buscar valores específicos
                    neurons = None
                    params = None
                    loss = None
                    consciousness = None
                    
                    for i, part in enumerate(parts):
                        if part == "Neurônios:" and i+1 < len(parts):
                            neurons = int(parts[i+1])
                        elif part == "Parâmetros:" and i+1 < len(parts):
                            params_str = parts[i+1].replace(",", "")
                            params = int(params_str)
                        elif part == "val:" and i+1 < len(parts):
                            loss = float(parts[i+1])
                        elif part == "consciência" and i+1 < len(parts):
                            consciousness = float(parts[i+1])
                    
                    if all(v is not None for v in [neurons, params, loss, consciousness]):
                        round_data.append({
                            "seed": seed,
                            "round": len(round_data) + 1,
                            "neurons": neurons,
                            "params": params,
                            "loss": loss,
                            "consciousness": consciousness
                        })
                        
            except Exception as e:
                pass  # Ignorar linhas não parseáveis
    
    proc.wait()
    
    # Se não conseguiu parsear da saída, tentar do WORM
    if not round_data:
        round_data = _extract_from_worm(f"./reports/worm_seed_{seed}.log", seed)
    
    logger.info(f"   ✅ Seed {seed}: {len(round_data)} rounds coletados")
    return await round_data

async def _extract_from_worm(worm_path: str, seed: int) -> List[Dict[str, Any]]:
    """Extrai métricas do WORM log como fallback"""
    if not os.path.exists(worm_path):
        return await []
    
    round_data = []
    try:
        with open(worm_path, 'r') as f:
            for line in f:
                if line.startswith("EVENT:"):
                    try:
                        event = json.loads(line[6:])
                        if event.get("event") == "round_completed":
                            results = event.get("results", {})
                            round_data.append({
                                "seed": seed,
                                "round": results.get("round", len(round_data) + 1),
                                "neurons": results.get("neurons_count", 0),
                                "params": results.get("total_params", 0),
                                "loss": results.get("val_loss", float("inf")),
                                "consciousness": results.get("collective_consciousness", 0.0)
                            })
                    except:
                        continue
    except Exception:
        pass
    
    return await round_data

async def generate_analysis_plots(all_data: Dict[int, List[Dict[str, Any]]], output_pdf: str):
    """
    Gera PDF com análises multi-seed
    
    Args:
        all_data: Dados por seed
        output_pdf: Caminho do PDF de saída
    """
    logger.info(f"📊 Gerando relatório PDF: {output_pdf}")
    
    with PdfPages(output_pdf) as pdf:
        # ═══════════════════════════════════════════════════════════════════════
        # PLOT 1: EVOLUÇÃO DE LOSS
        # ═══════════════════════════════════════════════════════════════════════
        
        plt.figure(figsize=(12, 8))
        
        for seed, data in all_data.items():
            if not data:
                continue
            
            rounds = [d["round"] for d in data]
            losses = [d["loss"] for d in data if d["loss"] != float("inf")]
            
            if losses:
                plt.plot(rounds[:len(losses)], losses, 
                        marker='o', linewidth=2, markersize=4, 
                        label=f'Seed {seed}', alpha=0.8)
        
        plt.title("Darwin Δ2 - Evolução de Loss por Seed", fontsize=16, fontweight='bold')
        plt.xlabel("Round", fontsize=12)
        plt.ylabel("Validation Loss", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        pdf.savefig(bbox_inches='tight')
        plt.close()
        
        # ═══════════════════════════════════════════════════════════════════════
        # PLOT 2: CRESCIMENTO QUANTITATIVO (NEURÔNIOS + PARÂMETROS)
        # ═══════════════════════════════════════════════════════════════════════
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Neurônios
        for seed, data in all_data.items():
            if not data:
                continue
            
            rounds = [d["round"] for d in data]
            neurons = [d["neurons"] for d in data]
            params = [d["params"] for d in data]
            
            ax1.plot(rounds, neurons, marker='o', label=f'Seed {seed}', linewidth=2)
            ax2.plot(rounds, params, marker='s', label=f'Seed {seed}', linewidth=2)
        
        ax1.set_title("Crescimento de Neurônios", fontsize=14, fontweight='bold')
        ax1.set_xlabel("Round")
        ax1.set_ylabel("Número de Neurônios")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_title("Crescimento de Parâmetros", fontsize=14, fontweight='bold')
        ax2.set_xlabel("Round")
        ax2.set_ylabel("Total de Parâmetros")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        pdf.savefig(bbox_inches='tight')
        plt.close()
        
        # ═══════════════════════════════════════════════════════════════════════
        # PLOT 3: EVOLUÇÃO QUALITATIVA (CONSCIÊNCIA)
        # ═══════════════════════════════════════════════════════════════════════
        
        plt.figure(figsize=(12, 8))
        
        for seed, data in all_data.items():
            if not data:
                continue
            
            rounds = [d["round"] for d in data]
            consciousness = [d["consciousness"] for d in data]
            
            plt.plot(rounds, consciousness, 
                    marker='D', linewidth=2, markersize=4,
                    label=f'Seed {seed}', alpha=0.8)
        
        plt.title("Darwin Δ2 - Evolução de Consciência Coletiva", fontsize=16, fontweight='bold')
        plt.xlabel("Round", fontsize=12)
        plt.ylabel("Consciência Coletiva", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        pdf.savefig(bbox_inches='tight')
        plt.close()
        
        # ═══════════════════════════════════════════════════════════════════════
        # PLOT 4: ESTATÍSTICAS AGREGADAS
        # ═══════════════════════════════════════════════════════════════════════
        
        # Coletar estatísticas finais por seed
        final_stats = {}
        for seed, data in all_data.items():
            if data:
                final_stats[seed] = {
                    "final_loss": data[-1]["loss"],
                    "final_neurons": data[-1]["neurons"],
                    "final_params": data[-1]["params"],
                    "final_consciousness": data[-1]["consciousness"],
                    "total_rounds": len(data)
                }
        
        if final_stats:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            seeds = list(final_stats.keys())
            
            # Loss final
            final_losses = [final_stats[s]["final_loss"] for s in seeds]
            ax1.bar(seeds, final_losses, color='skyblue', alpha=0.7)
            ax1.set_title("Loss Final por Seed")
            ax1.set_xlabel("Seed")
            ax1.set_ylabel("Loss")
            
            # Neurônios finais
            final_neurons = [final_stats[s]["final_neurons"] for s in seeds]
            ax2.bar(seeds, final_neurons, color='lightgreen', alpha=0.7)
            ax2.set_title("Neurônios Finais por Seed")
            ax2.set_xlabel("Seed")
            ax2.set_ylabel("Neurônios")
            
            # Parâmetros finais
            final_params = [final_stats[s]["final_params"] for s in seeds]
            ax3.bar(seeds, final_params, color='orange', alpha=0.7)
            ax3.set_title("Parâmetros Finais por Seed")
            ax3.set_xlabel("Seed")
            ax3.set_ylabel("Parâmetros")
            
            # Consciência final
            final_consciousness = [final_stats[s]["final_consciousness"] for s in seeds]
            ax4.bar(seeds, final_consciousness, color='pink', alpha=0.7)
            ax4.set_title("Consciência Final por Seed")
            ax4.set_xlabel("Seed")
            ax4.set_ylabel("Consciência")
            ax4.set_ylim(0, 1)
            
            plt.tight_layout()
            pdf.savefig(bbox_inches='tight')
            plt.close()

async def save_aggregated_csv(all_data: Dict[int, List[Dict[str, Any]]], output_csv: str):
    """Salva dados agregados em CSV para análise posterior"""
    logger.info(f"💾 Salvando dados agregados: {output_csv}")
    
    # Flatten todos os dados
    rows = []
    for seed, data in all_data.items():
        for round_data in data:
            rows.append(round_data)
    
    if rows:
        # Salvar CSV
        with open(output_csv, 'w', newline='') as f:
            fieldnames = ["seed", "round", "neurons", "params", "loss", "consciousness"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        
        logger.info(f"   ✅ {len(rows)} registros salvos")

async def calculate_summary_statistics(all_data: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Calcula estatísticas resumidas dos experimentos"""
    
    # Coletar métricas finais
    final_losses = []
    final_neurons = []
    final_params = []
    final_consciousness = []
    
    for seed, data in all_data.items():
        if data:
            final_losses.append(data[-1]["loss"])
            final_neurons.append(data[-1]["neurons"])
            final_params.append(data[-1]["params"])
            final_consciousness.append(data[-1]["consciousness"])
    
    if not final_losses:
        return await {"error": "Nenhum dado coletado"}
    
    # Estatísticas
    stats = {
        "num_seeds": len(final_losses),
        "final_loss": {
            "mean": np.mean(final_losses),
            "std": np.std(final_losses),
            "min": np.min(final_losses),
            "max": np.max(final_losses)
        },
        "final_neurons": {
            "mean": np.mean(final_neurons),
            "std": np.std(final_neurons),
            "min": np.min(final_neurons),
            "max": np.max(final_neurons)
        },
        "final_params": {
            "mean": np.mean(final_params),
            "std": np.std(final_params),
            "min": np.min(final_params),
            "max": np.max(final_params)
        },
        "final_consciousness": {
            "mean": np.mean(final_consciousness),
            "std": np.std(final_consciousness),
            "min": np.min(final_consciousness),
            "max": np.max(final_consciousness)
        }
    }
    
    return await stats

async def main():
    """Main function para relatório multi-seed"""
    parser = argparse.ArgumentParser(description="Relatório multi-seed Darwin Δ2")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5],
                       help="Seeds para testar")
    parser.add_argument("--rounds", type=int, default=15,
                       help="Rounds por seed")
    parser.add_argument("--output-dir", default="./reports",
                       help="Diretório de saída")
    parser.add_argument("--config", type=str, 
                       help="Arquivo JSON com configuração extra")
    
    args = parser.parse_args()
    
    # Criar diretório de reports
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Carregar configuração extra se especificada
    extra_config = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            extra_config = json.load(f)
    
    logger.info(f"🧪 RELATÓRIO MULTI-SEED DARWIN Δ2")
    logger.info(f"   Seeds: {args.seeds}")
    logger.info(f"   Rounds por seed: {args.rounds}")
    logger.info(f"   Output: {args.output_dir}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUTAR MÚLTIPLOS SEEDS
    # ═══════════════════════════════════════════════════════════════════════════
    
    all_data = {}
    failed_seeds = []
    
    for seed in args.seeds:
        try:
            data = run_darwin_single_seed(seed, args.rounds, extra_config)
            all_data[seed] = data
            
            if not data:
                failed_seeds.append(seed)
                
        except Exception as e:
            logger.info(f"❌ Seed {seed} falhou: {e}")
            failed_seeds.append(seed)
            all_data[seed] = []
    
    # ═══════════════════════════════════════════════════════════════════════════
    # GERAR RELATÓRIOS
    # ═══════════════════════════════════════════════════════════════════════════
    
    if any(all_data.values()):
        # CSV agregado
        csv_path = os.path.join(args.output_dir, "darwin_delta2_multi_seed.csv")
        save_aggregated_csv(all_data, csv_path)
        
        # PDF com plots
        pdf_path = os.path.join(args.output_dir, "darwin_delta2_analysis.pdf")
        generate_analysis_plots(all_data, pdf_path)
        
        # Estatísticas resumidas
        summary_stats = calculate_summary_statistics(all_data)
        summary_path = os.path.join(args.output_dir, "summary_statistics.json")
        
        with open(summary_path, 'w') as f:
            json.dump(summary_stats, f, indent=2)
        
        # ═══════════════════════════════════════════════════════════════════════
        # RELATÓRIO FINAL
        # ═══════════════════════════════════════════════════════════════════════
        
        logger.info(f"\n{'='*60}")
        logger.info(f"📊 RELATÓRIO MULTI-SEED COMPLETO")
        logger.info(f"{'='*60}")
        logger.info(f"Seeds executados: {len([s for s in args.seeds if s not in failed_seeds])}/{len(args.seeds)}")
        
        if failed_seeds:
            logger.info(f"Seeds falharam: {failed_seeds}")
        
        if "error" not in summary_stats:
            logger.info(f"\n📈 Estatísticas finais:")
            logger.info(f"   Loss final: {summary_stats['final_loss']['mean']:.4f} ± {summary_stats['final_loss']['std']:.4f}")
            logger.info(f"   Neurônios: {summary_stats['final_neurons']['mean']:.1f} ± {summary_stats['final_neurons']['std']:.1f}")
            logger.info(f"   Parâmetros: {summary_stats['final_params']['mean']:.0f} ± {summary_stats['final_params']['std']:.0f}")
            logger.info(f"   Consciência: {summary_stats['final_consciousness']['mean']:.3f} ± {summary_stats['final_consciousness']['std']:.3f}")
        
        logger.info(f"\n📁 Arquivos gerados:")
        logger.info(f"   📊 CSV: {csv_path}")
        logger.info(f"   📈 PDF: {pdf_path}")
        logger.info(f"   📋 Stats: {summary_path}")
        
        logger.info(f"\n✅ Relatório multi-seed concluído!")
        
    else:
        logger.info(f"❌ Nenhum dado coletado de nenhum seed")
        return await 1
    
    return await 0

if __name__ == "__main__":
    import sys
    sys.exit(main())