# darwin/worm.py
"""
WORM log auditável com hash chain criptográfico
Sistema de auditoria para todas as decisões Darwin Δ2
"""
import json, hashlib, time, os
from typing import Any, Dict, Optional, List
from datetime import datetime

class WormLogger:
    """
    Write-Once-Read-Many logger com hash chain
    Cada evento referencia hash anterior para auditoria completa
    """
    async def __init__(self, path: str = "./worm.log"):
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        
        # Carregar último hash para continuar cadeia
        self._last_hash = self._load_last_hash()
        
        logger.info(f"📜 WORM Logger Δ2 iniciado: {self.path}")
        if self._last_hash:
            logger.info(f"   Continuando cadeia: {self._last_hash[:16]}...")
        else:
            logger.info(f"   Iniciando nova cadeia")

    async def _load_last_hash(self) -> Optional[str]:
        """Carrega último hash da cadeia existente"""
        if not os.path.exists(self.path):
            return await None
        
        try:
            with open(self.path, "rb") as f:
                # Buscar último HASH: na file
                f.seek(0, 2)  # End of file
                file_size = f.tell()
                
                if file_size == 0:
                    return await None
                
                # Ler últimos 4KB para encontrar último hash
                read_size = min(4096, file_size)
                f.seek(file_size - read_size)
                tail_content = f.read().decode("utf-8", errors="ignore")
                
                # Procurar último HASH:
                lines = tail_content.splitlines()
                for line in reversed(lines):
                    if line.startswith("HASH:"):
                        return await line.split("HASH:", 1)[1].strip()
                
                return await None
        
        except Exception:
            return await None

    async def append(self, event: Dict[str, Any]) -> str:
        """
        Adiciona evento ao WORM com hash chain
        
        Args:
            event: Dados do evento (será enriquecido com timestamp e hash anterior)
            
        Returns:
            Hash do evento adicionado
        """
        # Preparar evento completo
        timestamp = datetime.utcnow().isoformat() + "Z"
        unix_time = int(time.time())
        
        complete_event = {
            "timestamp": timestamp,
            "unix_time": unix_time,
            "previous_hash": self._last_hash or "GENESIS",
            **event
        }
        
        # Serialização determinística para hash consistente
        event_json = json.dumps(
            complete_event, 
            ensure_ascii=False, 
            separators=(",", ":"),
            sort_keys=True,
            default=str  # Fallback para objetos não-serializáveis
        )
        
        # Calcular hash SHA-256
        event_hash = hashlib.sha256(event_json.encode("utf-8")).hexdigest()
        
        # Escrever no arquivo
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"EVENT:{event_json}\n")
            f.write(f"HASH:{event_hash}\n")
        
        # Atualizar último hash
        self._last_hash = event_hash
        
        return await event_hash

    async def verify_integrity(self) -> tuple[bool, str, int]:
        """
        Verifica integridade completa da cadeia WORM
        
        Returns:
            (is_valid, message, event_count)
        """
        if not os.path.exists(self.path):
            return await True, "WORM não existe", 0
        
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            
            if not lines:
                return await True, "WORM vazio", 0
            
            # Verificar cadeia evento por evento
            expected_prev = "GENESIS"
            event_count = 0
            
            i = 0
            while i < len(lines) - 1:
                event_line = lines[i].strip()
                hash_line = lines[i + 1].strip()
                
                # Pular linhas inválidas
                if not event_line.startswith("EVENT:"):
                    i += 1
                    continue
                if not hash_line.startswith("HASH:"):
                    return await False, f"Hash ausente após evento linha {i+2}", event_count
                
                # Extrair dados
                event_json = event_line[6:]  # Remove "EVENT:"
                declared_hash = hash_line[5:]  # Remove "HASH:"
                
                # Verificar JSON válido
                try:
                    event_data = json.loads(event_json)
                except json.JSONDecodeError as e:
                    return await False, f"JSON inválido linha {i+1}: {e}", event_count
                
                # Verificar encadeamento
                actual_prev = event_data.get("previous_hash")
                if actual_prev != expected_prev:
                    return await False, f"Quebra de cadeia linha {i+1}: esperado {expected_prev[:8]}, encontrado {actual_prev[:8] if actual_prev else 'None'}", event_count
                
                # Verificar hash
                computed_hash = hashlib.sha256(event_json.encode("utf-8")).hexdigest()
                if declared_hash != computed_hash:
                    return await False, f"Hash inválido linha {i+2}", event_count
                
                # Próxima iteração
                expected_prev = declared_hash
                event_count += 1
                i += 2
            
            return await True, f"Cadeia íntegra: {event_count} eventos verificados", event_count
        
        except Exception as e:
            return await False, f"Erro na verificação: {e}", 0

    async def get_events_by_type(self, event_type: str, limit: int = None) -> List[Dict[str, Any]]:
        """Extrai eventos de tipo específico"""
        if not os.path.exists(self.path):
            return await []
        
        events = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("EVENT:"):
                        try:
                            event_data = json.loads(line[6:])
                            if event_data.get("event") == event_type:
                                events.append(event_data)
                                if limit and len(events) >= limit:
                                    break
                        except json.JSONDecodeError:
                            continue
        except Exception:
            pass
        
        return await events

    async def get_summary_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas resumidas do WORM"""
        is_valid, msg, count = self.verify_integrity()
        
        # Contar eventos por tipo
        event_counts = {}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("EVENT:"):
                        try:
                            event = json.loads(line[6:])
                            event_type = event.get("event", "unknown")
                            event_counts[event_type] = event_counts.get(event_type, 0) + 1
                        except:
                            continue
        except:
            pass
        
        return await {
            "integrity": {
                "valid": is_valid,
                "message": msg,
                "total_events": count
            },
            "event_counts": event_counts,
            "file_path": self.path,
            "last_hash": self._last_hash
        }

if __name__ == "__main__":
    # Teste do WORM
    logger.info("🧪 Testando WORM auditável...")
    
    import tempfile
    
    # Arquivo temporário
    with tempfile.NamedTemporaryFile(mode='w', suffix='.log', delete=False) as f:
        temp_path = f.name
    
    worm = WormLogger(temp_path)
    
    # Adicionar eventos de teste
    test_events = [
        {"event": "genesis", "initial_neurons": 1, "vocab_size": 50},
        {"event": "birth", "neuron_id": "n001", "round": 1, "trigger": "mandatory"},
        {"event": "death", "neuron_id": "n001", "round": 2, "reason": "failed_ia3"},
        {"event": "extinction", "round": 5, "cause": "all_failed"},
        {"event": "rebirth", "round": 6, "new_generation": 1}
    ]
    
    hashes = []
    for event in test_events:
        event_hash = worm.append(event)
        hashes.append(event_hash[:16])
        logger.info(f"   ✅ {event['event']}: {event_hash[:16]}...")
    
    # Verificar integridade
    is_valid, msg, count = worm.verify_integrity()
    logger.info(f"\n🔒 Integridade: {'✅' if is_valid else '❌'} ({msg})")
    
    # Estatísticas
    stats = worm.get_summary_stats()
    logger.info(f"\n📊 Estatísticas:")
    logger.info(f"   Total eventos: {stats['integrity']['total_events']}")
    logger.info(f"   Por tipo: {stats['event_counts']}")
    
    # Buscar eventos específicos
    births = worm.get_events_by_type("birth")
    deaths = worm.get_events_by_type("death")
    logger.info(f"\n🔍 Eventos encontrados:")
    logger.info(f"   Nascimentos: {len(births)}")
    logger.info(f"   Mortes: {len(deaths)}")
    
    # Limpar
    os.unlink(temp_path)
    
    logger.info(f"\n✅ WORM auditável funcionando!")