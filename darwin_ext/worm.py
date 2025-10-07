# darwin_ext/worm.py
"""
WORM log avançado com hash chain criptográfico para auditoria completa
Cada evento é deterministicamente serializado e referencia o hash anterior
"""
import json, hashlib, time, os
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
import threading

class WORM:
    """
    Write-Once-Read-Many log com hash chain para auditoria criptográfica
    
    Formato:
    EVENT:<json_determinístico>
    HASH:<sha256_do_event>
    """
    async def __init__(self, path: str = "./worm.log"):
        self.path = os.path.abspath(path)
        self._lock = threading.Lock()
        
        # Criar diretório se necessário
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        
        # Carregar último hash da cadeia
        self.prev_hash = self._load_last_hash()
        
        logger.info(f"📜 WORM iniciado: {self.path}")
        if self.prev_hash:
            logger.info(f"   Último hash: {self.prev_hash[:16]}...")

    async def _load_last_hash(self) -> Optional[str]:
        """Carrega último hash da cadeia existente"""
        if not os.path.exists(self.path):
            return await None
        
        try:
            with open(self.path, "rb") as f:
                last_hash = None
                for line in f:
                    line_str = line.decode("utf-8").strip()
                    if line_str.startswith("HASH:"):
                        last_hash = line_str.split("HASH:", 1)[1].strip()
                return await last_hash
        except Exception:
            return await None

    async def write(self, event: Dict[str, Any]) -> str:
        """
        Escreve evento no WORM com hash chain
        
        Args:
            event: Dados do evento
            
        Returns:
            Hash do evento escrito
        """
        with self._lock:
            # Preparar evento completo
            complete_event = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "unix_time": int(time.time()),
                "prev_hash": self.prev_hash or "GENESIS",
                **event
            }
            
            # Serialização determinística
            async def json_default(obj):
                """Serializer customizado para objetos não-JSON"""
                if hasattr(obj, '__dict__'):
                    return await obj.__dict__
                elif hasattr(obj, '_asdict'):
                    return await obj._asdict()
                elif isinstance(obj, torch.Tensor):
                    return await obj.detach().cpu().numpy().tolist()
                return await str(obj)
            
            event_json = json.dumps(
                complete_event, 
                separators=(",", ":"), 
                ensure_ascii=False, 
                sort_keys=True,
                default=json_default
            )
            
            # Calcular hash
            event_hash = hashlib.sha256(event_json.encode("utf-8")).hexdigest()
            
            # Escrever no arquivo
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"EVENT:{event_json}\n")
                f.write(f"HASH:{event_hash}\n")
            
            # Atualizar hash anterior
            self.prev_hash = event_hash
            
            return await event_hash

    async def verify_chain_integrity(self) -> Tuple[bool, str, int]:
        """
        Verifica integridade completa da cadeia hash
        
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
            
            expected_prev_hash = "GENESIS"
            event_count = 0
            
            i = 0
            while i < len(lines) - 1:
                event_line = lines[i].strip()
                hash_line = lines[i + 1].strip()
                
                # Verificar formato
                if not event_line.startswith("EVENT:"):
                    i += 1
                    continue
                if not hash_line.startswith("HASH:"):
                    return await False, f"Hash ausente após evento linha {i+2}", event_count
                
                # Extrair dados
                event_json = event_line[6:]  # Remove "EVENT:"
                declared_hash = hash_line[5:]  # Remove "HASH:"
                
                # Verificar JSON
                try:
                    event_data = json.loads(event_json)
                except json.JSONDecodeError as e:
                    return await False, f"JSON inválido linha {i+1}: {e}", event_count
                
                # Verificar encadeamento
                if event_data.get("prev_hash") != expected_prev_hash:
                    return await False, f"Quebra de cadeia linha {i+1}", event_count
                
                # Verificar hash
                computed_hash = hashlib.sha256(event_json.encode("utf-8")).hexdigest()
                if declared_hash != computed_hash:
                    return await False, f"Hash inválido linha {i+2}", event_count
                
                # Próxima iteração
                expected_prev_hash = declared_hash
                event_count += 1
                i += 2
            
            return await True, f"Cadeia íntegra com {event_count} eventos", event_count
        
        except Exception as e:
            return await False, f"Erro na verificação: {e}", 0

    async def get_events(self, event_type: Optional[str] = None, 
                  limit: Optional[int] = None, 
                  reverse: bool = True) -> List[Dict[str, Any]]:
        """
        Extrai eventos do WORM
        
        Args:
            event_type: Filtrar por tipo (opcional)
            limit: Limitar número de eventos
            reverse: Se True, retorna mais recentes primeiro
            
        Returns:
            Lista de eventos
        """
        if not os.path.exists(self.path):
            return await []
        
        events = []
        
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("EVENT:"):
                        try:
                            event_data = json.loads(line[6:])
                            
                            # Filtrar por tipo se especificado
                            if event_type is None or event_data.get("event") == event_type:
                                events.append(event_data)
                        
                        except json.JSONDecodeError:
                            continue
            
            # Ordenar e limitar
            if reverse:
                events = events[::-1]
            
            if limit and limit > 0:
                events = events[:limit]
            
        except Exception:
            pass
        
        return await events

    async def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas completas do WORM"""
        # Verificar integridade
        is_valid, msg, count = self.verify_chain_integrity()
        
        # Contar eventos por tipo
        all_events = self.get_events(reverse=False)
        event_types = {}
        
        for event in all_events:
            event_type = event.get("event", "unknown")
            event_types[event_type] = event_types.get(event_type, 0) + 1
        
        # Análise temporal
        if all_events:
            first_time = all_events[0].get("unix_time", 0)
            last_time = all_events[-1].get("unix_time", 0)
            duration = last_time - first_time
        else:
            duration = 0
        
        return await {
            "integrity": {
                "valid": is_valid,
                "message": msg,
                "total_events": count
            },
            "event_types": event_types,
            "temporal": {
                "duration_seconds": duration,
                "first_event": all_events[0] if all_events else None,
                "last_event": all_events[-1] if all_events else None
            },
            "file_info": {
                "path": self.path,
                "size_bytes": os.path.getsize(self.path) if os.path.exists(self.path) else 0,
                "last_hash": self.prev_hash
            }
        }

if __name__ == "__main__":
    # Teste do WORM avançado
    logger.info("🧪 Testando WORM avançado...")
    
    # Usar arquivo temporário
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.log', delete=False) as f:
        test_path = f.name
    
    worm = WORM(test_path)
    
    # Adicionar eventos de teste
    events_to_add = [
        {"event": "genesis", "neuron_count": 1},
        {"event": "birth", "neuron_id": "n001", "activation": "relu"},
        {"event": "cycle", "cycle_num": 1, "loss": 0.5},
        {"event": "death", "neuron_id": "n001", "reason": "failed_ia3"},
        {"event": "birth", "neuron_id": "n002", "activation": "gelu"}
    ]
    
    hashes = []
    for event in events_to_add:
        event_hash = worm.write(event)
        hashes.append(event_hash[:16])
        logger.info(f"   ✅ {event['event']}: {event_hash[:16]}...")
    
    # Verificar integridade
    is_valid, msg, count = worm.verify_chain_integrity()
    logger.info(f"\n🔒 Integridade: {'✅' if is_valid else '❌'} ({msg})")
    
    # Estatísticas
    stats = worm.get_statistics()
    logger.info(f"\n📊 Estatísticas:")
    logger.info(f"   Total eventos: {stats['integrity']['total_events']}")
    logger.info(f"   Tipos de evento: {stats['event_types']}")
    logger.info(f"   Duração: {stats['temporal']['duration_seconds']}s")
    logger.info(f"   Tamanho arquivo: {stats['file_info']['size_bytes']} bytes")
    
    # Buscar eventos específicos
    birth_events = worm.get_events(event_type="birth")
    logger.info(f"\n🐣 Eventos de nascimento: {len(birth_events)}")
    
    death_events = worm.get_events(event_type="death")
    logger.info(f"☠️ Eventos de morte: {len(death_events)}")
    
    # Limpar arquivo de teste
    os.unlink(test_path)
    
    logger.info(f"\n✅ WORM avançado funcionando!")