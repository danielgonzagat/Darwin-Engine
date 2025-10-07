# darwin/core/__init__.py
from .brain_v3 import DarwinBrainV3, EvolutionaryMLP

__all__ = ["DarwinBrainV3", "EvolutionaryMLP"]
# Incompletude Infinita Auto-Loader
try:
    from incompletude_infinita import apply_incompletude
    import builtins
    if not hasattr(builtins, 'apply_incompletude'):
        builtins.apply_incompletude = apply_incompletude
except:
    pass
