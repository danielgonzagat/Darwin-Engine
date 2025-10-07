# darwin/data/__init__.py
from .datasets import make_adapter, SyntheticAdapter, TinyStoriesAdapter

__all__ = ["make_adapter", "SyntheticAdapter", "TinyStoriesAdapter"]
# Incompletude Infinita Auto-Loader
try:
    from incompletude_infinita import apply_incompletude
    import builtins
    if not hasattr(builtins, 'apply_incompletude'):
        builtins.apply_incompletude = apply_incompletude
except:
    pass
