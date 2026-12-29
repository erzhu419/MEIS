"""MEIS v3 controls sharing the writer, reader, and answer heads."""
from .executor import HegelKVExecutor
from .interface import Config


def build_b0_flat(cfg: Config) -> HegelKVExecutor:
    """B0_FlatSingleLayer: one A4-style address lookup over complete pages."""
    return HegelKVExecutor(cfg, flat_mode=True, allow_early_stop=False)


def build_b1_symtree(cfg: Config) -> HegelKVExecutor:
    """B1_UniformSymTree: fixed fanout, beam pruning and no lateral links."""
    return HegelKVExecutor(cfg, flat_mode=False, allow_early_stop=False)
