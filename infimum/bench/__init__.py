"""Benchmark layer: wires methods, problems, protocol and reports together.

For now it holds the method order that fixes plot colors (decision D12); the
suite runner and the result store will live here too.
"""

from infimum.bench.palette import method_order, registry_palette

__all__ = ["method_order", "registry_palette"]
