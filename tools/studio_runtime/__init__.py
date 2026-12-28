"""Helpers used exclusively inside a Studio process. Leave the base RVC files intact."""


def prepare_upstream_imports():
    """Share a graph cache with the RVC modules imported by Studio, before importing Config.

    A standalone RVC process never imports this package. Respect helpers already
    imported by embedding applications instead of replacing live modules.
    """
    import sys
    import tools
    from . import cuda_graph, file_io

    for name, module in (("cuda_graph", cuda_graph), ("file_io", file_io)):
        key = "tools." + name
        if key not in sys.modules:
            sys.modules[key] = module
            setattr(tools, name, module)
