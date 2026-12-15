"""MolForge engine package.

Importing this package populates the global operation registry by importing
the ``ops_*`` modules, each of which registers its operations at import time.
"""

from rdkitai.engine.registry import REGISTRY  # noqa: F401


def _register_all() -> None:
    """(Re)populate the registry. Idempotent via registry-level dup guards."""
    from rdkitai.engine import (  # noqa: F401
        ops_cluster,
        ops_descriptors,
        ops_docking,
        ops_filter,
        ops_scaffold,
        ops_scorecard,
        ops_search,
        ops_standardize,
        ops_transform,
    )

    ops_standardize.register()
    ops_descriptors.register()
    ops_filter.register()
    ops_search.register()
    ops_scaffold.register()
    ops_cluster.register()
    ops_transform.register()
    ops_scorecard.register()
    ops_docking.register()


if not REGISTRY.names():
    _register_all()
