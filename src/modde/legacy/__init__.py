"""Legacy pure-Python implementation of modde (version 0.0.4).

.. deprecated:: 1.0
    This implementation is frozen and will be removed in a future release
    (not before users have had time to migrate). It receives no bug fixes; it
    stays available as ``pip install modde==0.0.4``. Its known issues are listed
    in ``dev/archive/KNOWN_ISSUES_0.0.4.md`` in the repository.
"""
import warnings

warnings.warn(
    "modde.legacy (the 0.0.4 pure-Python implementation) is deprecated and will be "
    "removed in a future release. Move to the new API (see 'Migrating from 0.0.4' in the "
    "documentation), or pin modde==0.0.4 to keep the old implementation.",
    FutureWarning,
    stacklevel=2,
)

from .modularde import ModularDE  # noqa: E402
from .asktellde import AskTellDE  # noqa: E402
from .parameters import Parameters, TrackedStats  # noqa: E402
from .population import Population  # noqa: E402

__all__ = (
    "ModularDE",
    "AskTellDE",
    "Parameters",
    "TrackedStats",
    "Population",
)
