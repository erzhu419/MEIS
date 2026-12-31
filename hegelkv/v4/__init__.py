"""MEIS v4 deep-exploration tracks.

All v4 tracks live under this package and leave frozen v1/v2/v3 modules
untouched. Track modules are imported lazily from their own submodules so
parallel development branches stay isolated.
"""

__version__ = "0.4.0"
