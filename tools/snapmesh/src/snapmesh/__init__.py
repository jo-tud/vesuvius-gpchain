"""snapmesh (L1 subset): limit a half-strength snap of a tifxyz mesh so that no triangle flips.

Only the files the L1 rule uses are here: ``limit.py`` (the limiter), ``damp.py`` (half-strength
interpolation and the local orientation check) and ``io.py`` (tifxyz read/write). The full snap is an
input made by another tool.
"""

__version__ = "0.1.0"
