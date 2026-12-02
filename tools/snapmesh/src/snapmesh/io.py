"""tifxyz read/write in the layout VC3D uses (x.tif, y.tif, z.tif, meta.json; invalid = -1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile


def read_tifxyz(path: str | Path) -> tuple[np.ndarray, dict]:
    """Return (zyx (H, W, 3) float64 with NaN at invalid nodes, meta)."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    x, y, z = (tifffile.imread(path / f"{a}.tif").astype(np.float64) for a in "xyz")
    zyx = np.stack([z, y, x], -1)
    bad = ~np.all(np.isfinite(zyx), -1) | (x == -1) & (y == -1) & (z == -1)
    zyx[bad] = np.nan
    return zyx, meta


def write_tifxyz(path: str | Path, zyx: np.ndarray, meta: dict, extra: dict | None = None,
                 channels: dict[str, np.ndarray] | None = None) -> Path:
    """Write a tifxyz directory. ``meta`` is copied; bbox and area are recomputed.

    ``extra`` is merged into meta.json; ``channels`` are written as additional tifs next to
    x/y/z (VC3D ignores files it does not know).
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ok = np.all(np.isfinite(zyx), -1)
    for i, a in enumerate("zyx"):
        arr = np.where(ok, zyx[..., i], -1.0).astype(np.float32)
        tifffile.imwrite(path / f"{a}.tif", arr, compression="zlib")
    m = dict(meta)
    if ok.any():
        pts = zyx[ok]
        lo = pts.min(0)
        hi = pts.max(0)
        m["bbox"] = [[float(lo[2]), float(lo[1]), float(lo[0])], [float(hi[2]), float(hi[1]), float(hi[0])]]
        du = zyx[:-1, 1:] - zyx[:-1, :-1]
        dv = zyx[1:, :-1] - zyx[:-1, :-1]
        m["area_vx2"] = float(np.nansum(np.linalg.norm(np.cross(du, dv), axis=-1)))
    m["format"] = "tifxyz"
    m.setdefault("type", "seg")
    m["uuid"] = path.name
    if extra:
        m.update(extra)
    (path / "meta.json").write_text(json.dumps(m, indent=2))
    for name, arr in (channels or {}).items():
        tifffile.imwrite(path / f"{name}.tif", np.asarray(arr), compression="zlib")
    return path
