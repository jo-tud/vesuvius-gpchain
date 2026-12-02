"""Tests for the L1 limiter (tools/snapmesh/src/snapmesh/limit.py) on synthetic tifxyz meshes.

Run: <w2401 venv>/bin/python -m pytest tools/snapmesh/tests -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from snapmesh.damp import damp, topology  # noqa: E402
from snapmesh.io import read_tifxyz, write_tifxyz  # noqa: E402
from snapmesh.limit import bits_equal, convert, limit, selftest  # noqa: E402


def plane(h=60, w=60):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([np.full(x.shape, 100.0), 20.0 * y, 20.0 * x], -1)


def pair(tmp_path, export, snapped, scale=(0.05, 0.05)):
    a = write_tifxyz(tmp_path / "export", export, {"scale": list(scale)})
    b = write_tifxyz(tmp_path / "snap", snapped, {"scale": list(scale)})
    return a, b


def test_selftest_passes():
    r = selftest()
    assert r["A4"] == "PASS"
    assert r["planted_before"]["reversed_or_collapsed"] > 0
    assert r["planted_after"]["reversed_or_collapsed"] == 0


def test_fold_free_snap_is_plain_half_snap():
    a = plane()
    b = a.copy()
    b[..., 0] += 3.0 * np.sin(np.arange(a.shape[1]) / 7.0)[None, :]
    c, f, missing, r = limit(a, b)
    plain, _ = damp(a, b, 0.5)
    assert r["reason"] == "clear" and r["limited_nodes"] == 0
    assert bits_equal(c, plain) and np.all(f == 0.5) and not missing.any()
    assert r["criteria"] == {"A1": "PASS", "A2": "PASS", "A3": "PASS"}


def test_planted_fold_is_removed_locally():
    a = plane()
    b = a.copy()
    b[30, 30, 2] += 50.0  # a full-snap node pushed past its neighbour: the half snap flips triangles
    plain, _ = damp(a, b, 0.5)
    assert topology(a, plain)["reversed_or_collapsed"] > 0
    c, f, _, r = limit(a, b)
    assert r["reversed_or_collapsed"] == 0 and r["criteria"]["A1"] == "PASS"
    assert 0 < r["limited_nodes"] <= 25  # within the 5 x 5 nodes around the fold
    yy, xx = np.mgrid[0:60, 0:60]
    far = np.maximum(np.abs(yy - 30), np.abs(xx - 30)) > 3
    assert np.all(f[far] == 0.5)  # away from the fold the half snap is unchanged


def test_missing_snap_nodes_keep_export():
    a = plane()
    b = a.copy()
    b[..., 0] += 2.0
    b[5:8, 5:8] = np.nan
    c, f, missing, r = limit(a, b)
    assert missing.sum() == 9 and r["missing_snap_nodes"] == 9
    assert np.array_equal(c[5:8, 5:8], a[5:8, 5:8].astype(np.float32).astype(float))


def test_too_many_limited_nodes_fails_a3():
    a = plane()
    b = a.copy()
    b[::4, ::4, 2] += 50.0  # folds everywhere: limiting them all exceeds 1 % of the nodes
    _, _, _, r = limit(a, b)
    assert r["criteria"]["A3"] == "FAIL"


def test_convert_writes_reloadable_tifxyz(tmp_path):
    a = plane()
    b = a.copy()
    b[..., 0] += 2.0
    b[30, 30, 2] += 50.0
    ea, sb = pair(tmp_path, a, b)
    r = convert(ea, sb, tmp_path / "out")
    assert r["format_reload"] == "PASS" and r["scale_preserved"]
    out = tmp_path / "out"
    for name in ["x.tif", "y.tif", "z.tif", "meta.json", "limiter.json", "snap_fraction.tif",
                 "limited.tif", "snap_missing.tif", "displacement.tif"]:
        assert (out / name).is_file(), name
    back, meta = read_tifxyz(out)
    assert topology(read_tifxyz(ea)[0], back)["reversed_or_collapsed"] == 0
    assert meta["scale"] == [0.05, 0.05] and meta["limited_snap"]["rule"] == "L1"
    with pytest.raises(FileExistsError):
        convert(ea, sb, out)


def test_convert_refuses_other_grid_scale(tmp_path):
    a = plane()
    ea = write_tifxyz(tmp_path / "export", a, {"scale": [0.05, 0.05]})
    sb = write_tifxyz(tmp_path / "snap", a, {"scale": [0.1, 0.1]})
    with pytest.raises(ValueError, match="scale"):
        convert(ea, sb, tmp_path / "out")


def test_cli_exit_codes(tmp_path):
    a = plane()
    ok = a.copy()
    ok[..., 0] += 2.0
    bad = a.copy()
    bad[::4, ::4, 2] += 50.0
    env_cmd = [sys.executable, "-m", "snapmesh.limit"]
    env = dict(os.environ, PYTHONPATH=str(SRC))
    (tmp_path / "ok").mkdir()
    ea, sb = pair(tmp_path / "ok", a, ok)
    p = subprocess.run(env_cmd + [str(ea), str(sb), str(tmp_path / "ok" / "out")], env=env,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["criteria"]["A1"] == "PASS"
    (tmp_path / "bad").mkdir()
    ea, sb = pair(tmp_path / "bad", a, bad)
    p = subprocess.run(env_cmd + [str(ea), str(sb), str(tmp_path / "bad" / "out")], env=env,
                       capture_output=True, text=True)
    assert p.returncode == 2
    assert (tmp_path / "bad" / "out" / "limiter.json").is_file()  # a refused result is kept with its report
