#!/usr/bin/env python3
"""Fetch the CT chunks that a set of fitted winding meshes touch, from the public Vesuvius Challenge bucket, into a
local OME-Zarr root whose group 0 is the source level (here level 2 = 9.6 um, the fit's voxel frame).

Rule (unchanged from the stored runs): every valid mesh node, shifted by -PAD, 0, +PAD voxels on each axis (27
offsets), floor-divided by the chunk edge, gives a (z, y, x) chunk key; chunks outside the array are skipped; a chunk
the bucket does not have (HTTP 404) is left out, which zarr reads as the fill value 0.

Original gone: the organisers have said the uncompressed `...-masked.zarr` originals may be removed later, now that
their lossless vc-delta3d copies exist (`...-masked-fast-q1-c64-v0.3.2.vcd3d.zarr`, zarr v3, shards of 64^3 inner chunks; same bytes
on 50 of 50 Paris 4 chunks checked). When the original's `.zattrs` answers 403/404, the script reads the copy instead
(vc-delta3d >= 0.3.2) and writes the same local files: each 128^3 chunk is built from its 8 inner chunks. The copies
leave out empty shards, so a shard that answers 404 is left out only if the bucket listing holds other shards and not
this one; a copy that lists no shard (metadata only) or a listed shard that is not served stops the script, never
zeros. Both gone: stop with the HTTP 404.

  python fetch_ct.py ROOT MESH.tifxyz [MESH.tifxyz ...] [--src URL] [--level 2] [--pad 24] [--max-gb 40]
  (run in the w2401 venv: numpy, tifffile, vc-delta3d)
Writes ROOT/.zattrs, ROOT/.zgroup, ROOT/0/.zarray, ROOT/0/<z>/<y>/<x> and ROOT/fetch.json (counts, GB, seconds, and
which store was read).
"""
import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

SRC = ('https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/'
       '20260411134726-2.400um-0.2m-78keV-masked.zarr')
MASKED = '-masked.zarr'
COPY_SUFFIX = '-masked-fast-q1-c64-v0.3.2.vcd3d.zarr'
EMPTY = 2 ** 64 - 1                                          # shard index entry of an absent inner chunk
S3_NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'


def http_get(url, rng=None, tries=6):
    """Body of url (rng: 'a-b' or '-n'), None on 403/404; retries other errors with backoff, then raises."""
    req = urllib.request.Request(url, headers={'Range': f'bytes={rng}'} if rng else {})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            err = e
        except Exception as e:                               # noqa: BLE001 (retry any network error)
            err = e
        time.sleep(2 ** i)
    raise RuntimeError(f'fetch failed {url}: {err}')


def copy_of(src):
    i = src.find(MASKED)
    if i < 0:
        raise SystemExit(f'fetch_ct: {src} is not a ...-masked.zarr volume, no copy name for it')
    return src[:i] + COPY_SUFFIX + src[i + len(MASKED):]


class Copy:
    """One level of a vc-delta3d copy, read as the original's 128^3 v2 chunks (raw bytes)."""

    def __init__(self, url, ch):
        from importlib.metadata import version
        import vc_delta3d
        v = tuple(int(p) for p in version('vc-delta3d').split('.')[:3])
        if v < (0, 3, 2):
            raise SystemExit(f'fetch_ct: vc-delta3d {v} cannot decode the copies (fast frames), need >= 0.3.2')
        self.dec, self.url, self.ch = vc_delta3d.decompress, url, ch
        z = json.loads(http_get(url + '/zarr.json'))
        sh = z['codecs'][0]
        cfg = sh['configuration']
        if (sh['name'] != 'sharding_indexed' or cfg['index_location'] != 'end' or z['data_type'] != 'uint8'
                or [c['name'] for c in cfg['codecs']] != ['bytes', 'vc-delta3d']):
            raise SystemExit(f'fetch_ct: {url}: unexpected copy layout {z["codecs"]}')
        self.shape, self.fill = z['shape'], z.get('fill_value') or 0
        self.inner, shard = cfg['chunk_shape'][0], z['chunk_grid']['configuration']['chunk_shape'][0]
        if shard % self.inner or ch % self.inner:
            raise SystemExit(f'fetch_ct: {url}: shard {shard} / inner {self.inner} do not tile {ch}^3 chunks')
        self.n, self.f = shard // self.inner, ch // self.inner
        self.idx, self.lock, self.shards = {}, threading.Lock(), None

    def listed(self):
        """Shard keys 'z/y/x' the bucket lists under <level>/c/ (S3 ListObjectsV2, all pages; read once)."""
        with self.lock:
            if self.shards is None:
                u = urllib.parse.urlsplit(self.url + '/c/')
                base, prefix = f'{u.scheme}://{u.netloc}', u.path.lstrip('/')
                if re.fullmatch(r's3([.-][a-z0-9-]+)?\.amazonaws\.com', u.netloc):   # path-style URL
                    bucket, _, prefix = prefix.partition('/')
                    base += '/' + bucket
                keys, token = set(), None
                while True:
                    q = {'list-type': '2', 'prefix': prefix, **({'continuation-token': token} if token else {})}
                    body = http_get(base + '/?' + urllib.parse.urlencode(q))
                    if body is None:
                        raise SystemExit(f'fetch_ct: listing {base} {prefix} answered 403/404: cannot tell an '
                                         'absent shard from a gone one')
                    root = ET.fromstring(body)
                    keys |= {k.text[len(prefix):] for k in root.iter(S3_NS + 'Key') if k.text.startswith(prefix)}
                    token = root.findtext(S3_NS + 'NextContinuationToken')
                    if root.findtext(S3_NS + 'IsTruncated') != 'true' or not token:
                        break
                self.shards = keys
            return self.shards

    def index(self, sk):
        if sk in self.idx:
            return self.idx[sk]
        n3 = self.n ** 3
        key = '/'.join(map(str, sk))
        tail = http_get(f'{self.url}/c/{key}', f'-{n3 * 16 + 4}')
        if tail is None:
            shards = self.listed()
            if not shards:
                raise SystemExit(f'fetch_ct: shard index of {self.url}/c/{key} answered 403/404 and the bucket lists '
                                 'no shard of this copy (metadata only): stop, not zeros')
            if key in shards:
                raise SystemExit(f'fetch_ct: shard index of {self.url}/c/{key} answered 403/404 but the bucket lists '
                                 'that shard: stop, not zeros')
            idx = None                                       # absent shard: all fill
        else:
            if len(tail) != n3 * 16 + 4:
                raise RuntimeError(f'{self.url}/c/{key}: index tail {len(tail)} B, expected {n3 * 16 + 4}')
            idx = np.frombuffer(tail[:n3 * 16], '<u8').reshape(self.n, self.n, self.n, 2)
        self.idx[sk] = idx
        return idx

    def chunk(self, k):
        """(raw bytes of the original's chunk k, compressed bytes read), or (None, 0) if the copy holds none of it."""
        I, f, n = self.inner, self.f, self.n
        out = np.full((self.ch,) * 3, self.fill, np.uint8)
        got = 0
        for dz in range(f):
            for dy in range(f):
                for dx in range(f):
                    g = (k[0] * f + dz, k[1] * f + dy, k[2] * f + dx)
                    if any(g[d] * I >= self.shape[d] for d in range(3)):
                        continue
                    sk = tuple(v // n for v in g)
                    idx = self.index(sk)
                    if idx is None:
                        continue
                    off, nb = (int(v) for v in idx[g[0] % n, g[1] % n, g[2] % n])
                    if off == EMPTY:
                        continue
                    url = f'{self.url}/c/{sk[0]}/{sk[1]}/{sk[2]}'
                    comp = http_get(url, f'{off}-{off + nb - 1}')
                    if comp is None or len(comp) != nb:
                        raise RuntimeError(f'{url}: inner chunk {g} read gave {None if comp is None else len(comp)}'
                                           f' of {nb} B')
                    out[dz * I:(dz + 1) * I, dy * I:(dy + 1) * I, dx * I:(dx + 1) * I] = \
                        np.frombuffer(self.dec(comp, I ** 3), np.uint8).reshape(I, I, I)
                    got += nb
        return (out.tobytes(), got) if got else (None, 0)


def open_source(src, level):
    """(.zattrs dict, .zgroup bytes, .zarray bytes, Copy or None) from the original, or its copy if it is gone."""
    za = http_get(src + '/.zattrs')
    if za is not None:
        return (json.loads(za), http_get(src + '/.zgroup'), http_get(f'{src}/{level}/.zarray'), None)
    curl = copy_of(src)
    root = http_get(curl + '/zarr.json')
    if root is None:
        raise SystemExit(f'fetch_ct: HTTP 404 (or 403) for {src}/.zattrs and for its copy {curl}/zarr.json: '
                         'neither is served')
    ms = dict(json.loads(root)['attributes']['ome']['multiscales'][0], version='0.4')
    copy = Copy(f'{curl}/{level}', 128)
    zarray = json.dumps(dict(shape=list(copy.shape), chunks=[128] * 3, dtype='|u1', fill_value=copy.fill, order='C',
                             filters=None, dimension_separator='/', compressor=None, zarr_format=2), indent=4)
    return {'multiscales': [ms]}, b'{\n    "zarr_format": 2\n}', zarray.encode(), copy


def load_grid(d):
    g = np.stack([tifffile.imread(Path(d) / f'{c}.tif').astype(np.float64) for c in 'xyz'], -1)
    v = np.all(np.isfinite(g), -1) & ~np.all(g == -1, -1) & (g[..., 2] >= 0)
    return g, v


def touched(meshes, ch, pad):
    keys = set()
    for m in meshes:
        g, v = load_grid(m)
        p = g[v]
        for dz in (-pad, 0, pad):
            for dy in (-pad, 0, pad):
                for dx in (-pad, 0, pad):
                    q = np.floor((p[:, ::-1] + np.array([dz, dy, dx])) / ch).astype(int)   # (z, y, x) keys
                    keys |= set(map(tuple, np.unique(q, axis=0)))
    return keys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('root', type=Path)
    ap.add_argument('meshes', type=Path, nargs='+')
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--level', type=int, default=2)
    ap.add_argument('--pad', type=int, default=24)
    ap.add_argument('--max-gb', type=float, default=40)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args(argv)
    root, src = a.root, a.src.rstrip('/')
    (root / '0').mkdir(parents=True, exist_ok=True)
    meta, zgroup, za, copy = open_source(src, a.level)
    ms = meta['multiscales'][0]
    d = dict(ms['datasets'][a.level])
    d['path'] = '0'
    ms['datasets'] = [d]
    ms['name'] = f'{src.rsplit("/", 1)[-1]} re-rooted: 0 = source level {a.level}, touched chunks only'
    (root / '.zattrs').write_text(json.dumps(meta, indent=1))
    (root / '.zgroup').write_bytes(zgroup)
    (root / '0' / '.zarray').write_bytes(za)
    zj = json.loads(za)
    ch = zj['chunks'][0]
    assert zj['chunks'] == [ch] * 3, zj['chunks']
    shp = zj['shape']
    keys = sorted(k for k in touched(a.meshes, ch, a.pad) if all(0 <= k[i] < -(-shp[i] // ch) for i in range(3)))
    est = len(keys) * ch ** 3 * np.dtype(zj['dtype']).itemsize / 1e9
    print(len(keys), 'chunks, at most', round(est, 1), 'GB', flush=True)
    if est > a.max_gb:
        raise SystemExit(f'fetch_ct: {est:.1f} GB > --max-gb {a.max_gb}')

    def get(k):
        rel = f'{k[0]}/{k[1]}/{k[2]}'
        dst = root / '0' / rel
        if dst.exists():
            return 0, True
        dst.parent.mkdir(parents=True, exist_ok=True)
        if copy is not None:
            b, _ = copy.chunk(k)
            if b is None:
                return 0, False                              # the copy holds none of it: fill value 0
        else:
            for i in range(6):
                try:
                    b = urllib.request.urlopen(f'{src}/{a.level}/{rel}', timeout=60).read()
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        return 0, False                      # fill value 0, as zarr reads it
                    time.sleep(2 ** i)
                except Exception:                            # noqa: BLE001 (retry any network error)
                    time.sleep(2 ** i)
            else:
                raise RuntimeError(f'fetch failed {k}')
        tmp = dst.with_suffix('.part')
        tmp.write_bytes(b)
        tmp.replace(dst)
        return len(b), True

    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(get, keys))
    info = dict(src=src, read_from=copy.url if copy is not None else f'{src}/{a.level}', level=a.level,
                pad_vx=a.pad, meshes=[str(m) for m in a.meshes], n_chunks=len(keys),
                n_missing_remote=sum(not r[1] for r in res), gb=round(sum(r[0] for r in res) / 1e9, 2),
                seconds=round(time.time() - t0, 1))
    (root / 'fetch.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
