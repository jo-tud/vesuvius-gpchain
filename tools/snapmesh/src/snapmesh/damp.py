"""Damp an existing snap on the same native grid; no truth or image inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
from .io import read_tifxyz, write_tifxyz


class TopologyGuardError(ValueError):
    """A retained candidate failed the local guard, with its measured report."""

    def __init__(self, report):
        self.report = dict(report)
        super().__init__('local topology guard failed: '+json.dumps(self.report))


def damp(export, snapped, fraction=0.5):
    if export.shape != snapped.shape or export.ndim != 3 or export.shape[-1] != 3:
        raise ValueError('matching H,W,3 native grids required')
    if not 0 <= fraction <= 1:
        raise ValueError('fraction must be in [0,1]')
    valid = np.isfinite(export).all(-1)
    both = valid & np.isfinite(snapped).all(-1)
    out = export.copy()
    out[both] += fraction * (snapped[both]-export[both])
    out[~valid] = np.nan
    return out, valid & ~both


def topology(export, candidate):
    valid = np.isfinite(export).all(-1)
    q = valid[:-1,:-1] & valid[:-1,1:] & valid[1:,:-1] & valid[1:,1:]
    def normals(p):
        a,b,c,d=p[:-1,:-1][q],p[:-1,1:][q],p[1:,:-1][q],p[1:,1:][q]
        return np.concatenate([np.cross(b-a,c-a),np.cross(c-d,b-d)])
    a,b=normals(export),normals(candidate)
    original=np.linalg.norm(a,axis=1)>0
    dot=np.einsum('ij,ij->i',a,b)
    return dict(valid_nodes=int(valid.sum()),new_valid_nodes=int((np.isfinite(candidate).all(-1)&~valid).sum()),
                lost_valid_nodes=int((valid&~np.isfinite(candidate).all(-1)).sum()),
                triangles=int(original.sum()),reversed_or_collapsed=int((original&(dot<=0)).sum()))


def convert(export_path, snap_path, output, fraction=.5):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    a,ma=read_tifxyz(export_path);b,mb=read_tifxyz(snap_path)
    if ma.get('scale')!=mb.get('scale'):raise ValueError('native grid scale differs')
    c,missing=damp(a,b,fraction)
    # Score/guard the float32 values that VC3D and the evaluator will reload.
    c=c.astype(np.float32).astype(float)
    report=topology(a,c);report.update(fraction=fraction,missing_snap_nodes=int(missing.sum()),
        confidence='uncalibrated; displacement and missing-snap flags only; winding identity untested')
    displacement=np.linalg.norm(c-a,axis=-1)
    report['displacement_vox_median_p95_max']=np.nanquantile(displacement,[.5,.95,1]).tolist()
    write_tifxyz(output,c,ma,extra={'damped_snap':report},channels={'snap_missing':missing.astype(np.uint8),'displacement':displacement.astype(np.float32)})
    reread,_=read_tifxyz(output)
    np.testing.assert_array_equal(reread,c)
    report['format_reload']='PASS'
    if report['new_valid_nodes'] or report['lost_valid_nodes'] or report['reversed_or_collapsed']:
        raise TopologyGuardError(report)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('export',type=Path);ap.add_argument('snapped',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--fraction',type=float,default=.5);a=ap.parse_args()
    print(json.dumps(convert(a.export,a.snapped,a.out,a.fraction),indent=2))


if __name__=='__main__':main()
