"""Local export-relative displacement limiter for a half-strength native snap."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from .damp import damp, topology
from .io import read_tifxyz, write_tifxyz

FACTORS = np.array([.5, .25, .125, .0625, .03125, .015625, .0078125, .00390625, 0.])


def bad_vertices(export, candidate):
    """Same triangles and nonpositive-dot rule as damp.topology, with node locations."""
    v = np.isfinite(export).all(-1)
    q = v[:-1,:-1] & v[:-1,1:] & v[1:,:-1] & v[1:,1:]
    y,x = np.nonzero(q)
    seeds = np.zeros(v.shape, bool)
    count = 0
    for offsets in [((0,0),(0,1),(1,0)), ((1,1),(1,0),(0,1))]:
        a,b,c = [export[y+dy,x+dx] for dy,dx in offsets]
        d,e,f = [candidate[y+dy,x+dx] for dy,dx in offsets]
        na,nb = np.cross(b-a,c-a),np.cross(e-d,f-d)
        bad = (np.linalg.norm(na,axis=1)>0) & (np.einsum('ij,ij->i',na,nb)<=0)
        count += int(bad.sum())
        for dy,dx in offsets: seeds[y[bad]+dy,x[bad]+dx] = True
    return seeds,count


def bits_equal(a,b):
    """Compare coordinates as written by native tifxyz I/O, including invalid -1."""
    def bits(x):
        good=np.isfinite(x).all(-1)
        return np.where(good[...,None],x,-1).astype(np.float32).view(np.uint32)
    return np.array_equal(bits(a),bits(b))


def limit(export, snapped):
    plain,missing = damp(export,snapped,.5)
    plain = plain.astype(np.float32).astype(float)
    candidate=plain.copy(); level=np.zeros(export.shape[:2],np.uint8)
    valid=np.isfinite(export).all(-1); both=valid & np.isfinite(snapped).all(-1)
    history=[]; reason='iteration_limit'
    for sweep in range(65):
        seeds,n = bad_vertices(export,candidate)
        assert n==topology(export,candidate)['reversed_or_collapsed']
        limited=level>0
        history.append(dict(sweep=sweep,bad_triangles=n,limited_nodes=int(limited.sum())))
        if limited.sum()>.01*valid.sum():reason='limited_share_exceeded';break
        if n==0:reason='clear';break
        if sweep==64:break
        ring=binary_dilation(seeds,structure=np.ones((3,3),bool),border_value=0) & both
        change=ring & (level<len(FACTORS)-1)
        if not change.any():reason='no_factor_change';break
        level[change]+=1
        candidate[change]=(export[change]+FACTORS[level[change],None]*(snapped[change]-export[change])).astype(np.float32)
    report=topology(export,candidate)
    report.update(rule='L1',reason=reason,limited_nodes=int((level>0).sum()),
                  limited_share=float((level>0).sum()/valid.sum()) if valid.any() else 0.,
                  outside_bit_identical=bits_equal(candidate[level==0],plain[level==0]),
                  missing_snap_nodes=int(missing.sum()),history=history,
                  confidence='local orientation check only; winding identity and global crossings untested')
    report['criteria']={'A1':'PASS' if not any(report[k] for k in ['reversed_or_collapsed','new_valid_nodes','lost_valid_nodes']) else 'FAIL',
                        'A2':'PASS' if report['outside_bit_identical'] else 'FAIL',
                        'A3':'PASS' if report['limited_share']<=.01 else 'FAIL'}
    return candidate,FACTORS[level],missing,report


def convert(export_path,snap_path,output):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    a,ma=read_tifxyz(export_path);b,mb=read_tifxyz(snap_path)
    if ma.get('scale')!=mb.get('scale'):raise ValueError('native grid scale differs')
    c,f,missing,report=limit(a,b)
    displacement=np.linalg.norm(c-a,axis=-1)
    report['displacement_vox_median_p95_max']=np.nanquantile(displacement,[.5,.95,1]).tolist()
    write_tifxyz(output,c,ma,extra={'limited_snap':report},channels={
        'snap_missing':missing.astype(np.uint8),'snap_fraction':f.astype(np.float32),
        'limited':(f<.5).astype(np.uint8),'displacement':displacement.astype(np.float32)})
    reload,meta=read_tifxyz(output)
    if not bits_equal(c,reload):raise ValueError('written coordinates changed')
    report['format_reload']='PASS'
    report['reloaded_guard']=topology(a,reload)
    report['scale_preserved']=ma.get('scale')==meta.get('scale')
    (output/'limiter.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def selftest():
    y,x=np.mgrid[0:101,0:101];a=np.stack([np.zeros_like(x),y,x],-1).astype(float)
    b=a.copy();b[...,0]+=4
    c,f,_,r=limit(a,b);p,_=damp(a,b)
    assert bits_equal(c,p) and np.all(f==.5) and r['reason']=='clear'
    b=a.copy();b[50,50,2]+=6
    p,_=damp(a,b);assert topology(a,p)['reversed_or_collapsed']>0
    c,f,_,r=limit(a,b)
    assert r['reversed_or_collapsed']==0, r
    c2,f2,_,r2=limit(a,b);assert bits_equal(c,c2) and np.array_equal(f,f2) and r==r2
    return {'A4':'PASS','planted_before':topology(a,p),'planted_after':r,'fold_free_unchanged':True}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('export',type=Path,nargs='?');ap.add_argument('snapped',type=Path,nargs='?');ap.add_argument('out',type=Path,nargs='?')
    ap.add_argument('--selftest',action='store_true');args=ap.parse_args()
    if args.selftest:print(json.dumps(selftest(),indent=2));return
    if not all([args.export,args.snapped,args.out]):ap.error('export snapped out required')
    r=convert(args.export,args.snapped,args.out);print(json.dumps(r,indent=2))
    if 'FAIL' in r['criteria'].values():raise SystemExit(2)


if __name__=='__main__':main()
