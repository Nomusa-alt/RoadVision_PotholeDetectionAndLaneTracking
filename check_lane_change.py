"""Check lane changes against the RAW lane model.

Run lane_raw.py (or the 04B RAW COMBINED stage) first: it writes left_x_at_..pct / right_x_at_..pct columns, the position of each lane line at fixed rows
of the picture. This script then finds the moments when BOTH lines move at least 0.6 lane widths the same way: a real lane change.

    python check_lane_change.py lane_raw_frames.csv
"""
import csv,sys,numpy as np
_SEEN={}
def load(f):
    rows=list(csv.DictReader(open(f))); T=np.array([float(r['time_s']) for r in rows])
    best=None
    for k in rows[0]:
        if k.startswith('left_x_at_'):
            tag=k[len('left_x_at_'):]
            L=np.array([float(r['left_x_at_'+tag]) if r['left_x_at_'+tag] else np.nan for r in rows]); R=np.array([float(r['right_x_at_'+tag]) if r['right_x_at_'+tag] else np.nan for r in rows])
            cov=np.mean(~np.isnan(L)&~np.isnan(R))
            if best is None or cov>best[0]: best=(cov,tag,L,R)
    if not _SEEN.get(f): print('  using image row',best[1],'both lines present in %.0f%% of frames'%(100*best[0])); _SEEN[f]=1
    return T,best[2],best[3]
def med(a,t,t0,t1):
    m=(t>=t0)&(t<t1); v=a[m]; v=v[~np.isnan(v)]
    return (np.median(v),len(v)) if len(v)>=4 else (np.nan,len(v))
def find(f,win=0.6,gap=0.4):
    t,L,R=load(f); out=[]; last=-99
    for tt in np.arange(win,t[-1]-win-gap,0.1):
        l0,_=med(L,t,tt-win,tt); r0,_=med(R,t,tt-win,tt); l1,_=med(L,t,tt+gap,tt+gap+win); r1,_=med(R,t,tt+gap,tt+gap+win)
        if np.isnan([l0,r0,l1,r1]).any(): continue
        w=r0-l0
        if w<=0.05: continue
        dl=(l1-l0)/w; dr=(r1-r0)/w
        if abs(dl)>=0.6 and abs(dr)>=0.6 and dl*dr>0 and tt-last>=4:
            out.append((round(float(tt+gap/2),1),'LEFT' if dl<0 else 'RIGHT',round(float(dl),2),round(float(dr),2))); last=tt
    return out
if __name__=='__main__':
    for f in sys.argv[1:]:
        t,L,R=load(f); print(f,'-', len(t),'frames')
        print('  raw-boundary jumps (both lines move >=0.6 lane width the same way):',find(f))
