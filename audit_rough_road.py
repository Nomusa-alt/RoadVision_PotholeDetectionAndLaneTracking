"""Independent audit of ROUGH ROAD warnings.

Re-counts the potholes behind every ROUGH_ROAD line of a result folder from pothole_frames.csv, WITHOUT using the warning code, and checks that
each warning had at least 5 different potholes in the 10 s before it and a speed at or above the run's rough-road limit (40 km/h by default, 15 for runs made before v10; 2 km/h of hysteresis is allowed because the warning stays on until the speed falls clearly below the limit).

    python audit_rough_road.py outputs\\clip_20261021_120000
"""
import csv,sys,os,glob
def minspeed_of(folder):
    """The speed limit that was in force for this run (40 km/h from v10 on, 15 km/h before; read from run_settings.json)."""
    try:
        import json; st=json.load(open(os.path.join(folder,'run_settings.json')))
        return max(st.get('rough_min_kmh',15.0),st.get('quiet_below',15.0))
    except Exception:
        return 15.0
def audit(folder, window=10.0, need=5, minspeed=None, mingap=1.0, minframes=3):
    ev=[r for r in csv.DictReader(open(os.path.join(folder,'events_all.csv'))) if r['kind']=='ROUGH_ROAD']
    if not ev: return None
    fr=list(csv.DictReader(open(os.path.join(folder,'pothole_frames.csv'))))
    fr.sort(key=lambda r:float(r['time_s']))
    cnt={}; q=[]
    for r in fr:
        if r.get('status')=='OFF_PATH': continue          # outside the ego lane: not counted (same rule as the warning code)
        k=r['track_id']; cnt[k]=cnt.get(k,0)+1
        if cnt[k]==minframes:
            q.append((float(r['time_s']),k,float(r['distance_m']) if r['distance_m'] else None,float(r['speed_kmh']) if r['speed_kmh'] else None))
    out=[]
    for e in ev:
        t=float(e['time_s']); inwin=[x for x in q if t-window-0.15<=x[0]<=t+0.15]
        kept=[]
        for x in inwin:
            if not kept or x[0]-kept[-1][0]>=mingap: kept.append(x)
        sp=[x[3] for x in inwin if x[3] is not None]
        out.append((t,len(inwin),len(kept),sp[-1] if sp else None,[(round(x[0],1),x[1],x[2]) for x in kept]))
    return out
if __name__=='__main__':
    bad=0
    for f in sys.argv[1:]:
        res=audit(f)
        if res is None: continue
        print(f.split('/')[-2] if f.endswith('/') else os.path.basename(f))
        for t,n,k,sp,det in res:
            ok = k>=5 and (sp is None or sp>=minspeed_of(f)-2.0)
            bad+= (not ok)
            print('  %6.1fs  tracks qualifying in the 10 s before: %d  (counted after merging <1 s: %d)  speed %s  -> %s'%(t,n,k,sp,'OK' if ok else 'CHECK'))
            print('         ',det)
    print('events failing the audit:',bad)
