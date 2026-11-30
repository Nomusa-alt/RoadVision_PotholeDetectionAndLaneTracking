"""Automatic dashcam speed OCR with explicit uncertainty and km/h, KM/H, mph, MP/H support.
Usage: python auto_speed_v3.py VIDEO --out speed.csv [--debug debug.jpg] [--roi x0 y0 x1 y1]
Requires opencv-python, numpy, pytesseract and tesseract-ocr.
"""
import argparse, csv, re, collections, math
from pathlib import Path
import cv2
import numpy as np
import pytesseract
import os
if os.environ.get('TESSERACT_CMD'):
    pytesseract.pytesseract.tesseract_cmd = os.environ['TESSERACT_CMD']     # Windows: path to tesseract.exe

# Require a unit: prevents reading arbitrary numbers as vehicle speeds.
PAT = re.compile(r'(?<!\d)(\d{1,3})\s*(K\s*M\s*[/\\|I1]?\s*H|K\s*P\s*H|M\s*P\s*[/\\|I1]?\s*H)', re.I)


def parse_speed(text):
    # OCR frequently inserts spaces or reads a slash as I, |, or 1.
    text = text.upper().replace('／','/').replace('\\','/')
    found=[]
    for m in PAT.finditer(text):
        val=int(m.group(1)); u=re.sub(r'\s+', '', m.group(2))
        unit='mph' if u.startswith('MP') else 'kmh'
        if 0 <= val <= (180 if unit == 'mph' else 250):
            found.append((val,unit))
    return found


def variants(crop):
    if crop.size == 0: return
    gray=cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    scale=min(5.0,max(1.8,70/max(h,1)))
    g=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    g=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(g)
    yield cv2.copyMakeBorder(g,20,20,20,20,cv2.BORDER_CONSTANT,value=0)
    for thresh in (0, 135, 180):
        if thresh==0:
            _,mask=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        else:
            _,mask=cv2.threshold(g,thresh,255,cv2.THRESH_BINARY)
        yield cv2.copyMakeBorder(mask,20,20,20,20,cv2.BORDER_CONSTANT,value=0)


def ocr_candidates(crop, thorough=False):
    votes=collections.Counter()
    for k,im in enumerate(variants(crop)):
        if not thorough and k>0: break
        for psm in ((7, 6) if thorough else (7,)):
            try:
                txt=pytesseract.image_to_string(im,config=f'--psm {psm} -c tessedit_char_whitelist=0123456789kmhKMPH/|I ',timeout=8)
            except (RuntimeError, pytesseract.TesseractError):
                continue
            for val,unit in parse_speed(txt): votes[(val,unit)]+=1
    return votes


def roi_windows(w,h):
    # First look in the bottom overlays, including the final 10 pixels.
    # Multiple horizontal windows ensure other telemetry cannot steal a digit.
    for y0,y1 in [(int(h*.93),h),(int(h*.85),h)]:
        for x0,x1 in [(int(w*.35),int(w*.90)),(int(w*.15),int(w*.75)),(0,w)]:
            yield (x0,y0,x1,y1)


def auto_roi(cap, fps, n, debug=False):
    sample_times=[.12,.50,.84]
    H=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); W=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    results=[]
    for frac in sample_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n-1,int(frac*n)))
        ok,frame=cap.read()
        if not ok: continue
        for box in roi_windows(W,H):
            x0,y0,x1,y1=box
            votes=ocr_candidates(frame[y0:y1,x0:x1])
            if votes:
                (val,unit),count=votes.most_common(1)[0]
                results.append((box,unit,val,count,frac))
    if not results:
        return None
    # Favor repeated unit matches on multiple timestamps; prefer smaller windows.
    ranked=[]
    for box in set(r[0] for r in results):
        hits=[r for r in results if r[0]==box]
        units=collections.Counter(r[1] for r in hits)
        unit=units.most_common(1)[0][0]
        hits=[r for r in hits if r[1]==unit]
        unique=len(set(r[4] for r in hits))
        area=(box[2]-box[0])*(box[3]-box[1])/(W*H)
        score=unique*10+sum(min(3,r[3]) for r in hits)-area*10
        ranked.append((score,box,unit,unique))
    _,box,unit,seen=max(ranked,key=lambda r:r[0])
    if seen < 2:
        print('WARNING: speed ROI matched in only one sampled frame; verify output carefully.')
    return box,unit,seen


def read_frame(frame,box):
    x0,y0,x1,y1=box
    votes=ocr_candidates(frame[y0:y1,x0:x1],thorough=True)
    if not votes: return None,None,0
    (val,unit),cnt=votes.most_common(1)[0]
    return val,unit,cnt


def temporal_filter(raw, max_accel_kmh_s=12):
    # Reject isolated outliers using both neighbours, and avoid filling long gaps.
    values=list(raw); n=len(values)
    cleaned=values[:]
    for i in range(1,n-1):
        a,b,c=values[i-1:i+2]
        if a is None or b is None or c is None: continue
        if abs(a-c)<=12 and abs(b-(a+c)/2)>max(12,0.35*max(a,c)):
            cleaned[i]=None
    # Physically implausible jumps without confirmation are rejected.
    for i in range(1,n):
        if cleaned[i] is None: continue
        previous=next((cleaned[j] for j in range(i-1,max(-1,i-4),-1) if cleaned[j] is not None),None)
        if previous is None: continue
        if abs(cleaned[i]-previous)>max_accel_kmh_s*max(1,i-(next((j for j in range(i-1,max(-1,i-4),-1) if cleaned[j] is not None),i-1))):
            # Preserve if following observation confirms the new speed.
            following=values[i+1] if i+1<n else None
            if following is None or abs(following-cleaned[i])>8:
                cleaned[i]=None
    return cleaned


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('video'); ap.add_argument('--out',default='speed.csv')
    ap.add_argument('--roi',nargs=4,type=int,help='Optional manual override x0 y0 x1 y1')
    ap.add_argument('--every',type=float,default=1.0)
    ap.add_argument('--debug',default=None,help='Save sample frame with detected ROI')
    ap.add_argument('--min-votes',type=int,default=1)
    args=ap.parse_args()
    if args.every<=0: ap.error('--every must be positive')
    cap=cv2.VideoCapture(args.video)
    if not cap.isOpened(): raise SystemExit('Cannot open video: '+args.video)
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W=int(cap.get(3)); H=int(cap.get(4))
    if n<1: raise SystemExit('Video has no frames')
    if args.roi:
        box=tuple(args.roi); unit=None
    else:
        detected=auto_roi(cap,fps,n)
        if detected is None:
            raise SystemExit('No reliable speed overlay located. Speed remains UNKNOWN; use --roi only after inspecting video.')
        box,unit,seen=detected
        print(f'Auto ROI: {box}, unit={unit}, matched sampled frames={seen}')
    x0,y0,x1,y1=box
    if not (0<=x0<x1<=W and 0<=y0<y1<=H):
        raise SystemExit(f'Invalid ROI {box} for video {W}x{H}')
    if args.debug:
        cap.set(cv2.CAP_PROP_POS_FRAMES,min(n-1,int(n*.35)))
        ok,frame=cap.read()
        if ok:
            cv2.rectangle(frame,(x0,y0),(x1-1,y1-1),(0,255,0),3)
            cv2.imwrite(args.debug,frame)
    step=max(1,round(args.every*fps))
    readings=[]
    for k in range(0,n,step):
        cap.set(cv2.CAP_PROP_POS_FRAMES,k)
        ok,frame=cap.read()
        if not ok: continue
        v,u,votes=read_frame(frame,box)
        if unit and u and u!=unit: v=None
        if not unit and u: unit=u
        if votes<args.min_votes: v=None
        readings.append((k/fps,v,u,votes))
    cap.release()
    raw=[r[1] for r in readings]
    filtered=temporal_filter(raw)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    with open(args.out,'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['time_s','shown_value','unit','speed_kmh','source','ocr_votes'])
        for (t,raw_v,raw_u,votes),val in zip(readings,filtered):
            speed=round(val*(1.609344 if unit=='mph' else 1),2) if val is not None else ''
            writer.writerow([f'{t:.3f}',raw_v if raw_v is not None else '',unit or raw_u or '',speed,'ocr' if val is not None else 'missing',votes])
    print(f'Output: {args.out} | {len(readings)} readings | valid: {sum(v is not None for v in filtered)} | missing/rejected: {sum(v is None for v in filtered)}')
    print('Check values against video. Do not use for safety decisions without speed validation.')

if __name__=='__main__': main()
