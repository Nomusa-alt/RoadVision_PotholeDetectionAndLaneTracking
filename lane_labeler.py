#!/usr/bin/env python3
"""
lane_labeler.py - label ego-lane boundaries INSIDE Google Colab (or any Jupyter), no installs beyond opencv/numpy.

Two classes (same as your lane model):
    0 = left_ego_boundary   the line on the LEFT  edge of the lane your car is driving in
    1 = right_ego_boundary  the line on the RIGHT edge of the lane your car is driving in

You click a few points along each line (from near the car up to the horizon); dashed lines are ONE continuous line drawn
through the dashes. Labels are saved as
    polylines/<frame>.json   the clicked points (normalised 0-1)  -> also usable as ground truth for IoU evaluation
    labels/<frame>.txt       YOLO-seg polygons (thick line)       -> training labels
Optionally every frame is PRE-FILLED with your current lane model's prediction so you only fix mistakes.

Colab usage
    import lane_labeler as LL
    LL.extract_frames('/content/drive/MyDrive/LaneDataset/videos', '/content/drive/MyDrive/LaneDataset/frames', every_s=1.0)
    lab = LL.LaneLabeler('/content/drive/MyDrive/LaneDataset', model_path='lane_model_best.pt')   # model_path optional
    lab.show()
    ...
    LL.export_yolo('/content/drive/MyDrive/LaneDataset', '/content/drive/MyDrive/LaneDataset/yolo', val_prefixes=['LaneTracking_2'])
"""
import base64, glob, json, os, random, shutil
import cv2
import numpy as np

CLASS_NAMES = {0: 'left_ego_boundary', 1: 'right_ego_boundary'}


# ---------------------------------------------------------------------------------------------------------------- frames
def extract_frames(videos_dir, frames_dir, every_s=1.0, max_per_video=80, min_diff=6.0, max_width=1280):
    """Save one frame every `every_s` seconds from every video in videos_dir (skips near-duplicates).
    Names: <videoname>_<seconds*100>.jpg  -> the video name is the prefix, so you can split train/val BY VIDEO later."""
    os.makedirs(frames_dir, exist_ok=True)
    vids = sorted(sum([glob.glob(os.path.join(videos_dir, e)) for e in ('*.mp4', '*.avi', '*.mov', '*.mkv', '*.MP4')], []))
    total = 0
    for v in vids:
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(every_s * fps)))
        stem = os.path.splitext(os.path.basename(v))[0].replace(' ', '_')
        # spread evenly if the clip is long
        idxs = list(range(0, n, step))
        if len(idxs) > max_per_video:
            idxs = [idxs[int(i * len(idxs) / max_per_video)] for i in range(max_per_video)]
        last, saved = None, 0
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if not ok:
                continue
            if f.shape[1] > max_width:
                f = cv2.resize(f, (max_width, int(f.shape[0] * max_width / f.shape[1])))
            small = cv2.cvtColor(cv2.resize(f, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if last is not None and float(np.abs(small - last).mean()) < min_diff:
                continue                                    # almost the same picture as the previous kept frame
            last = small
            name = f'{stem}_{int(round(100 * i / fps)):06d}.jpg'
            cv2.imwrite(os.path.join(frames_dir, name), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
        cap.release()
        print(f'{os.path.basename(v)}: {saved} frames saved (from {n} frames, {n / fps:.0f} s)')
        total += saved
    print('total frames:', total)
    return total


# ---------------------------------------------------------------------------------------------------------------- labels
def polylines_to_yolo(polys, W, H, thickness_frac=0.012):
    """polys: {cls: [[x,y],...] normalised}. Returns YOLO-seg text lines (one thick-line polygon per class)."""
    lines = []
    th = max(3, int(round(thickness_frac * W)))
    for cls, pts in sorted(polys.items()):
        if len(pts) < 2:
            continue
        p = np.array([[x * W, y * H] for x, y in pts], np.float32)
        m = np.zeros((H, W), np.uint8)
        cv2.polylines(m, [p.astype(np.int32).reshape(-1, 1, 2)], False, 255, th, cv2.LINE_AA)
        cnts, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2)
        if len(c) < 3:
            continue
        coords = ' '.join(f'{x / W:.5f} {y / H:.5f}' for x, y in c)
        lines.append(f'{int(cls)} {coords}')
    return lines


def _prefill(model, img):
    """Your lane model's guess -> {cls: [[x,y],...]} (normalised). Lines are told apart by POSITION, not class name."""
    H, W = img.shape[:2]
    r = model.predict(img, imgsz=640, conf=0.20, verbose=False)[0]
    if r.masks is None:
        return {}
    cands = []
    for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        m = cv2.resize(m, (W, H)) > 0.5
        ys, xs = np.where(m)
        if len(ys) < 60 or ys.max() - ys.min() < 0.05 * H:
            continue
        rows = np.linspace(ys.min(), ys.max(), 7)
        pts = []
        for y in rows:
            sel = np.abs(ys - y) <= 3
            if sel.sum() >= 2:
                pts.append([float(xs[sel].mean()) / W, float(y) / H])
        if len(pts) >= 3:
            near = ys > ys.min() + 0.6 * (ys.max() - ys.min())
            cands.append((float(c), float(xs[near].mean()) / W, pts))
    out = {}
    left = [c for c in cands if c[1] < 0.5]
    right = [c for c in cands if c[1] >= 0.5]
    if left:
        out[0] = max(left, key=lambda c: c[0])[2]
    if right:
        out[1] = max(right, key=lambda c: c[0])[2]
    return out


# ---------------------------------------------------------------------------------------------------------------- widget
HTML = r"""
<div id="LL" style="font-family:sans-serif;max-width:980px">
 <div id="LLbar" style="margin:4px 0">
  <button id="bL" style="background:#1e88e5;color:#fff;padding:6px 10px">1 LEFT boundary (class 0)</button>
  <button id="bR" style="background:#fb8c00;color:#fff;padding:6px 10px">2 RIGHT boundary (class 1)</button>
  <button id="bU">Undo point (Z)</button> <button id="bC">Clear this line (C)</button>
  <button id="bP">&larr; Prev (P)</button>
  <button id="bS" style="background:#43a047;color:#fff;padding:6px 14px"><b>Save &amp; next (S)</b></button>
  <button id="bN">No lane visible (N)</button> <button id="bK">Skip (K)</button>
 </div>
 <div id="LLinfo" style="margin:4px 0;font-size:14px"></div>
 <canvas id="LLc" style="border:1px solid #888;cursor:crosshair;max-width:100%"></canvas>
 <div style="font-size:12px;color:#555">Click points along the line from near the car up toward the horizon (4-6 points). Dashed line = one continuous line through the dashes.
  Only label the lane YOUR car is in. If a boundary is not visible, leave it empty. Keys work when the picture is focused (click it once).</div>
</div>
<script>
(function(){
const inv = (name, args) => google.colab.kernel.invokeFunction(name, args, {}).then(r => r.data['application/json']);
let cur = null, cls = 0, img = new Image(), polys = {0:[],1:[]}, idx = %START%;
const cv = document.getElementById('LLc'), ctx = cv.getContext('2d');
const info = document.getElementById('LLinfo');
const COL = {0:'#1e88e5', 1:'#fb8c00'};
function draw(){
  if(!cur) return;
  ctx.drawImage(img,0,0,cv.width,cv.height);
  for (const k of [0,1]) {
    const p = polys[k]; if(!p.length) continue;
    ctx.strokeStyle = COL[k]; ctx.fillStyle = COL[k]; ctx.lineWidth = 3;
    ctx.beginPath();
    p.forEach((q,i)=>{ const x=q[0]*cv.width, y=q[1]*cv.height; i?ctx.lineTo(x,y):ctx.moveTo(x,y); });
    ctx.stroke();
    p.forEach(q=>{ ctx.beginPath(); ctx.arc(q[0]*cv.width,q[1]*cv.height,4,0,7); ctx.fill(); });
  }
  document.getElementById('bL').style.outline = cls==0?'3px solid #000':'none';
  document.getElementById('bR').style.outline = cls==1?'3px solid #000':'none';
}
function setInfo(){ info.innerHTML = '<b>'+cur.name+'</b> &nbsp; frame '+(idx+1)+' / '+cur.n+' &nbsp; | &nbsp; labelled: '+cur.done+' &nbsp; no-lane: '+cur.neg+' &nbsp; skipped: '+cur.skipped+' &nbsp; | this frame: <b style="color:'+({saved:'#2e7d32',neg:'#1565c0',skip:'#c62828'}[cur.status]||'#555')+'">'+({saved:'SAVED with lines',neg:'NO LANE (negative)',skip:'SKIPPED - no label'}[cur.status]||cur.status)+'</b>'+(cur.prefilled?' (pre-filled by model - check it!)':''); }
async function load(i){
  const r = await inv('LL_get', [i]);
  if(!r) return;
  cur = r; idx = r.idx; polys = {0:(r.polys['0']||[]), 1:(r.polys['1']||[])};
  img = new Image(); img.onload = ()=>{ cv.width = img.width; cv.height = img.height; draw(); setInfo(); cv.focus(); };
  img.src = 'data:image/jpeg;base64,'+r.img;
}
async function save(kind){
  if (kind=='save' && !(polys[0].length>=2 || polys[1].length>=2)) {
    info.innerHTML = '<b style="color:#c62828">Nothing to save: this frame has no line with 2+ points.</b> Draw the lines, or press N (no lane visible) or K (skip).';
    return;
  }
  await inv('LL_save', [idx, kind, JSON.stringify(polys)]);
  await load(idx+1 < cur.n ? idx+1 : idx);
}
cv.tabIndex = 0;
cv.addEventListener('click', e=>{
  const b = cv.getBoundingClientRect();
  const x = (e.clientX-b.left)/b.width, y=(e.clientY-b.top)/b.height;
  polys[cls].push([x,y]); draw();
});
document.getElementById('bL').onclick=()=>{cls=0;draw();};
document.getElementById('bR').onclick=()=>{cls=1;draw();};
document.getElementById('bU').onclick=()=>{polys[cls].pop();draw();};
document.getElementById('bC').onclick=()=>{polys[cls]=[];draw();};
document.getElementById('bP').onclick=()=>{ if(idx>0) load(idx-1); };
document.getElementById('bS').onclick=()=>save('save');
document.getElementById('bN').onclick=()=>save('neg');
document.getElementById('bK').onclick=()=>save('skip');
cv.addEventListener('keydown', e=>{
  const k=e.key.toLowerCase();
  if(k=='1') cls=0; else if(k=='2') cls=1; else if(k=='z') polys[cls].pop(); else if(k=='c') polys[cls]=[];
  else if(k=='s'||k=='enter') {save('save');return;} else if(k=='n'){save('neg');return;} else if(k=='k'){save('skip');return;}
  else if(k=='p'||k=='arrowleft'){ if(idx>0) load(idx-1); return; }
  draw();
});
load(idx);
})();
</script>
"""


class LaneLabeler:
    def __init__(self, root, model_path=None, thickness_frac=0.012, display_width=960, shuffle=True, seed=0):
        self.root = root
        self.frames_dir = os.path.join(root, 'frames')
        self.labels_dir = os.path.join(root, 'labels')
        self.poly_dir = os.path.join(root, 'polylines')
        self.status_path = os.path.join(root, 'status.json')
        for d in (self.labels_dir, self.poly_dir):
            os.makedirs(d, exist_ok=True)
        self.frames = sorted(glob.glob(os.path.join(self.frames_dir, '*.jpg')))
        if not self.frames:
            raise SystemExit(f'no frames in {self.frames_dir} - run extract_frames first')
        if shuffle:                                 # mix videos so every session sees variety
            random.Random(seed).shuffle(self.frames)
        self.status = json.load(open(self.status_path)) if os.path.exists(self.status_path) else {}
        self.thick, self.dw = thickness_frac, display_width
        self.model = None
        if model_path:
            from ultralytics import YOLO
            self.model = YOLO(model_path)

    # -- state helpers
    def _name(self, i):
        return os.path.splitext(os.path.basename(self.frames[i]))[0]

    def _counts(self):
        v = list(self.status.values())
        return v.count('saved'), v.count('neg'), v.count('skip')

    def _first_todo(self):
        for i in range(len(self.frames)):
            if self._name(i) not in self.status:
                return i
        return 0

    # -- callbacks
    def get(self, i):
        i = max(0, min(int(i), len(self.frames) - 1))
        path = self.frames[i]
        img = cv2.imread(path)
        H, W = img.shape[:2]
        name = self._name(i)
        polys, prefilled = {}, False
        pj = os.path.join(self.poly_dir, name + '.json')
        if os.path.exists(pj):
            polys = {str(k): v for k, v in json.load(open(pj)).items()}
        elif self.model is not None and self.status.get(name) in (None, 'skip'):
            polys = {str(k): v for k, v in _prefill(self.model, img).items()}
            prefilled = bool(polys)
        s = cv2.resize(img, (self.dw, int(H * self.dw / W))) if W > self.dw else img
        ok, buf = cv2.imencode('.jpg', s, [cv2.IMWRITE_JPEG_QUALITY, 88])
        d, n_, k_ = self._counts()
        return dict(idx=i, n=len(self.frames), name=os.path.basename(path), img=base64.b64encode(buf).decode(),
                    polys=polys, prefilled=prefilled, status=self.status.get(name, 'not labelled yet'),
                    done=d, neg=n_, skipped=k_)

    def save(self, i, kind, polys_json):
        i = int(i)
        name = self._name(i)
        img = cv2.imread(self.frames[i])
        H, W = img.shape[:2]
        txt, pj = os.path.join(self.labels_dir, name + '.txt'), os.path.join(self.poly_dir, name + '.json')
        if kind == 'save':
            polys = {int(k): sorted(v, key=lambda p: -p[1]) for k, v in json.loads(polys_json).items() if len(v) >= 2}
            lines = polylines_to_yolo(polys, W, H, self.thick)
            if not lines:
                self.status[name] = 'skip'
                for p in (txt, pj):
                    if os.path.exists(p): os.remove(p)
            else:
                open(txt, 'w').write('\n'.join(lines) + '\n')
                json.dump({str(k): v for k, v in polys.items()}, open(pj, 'w'))
                self.status[name] = 'saved'
        elif kind == 'neg':
            open(txt, 'w').write('')                # empty label file = background-only image (a negative)
            if os.path.exists(pj): os.remove(pj)
            self.status[name] = 'neg'
        else:
            self.status[name] = 'skip'
            for p in (txt, pj):
                if os.path.exists(p): os.remove(p)
        json.dump(self.status, open(self.status_path, 'w'))
        return {'ok': True}

    def show(self):
        from IPython.display import HTML as H_, display, JSON
        from google.colab import output
        output.register_callback('LL_get', lambda i: JSON(self.get(i)))
        output.register_callback('LL_save', lambda i, k, p: JSON(self.save(i, k, p)))
        display(H_(HTML.replace('%START%', str(self._first_todo()))))
        d, n, s = self._counts()
        print(f'{len(self.frames)} frames | labelled {d} | no-lane {n} | skipped {s} | labels -> {self.labels_dir}')


# ---------------------------------------------------------------------------------------------------------------- export
def export_yolo(root, out_dir, val_prefixes=(), val_fraction=0.15, seed=0, include_negatives=True):
    """Copy labelled frames into YOLO folders. Videos whose name starts with a prefix in val_prefixes go to VAL entirely
    (split BY VIDEO so there is no leakage between neighbouring frames). If none given, whole videos are picked for val."""
    frames_dir, labels_dir = os.path.join(root, 'frames'), os.path.join(root, 'labels')
    st = json.load(open(os.path.join(root, 'status.json')))
    keep = ('saved', 'neg') if include_negatives else ('saved',)       # skipped frames are never exported
    items = [n for n, s in st.items() if s in keep
             and os.path.exists(os.path.join(frames_dir, n + '.jpg')) and os.path.exists(os.path.join(labels_dir, n + '.txt'))]
    n_skip = sum(1 for s in st.values() if s == 'skip')
    if os.path.isdir(out_dir):                                          # start clean, so a frame skipped later cannot linger
        for sub in ('images', 'labels'):
            shutil.rmtree(os.path.join(out_dir, sub), ignore_errors=True)
    def video_of(n): return n.rsplit('_', 1)[0]
    vids = sorted({video_of(n) for n in items})
    val_v = [v for v in vids if any(v.startswith(p) for p in val_prefixes)]
    if not val_v:
        k = max(1, int(round(val_fraction * len(vids))))
        val_v = random.Random(seed).sample(vids, k) if len(vids) > 1 else []
    for sp in ('train', 'val'):
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(out_dir, sub, sp), exist_ok=True)
    cnt = {'train': 0, 'val': 0}
    cls_cnt = {'train': [0, 0], 'val': [0, 0]}
    for n in items:
        sp = 'val' if video_of(n) in val_v else 'train'
        shutil.copy(os.path.join(frames_dir, n + '.jpg'), os.path.join(out_dir, 'images', sp, n + '.jpg'))
        shutil.copy(os.path.join(labels_dir, n + '.txt'), os.path.join(out_dir, 'labels', sp, n + '.txt'))
        cnt[sp] += 1
        for ln in open(os.path.join(labels_dir, n + '.txt')):
            if ln.strip(): cls_cnt[sp][int(ln.split()[0])] += 1
    yaml = (f'path: {out_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: left_ego_boundary\n  1: right_ego_boundary\n')
    open(os.path.join(out_dir, 'data.yaml'), 'w').write(yaml)
    print('videos in VAL:', val_v)
    print('images:', cnt, '| instances per class [left,right]:', cls_cnt)
    print(f'left out: {n_skip} skipped frames' + ('' if include_negatives else ' + no-lane negatives'))
    print('data.yaml ->', os.path.join(out_dir, 'data.yaml'))
    return out_dir
