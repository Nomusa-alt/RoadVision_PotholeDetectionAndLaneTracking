"""
RoadVision | Detection Studio - desktop app (Windows / Linux / macOS, CPU only).  Run:  python roadvision_app.py

Pick a dashcam video, choose a test stage (01 Raw / 02 Potholes / 03 Lanes / 04 Combined), press START TEST. 'Previous result' replays an earlier run. When it finishes, the result plays inside the
app (with the warning sounds on Windows) and the folder outputs/<video>_<time>/ holds result.mp4, the CSV logs and summary.txt.

It runs the same scripts you can run from a terminal (roadvision_core.py) - the app only gives them a window.
Research / demo use. Distances are estimates; not a safety device.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roadvision_core as core                                     # noqa: E402

SETTINGS = HERE / 'roadvision_settings.json'
BG = '#0a1020'          # window
PANEL = '#101a2f'       # cards
PANEL2 = '#0d1527'      # entry boxes, tables
LINE = '#1d2a47'
TX = '#e8eef9'
MU = '#8ea0bd'
GREEN = '#22c55e'
AMBER = '#f5b301'
RED = '#ef4444'
VIOLET = '#a78bfa'


def _load_settings():
    try:
        return json.load(open(SETTINGS))
    except Exception:
        return {}


def _first_existing(*paths):
    for p in paths:
        if p and os.path.isfile(str(p)):
            return str(p)
    return ''


class Player:
    """Plays result.mp4 inside a Tk label, fires the warning sounds at the event times (Windows: short beeps, no speech)."""

    def __init__(self, app, label, slider, time_var):
        self.app, self.label, self.slider, self.time_var = app, label, slider, time_var
        self.cap = None; self.fps = 30.0; self.n = 0; self.i = 0
        self.playing = False; self.events = []; self.next_ev = 0
        self.after_id = None; self.photo = None; self._seeking = False

    def load(self, path, events):
        import cv2
        self.stop()
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.events = sorted(events, key=lambda e: e['t'])
        self.slider.configure(to=max(1, self.n - 1))
        self.seek(0)

    def _show(self, frame):
        import cv2
        from PIL import Image, ImageTk
        lw, lh = max(100, self.label.winfo_width()), max(100, self.label.winfo_height())
        h, w = frame.shape[:2]
        k = min(lw / w, lh / h)
        if k < 1.0 or k > 1.0:
            frame = cv2.resize(frame, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.label.configure(image=self.photo)

    def seek(self, i):
        import cv2
        if self.cap is None:
            return
        self.i = int(max(0, min(i, self.n - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.i)
        ok, fr = self.cap.read()
        if ok:
            self._show(fr)
        t = self.i / self.fps
        self.next_ev = next((k for k, e in enumerate(self.events) if e['t'] > t), len(self.events))
        self.app._last_pothole_beep = -1e9
        self._update_ui()

    def _update_ui(self):
        self._seeking = True
        self.slider.set(self.i)
        self._seeking = False
        self.time_var.set(f'{self.i / self.fps:6.1f} s / {self.n / self.fps:6.1f} s')
        try:
            self.app.show_latest(self.events[self.next_ev - 1] if self.next_ev > 0 else None)
            self.app.show_playhead(self.i / self.fps)
        except Exception:
            pass

    def toggle(self):
        if self.cap is None:
            return
        if self.playing:
            self.stop()
        else:
            if self.i >= self.n - 1:
                self.seek(0)
            self.playing = True
            self._step(time.time())

    def stop(self):
        self.playing = False
        if self.after_id is not None:
            try:
                self.label.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

    def _step(self, t_start):
        if not self.playing or self.cap is None:
            return
        ok, fr = self.cap.read()
        if not ok:
            self.playing = False
            return
        self._show(fr)
        self.i += 1
        t = self.i / self.fps
        while self.next_ev < len(self.events) and self.events[self.next_ev]['t'] <= t:
            self.app.fire_sound(self.events[self.next_ev])
            self.next_ev += 1
        self._update_ui()
        delay = max(1, int(1000 / self.fps))
        self.after_id = self.label.after(delay, lambda: self._step(t_start))


BLUE = '#2f7bff'
STAGE_OFF = PANEL
CARD_LINE = LINE
VIDEO_BG = '#050a15'
NAVY = TX
# three warnings (capitals) and the rest is information (small letters)
KIND_NAME = {'POTHOLE': 'WARNING: POTHOLE AHEAD', 'ROUGH_ROAD': 'WARNING: ROUGH ROAD', 'LDW': 'WARNING: LANE DRIFT',
             'LANE_CHANGE': 'Information: lane changed', 'DETECTED': 'Information: pothole detected'}
KIND_COLOR = {'POTHOLE': '#ff6b6b', 'ROUGH_ROAD': '#ff6b6b', 'LDW': '#ff6b6b', 'LANE_CHANGE': '#6ea3ff', 'DETECTED': MU}
DOT_COLOR = {'POTHOLE': AMBER, 'ROUGH_ROAD': RED, 'LANE_CHANGE': BLUE, 'LDW': VIOLET}
STAGES = (('Detect', '01', 'RAW', 'Raw: detection boxes only'),
          ('Pothole', '02', 'POTHOLES', 'Potholes + warnings'),
          ('Lane', '03', 'LANES', 'Lane tracking'),
          ('LaneRaw', '03B', 'RAW LANES', 'Raw lane model only'),
          ('Combined', '04', 'COMBINED', 'Combined system'),
          ('CombinedRaw', '04B', 'RAW COMBINED', 'Raw potholes + raw lanes'))
LANE_LEN = {'Short': -0.30, 'Normal': -0.20, 'Long': 0.06}      # drawing only: how much of the far end of the lane corridor is shown
SECTION_ORDER = ('video', 'mode', 'pm', 'lm', 'speed', 'lane', 'cam', 'qual')


class App:
    def __init__(self, root):
        self.root = root
        root.title('RoadVision | Detection Studio')
        root.geometry(f'1280x{min(820, root.winfo_screenheight() - 90)}')
        root.minsize(1100, 680)
        try: root.state('zoomed')            # start maximised on Windows so the video pane is as large as the screen allows
        except Exception: pass
        root.configure(bg=BG)
        st = _load_settings()
        self.q = queue.Queue()
        self.runner = None
        self.result = None
        self.t_start = 0.0
        self.last_out = None
        v = tk.StringVar
        m0 = st.get('mode') if st.get('mode') in ('Detect', 'LaneRaw', 'Pothole', 'Lane', 'Combined', 'CombinedRaw') else 'Detect'
        self.mode = v(value=m0)
        self.stage = v(value=m0)
        self.lane_raw = tk.BooleanVar(value=(m0 == 'LaneRaw'))
        self.video = v(value='')
        self.pothole_model = v(value=st.get('pothole_model') or _first_existing(HERE / 'pothole_best.pt', HERE / 'best.pt'))
        self.lane_model = v(value=st.get('lane_model') or _first_existing(HERE / 'lane_model_ft1.pt', HERE / 'lane_model_best.pt'))
        self.speed_src = v(value=st.get('speed_src', 'const')); self.speed_const = v(value=st.get('speed_const', '30'))
        self.speed_csv = v(value='')
        self.quiet_below = v(value=st.get('quiet_below', '15')); self.switch_kmh = v(value=st.get('banner_below', '40')); self.rough_n = v(value=st.get('rough_n', '5')); self.rough_win = v(value=st.get('rough_win', '10')); self.rough_kmh = v(value=st.get('rough_kmh', '40')); self.lane_len = v(value=st.get('lane_len', 'Normal')); self.conf = v(value=st.get('conf', '0.30'))
        _pr = st.get('preset')
        self.preset = v(value=_pr if _pr in core.CAMERA_PRESETS else 'Typical dashcam (default estimates)')   # old/unknown saved name -> typical dashcam estimates
        self.height, self.pitch, self.hfov, self.hood, self.road_bottom = (v() for _ in range(5))
        self._preset_changed()
        self.ldw = tk.BooleanVar(value=True); self.cam_x = v(value='auto')
        self.imgsz = v(value=st.get('imgsz', '960')); self.lane_w = v(value=st.get('lane_w', '640')); self.lane_every = v(value=st.get('lane_every', '1')); self._pv_mtime = None; self._pv_photo = None
        self.sound = tk.BooleanVar(value=True);
        self.status = v(value='Choose a video to begin.')
        self._style()
        self._build()
        for var in (self.speed_src, self.speed_const):
            var.trace_add('write', lambda *a: self._update_speed_stat())
        self._mode_changed()
        root.after(100, self._poll)
        root.protocol('WM_DELETE_WINDOW', self._close)

    # ------------------------------------------------------------------------------------------------ layout
    def _style(self):
        s = ttk.Style()
        try:
            s.theme_use('clam')
        except Exception:
            pass
        r = self.root
        r.option_add('*TCombobox*Listbox.background', PANEL2); r.option_add('*TCombobox*Listbox.foreground', TX)
        r.option_add('*TCombobox*Listbox.selectBackground', BLUE); r.option_add('*TCombobox*Listbox.selectForeground', 'white')
        F = 'Segoe UI'
        s.configure('.', background=PANEL, foreground=TX, fieldbackground=PANEL2, bordercolor=LINE, lightcolor=PANEL, darkcolor=PANEL, troughcolor=LINE, font=(F, 9))
        s.configure('TFrame', background=PANEL); s.configure('TLabel', background=PANEL, foreground=TX, font=(F, 9))
        s.configure('TRadiobutton', background=PANEL, foreground=TX, font=(F, 9)); s.configure('TCheckbutton', background=PANEL, foreground=TX, font=(F, 9))
        for w_ in ('TRadiobutton', 'TCheckbutton'):
            s.configure(w_, indicatorbackground=PANEL2, indicatorforeground='#6ea3ff', indicatorcolor=PANEL2, upperbordercolor='#2a3b61', lowerbordercolor='#2a3b61')
            s.map(w_, background=[('active', PANEL)], indicatorbackground=[('selected', PANEL2), ('!selected', PANEL2)], indicatorcolor=[('selected', BLUE), ('!selected', PANEL2)],
                  foreground=[('active', TX)])
        s.configure('TButton', font=(F, 9, 'bold'), padding=(10, 5), background='#1a2745', foreground='#dbe6fa', bordercolor='#2a3b61', borderwidth=1, focuscolor=PANEL)
        s.map('TButton', background=[('active', '#243559'), ('disabled', PANEL2)], foreground=[('disabled', '#5d6d8c')])
        s.configure('TEntry', fieldbackground=PANEL2, foreground=TX, insertcolor=TX, bordercolor=LINE)
        s.configure('TCombobox', fieldbackground=PANEL2, background='#1a2745', foreground=TX, arrowcolor=TX, bordercolor=LINE, selectbackground=PANEL2, selectforeground=TX)
        s.map('TCombobox', fieldbackground=[('readonly', PANEL2)], foreground=[('readonly', TX)])
        s.configure('Hint.TLabel', background=PANEL, foreground=MU, font=(F, 8))
        s.configure('Cap.TLabel', background=PANEL, foreground=MU, font=(F, 8))
        s.configure('Horizontal.TProgressbar', background=BLUE, troughcolor='#1a2542', thickness=9, borderwidth=0)
        s.configure('TNotebook', background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        s.configure('TNotebook.Tab', padding=(18, 8), font=(F, 9, 'bold'), background=BG, foreground=MU, borderwidth=0)
        s.map('TNotebook.Tab', background=[('selected', PANEL)], foreground=[('selected', 'white')], lightcolor=[('selected', BLUE)], padding=[('selected', (18, 8))], expand=[('selected', (0, 0, 0, 0))])
        s.configure('Horizontal.TScale', background='#6ea3ff', troughcolor='#1c2946', bordercolor=LINE, lightcolor='#6ea3ff', darkcolor='#6ea3ff')
        s.configure('Treeview', rowheight=24, font=(F, 9), background=PANEL2, fieldbackground=PANEL2, foreground=TX, bordercolor=LINE)
        s.map('Treeview', background=[('selected', BLUE)], foreground=[('selected', 'white')])
        s.configure('Treeview.Heading', font=(F, 9, 'bold'), background='#16233f', foreground=MU, relief='flat')
        s.configure('Vertical.TScrollbar', background='#1a2745', troughcolor=BG, arrowcolor=MU, bordercolor=BG)
        s.configure('Horizontal.TScrollbar', background='#1a2745', troughcolor=BG, arrowcolor=MU, bordercolor=BG)

    def _build(self):
        r = self.root
        # ---- header band
        head = tk.Frame(r, bg='#0c142a', height=74); head.pack(side='top', fill='x'); head.pack_propagate(False)
        tk.Frame(r, bg=LINE, height=1).pack(side='top', fill='x')
        t = tk.Frame(head, bg='#0c142a'); t.pack(side='left', padx=22, pady=8)
        lg = tk.Frame(t, bg='#0c142a'); lg.pack(anchor='w')
        tk.Label(lg, text='ROAD', bg='#0c142a', fg='white', font=('Segoe UI', 21, 'bold')).pack(side='left')
        tk.Label(lg, text='VISION', bg='#0c142a', fg=BLUE, font=('Segoe UI', 21, 'bold')).pack(side='left')
        tk.Label(t, text='Detection Studio  \u2022  Research prototype', bg='#0c142a', fg=MU, font=('Segoe UI', 9)).pack(anchor='w')
        sb_ = tk.Frame(head, bg='#0c142a'); sb_.pack(side='right', padx=22)
        self.stage_btns = {}
        for key, num, name, _full in STAGES:
            b = tk.Button(sb_, text=f'{num} {name}', font=('Segoe UI', 9, 'bold'), fg='#b8c6de', bg=PANEL, activebackground=BLUE, activeforeground='white',
                          relief='flat', bd=0, highlightthickness=1, highlightbackground='#2a3b61', padx=13, pady=7, cursor='hand2', command=lambda k=key: self._pick_stage(k))
            b.pack(side='left', padx=3); self.stage_btns[key] = b
        # ---- bottom bar (packed before the body so START is always visible)
        tk.Frame(r, bg=LINE, height=1).pack(side='bottom', fill='x')
        bottom = tk.Frame(r, bg='#0b1326'); bottom.pack(side='bottom', fill='x', ipady=6)
        self.start_btn = tk.Button(bottom, text='\u25B6  START TEST', font=('Segoe UI', 11, 'bold'), fg='white', bg=BLUE, activebackground='#1f63e6', activeforeground='white',
                                   disabledforeground='#8fb0e8', relief='flat', bd=0, padx=26, pady=11, cursor='hand2', command=self.start)
        self.start_btn.pack(side='left', padx=(14, 0), pady=6)
        self.stop_btn = ttk.Button(bottom, text='Stop', command=self.stop, state='disabled'); self.stop_btn.pack(side='left', padx=(10, 4), ipady=4)
        ttk.Button(bottom, text='Results folder', command=self._open_folder).pack(side='left', padx=4, ipady=4)
        ttk.Button(bottom, text='Previous result', command=self._open_previous).pack(side='left', padx=4, ipady=4)
        col = tk.Frame(bottom, bg='#0b1326'); col.pack(side='left', fill='x', expand=True, padx=(16, 14))
        self.bar = ttk.Progressbar(col, maximum=100); self.bar.pack(fill='x', pady=(4, 2))
        tk.Label(col, textvariable=self.status, bg='#0b1326', fg=MU, font=('Segoe UI', 8), anchor='w').pack(fill='x')
        # ---- body
        body = tk.Frame(r, bg=BG); body.pack(fill='both', expand=True)
        outer = tk.Frame(body, bg=BG); outer.pack(side='left', fill='y', padx=(14, 0), pady=10); self._outer = outer
        cv = tk.Canvas(outer, width=350, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient='vertical', command=cv.yview)
        left = tk.Frame(cv, bg=BG); cv.create_window((0, 0), window=left, anchor='nw', width=350)
        left.bind('<Configure>', lambda e: cv.configure(scrollregion=cv.bbox('all')))
        cv.configure(yscrollcommand=sb.set); cv.pack(side='left', fill='y'); sb.pack(side='left', fill='y')

        def wheel(e):
            cv.yview_scroll(int(-e.delta / 120) if e.delta else (1 if e.num == 5 else -1), 'units')

        def bind_wheel(_e):
            cv.bind_all('<MouseWheel>', wheel); cv.bind_all('<Button-4>', wheel); cv.bind_all('<Button-5>', wheel)

        def unbind_wheel(_e):
            for ev in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                cv.unbind_all(ev)
        cv.bind('<Enter>', bind_wheel); cv.bind('<Leave>', unbind_wheel)
        right = tk.Frame(body, bg=BG); right.pack(side='left', fill='both', expand=True, padx=(14, 14), pady=(10, 0)); self._right = right
        self.sections = {}; self.sec_titles = {}
        TITLES = {'video': 'VIDEO', 'mode': 'TEST STAGE', 'pm': 'POTHOLE MODEL', 'lm': 'LANE MODEL', 'speed': 'VEHICLE SPEED',
                  'lane': 'LANE OPTIONS', 'cam': 'CAMERA (ESTIMATES)', 'qual': 'TEST SETTINGS'}
        self._sec_names = TITLES

        def section(key):
            outerf = tk.Frame(left, bg=BG)
            lab = tk.Label(outerf, text='', bg=BG, fg=MU, font=('Segoe UI', 9, 'bold'), anchor='w'); lab.pack(fill='x', pady=(0, 3))
            line = tk.Frame(outerf, bg=CARD_LINE); line.pack(fill='x')
            card = ttk.Frame(line, padding=10); card.pack(fill='x', padx=1, pady=1)
            self.sections[key] = outerf; self.sec_titles[key] = lab
            return card

        f = section('video')
        ttk.Button(f, text='Choose video', command=self._choose_video).pack(anchor='w')
        self.video_lbl = ttk.Label(f, text='no video selected', style='Hint.TLabel', wraplength=300); self.video_lbl.pack(anchor='w', pady=(6, 0))
        self.video_info = ttk.Label(f, text='', style='Hint.TLabel', wraplength=300); self.video_info.pack(anchor='w')

        f = section('mode')
        for key, num, _n, full in STAGES:
            row = ttk.Frame(f); row.pack(fill='x', pady=2)
            ttk.Radiobutton(row, text=f'{num}   {full}', variable=self.stage, value=key, command=self._stage_changed).pack(anchor='w')

        f = section('pm')
        ttk.Label(f, text='Pothole model (.pt)', style='Hint.TLabel').pack(anchor='w')
        self._file_row(f, self.pothole_model)
        f = section('lm')
        ttk.Label(f, text='Lane model (.pt)', style='Hint.TLabel').pack(anchor='w')
        self._file_row(f, self.lane_model)

        f = section('speed')
        row = ttk.Frame(f); row.pack(fill='x')
        ttk.Radiobutton(row, text='Assumed constant', variable=self.speed_src, value='const').pack(side='left')
        ttk.Entry(row, textvariable=self.speed_const, width=6).pack(side='left', padx=4); ttk.Label(row, text='km/h').pack(side='left')
        row = ttk.Frame(f); row.pack(fill='x', pady=(2, 0))
        ttk.Radiobutton(row, text='Speed CSV', variable=self.speed_src, value='csv').pack(side='left')
        ttk.Button(row, text='Browse', command=lambda: self._browse(self.speed_csv, [('CSV', '*.csv')])).pack(side='left', padx=4)
        ttk.Label(row, textvariable=self.speed_csv, style='Hint.TLabel', width=12).pack(side='left')
        ttk.Radiobutton(f, text='Read the speed stamp from the video (OCR, slow)', variable=self.speed_src, value='ocr').pack(anchor='w', pady=(2, 0))
        row = ttk.Frame(f); row.pack(fill='x', pady=(6, 0))
        ttk.Label(row, text='Stay quiet below').pack(side='left')
        ttk.Entry(row, textvariable=self.quiet_below, width=5).pack(side='left', padx=4); ttk.Label(row, text='km/h (0 = always)').pack(side='left')
        row = ttk.Frame(f); row.pack(fill='x', pady=(3, 0))
        ttk.Label(row, text='Pothole banner below').pack(side='left')
        ttk.Entry(row, textvariable=self.switch_kmh, width=5).pack(side='left', padx=4); ttk.Label(row, text='km/h').pack(side='left')
        row = ttk.Frame(f); row.pack(fill='x', pady=(3, 0))
        ttk.Label(row, text='Rough road: beep + voice if').pack(side='left')
        ttk.Entry(row, textvariable=self.rough_n, width=3).pack(side='left', padx=4); ttk.Label(row, text='potholes in').pack(side='left')
        ttk.Entry(row, textvariable=self.rough_win, width=4).pack(side='left', padx=4); ttk.Label(row, text='s').pack(side='left')
        row = ttk.Frame(f); row.pack(fill='x', pady=(3, 0))
        ttk.Label(row, text='Rough road only from').pack(side='left')
        ttk.Entry(row, textvariable=self.rough_kmh, width=5).pack(side='left', padx=4); ttk.Label(row, text='km/h and above').pack(side='left')
        ttk.Button(f, text='How do the warnings work?', command=self._help_warnings).pack(anchor='w', pady=(6, 0))

        f = section('lane')
        ttk.Checkbutton(f, text='Lane departure warning', variable=self.ldw).pack(anchor='w')
        row = ttk.Frame(f); row.pack(fill='x', pady=(4, 0))
        ttk.Label(row, text='Camera centred on car?').pack(side='left')
        ttk.Combobox(row, textvariable=self.cam_x, values=['auto', '0.5'], width=6).pack(side='left', padx=4)
        row = ttk.Frame(f); row.pack(fill='x', pady=(4, 0))
        ttk.Label(row, text='Lane length drawn').pack(side='left')
        ttk.Combobox(row, textvariable=self.lane_len, values=list(LANE_LEN), width=8, state='readonly').pack(side='left', padx=4)

        f = section('cam')
        cb = ttk.Combobox(f, textvariable=self.preset, values=list(core.CAMERA_PRESETS), state='readonly', width=34)
        cb.pack(anchor='w'); cb.bind('<<ComboboxSelected>>', lambda e: self._preset_changed())
        ttk.Label(f, text='Presets are estimates. They decide the distances.', style='Hint.TLabel', wraplength=300).pack(anchor='w', pady=(3, 0))
        g = ttk.Frame(f); g.pack(fill='x', pady=(6, 0))
        for k, (lab, var) in enumerate((('height m', self.height), ('pitch deg', self.pitch), ('HFOV deg', self.hfov),
                                         ('hood 0-1', self.hood), ('road ends', self.road_bottom))):
            ttk.Label(g, text=lab, style='Hint.TLabel').grid(row=0, column=k, padx=2)
            ttk.Entry(g, textvariable=var, width=5).grid(row=1, column=k, padx=2)
        ttk.Label(f, text='road ends: only if the bonnet is in view. Empty = automatic.', style='Hint.TLabel', wraplength=300).pack(anchor='w', pady=(4, 0))

        f = section('qual')
        row = ttk.Frame(f); row.pack(fill='x')
        ttk.Label(row, text='Pothole size', width=11).pack(side='left')
        ttk.Combobox(row, textvariable=self.imgsz, values=['640', '960'], width=6, state='readonly').pack(side='left', padx=4)
        ttk.Button(row, text='Fast demo', command=self._fast).pack(side='left', padx=6)
        row = ttk.Frame(f); row.pack(fill='x', pady=(5, 0))
        ttk.Label(row, text='Confidence', width=11).pack(side='left')
        ttk.Combobox(row, textvariable=self.conf, values=['0.15', '0.20', '0.25', '0.30', '0.35', '0.40', '0.50', '0.60'], width=6).pack(side='left', padx=4)
        self.lane_rows = ttk.Frame(f)
        row = ttk.Frame(self.lane_rows); row.pack(fill='x')
        ttk.Label(row, text='Lane width').pack(side='left')
        ttk.Combobox(row, textvariable=self.lane_w, values=['480', '640', '960'], width=5, state='readonly').pack(side='left', padx=4)
        ttk.Label(row, text='Every').pack(side='left', padx=(6, 0))
        ttk.Combobox(row, textvariable=self.lane_every, values=['1', '2', '3', '5'], width=3, state='readonly').pack(side='left', padx=4)
        ttk.Label(row, text='frames').pack(side='left')
        self.qual_hint = ttk.Label(f, text='', style='Hint.TLabel', wraplength=300)
        self.qual_hint.pack(anchor='w', pady=(4, 0))

        # ---- right side: four stat cards + tabs
        strip = tk.Frame(right, bg=BG); strip.pack(fill='x'); self._strip = strip
        for c, w in enumerate((1, 1, 1, 2)):
            strip.columnconfigure(c, weight=w, uniform='stat')

        def stat_card(col, title, anchor='w'):
            card = tk.Frame(strip, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
            card.grid(row=0, column=col, sticky='nsew', padx=(0 if col == 0 else 5, 0 if col == 3 else 5))
            tk.Label(card, text=title, bg=PANEL, fg=MU, font=('Segoe UI', 8, 'bold'), anchor='w').pack(fill='x', padx=12, pady=(7, 0))
            big = tk.Label(card, text='\u2014', bg=PANEL, fg=TX, font=('Segoe UI', 16, 'bold'), anchor='w'); big.pack(fill='x', padx=12)
            cap = tk.Label(card, text='', bg=PANEL, fg=MU, font=('Segoe UI', 8), anchor='w'); cap.pack(fill='x', padx=12, pady=(0, 7))
            return big, cap
        self.speed_big, self.speed_cap = stat_card(0, 'SPEED')
        self.pot_big, self.pot_cap = stat_card(1, 'POTHOLES')
        self.lane_big, self.lane_cap = stat_card(2, 'LANE AT PLAYHEAD')
        self.ev_big, self.ev_cap = stat_card(3, 'LATEST EVENT AT THE PLAYHEAD')

        nb = ttk.Notebook(right); nb.pack(fill='both', expand=True, pady=(8, 0)); self.nb = nb
        tab = ttk.Frame(nb); nb.add(tab, text='VIDEO')
        self.tl_card = ttk.Frame(tab, padding=(8, 4)); self.tl_card.pack(side='bottom', fill='x')
        stage = tk.Frame(tab, bg=VIDEO_BG); stage.pack(fill='both', expand=True)
        self.vid = tk.Label(stage, bg=VIDEO_BG, text='Press START TEST, or open a previous result.', fg='#9fb3cf', font=('Segoe UI', 11))
        self.vid.place(relx=0, rely=0, relwidth=1, relheight=1)         # placed, so the picture size never changes the layout
        ctl = ttk.Frame(tab, padding=(6, 6)); ctl.pack(side='bottom', fill='x')
        self.time_var = tk.StringVar(value='')
        self.slider = ttk.Scale(ctl, from_=0, to=1, orient='horizontal', command=self._slider_moved)
        self.player = Player(self, self.vid, self.slider, self.time_var)
        ttk.Button(ctl, text='\u25B6 / \u275A\u275A', command=self.player.toggle).pack(side='left')
        ttk.Button(ctl, text='Restart', command=lambda: self.player.seek(0)).pack(side='left', padx=4)
        self.slider.pack(side='left', fill='x', expand=True, padx=8)
        ttk.Label(ctl, textvariable=self.time_var, width=18).pack(side='left')
        self._build_timeline()
        ttk.Checkbutton(ctl, text='Sound', variable=self.sound).pack(side='left', padx=4)
        ttk.Button(ctl, text='Open in video player', command=self._open_video).pack(side='left', padx=4)
        ttk.Button(ctl, text='Big video (F11)', command=self._toggle_big).pack(side='left', padx=4)
        self.root.bind('<F11>', self._toggle_big); self.root.bind('<Escape>', lambda e: self._toggle_big() if getattr(self, '_big', False) else None)

        self.tree_det = self._make_tree(nb, 'DETECTIONS', 'Potholes the model found (double-click one to jump to it in the video).')
        self.tree = self._make_tree(nb, 'WARNINGS', 'Warnings, lane departures and lane changes (double-click one to jump to it in the video).')
        self._build_csv_tab(nb)
        tab = ttk.Frame(nb); nb.add(tab, text='LOG')
        self.log = tk.Text(tab, wrap='none', font=('Consolas', 9), bg=PANEL2, fg='#d0d8e0', insertbackground=TX, relief='flat'); self.log.pack(fill='both', expand=True)

    # ---- CSV tab: every csv file of the result, shown as a table
    CSV_ROW_LIMIT = 20000

    def _build_csv_tab(self, nb):
        tab = ttk.Frame(nb); nb.add(tab, text='CSV')
        top = ttk.Frame(tab, padding=(6, 6)); top.pack(fill='x')
        ttk.Label(top, text='File:').pack(side='left')
        self.csv_name = tk.StringVar(value='')
        self.csv_box = ttk.Combobox(top, textvariable=self.csv_name, state='readonly', width=34, values=[])
        self.csv_box.pack(side='left', padx=6); self.csv_box.bind('<<ComboboxSelected>>', lambda e: self._csv_show())
        ttk.Button(top, text='Open in Excel / default app', command=self._csv_open).pack(side='left', padx=4)
        self.csv_info = ttk.Label(top, text='Run a test or open a previous result: its csv files appear here.', style='Hint.TLabel'); self.csv_info.pack(side='left', padx=8)
        box = ttk.Frame(tab); box.pack(fill='both', expand=True)
        self.csv_tree = ttk.Treeview(box, columns=('_',), show='headings')
        vs = ttk.Scrollbar(box, orient='vertical', command=self.csv_tree.yview); hs = ttk.Scrollbar(box, orient='horizontal', command=self.csv_tree.xview)
        self.csv_tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        hs.pack(side='bottom', fill='x'); vs.pack(side='right', fill='y'); self.csv_tree.pack(side='left', fill='both', expand=True)
        self.csv_dir = None

    def csv_load_clear(self):
        self._csv_load_folder(None)

    def _csv_load_folder(self, d):
        """List the csv files in a result folder (events_all.csv first) and show the first one."""
        self.csv_dir = Path(d) if d else None
        names = []
        if self.csv_dir and self.csv_dir.is_dir():
            names = sorted(p.name for p in self.csv_dir.glob('*.csv'))
            for first in reversed(('events_all.csv', 'pothole_frames.csv', 'lane_frames.csv')):
                if first in names:
                    names.remove(first); names.insert(0, first)
        self.csv_box.configure(values=names)
        pick = names[0] if names else ''
        for n in names:                                        # start on the first file that actually has rows (events_all.csv is often empty)
            try:
                with open(self.csv_dir / n, encoding='utf-8') as f:
                    if sum(1 for _ in zip(f, range(2))) >= 2:
                        pick = n; break
            except Exception:
                pass
        self.csv_name.set(pick)
        self._csv_show()

    def _csv_show(self):
        import csv
        tr = self.csv_tree
        tr.delete(*tr.get_children())
        name = self.csv_name.get()
        if not name or not self.csv_dir:
            tr.configure(columns=('_',)); tr.heading('_', text=''); self.csv_info.configure(text='No csv files in this result.' if self.csv_dir else ''); return
        try:
            with open(self.csv_dir / name, newline='', encoding='utf-8') as f:
                rd = csv.reader(f)
                head = next(rd, [])
                if not head:
                    self.csv_info.configure(text=f'{name} is empty (nothing was logged).'); tr.configure(columns=('_',)); tr.heading('_', text=''); return
                cols = [f'c{i}' for i in range(len(head))]
                tr.configure(columns=cols)
                for c, h in zip(cols, head):
                    tr.heading(c, text=h); tr.column(c, width=max(70, min(260, 10 * len(h) + 24)), anchor='w', stretch=False)
                n = 0
                for row in rd:
                    if n >= self.CSV_ROW_LIMIT:
                        break
                    tr.insert('', 'end', values=row + [''] * (len(cols) - len(row))); n += 1
            more = f' (first {self.CSV_ROW_LIMIT:,} rows shown: open it in Excel for the rest)' if n >= self.CSV_ROW_LIMIT else ''
            self.csv_info.configure(text=f'{n:,} rows{more}' if n else f'{name}: header only, no rows (nothing was logged).')
        except Exception as ex:
            self.csv_info.configure(text=f'Could not read {name}: {ex}')

    def _csv_open(self):
        if self.csv_dir and self.csv_name.get():
            self._open_path(self.csv_dir / self.csv_name.get())

    @staticmethod
    def sound_label(kind):
        return {'ROUGH_ROAD': 'beep + voice', 'LDW': 'one beep'}.get(kind, 'silent')

    def _make_tree(self, nb, title, hint):
        tab = ttk.Frame(nb); nb.add(tab, text=title)
        cols = ('time', 'kind', 'message', 'sound')
        tree = ttk.Treeview(tab, columns=cols, show='headings')
        for c, w in zip(cols, (80, 200, 420, 110)):
            tree.heading(c, text={'kind': 'Warning or information'}.get(c, c.title())); tree.column(c, width=w, anchor='w')
        tree.pack(fill='both', expand=True); tree.bind('<Double-1>', self._tree_seek)
        ttk.Label(tab, text=hint, style='Hint.TLabel').pack(anchor='w', padx=6, pady=3)
        return tree

    def _file_row(self, parent, var):
        row = ttk.Frame(parent); row.pack(fill='x', pady=(2, 0))
        ttk.Entry(row, textvariable=var, width=24).pack(side='left', fill='x', expand=True)
        tick = tk.Label(row, text='', bg=PANEL, font=('Segoe UI', 11, 'bold'), width=2); tick.pack(side='left')

        def upd(*_a):
            ok = os.path.isfile(var.get().strip())
            tick.configure(text='\u2713' if ok else '\u2717', fg=GREEN if ok else RED)
        var.trace_add('write', upd); upd()
        ttk.Button(row, text='Browse', command=lambda: self._browse(var, [('PyTorch weights', '*.pt'), ('All', '*.*')])).pack(side='left', padx=(6, 0))

    # ------------------------------------------------------------------------------------------------ stage / mode
    def _pick_stage(self, key):
        self.stage.set(key); self._stage_changed()

    def _stage_changed(self):
        st = self.stage.get()
        self.mode.set(st)
        self._mode_changed()

    def _update_speed_stat(self):
        if self.mode.get() in ('Pothole', 'Combined'):
            src = self.speed_src.get()
            if src == 'const':
                self.speed_big.configure(text=f'{self.speed_const.get().strip() or "?"} km/h'); self.speed_cap.configure(text='assumed, not the real speed')
            elif src == 'csv':
                self.speed_big.configure(text='CSV'); self.speed_cap.configure(text='from your speed file')
            else:
                self.speed_big.configure(text='VIDEO STAMP'); self.speed_cap.configure(text='read from the video stamp')
        else:
            self.speed_big.configure(text='—'); self.speed_cap.configure(text='Not used in this mode')

    def show_latest(self, ev):
        """Called by the player: the most recent event at or before the playhead."""
        if ev is None:
            self.ev_big.configure(text='\u2014', fg=TX)
            self.ev_cap.configure(text={'Detect': 'Detection boxes only', 'LaneRaw': 'Raw lane model, nothing else', 'CombinedRaw': 'Both raw models, nothing else', 'Lane': 'Lane tracking only',
                                        'Pothole': 'Potholes + warnings', 'Combined': 'Potholes + lanes'}.get(self.mode.get(), ''))
            return
        txt = ev.get('text', '')
        self.ev_big.configure(text=KIND_NAME.get(ev['kind'], ev['kind']), fg=KIND_COLOR.get(ev['kind'], TX))
        self.ev_cap.configure(text=f'{ev["t"]:.1f} s  {txt[:70]}')

    def _mode_changed(self):
        m = self.mode.get()
        det = m == 'Detect'
        for key, btn in self.stage_btns.items():
            on = key == self.stage.get()
            btn.configure(bg=BLUE if on else PANEL, fg='white' if on else '#b8c6de', highlightbackground='#6ea3ff' if on else '#2a3b61')
        self.qual_hint.configure(text='640 is faster, 960 sees smaller potholes.' + ('' if det else ' Lane every 3 frames is faster.'))
        show = {'video': True, 'mode': True, 'pm': m in ('Detect', 'Pothole', 'Combined', 'CombinedRaw'), 'lm': m in ('Lane', 'Combined', 'LaneRaw', 'CombinedRaw'),
                'speed': m in ('Pothole', 'Combined'), 'cam': m in ('Pothole', 'Lane', 'Combined'), 'lane': m in ('Lane', 'Combined'),
                'qual': True}
        try:
            if m in ('Lane', 'Combined', 'LaneRaw', 'CombinedRaw'):
                self.lane_rows.pack(fill='x', pady=(5, 0), before=self.qual_hint)
            else:
                self.lane_rows.pack_forget()
        except Exception:
            pass
        for key in SECTION_ORDER:
            self.sections[key].pack_forget()
        n = 0
        for key in SECTION_ORDER:
            if show[key]:
                n += 1
                self.sec_titles[key].configure(text=f'{n} \u00B7 {self._sec_names[key]}')
                self.sections[key].pack(fill='x', pady=(0, 8))
        self._update_speed_stat()
        if self.player.cap is None:
            self.show_latest(None)


    # ------------------------------------------------------------------------------------------------ playhead cards + timeline
    LANE_STATE = {'OK': ('OK', GREEN), 'CAUTION': ('CAUTION', AMBER), 'WARNING': ('DRIFT', '#ffa24a'), 'SUPPRESSED': ('QUIET', MU),
                  'LANE CHANGE': ('LANE CHANGE', '#6ea3ff'), 'UNAVAILABLE': ('NOT CLEAR', MU),
                  'NOT CLEAR': ('NOT CLEAR', AMBER), 'CALIBRATING': ('CALIBRATING', MU)}

    def _build_timeline(self):
        top = ttk.Frame(self.tl_card); top.pack(fill='x')
        ttk.Label(top, text='EVENTS & LANE OFFSET', foreground=MU, font=('Segoe UI', 8, 'bold')).pack(side='left')
        ttk.Label(top, text='   (click to jump)', style='Hint.TLabel').pack(side='left')
        for kind, lab in reversed((('POTHOLE', 'pothole warning'), ('ROUGH_ROAD', 'rough road warning'), ('LDW', 'lane drift warning'), ('LANE_CHANGE', 'lane change (information)'))):
            tk.Label(top, text=lab, bg=PANEL, fg=MU, font=('Segoe UI', 8)).pack(side='right', padx=(0, 10))
            tk.Label(top, text='\u25CF', bg=PANEL, fg=DOT_COLOR[kind], font=('Segoe UI', 8)).pack(side='right')
        self.tl = tk.Canvas(self.tl_card, height=60, bg=PANEL, highlightthickness=0); self.tl.pack(fill='x')
        self.tl_lane_t, self.tl_lane = [], []           # per frame: time, (available, offset, state)
        self.tl_events = []
        self.tl.bind('<Configure>', lambda e: self._tl_draw())
        self.tl.bind('<Button-1>', self._tl_click); self.tl.bind('<B1-Motion>', self._tl_click)

    def _tl_geom(self):
        w, h = max(60, self.tl.winfo_width()), max(30, self.tl.winfo_height())
        dur = (self.player.n / self.player.fps) if self.player.cap is not None and self.player.fps else 0.0
        return w, h, dur

    def _tl_x(self, t, w, dur):
        return 8 + (w - 16) * (0.0 if dur <= 0 else min(1.0, max(0.0, t / dur)))

    def _tl_draw(self):
        c = self.tl; c.delete('all')
        w, h, dur = self._tl_geom()
        mid = h / 2
        if dur <= 0:
            c.create_text(w / 2, mid, text='Pothole and lane events appear here after a test.', fill=MU, font=('Segoe UI', 9)); return
        amp = (h / 2 - 7) / 0.75                          # +-0.75 lane widths fill the strip; +-0.5 is the lane edge
        c.create_line(8, mid, w - 8, mid, fill='#2a3b61')
        for k in (-0.5, 0.5):
            c.create_line(8, mid + k * amp, w - 8, mid + k * amp, fill='#5b4d8a', dash=(4, 4))
        if self.tl_lane_t:
            step = max(1, len(self.tl_lane_t) // max(1, (w - 16)))
            seg = []
            for i in range(0, len(self.tl_lane_t), step):
                avail, off, _st = self.tl_lane[i]
                if avail and off is not None:
                    seg.extend((self._tl_x(self.tl_lane_t[i], w, dur), mid + max(-0.75, min(0.75, off)) * amp))
                else:
                    if len(seg) >= 4:
                        c.create_line(*seg, fill='#6ea3ff', width=1.5)
                    seg = []
            if len(seg) >= 4:
                c.create_line(*seg, fill='#6ea3ff', width=1.5)
        for e in self.tl_events:
            col = DOT_COLOR.get(e['kind'])
            if col:
                x = self._tl_x(e['t'], w, dur)
                c.create_oval(x - 5, mid - 5, x + 5, mid + 5, fill=col, outline=PANEL, width=2)
        c.create_line(0, 0, 0, h, fill='white', tags='ph')
        self._tl_move(self.player.i / self.player.fps if self.player.fps else 0.0)

    def _tl_move(self, t):
        w, h, dur = self._tl_geom()
        x = self._tl_x(t, w, dur)
        self.tl.coords('ph', x, 0, x, h)

    def _tl_click(self, e):
        p = self.player
        if p.cap is None or p.n <= 0:
            return
        w, _h, dur = self._tl_geom()
        t = max(0.0, min(dur, (e.x - 8) / max(1.0, (w - 16)) * dur))
        p.stop(); p.seek(int(t * p.fps))

    def _load_playhead_data(self, out_dir, events):
        """Read what the cards and the timeline need from the result folder (all of it is already saved there by the run)."""
        import csv
        self.tl_lane_t, self.tl_lane, self.tl_events = [], [], list(events or [])
        n_tracks, has_pot = None, False
        if out_dir:
            d = Path(out_dir)
            try:
                with open(d / 'lane_frames.csv', newline='', encoding='utf-8') as f:
                    for r in csv.DictReader(f):
                        off = r.get('offset_lane_widths', '')
                        self.tl_lane_t.append(float(r['time_s']))
                        self.tl_lane.append((r.get('lane_available') == '1', float(off) if off not in ('', None) else None, r.get('ldw_state', '')))
            except Exception:
                self.tl_lane_t, self.tl_lane = [], []
            try:
                with open(d / 'pothole_events.csv', newline='', encoding='utf-8') as f:
                    n_tracks = sum(1 for _ in csv.DictReader(f)); has_pot = True
            except Exception:
                pass
        if has_pot:
            nw = sum(1 for e in self.tl_events if e['kind'] == 'POTHOLE')
            self.pot_big.configure(text=f'{n_tracks} tracked')
            self.pot_cap.configure(text=(f'{nw} warning{"s" if nw != 1 else ""} in this video' if self.mode.get() in ('Pothole', 'Combined') else 'detection boxes only, no warnings'))
        else:
            self.pot_big.configure(text='\u2014'); self.pot_cap.configure(text='' if out_dir else 'Appears after a test')
        self._tl_draw()
        try:
            self.show_playhead(0.0)
        except Exception:
            pass

    def show_playhead(self, t):
        """Lane card (state and offset at the playhead) and the timeline cursor."""
        try:
            self._tl_move(t)
        except Exception:
            pass
        if not self.tl_lane_t:
            self.lane_big.configure(text='\u2014', fg=TX)
            self.lane_cap.configure(text='Not used in this mode' if self.mode.get() in ('Detect', 'Pothole') else '')
            return
        import bisect
        i = max(0, min(len(self.tl_lane_t) - 1, bisect.bisect_right(self.tl_lane_t, t) - 1))
        avail, off, st = self.tl_lane[i]
        label, col = self.LANE_STATE.get(st, (st or '\u2014', TX))
        self.lane_big.configure(text=label, fg=col)
        self.lane_cap.configure(text=(f'offset {off:+.2f} lane widths'.replace('-', '\u2212') if (avail and off is not None) else 'lane not found here'))

    # ------------------------------------------------------------------------------------------------ small actions
    def _browse(self, var, types):
        p = filedialog.askopenfilename(filetypes=types)
        if p:
            var.set(p)

    def _choose_video(self):
        p = filedialog.askopenfilename(title='Choose a dashcam video', filetypes=[('Video', '*.mp4 *.mov *.avi *.mkv *.m4v'), ('All', '*.*')])
        if p:
            self.video.set(p); self.video_lbl.configure(text=p); self._video_facts(p)
            prof = core.guess_clip_profile(p)
            if prof:                                           # a clip we already know: fill in its camera settings
                self.preset.set(prof['preset']); self._preset_changed()
                if 'road_bottom' in prof:
                    self.road_bottom.set(str(prof['road_bottom']))
                if 'lane_extend' in prof:
                    self.lane_len.set('Long' if prof['lane_extend'] > 0 else 'Normal')
                self.video_lbl.configure(text=p + f'\nRecognised "{prof["name"]}": camera settings filled in for you.')
                self.status.set(f'Recognised {prof["name"]}: camera settings filled in.')
            else:
                self.status.set('Ready. New clip: check the camera settings.')

    def _video_facts(self, p):
        """One line under the video name: length, picture size and frame rate (read from the file)."""
        try:
            import cv2
            c = cv2.VideoCapture(str(p))
            fps = c.get(cv2.CAP_PROP_FPS) or 0.0
            n = c.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            w, h = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
            c.release()
            self.video_info.configure(text=f'{n / fps:.1f} s  \u00B7  {w}\u00D7{h}  \u00B7  {fps:.0f} fps' if fps and n else '')
        except Exception:
            self.video_info.configure(text='')

    def _help_warnings(self):
        try:
            q, sw, rn, rw, rk = self.quiet_below.get(), self.switch_kmh.get(), self.rough_n.get(), self.rough_win.get(), self.rough_kmh.get()
        except Exception:
            q, sw, rn, rw, rk = '15', '40', '5', '10', '40'
        messagebox.showinfo('How the warnings work',
            'RoadVision gives exactly THREE warnings. Everything else on the screen is information.\n\n'
            f'1. POTHOLE AHEAD - SLOW DOWN: a red banner, no sound. Shown when a pothole in your lane is too close to stop for at this speed (or nearly). Only from {q} km/h up to below {sw} km/h (from {sw} km/h the rough-road warning takes over). At most once per 8 s.\n\n'
            f'2. ROUGH ROAD AHEAD - REDUCE SPEED: banner, one beep and a voice. Shown when {rn} different potholes (none outside your lane) are seen within {rw} s, at {rk} km/h or more, with no upper limit (tested up to 100 km/h). At most once per 15 s.\n\n'
            '3. LANE DRIFT: one short beep, no banner. Shown once each time the car drifts over its lane line.\n\n'
            'INFORMATION (never a warning, never a sound): box colours, "LANE CHANGED", "LANE NOT CLEAR", the top bar ("Nearest pothole ... m"), "warnings paused below '
            f'{q} km/h" and "assumed, not measured".\n\n'
            'ASSUMED SPEED ("Assumed constant" in box 5): the banners are still shown, but there is no beep and no voice, because the speed is not a real speed. Use the speed stamp or a speed file for sound.')

    def _fast(self):
        self.imgsz.set('640'); self.lane_w.set('480'); self.lane_every.set('3')
        self.status.set('Fast demo: pothole 640, lane width 480, lane every 3 frames.')

    def _preset_changed(self):
        p = core.CAMERA_PRESETS.get(self.preset.get())
        if not p:
            return
        self.height.set(str(p['height'])); self.pitch.set(str(p['pitch'])); self.hfov.set(str(p['hfov']))
        self.hood.set(str(p['hood'])); self.road_bottom.set('' if p['road_bottom'] is None else str(p['road_bottom']))

    def _slider_moved(self, v):
        if not self.player._seeking and self.player.cap is not None:
            self.player.stop(); self.player.seek(int(float(v)))

    def _tree_seek(self, e):
        tree = e.widget
        sel = tree.selection()
        if sel and self.player.cap is not None:
            t = float(tree.item(sel[0])['values'][0])
            self.nb.select(0); self.player.stop(); self.player.seek(int(max(0, t - 1.0) * self.player.fps))

    def _open_folder(self):
        self._open_path(self.last_out or core.Config(video='').out_root)

    def _toggle_big(self, event=None):
        # F11 / Big video button: full screen, hide the settings column and the four stat cards so the video fills the screen
        self._big = not getattr(self, '_big', False)
        try:
            if self._big:
                self._outer.pack_forget(); self._strip.pack_forget()
                self.nb.select(0)
                self.root.attributes('-fullscreen', True)
            else:
                self.root.attributes('-fullscreen', False)
                self._outer.pack(side='left', fill='y', padx=(14, 0), pady=10, before=self._right)
                self._strip.pack(fill='x', before=self.nb)
        except Exception:
            pass

    def _open_video(self):
        if self.result and os.path.isfile(self.result['video']):
            self._open_path(self.result['video'])

    @staticmethod
    def _open_path(p):
        try:
            Path(p).mkdir(parents=True, exist_ok=True) if not os.path.splitext(str(p))[1] else None
            if sys.platform.startswith('win'):
                os.startfile(str(p))
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', str(p)])
            else:
                subprocess.Popen(['xdg-open', str(p)])
        except Exception as ex:
            messagebox.showinfo('RoadVision', f'Could not open it: {ex}\n{p}')

    # ------------------------------------------------------------------------------------------------ sound
    @staticmethod
    def _assumed_from(out_dir):
        """True when that result was made with an assumed constant speed in a stage that uses speed (pothole or combined)."""
        try:
            rs = json.load(open(Path(out_dir) / 'run_settings.json', encoding='utf-8'))
            return rs.get('mode') in ('pothole', 'combined') and rs.get('speed_source', 'const') == 'const'
        except Exception:
            return False

    def fire_sound(self, ev):
        if getattr(self, 'cur_assumed', False) or not self.sound.get() or ev.get('kind') not in ('ROUGH_ROAD', 'LDW'):
            return          # only a rough road (beep + voice) and a lane departure (ping) make a sound; single potholes, lane changes and detections are silent
        threading.Thread(target=self._sound_worker, args=(ev,), daemon=True).start()

    @staticmethod
    def _sound_worker(ev):
        if not sys.platform.startswith('win'):
            return                      # sound inside the app is Windows-only; the saved video has sound if ffmpeg is installed
        try:
            import winsound
            if ev.get('kind') == 'LDW':          # lane departure: ONE short high beep, no words
                winsound.Beep(1200, 150)
                return
            winsound.Beep(880, 180)              # rough road: one beep, then the voice
            text = ''.join(ch for ch in (ev.get('voice') or 'Rough road ahead. Reduce speed.') if ch.isalnum() or ch in ' .,-')
            ps = ("Add-Type -AssemblyName System.Speech; "
                  f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')")
            subprocess.run(['powershell', '-NoProfile', '-Command', ps], creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
        except Exception:
            pass

    # ------------------------------------------------------------------------------------------------ run
    def _config(self):
        def num(var, name, lo=None, hi=None, optional=False):
            s = var.get().strip()
            if optional and s == '':
                return None
            try:
                x = float(s)
            except ValueError:
                raise ValueError(f'"{name}" must be a number')
            if (lo is not None and x < lo) or (hi is not None and x > hi):
                raise ValueError(f'"{name}" must be between {lo} and {hi}')
            return x
        if not self.video.get():
            raise ValueError('Choose a video first.')
        mode = self.mode.get().lower()
        cfg = core.Config(video=self.video.get(), mode=mode, pothole_model=self.pothole_model.get().strip(),
                          lane_model=self.lane_model.get().strip(), speed_source=self.speed_src.get(),
                          speed_csv=self.speed_csv.get(), imgsz=int(self.imgsz.get()), lane_width=int(self.lane_w.get()), lane_every=int(self.lane_every.get()),
                          ldw=self.ldw.get(), cam_x=self.cam_x.get().strip() or 'auto',
                          sound=self.sound.get())
        cfg.conf = num(self.conf, 'confidence', 0.05, 0.95)
        cfg.preset_name = self.preset.get()                          # the stamp check box in the video is drawn only for the Hyundai i10 presets
        cfg.lane_extend = LANE_LEN.get(self.lane_len.get(), -0.20)
        if mode not in ('detect', 'laneraw', 'combinedraw'):          # detect-only and raw-lane modes ignore every camera number
            cfg.quiet_below = num(self.quiet_below, 'stay quiet below', 0, 100)
            cfg.switch_kmh = num(self.switch_kmh, 'single-pothole banner speed', 20, 200)
            cfg.rough_min = int(num(self.rough_n, 'rough-road pothole count', 2, 30))
            cfg.rough_window_s = num(self.rough_win, 'rough-road seconds', 2, 60)
            cfg.rough_min_kmh = num(self.rough_kmh, 'rough-road speed', 0, 250)
            cfg.height = num(self.height, 'height', 0.3, 4); cfg.pitch = num(self.pitch, 'pitch', -45, 45)
            cfg.hfov = num(self.hfov, 'HFOV', 20, 170); cfg.hood = num(self.hood, 'hood', 0.3, 1)
            cfg.road_bottom = num(self.road_bottom, 'road ends', 0.4, 0.98, optional=True)
        if mode in ('pothole', 'combined') and cfg.speed_source == 'const':
            cfg.speed_const = num(self.speed_const, 'assumed speed', 0, 220)
        return cfg

    def start(self):
        try:
            cfg = self._config()
        except ValueError as ex:
            messagebox.showwarning('RoadVision', str(ex)); return
        self.log.delete('1.0', 'end'); self.csv_load_clear()
        self._clear_trees(); self._load_playhead_data(None, [])
        self.player.stop()
        self.start_btn.configure(state='disabled'); self.stop_btn.configure(state='normal')
        self.bar['value'] = 0; self.t_start = time.time(); self.result = None; self._pv_mtime = None
        self.vid.configure(image='', text='Processing... a live preview appears here.'); self.nb.select(0)
        self.runner = core.Runner(cfg, log=lambda s: self.q.put(('log', s)), progress=lambda f, t: self.q.put(('prog', (f, t))))
        self._save_settings()

        def work():
            try:
                res = self.runner.run()
                self.q.put(('done', res))
            except core.Stopped:
                self.q.put(('stopped', None))
            except Exception as ex:                                  # shown to the user, not swallowed
                self.q.put(('error', str(ex)))
        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        if self.runner:
            self.runner.abort(); self.status.set('Stopping...')

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == 'log':
                    self.log.insert('end', val + '\n'); self.log.see('end')
                elif kind == 'prog':
                    f, t = val
                    self.bar['value'] = 100 * f
                    el = time.time() - self.t_start
                    eta = f' | about {max(0, el / max(f, 0.02) - el) / 60:.1f} min left' if f > 0.08 else ''
                    self.status.set(f'{t} ({100 * f:.0f}%){eta}')
                elif kind == 'done':
                    self._finished(val)
                elif kind == 'stopped':
                    self._idle('Stopped. Partial files may be incomplete - do not use them as results.')
                elif kind == 'error':
                    self._idle('Failed - see the Log tab.')
                    messagebox.showerror('RoadVision', val)
        except queue.Empty:
            pass
        if self.runner is not None and str(self.start_btn['state']) == 'disabled':
            self._show_preview()
        self.root.after(100, self._poll)

    def _show_preview(self):
        out = getattr(self.runner, 'out_dir', None)
        if not out:
            return
        p = Path(out) / 'preview.jpg'
        try:
            m = p.stat().st_mtime
            if m == self._pv_mtime:
                return
            from PIL import Image, ImageTk
            im = Image.open(p); im.load()
            self._pv_mtime = m
            lw, lh = max(100, self.vid.winfo_width()), max(100, self.vid.winfo_height())
            k = min(lw / im.width, lh / im.height)
            im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))))
            self._pv_photo = ImageTk.PhotoImage(im)
            self.vid.configure(image=self._pv_photo, text='')
        except Exception:
            pass                                    # the file may be mid-write; try again next tick

    def _clear_trees(self):
        for tr in (self.tree, self.tree_det):
            for i in tr.get_children():
                tr.delete(i)

    def _idle(self, msg):
        self.start_btn.configure(state='normal'); self.stop_btn.configure(state='disabled'); self.status.set(msg)

    def _finished(self, res):
        self._idle(f'Done in {res["elapsed_s"] / 60:.1f} min. Results: {res["out_dir"]}')
        self.bar['value'] = 100
        self._show_result(res)
        if res.get('warnings'):
            messagebox.showinfo('RoadVision', '\n\n'.join(res['warnings']))

    def _show_result(self, res):
        self.result = res; self.last_out = res['out_dir']
        self.cur_assumed = self._assumed_from(res['out_dir'])      # an assumed speed is not a real speed: the app stays silent for that result
        self.log.insert('end', '\n===== RESULT SUMMARY (also saved as summary.txt) =====\n' + res['summary_text'] + '\n'); self.log.see('end')
        self._csv_load_folder(res['out_dir'])
        self._clear_trees()
        for e in res['events']:
            vals = (f'{e["t"]:.2f}', KIND_NAME.get(e['kind'], e['kind']), e['text'] + self._short_detail(e.get('detail', '')),
                    'silent (assumed speed)' if (self.cur_assumed and e['kind'] in ('ROUGH_ROAD', 'LDW')) else self.sound_label(e['kind']))
            if e['kind'] in ('DETECTED', 'POTHOLE'):
                self.tree_det.insert('', 'end', values=vals)
            if e['kind'] != 'DETECTED':
                self.tree.insert('', 'end', values=vals)
        self.player.load(res['video'], res['events'])
        self._load_playhead_data(res['out_dir'], res['events'])
        self.nb.select(0)

    @staticmethod
    def _short_detail(detail):
        """'5 different potholes within 7.9 s (tracks 1, 4, 14) at 87 km/h' -> '  (5 potholes in 7.9 s at 87 km/h)'; the full text stays in events_all.csv."""
        import re
        m = re.match(r'(\d+) different potholes within ([\d.]+) s .* at (\d+) km/h', detail or '')
        return f'  ({m.group(1)} potholes in {m.group(2)} s at {m.group(3)} km/h)' if m else ''

    def load_result_folder(self, d):
        """Show a result saved by an earlier run (no processing): video, warnings and summary."""
        import csv
        d = Path(d)
        video = d / 'result.mp4'
        if not video.is_file():
            raise FileNotFoundError('That folder has no result.mp4. Choose a folder inside "outputs" made by RoadVision.')
        events = []
        ev = d / 'events_all.csv'
        if ev.is_file():
            with open(ev, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    events.append(dict(t=float(r['time_s']), kind=r['kind'], text=r['message'], voice=r.get('voice', ''), detail=r.get('detail', '') or ''))
        txt = (d / 'summary.txt').read_text(encoding='utf-8') if (d / 'summary.txt').is_file() else '(no summary.txt in this folder)'
        self.log.delete('1.0', 'end')
        self._show_result(dict(video=str(video), events=events, summary_text=txt, out_dir=str(d)))
        try:                                                    # show the stage that made this result
            rs = json.load(open(d / 'run_settings.json', encoding='utf-8'))
            m = rs.get('mode', '')
            name = {'detect': 'Detect', 'laneraw': 'LaneRaw', 'combinedraw': 'CombinedRaw', 'pothole': 'Pothole', 'lane': 'Lane', 'combined': 'Combined'}.get(m)
            if name:
                self.mode.set(name); self.stage.set(name); self._mode_changed()
                if m in ('pothole', 'combined'):                # the speed card must describe THAT run, not the form's current choice
                    src = rs.get('speed_source', 'const')
                    if src == 'const':
                        self.speed_big.configure(text=f'{float(rs.get("speed_const", 0)):g} km/h'); self.speed_cap.configure(text='assumed, not the real speed')
                    elif src == 'csv':
                        self.speed_big.configure(text='CSV'); self.speed_cap.configure(text='from a speed file')
                    else:
                        self.speed_big.configure(text='VIDEO STAMP'); self.speed_cap.configure(text='read from the video stamp')
        except Exception:
            pass
        self._load_playhead_data(str(d), events)                   # again, now that the stage of that run is known
        self.status.set(f'Showing an earlier result: {d.name} (nothing is being processed)')

    def _list_results(self):
        root = Path(core.Config(video='').out_root)
        rows = []
        if root.is_dir():
            for d in root.iterdir():
                if d.is_dir() and (d / 'result.mp4').is_file():
                    mode = ''
                    try:
                        mode = json.load(open(d / 'run_settings.json', encoding='utf-8')).get('mode', '')
                    except Exception:
                        pass
                    rows.append((d.stat().st_mtime, d, mode))
        rows.sort(key=lambda r: r[0], reverse=True)
        return rows

    def _open_previous(self):
        """A small window listing every earlier result in outputs/ (newest first). Double-click one to play it here."""
        if self.runner is not None and str(self.start_btn['state']) == 'disabled':
            messagebox.showinfo('RoadVision', 'A test is running. Wait for it to finish (or press Stop) before opening an earlier result.')
            return
        dlg = tk.Toplevel(self.root); dlg.title('Previous results'); dlg.configure(bg=BG); dlg.geometry('760x420'); dlg.transient(self.root)
        tk.Label(dlg, text='PREVIOUS RESULTS', bg=BG, fg=TX, font=('Segoe UI', 11, 'bold')).pack(anchor='w', padx=14, pady=(12, 0))
        tk.Label(dlg, text='Double-click a result to play it in this window (nothing is processed again).', bg=BG, fg=MU, font=('Segoe UI', 9)).pack(anchor='w', padx=14, pady=(0, 6))
        cols = ('folder', 'mode', 'when')
        tv = ttk.Treeview(dlg, columns=cols, show='headings', selectmode='browse')
        for c, w, t in (('folder', 440, 'Result folder'), ('mode', 90, 'Mode'), ('when', 150, 'Finished')):
            tv.heading(c, text=t); tv.column(c, width=w, anchor='w')
        tv.pack(fill='both', expand=True, padx=14)
        paths = {}
        for mt, d, mode in self._list_results():
            iid = tv.insert('', 'end', values=(d.name, mode, time.strftime('%d %b %Y  %H:%M', time.localtime(mt))))
            paths[iid] = d
        if not paths:
            tk.Label(dlg, text='No results found in the outputs folder yet. Use "Browse..." to pick a result folder from somewhere else.',
                     bg=BG, fg=AMBER, font=('Segoe UI', 9), wraplength=700, justify='left').pack(anchor='w', padx=14, pady=4)

        def play(d):
            try:
                self.load_result_folder(d)
                dlg.destroy()
            except Exception as ex:
                messagebox.showwarning('RoadVision', str(ex), parent=dlg)

        def play_sel(_e=None):
            sel = tv.selection()
            if sel:
                play(paths[sel[0]])

        def browse():
            start = Path(core.Config(video='').out_root)
            d = filedialog.askdirectory(parent=dlg, title='Choose a result folder', initialdir=str(start if start.is_dir() else HERE))
            if d:
                play(d)
        tv.bind('<Double-1>', play_sel)
        bar = tk.Frame(dlg, bg=BG); bar.pack(fill='x', padx=14, pady=10)
        tk.Button(bar, text='\u25B6  PLAY SELECTED', font=('Segoe UI', 10, 'bold'), fg='white', bg=BLUE, activebackground='#1f63e6', activeforeground='white',
                  relief='flat', bd=0, padx=18, pady=8, command=play_sel).pack(side='left')
        ttk.Button(bar, text='Browse...', command=browse).pack(side='left', padx=8, ipady=3)
        ttk.Button(bar, text='Close', command=dlg.destroy).pack(side='right', ipady=3)
        if paths:
            first = tv.get_children()[0]; tv.selection_set(first); tv.focus(first)

    def _save_settings(self):
        try:
            json.dump(dict(mode=self.mode.get(), pothole_model=self.pothole_model.get(), lane_model=self.lane_model.get(),
                           speed_src=self.speed_src.get(), speed_const=self.speed_const.get(), preset=self.preset.get(),
                           imgsz=self.imgsz.get(), lane_w=self.lane_w.get(), lane_every=self.lane_every.get(), quiet_below=self.quiet_below.get(), banner_below=self.switch_kmh.get(), rough_n=self.rough_n.get(), rough_win=self.rough_win.get(), rough_kmh=self.rough_kmh.get(), lane_len=self.lane_len.get(), conf=self.conf.get()), open(SETTINGS, 'w'), indent=1)
        except Exception:
            pass

    def _close(self):
        if self.runner:
            self.runner.abort()
        self.player.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
