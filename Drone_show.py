#!/usr/bin/env python3
"""
DRONE SHOW  -  turn your photo into a night-sky drone light show.

    swarm launches  ->  vortex  ->  glowing sphere  ->  morphs into YOUR PORTRAIT
    (with fireworks, twinkling stars, a city skyline and a camera sway)

Usage
-----
    python drone_show.py                    # plays live; uses the photo in this folder
    python drone_show.py --photo me.jpg     # pick a specific photo
    python drone_show.py --export show.mp4  # render a video file (1080x1920) instead
    python drone_show.py --help             # all options

Controls (live window):  SPACE pause | R restart | F fullscreen | S screenshot | ESC quit
"""
import argparse
import glob
import math
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif")
AUDIO_EXT = (".mp3", ".wav", ".ogg", ".m4a", ".flac")

# ----------------------------------------------------------------------------
# Timeline (seconds)
# ----------------------------------------------------------------------------
T_LAUNCH = 3.2          # drones rise from the ground into the swarm
T_VORTEX_END = 6.6      # swirling swarm
T_SPHERE_START = 6.6    # swarm -> sphere
T_SPHERE_FORMED = 9.6
T_SPHERE_END = 13.6     # sphere rotates
T_FACE_START = 13.6     # sphere -> portrait
T_FACE_FORMED = 18.2
FIREWORK_START = 7.0
# >>> WINDOW SHAPE: change this to make the window wider/narrower (width / height) <<<
#     9/16 = tall phone-style (default)   1.0 = square   4/3 = wide   16/9 = very wide (landscape)
WINDOW_ASPECT = 16 / 9
CAM_D = 2.3             # camera distance (perspective strength)

WARM = np.array([1.0, 0.80, 0.70], np.float32)

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)

def find_photo(explicit=None):
    if explicit:
        if not os.path.isfile(explicit):
            sys.exit(f"Photo not found: {explicit}")
        return explicit
    cands = []
    for f in os.listdir(HERE):
        p = os.path.join(HERE, f)
        if os.path.isfile(p) and f.lower().endswith(IMG_EXT) and not f.lower().startswith(("drone_show", "screenshot")):
            cands.append(p)
    if cands:
        return max(cands, key=os.path.getmtime)  # newest photo wins
    demo = sorted(glob.glob(os.path.join(HERE, "samples", "*")))
    demo = [d for d in demo if d.lower().endswith(IMG_EXT)]
    if demo:
        print("[!] No photo found next to the script - using the demo image. "
              "Put your photo (jpg/png/...) in this folder.")
        return demo[0]
    sys.exit("No photo found. Put a .jpg/.png photo in the same folder as drone_show.py")

def find_audio(explicit=None):
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    for f in sorted(os.listdir(HERE)):
        if f.lower().endswith(AUDIO_EXT):
            return os.path.join(HERE, f)
    return None

def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

# ----------------------------------------------------------------------------
# Photo  ->  drone positions
# ----------------------------------------------------------------------------
def background_mask(im):
    """True where the pixel is (probably) background. Flood-fills from the borders."""
    small = im.copy()
    small.thumbnail((320, 320))
    small = small.filter(ImageFilter.GaussianBlur(1.5))
    w, h = small.size
    marker = (1, 254, 3)
    seeds = []
    for k in range(0, 9):
        f = k / 8
        seeds += [(int(f * (w - 1)), 0), (int(f * (w - 1)), h - 1), (0, int(f * (h - 1))), (w - 1, int(f * (h - 1)))]
    for sd in seeds:
        if small.getpixel(sd) != marker:
            ImageDraw.floodfill(small, sd, marker, thresh=48)
    arr = np.asarray(small)
    bg = np.all(arr == np.array(marker), axis=-1)
    m = Image.fromarray((~bg * 255).astype(np.uint8))           # foreground
    m = m.filter(ImageFilter.MedianFilter(5))
    m = m.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))   # close holes
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))   # remove specks
    return m  # 'L' image, 255 = subject

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16.0

def hex_lattice(w, h, s):
    dy = s * 0.8660254
    nj, ni = int(h / dy) + 1, int(w / s) + 2
    jj, ii = np.meshgrid(np.arange(nj), np.arange(ni), indexing="ij")
    X = ii * s + (jj % 2) * s * 0.5
    Y = jj * dy
    ok = (X < w - 1) & (Y < h - 1)
    return X[ok], Y[ok], ii[ok], jj[ok]

def build_portrait(path, target_n, args):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((900, 900), Image.LANCZOS)

    # --- find subject --------------------------------------------------------
    mask_img = None
    if args.bg != "keep":
        try:
            if args.bg == "ai":
                from rembg import remove  # optional, better results
                cut = remove(im)
                mask_img = cut.split()[-1]
            else:
                mask_img = background_mask(im).resize(im.size, Image.BILINEAR)
        except Exception as e:
            print(f"[!] background removal skipped ({e})")
        if mask_img is not None:
            frac = (np.asarray(mask_img) > 127).mean()
            if frac < 0.08 or frac > 0.97:
                mask_img = None
    if mask_img is not None:
        bbox = mask_img.point(lambda v: 255 if v > 127 else 0).getbbox()
        pad = int(0.03 * max(im.size))
        bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                min(im.size[0], bbox[2] + pad), min(im.size[1], bbox[3] + pad))
        im, mask_img = im.crop(bbox), mask_img.crop(bbox)
    w, h = im.size
    rgb = np.asarray(im).astype(np.float32) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)

    if mask_img is not None:
        mask = np.asarray(mask_img) > 127
    else:  # no clean cut-out: use a soft oval so the photo edges don't show as a rectangle
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) <= 1.0

    # --- tone: stretch + local contrast so eyes / hair strands pop -----------------------
    lo, hi = np.percentile(lum[mask], (2, 98))
    tone = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)
    if args.invert:
        tone = 1 - tone
    t8 = Image.fromarray((tone * 255).astype(np.uint8))
    blur = np.asarray(t8.filter(ImageFilter.GaussianBlur(max(w, h) / 45))).astype(np.float32) / 255
    tone = np.clip(tone + 1.1 * (tone - blur), 0, 1)
    thr = np.percentile(tone[mask], args.dark_cut)

    def keep_for(s):
        X, Y, ii, jj = hex_lattice(w, h, s)
        xi, yi = X.astype(int), Y.astype(int)
        tv = tone[yi, xi]
        ok = mask[yi, xi] & (tv + (BAYER[jj % 4, ii % 4] - 0.5) * 0.35 > thr)
        return X[ok], Y[ok], tv[ok], rgb[yi[ok], xi[ok]]

    lo_s, hi_s = 1.0, float(max(w, h))
    for _ in range(28):  # find lattice spacing that gives ~target_n drones
        mid = (lo_s + hi_s) / 2
        if len(keep_for(mid)[0]) > target_n:
            lo_s = mid
        else:
            hi_s = mid
    s_img = hi_s
    X, Y, tv, col = keep_for(s_img)

    PH = 1.18  # world height of the portrait (screen width == 1.0)
    sc = min(PH / h, 0.90 / w)
    x = (X - w / 2) * sc
    y = -(Y - h / 2) * sc
    x -= (x.max() + x.min()) / 2
    y -= (y.max() + y.min()) / 2
    y += 0.03
    # gentle 3-D relief: head bulges toward the camera, bright = slightly nearer
    rx = x / max(np.abs(x).max(), 1e-3)
    ry = y / max(np.abs(y).max(), 1e-3)
    z = -(0.11 * np.sqrt(np.clip(1 - 0.55 * rx ** 2 - 0.35 * ry ** 2, 0, 1)) + 0.035 * tv)
    pts = np.stack([x, y, z], 1).astype(np.float32)

    # colours
    if args.color == "photo":
        c = col / np.maximum(col.max(1, keepdims=True), 0.35)
        c = 0.65 * c + 0.35 * WARM
    elif args.color == "white":
        c = np.ones_like(col) * np.array([1.0, 0.97, 0.92], np.float32)
    else:
        c = np.ones_like(col) * WARM
    bri = 0.45 + 0.55 * np.clip(tv, 0, 1)
    return pts, c.astype(np.float32), bri.astype(np.float32), s_img * sc

def text_points(text, spacing, y_center, max_w=0.86, height=0.085):
    fonts = ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "Helvetica.ttc",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
    font = None
    for f in fonts:
        try:
            font = ImageFont.truetype(f, 200)
            break
        except Exception:
            pass
    if font is None:
        font = ImageFont.load_default()
    img = Image.new("L", (3000, 360), 0)
    ImageDraw.Draw(img).text((20, 20), text, fill=255, font=font)
    bb = img.getbbox()
    if not bb:
        return np.zeros((0, 3), np.float32)
    img = img.crop(bb)
    w, h = img.size
    sc = min(height / h, max_w / w)
    X, Y, _, _ = hex_lattice(w, h, spacing / sc)
    a = np.asarray(img)
    ok = a[Y.astype(int), X.astype(int)] > 127
    X, Y = X[ok], Y[ok]
    x = (X - w / 2) * sc
    y = -(Y - h / 2) * sc + y_center
    return np.stack([x, y, np.full_like(x, -0.02)], 1).astype(np.float32)

# ----------------------------------------------------------------------------
# Fireworks
# ----------------------------------------------------------------------------
PALETTE = np.array([[255, 90, 160], [255, 210, 80], [90, 255, 160], [80, 200, 255],
                    [190, 110, 255], [255, 140, 60], [255, 255, 255]], np.float32) / 255

class Fireworks:
    def __init__(self, W, H, rng, U=None):
        self.W, self.H, self.rng = W, H, rng
        self.U = U or W
        self.reset()

    def reset(self):
        self.p = np.zeros((0, 2), np.float32)
        self.v = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.maxlife = np.zeros(0, np.float32)
        self.g = np.zeros(0, np.float32)
        self.col = np.zeros((0, 3), np.float32)
        self.next_t = FIREWORK_START

    def burst(self, cx, cy):
        r, W = self.rng, self.U
        kind = r.choice(["peony", "ring", "willow", "peony"])
        col = PALETTE[r.integers(0, len(PALETTE) - 1)]
        s0 = W * r.uniform(0.17, 0.26)
        if kind == "ring":
            n = 110
            a = np.linspace(0, 2 * np.pi, n, endpoint=False)
            tilt = r.uniform(0.35, 1.0)
            v = np.stack([np.cos(a) * s0, np.sin(a) * s0 * tilt], 1)
            life, g, c = np.full(n, 1.5), np.full(n, W * 0.05), np.tile(col, (n, 1))
        elif kind == "willow":
            n = 170
            a = r.uniform(0, 2 * np.pi, n)
            sp = s0 * r.uniform(0.3, 1.0, n)
            v = np.stack([np.cos(a) * sp, np.sin(a) * sp], 1)
            life, g = r.uniform(2.2, 3.4, n), np.full(n, W * 0.16)
            c = np.tile(np.array([1.0, 0.78, 0.35], np.float32), (n, 1))
        else:
            n = 230
            a = r.uniform(0, 2 * np.pi, n)
            sp = s0 * r.uniform(0.82, 1.0, n)
            v = np.stack([np.cos(a) * sp, np.sin(a) * sp], 1)
            life, g = r.uniform(1.4, 2.1, n), np.full(n, W * 0.07)
            c = np.tile(col, (n, 1))
            c = np.where((r.random(n) < 0.25)[:, None], np.array([1, 1, 1.0]), c)
        self.p = np.concatenate([self.p, np.tile([cx, cy], (n, 1)).astype(np.float32)])
        self.v = np.concatenate([self.v, v.astype(np.float32)])
        self.life = np.concatenate([self.life, life.astype(np.float32)])
        self.maxlife = np.concatenate([self.maxlife, life.astype(np.float32)])
        self.g = np.concatenate([self.g, g.astype(np.float32)])
        self.col = np.concatenate([self.col, c.astype(np.float32)])

    def update(self, t, dt):
        W, H, r = self.W, self.H, self.rng
        while t >= self.next_t:
            zone = r.random()
            if zone < 0.38:
                fx = r.uniform(0.08, 0.30)
            elif zone < 0.76:
                fx = r.uniform(0.70, 0.92)
            else:
                fx = r.uniform(0.30, 0.70)
            fy = r.uniform(0.07, 0.20) if 0.30 < fx < 0.70 else r.uniform(0.08, 0.42)
            self.burst(fx * W, fy * H)
            self.next_t += r.uniform(0.7, 1.7) if t < T_FACE_FORMED else r.uniform(0.9, 1.9)
        if len(self.life):
            self.v *= math.exp(-1.7 * dt)
            self.v[:, 1] += self.g * dt
            self.p += self.v * dt
            self.life -= dt
            alive = self.life > 0
            if not alive.all():
                for k in ("p", "v", "life", "maxlife", "g", "col"):
                    setattr(self, k, getattr(self, k)[alive])

    def draw(self, buf, rad):
        if not len(self.life):
            return
        f = np.clip(self.life / self.maxlife, 0, 1) ** 0.6
        f *= 0.75 + 0.25 * self.rng.random(len(f))  # sparkle
        col = np.clip(self.col * f[:, None] * 255, 0, 255).astype(np.uint8)
        ix, iy = self.p[:, 0].astype(int), self.p[:, 1].astype(int)
        W, H = buf.shape[:2]
        ok = (ix > 1) & (ix < W - 2) & (iy > 1) & (iy < H - 2)
        ix, iy, col = ix[ok], iy[ok], col[ok]
        stamp(buf, ix, iy, col, rad)

OFFS_CACHE = {}

def offsets(r):
    if r not in OFFS_CACHE:
        OFFS_CACHE[r] = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                         if 0 < dx * dx + dy * dy <= r * r + 1]
    return OFFS_CACHE[r]

def stamp(buf, ix, iy, col, r):
    if r > 0:
        dim = (col * 0.5).astype(np.uint8)
        for dx, dy in offsets(r):
            buf[ix + dx, iy + dy] = dim
    buf[ix, iy] = col

# ----------------------------------------------------------------------------
# The show
# ----------------------------------------------------------------------------
class Show:
    def __init__(self, pg, W, H, photo, args):
        self.pg, self.W, self.H, self.args = pg, W, H, args
        self.U = min(W, H * 9 / 16)  # world unit (screen width in portrait mode)
        self.rng = np.random.default_rng(args.seed)
        rng = self.rng

        pts, col, bri, spacing = build_portrait(photo, args.drones, args)
        K = len(pts)
        if args.text:
            tp = text_points(args.text, spacing, y_center=pts[:, 1].min() - 0.075)
            tcol = np.tile(np.array([0.85, 0.75, 1.0], np.float32), (len(tp), 1))
            pts = np.concatenate([pts, tp])
            col = np.concatenate([col, tcol])
            bri = np.concatenate([bri, np.full(len(tp), 0.95, np.float32)])
        N = len(pts)
        self.N = N
        print(f"Drones: {N}")

        # --- order drones so the sphere->portrait morph looks coherent ---------------------
        nb = max(20, int(math.sqrt(N) * 0.8))
        band = np.floor((pts[:, 1].max() - pts[:, 1]) / (np.ptp(pts[:, 1]) + 1e-6) * (nb - 1e-3)).astype(int)
        order = np.lexsort((pts[:, 0], band))
        self.face, self.face_col, self.face_bri = pts[order], col[order], bri[order]
        i = np.arange(N) + 0.5
        phi = np.arccos(1 - 2 * i / N)
        th = math.pi * (1 + 5 ** 0.5) * i
        sph = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1)
        sband = np.floor((1 - sph[:, 1]) / 2 * (nb - 1e-3)).astype(int)
        az = np.arctan2(sph[:, 0], sph[:, 2])
        self.sph = sph[np.lexsort((az, sband))].astype(np.float32)

        # --- other formations ----------------------------------------------------------------
        self.ground = np.stack([rng.uniform(-0.5, 0.5, N), np.full(N, -0.80) + rng.uniform(0, 0.02, N),
                                rng.uniform(-0.25, 0.5, N)], 1).astype(np.float32)
        d = rng.normal(size=(N, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        v0 = d * (rng.random((N, 1)) ** (1 / 3)) * np.array([0.52, 0.50, 0.36])
        self.v_r = np.hypot(v0[:, 0], v0[:, 2]).astype(np.float32)
        self.v_th = np.arctan2(v0[:, 2], v0[:, 0]).astype(np.float32)
        self.v_y = v0[:, 1].astype(np.float32)
        self.phase = rng.uniform(0, 2 * np.pi, N).astype(np.float32)

        self.delay_launch = rng.random(N).astype(np.float32)
        self.delay_sphere = rng.random(N).astype(np.float32)
        ynorm = (self.face[:, 1].max() - self.face[:, 1]) / (np.ptp(self.face[:, 1]) + 1e-6)
        self.delay_face = (0.72 * ynorm + 0.28 * rng.random(N)).astype(np.float32)
        self.arc_launch = (rng.normal(size=(N, 3)) * 0.05).astype(np.float32)
        self.arc_sphere = (rng.normal(size=(N, 3)) * 0.18).astype(np.float32)
        self.arc_face = (rng.normal(size=(N, 3)) * 0.22).astype(np.float32)

        hue = rng.random(N)
        self.swarm_col = self.hsv(hue, 0.38, 1.0)
        self.swarm_col[rng.random(N) < 0.4] = np.array([0.80, 0.90, 1.0], np.float32)

        # --- rendering buffers ----------------------------------------------------------------
        self.rad = max(1, int(round(self.U / 720 * 1.1)))
        self.trail_d = np.zeros((W, H, 3), np.uint8)
        self.trail_f = np.zeros((W, H, 3), np.uint8)
        self.lut_d = (np.arange(256) * 0.70).astype(np.uint8)
        self.lut_f = (np.arange(256) * 0.90).astype(np.uint8)
        self.fw = Fireworks(W, H, np.random.default_rng(args.seed + 1), self.U)
        self.make_background()
        self.stars_t = rng.uniform(0, 6.28, len(self.stars)).astype(np.float32)

    # ---- helpers -------------------------------------------------------------------------------
    @staticmethod
    def hsv(h, s, v):
        h6 = (h % 1.0) * 6
        i = h6.astype(int) % 6
        f = h6 - np.floor(h6)
        p, q, t_ = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
        out = np.zeros((len(h), 3), np.float32)
        for k, (r, g, b) in enumerate([(v, t_, p), (q, v, p), (p, v, t_), (p, q, v), (t_, p, v), (v, p, q)]):
            sel = i == k
            out[sel, 0] = np.broadcast_to(r, h.shape)[sel]
            out[sel, 1] = np.broadcast_to(g, h.shape)[sel]
            out[sel, 2] = np.broadcast_to(b, h.shape)[sel]
        return out

    def make_background(self):
        pg, W, H, rng = self.pg, self.W, self.H, self.rng
        y = np.linspace(0, 1, H, dtype=np.float32)[None, :, None]
        top, mid, low = np.array([3, 4, 12]), np.array([8, 7, 24]), np.array([34, 14, 58])
        g = np.where(y < 0.6, top + (mid - top) * (y / 0.6), mid + (low - mid) * np.clip((y - 0.6) / 0.4, 0, 1) ** 1.6)
        bg = np.broadcast_to(g, (W, H, 3)).astype(np.float32).copy()
        xx = np.linspace(-1, 1, W, dtype=np.float32)[:, None, None]
        yy = np.linspace(-1, 1, H, dtype=np.float32)[None, :, None]
        bg *= (1 - 0.35 * np.clip(xx ** 2 + yy ** 2 - 0.4, 0, 1))  # vignette
        self.bg = pg.surfarray.make_surface(np.clip(bg, 0, 255).astype(np.uint8))
        # skyline (drawn on top of the drones so they launch from "behind" the city)
        sky = pg.Surface((W, H), pg.SRCALPHA)
        x, base = 0, int(H * 0.965)
        while x < W:
            bw = int(rng.uniform(0.035, 0.09) * W)
            bh = int(rng.uniform(0.012, 0.055) * H)
            pg.draw.rect(sky, (2, 2, 6, 255), (x, base - bh, bw, H - base + bh))
            for wy in range(base - bh + 6, base - 4, max(6, int(H * 0.008))):
                for wx in range(x + 4, x + bw - 4, max(6, int(W * 0.012))):
                    if rng.random() < 0.12:
                        pg.draw.rect(sky, (255, 200, 120, 190), (wx, wy, max(1, W // 360), max(1, W // 360)))
            x += bw + int(rng.uniform(0, 0.01) * W)
        pg.draw.rect(sky, (2, 2, 6, 255), (0, base + int(H * 0.012), W, H))
        self.skyline = sky
        n = int(W * H / 5200)
        self.stars = np.stack([rng.uniform(2, W - 2, n), rng.uniform(2, H * 0.78, n)], 1).astype(int)
        self.star_b = rng.uniform(25, 120, n).astype(np.float32)

    # ---- drone motion -----------------------------------------------------------------------------
    def vortex(self, t):
        om = 0.55 / (0.22 + self.v_r)
        th = self.v_th + om * t
        c = np.array([0.12 * math.sin(0.5 * t), 0.06 * math.sin(0.37 * t) + 0.02, 0.0], np.float32)
        return np.stack([self.v_r * np.cos(th), self.v_y + 0.04 * np.sin(1.7 * t + self.phase),
                         self.v_r * np.sin(th)], 1) + c

    def sphere(self, t):
        R = 0.355 * (1 + 0.012 * math.sin(2.2 * t))
        a, tl = 0.75 * t, 0.32
        ca, sa, ct, st = math.cos(a), math.sin(a), math.cos(tl), math.sin(tl)
        p = self.sph
        x, z = p[:, 0] * ca + p[:, 2] * sa, -p[:, 0] * sa + p[:, 2] * ca
        y = p[:, 1]
        y2, z2 = y * ct - z * st, y * st + z * ct
        return np.stack([x, y2, z2], 1) * R + np.array([0, 0.03, 0], np.float32)

    @staticmethod
    def blend(A, B, u, delay, arc, span=0.6):
        e = sstep((u - delay * span) / (1 - span))
        return A + (B - A) * e[:, None] + arc * np.sin(np.pi * e)[:, None], e

    def positions(self, t):
        if t < T_LAUNCH:
            P, _ = self.blend(self.ground, self.vortex(t), t / T_LAUNCH, self.delay_launch, self.arc_launch, 0.7)
        elif t < T_SPHERE_START:
            P = self.vortex(t)
        elif t < T_SPHERE_FORMED:
            P, _ = self.blend(self.vortex(t), self.sphere(t), (t - T_SPHERE_START) / (T_SPHERE_FORMED - T_SPHERE_START),
                              self.delay_sphere, self.arc_sphere)
        elif t < T_FACE_START:
            P = self.sphere(t)
        elif t < T_FACE_FORMED:
            P, _ = self.blend(self.sphere(t), self.face, (t - T_FACE_START) / (T_FACE_FORMED - T_FACE_START),
                              self.delay_face, self.arc_face, 0.65)
        else:
            P = self.face + 0.0015 * np.stack([np.sin(2 * t + self.phase), np.cos(2.3 * t + self.phase * 2),
                                              np.zeros(self.N)], 1)
        return P

    # ---- one frame ------------------------------------------------------------------------------------
    def render(self, t, dt):
        pg, W, H, U = self.pg, self.W, self.H, self.U
        P = self.positions(t)

        # camera sway once the portrait is forming
        sway = sstep((t - T_FACE_START - 1.5) / 4.0)
        yaw = 0.17 * math.sin(0.55 * (t - T_FACE_START)) * sway + 0.05 * math.sin(0.4 * t)
        pitch = 0.04 * math.sin(0.43 * t) * sway
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        x = P[:, 0] * cy_ + P[:, 2] * sy_
        z = -P[:, 0] * sy_ + P[:, 2] * cy_
        y = P[:, 1] * math.cos(pitch) - z * math.sin(pitch)
        z = P[:, 1] * math.sin(pitch) + z * math.cos(pitch)
        k = CAM_D / (CAM_D + z)
        sx, sy = W * 0.5 + x * k * U, H * 0.47 - y * k * U

        # colour / brightness
        ww = sstep((t - 7.5) / 2.5)
        tw = sstep((t - T_FACE_START - 1.0) / (T_FACE_FORMED - T_FACE_START))
        c = self.swarm_col + (WARM - self.swarm_col) * ww
        c = c + (self.face_col - c) * tw
        bri = 1.0 + (self.face_bri - 1.0) * tw
        bri = bri * (0.86 + 0.14 * np.sin(t * 6.0 + self.phase * 3))
        bri = bri * (1 - 0.40 * np.clip((z + 0.4) / 0.8, 0, 1))        # far = dimmer
        launch_fade = np.clip(t / 0.6, 0, 1)
        if t > T_FACE_FORMED:
            wy = 0.75 - ((t - T_FACE_FORMED) % 5.5) * 0.42              # shimmer sweeping down the face
            bri = bri * (1 + 0.32 * np.exp(-((P[:, 1] - wy) / 0.09) ** 2))
        col = np.clip(c * bri[:, None] * 255 * launch_fade, 0, 255).astype(np.uint8)

        # draw drones (far first so near ones win)
        ix, iy = sx.astype(np.int32), sy.astype(np.int32)
        r = self.rad
        ok = (ix > r) & (ix < W - r - 1) & (iy > r) & (iy < H - r - 1)
        order = np.argsort(-z[ok])
        ixo, iyo, colo = ix[ok][order], iy[ok][order], col[ok][order]
        dots = np.zeros((W, H, 3), np.uint8)
        stamp(dots, ixo, iyo, colo, r)

        # fireworks + stars
        self.fw.update(t, dt)
        fwb = np.zeros((W, H, 3), np.uint8)
        self.fw.draw(fwb, r)
        tw_s = (0.55 + 0.45 * np.sin(t * 2.0 + self.stars_t)) * self.star_b
        sc = np.stack([tw_s, tw_s, tw_s * 1.1], 1).clip(0, 255).astype(np.uint8)
        fwb[self.stars[:, 0], self.stars[:, 1]] = np.maximum(fwb[self.stars[:, 0], self.stars[:, 1]], sc)

        self.trail_d = np.maximum(self.lut_d[self.trail_d], dots)
        self.trail_f = np.maximum(self.lut_f[self.trail_f], fwb)
        comp = np.maximum(self.trail_d, self.trail_f)

        # compose with bloom
        layer = pg.surfarray.make_surface(comp)
        out = self.bg.copy()
        out.blit(layer, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        for div, gain in ((5, 125), (14, 150)):
            sm = pg.transform.smoothscale(layer, (max(2, W // div), max(2, H // div)))
            bg_ = pg.transform.smoothscale(sm, (W, H))
            bg_.fill((gain, gain, gain), special_flags=pg.BLEND_RGB_MULT)
            out.blit(bg_, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        out.blit(self.skyline, (0, 0))
        return out

# ----------------------------------------------------------------------------
# Run modes
# ----------------------------------------------------------------------------
def run_export(show, args, audio):
    ff = find_ffmpeg()
    if not ff:
        sys.exit("Video export needs ffmpeg.  Run:  pip install imageio-ffmpeg   (or install ffmpeg)")
    W, H, fps = show.W, show.H, args.fps
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-af", "apad", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-t", str(args.duration), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.export]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(args.duration * fps)
    for f in range(n):
        surf = show.render(f / fps, 1 / fps)
        proc.stdin.write(show.pg.image.tostring(surf, "RGB"))
        if f % 30 == 0:
            print(f"\r  rendering {f * 100 // n:3d}%", end="", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"\r  done -> {args.export}          ")

def run_live(pg, show, args, audio):
    W, H = show.W, show.H
    screen = pg.display.set_mode((W, H), pg.SCALED | pg.RESIZABLE)
    pg.display.set_caption("Drone Show  -  SPACE pause | R restart | F fullscreen | S screenshot | ESC quit")
    clock = pg.time.Clock()
    music = False
    if audio:
        try:
            pg.mixer.init()
            pg.mixer.music.load(audio)
            pg.mixer.music.play(-1)
            music = True
        except Exception as e:
            print(f"[!] could not play audio: {e}")
    t, paused, shot = 0.0, False, 0
    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.KEYDOWN:
                if e.key == pg.K_SPACE:
                    paused = not paused
                    if music:
                        (pg.mixer.music.pause if paused else pg.mixer.music.unpause)()
                elif e.key == pg.K_r:
                    t = 0.0
                    show.fw.reset()
                    show.trail_d[:] = 0
                    show.trail_f[:] = 0
                    if music:
                        pg.mixer.music.play(-1)
                elif e.key == pg.K_f:
                    pg.display.toggle_fullscreen()
                elif e.key == pg.K_s:
                    name = os.path.join(HERE, f"screenshot_{shot:02d}.png")
                    pg.image.save(screen, name)
                    shot += 1
                    print("saved", name)
        if not paused:
            t += dt
            if args.loop and t > args.loop_after:
                t = 0.0
                show.fw.reset()
        surf = show.render(t, 0 if paused else dt)
        screen.blit(surf, (0, 0))
        pg.display.flip()

def main():
    ap = argparse.ArgumentParser(description="Photo -> drone light show animation")
    ap.add_argument("--photo", help="path to your photo (default: newest image in this folder)")
    ap.add_argument("--drones", type=int, default=7000, help="number of drones/dots (default 7000)")
    ap.add_argument("--export", metavar="OUT.mp4", help="render to a video file instead of a live window")
    ap.add_argument("--duration", type=float, default=28.0, help="seconds to render when exporting")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default=None, help="WxH, e.g. 1280x720 (wide) or 720x1280 (tall)")
    ap.add_argument("--text", help='optional caption made of drones under the portrait, e.g. --text "AARZOO"')
    ap.add_argument("--color", choices=["warm", "photo", "white"], default="warm", help="drone colours on the portrait")
    ap.add_argument("--bg", choices=["auto", "ai", "keep"], default="auto",
                    help="background removal: auto (simple), ai (needs 'pip install rembg'), keep (use whole photo)")
    ap.add_argument("--dark-cut", type=float, default=16, help="%% of darkest pixels left empty (0-60). Higher = more contrast")
    ap.add_argument("--invert", action="store_true", help="use if your photo has a bright background / dark subject looks wrong")
    ap.add_argument("--music", help="audio file to play (default: any mp3/wav in this folder)")
    ap.add_argument("--no-music", action="store_true")
    ap.add_argument("--loop", action="store_true", help="restart automatically (live mode)")
    ap.add_argument("--loop-after", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.export:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    try:
        import pygame as pg
    except ImportError:
        sys.exit("pygame is missing.  Run:  pip install -r requirements.txt")
    pg.init()

    if args.size:
        W, H = (int(v) for v in args.size.lower().split("x"))
    elif args.export:
        W, H = 1080, 1920
    else:
        try:
            dh = pg.display.get_desktop_sizes()[0][1]
        except Exception:
            dh = 1000
        H = min(1280, int(dh * 0.88))
        if WINDOW_ASPECT > 1:
            H = min(H, 720)
        W = int(H * WINDOW_ASPECT)
    W, H = W // 2 * 2, H // 2 * 2
    if args.export:
        pg.display.set_mode((1, 1))

    photo = find_photo(args.photo)
    print("Photo:", os.path.basename(photo))
    show = Show(pg, W, H, photo, args)
    audio = None if args.no_music else find_audio(args.music)
    if audio:
        print("Music:", os.path.basename(audio))

    if args.export:
        run_export(show, args, audio)
    else:
        run_live(pg, show, args, audio)
    pg.quit()

if __name__ == "__main__":
    main()
