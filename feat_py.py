"""Reference feature extractor (colour + texture, 163 dims). The browser app reimplements exactly this in JS.

Input: RGB uint8 image 256x256. Steps:
  1. 2x2 mean pooling -> 128x128 float64
  2. HSV (standard formulas) -> 32-bin density histograms per channel (96) + mean/std/skew per channel (9)
  3. grey = 0.299R + 0.587G + 0.114B
  4. LBP (8 neighbours, radius 1, no interpolation, 'uniform' labels 0..9) -> normalised 10-bin histogram (10)
  5. GLCM on grey//8 (32 levels), d in {1,3}, angles 0/45/90/135, symmetric, normalised ->
     contrast, homogeneity, energy, correlation, dissimilarity, ASM  (6 x 2 x 4 = 48)
"""
import numpy as np

def pool(img):
    a = img.astype(np.float64)
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4.0

def hsv(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b); dl = mx - mn
    v = mx / 255.0
    s = np.where(mx > 0, dl / np.where(mx > 0, mx, 1), 0.0)
    safe = np.where(dl > 0, dl, 1)
    hr = np.mod((g - b) / safe, 6.0); hg = (b - r) / safe + 2.0; hb = (r - g) / safe + 4.0
    h = np.where(dl == 0, 0.0, np.where(mx == r, hr, np.where(mx == g, hg, hb))) / 6.0
    return h, s, v

def color_feats(a):
    out = []
    chans = hsv(a)
    for c in chans:
        idx = np.minimum(np.floor(c * 32).astype(int), 31)
        out.append(np.bincount(idx.ravel(), minlength=32) * 32.0 / c.size)
    mom = []
    for c in chans:
        x = c.ravel(); mu = x.mean(); sd = np.sqrt(((x - mu) ** 2).mean())
        mom += [mu, sd, ((x - mu) ** 3).mean() / (sd ** 3 + 1e-8)]
    return np.concatenate(out + [np.array(mom)])

NB = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
# uniform LBP lookup: number of 1s if <=2 circular transitions, else 9
LUT = np.zeros(256, dtype=int)
for code in range(256):
    bits = [(code >> k) & 1 for k in range(8)]
    tr = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
    LUT[code] = sum(bits) if tr <= 2 else 9

def lbp_hist(gr):
    H, W = gr.shape; c = gr[1:H - 1, 1:W - 1]; code = np.zeros(c.shape, dtype=int)
    for k, (dy, dx) in enumerate(NB):
        code |= (gr[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx] >= c).astype(int) << k
    lab = LUT[code]
    return np.bincount(lab.ravel(), minlength=10) / lab.size

def glcm_feats(gr):
    q = np.minimum(np.floor(gr / 8.0).astype(int), 31); H, W = q.shape
    offs = []
    for d in (1, 3):
        offs.append([(0, d), (-d, d), (-d, 0), (-d, -d)])
    I, J = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    props = {k: np.zeros((2, 4)) for k in ("con", "hom", "ene", "cor", "dis", "asm")}
    for di, row in enumerate(offs):
        for ai, (dy, dx) in enumerate(row):
            y0, y1 = max(0, -dy), H - max(0, dy); x0, x1 = max(0, -dx), W - max(0, dx)
            a = q[y0:y1, x0:x1].ravel(); b = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
            P = np.bincount(a * 32 + b, minlength=1024).reshape(32, 32).astype(np.float64)
            P = P + P.T; P /= P.sum()
            asm = (P ** 2).sum()
            mu = (I * P).sum(); sd = np.sqrt((((I - mu) ** 2) * P).sum())
            props["con"][di, ai] = (P * (I - J) ** 2).sum()
            props["hom"][di, ai] = (P / (1.0 + (I - J) ** 2)).sum()
            props["ene"][di, ai] = np.sqrt(asm)
            props["cor"][di, ai] = 1.0 if sd < 1e-12 else (P * (I - mu) * (J - mu)).sum() / (sd * sd)
            props["dis"][di, ai] = (P * np.abs(I - J)).sum()
            props["asm"][di, ai] = asm
    return np.concatenate([props[k].ravel() for k in ("con", "hom", "ene", "cor", "dis", "asm")])

def features(img256):
    a = pool(img256)
    gr = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return np.concatenate([color_feats(a), lbp_hist(gr), glcm_feats(gr)])
