import os, json, math
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_PATH = os.path.join(BASE_DIR, 'assets', 'Input1.jpg')
SCRATCH_DIR = os.path.join(BASE_DIR, 'preview')
OUT_JS = os.path.join(BASE_DIR, 'portrait-data.js')

os.makedirs(SCRATCH_DIR, exist_ok=True)

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7

# Exact polygon helper
def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside

def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d

# Polygons traced from preview/coord_check.png & preview/face_grid.png (1024x576)
FACE_POLY = [
    (602, 84), (628, 76), (648, 86), (662, 108), (674, 136),
    (690, 166), (692, 198), (678, 224), (654, 240), (638, 266),
    (584, 266), (586, 224), (566, 200), (562, 168), (568, 144),
    (574, 122), (584, 102)
]

# Top raised arm + hand resting on head
TOP_HAND_POLY = [
    (418, 138), (422, 104), (458, 78), (520, 50), (584, 26),
    (628, 20), (670, 34), (710, 66), (708, 120), (672, 114),
    (660, 88), (624, 70), (584, 72), (534, 96), (484, 132),
    (502, 178), (466, 212), (434, 178)
]

# Lower hand resting near shoulder/collarbone
LOWER_HAND_POLY = [
    (492, 412), (506, 336), (528, 292), (566, 270), (618, 276),
    (642, 310), (610, 326), (572, 318), (548, 354), (542, 412)
]

# Torso, blouse & saree folds
BODY_POLY = [
    (466, 212), (502, 178), (546, 222), (584, 264), (654, 248),
    (692, 290), (718, 360), (720, 480), (722, 576), (420, 576),
    (446, 470), (470, 360), (496, 280)
]

# Eye definitions (almond apertures) from preview/face_grid.png:
EYE_L = {'cx': 587.5, 'cy': 142.0, 'rx': 12.5, 'ry': 7.5, 'tilt': -0.05}
EYE_R = {'cx': 635.0, 'cy': 149.0, 'rx': 16.5, 'ry': 8.2, 'tilt': 0.24}

# Bindi
BINDI = {'cx': 609.5, 'cy': 125.0, 'rx': 3.5, 'ry': 4.5}

def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None

def prepare_portrait_canvas(path):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f'Could not load image: {path}')

    # Frame upper-to-mid portrait cleanly onto 1024x576 right-anchored canvas
    h_src, w_src = bgr.shape[:2]
    if (w_src, h_src) == (W, H):
        canvas = bgr
        sub = bgr[:, 280:1024]
        x_off = 280
    else:
        # Aspect-preserving portrait crop fitted to 576px height, right-aligned at x=280..1024
        y0 = int(h_src * 0.182)
        y1 = int(h_src * 0.682)
        x0 = int(w_src * 0.097)
        x1 = int(w_src * 0.958)
        crop = bgr[y0:y1, x0:x1]
        fit_w = 744
        sub = cv2.resize(crop, (fit_w, H), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        x_off = W - fit_w
        canvas[:, x_off:W] = sub

    # Isolate subject from bright desaturated bokeh background via GrabCut + elliptical wisp recovery
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    _, S_ch, V_ch = cv2.split(hsv)
    gray_sub = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY).astype(np.float32)

    gc_mask = np.full(sub.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[:, :80] = cv2.GC_BGD
    gc_mask[:14, :] = cv2.GC_BGD
    gc_mask[:, -50:] = cv2.GC_BGD
    gc_mask[(S_ch < 14) & (V_ch > 155)] = cv2.GC_PR_BGD
    gc_mask[S_ch > 36] = cv2.GC_FGD
    gc_mask[(V_ch < 85) & (S_ch <= 36)] = cv2.GC_PR_FGD
    xs_sub = np.arange(sub.shape[1])[None, :]
    gc_mask[(V_ch < 45) & (xs_sub > 180) & (xs_sub < sub.shape[1] - 90)] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(sub, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)

    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)

    # Recover delicate wispy hair strands on the right cascade
    bg_est = cv2.dilate(gray_sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    wisp_darkness = np.clip((bg_est - gray_sub - 16.0) / 48.0, 0.0, 1.0)
    near_fg = cv2.dilate((fg > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (85, 85))).astype(np.float32)
    hair_wisp_zone = np.zeros_like(fg)
    hair_wisp_zone[115:, 390:-55] = 1.0
    alpha_sub = np.maximum(fg, wisp_darkness * near_fg * hair_wisp_zone)
    alpha_sub = cv2.GaussianBlur(alpha_sub, (3, 3), 0.7)

    # Build silver-lit hair strand luminance so dark hair gleams softly on #000000 without overpowering the face
    hair_fine = cv2.GaussianBlur(gray_sub, (3, 3), 0.8) - cv2.GaussianBlur(gray_sub, (15, 15), 4.0)
    strand_sheen = np.clip(0.48 + hair_fine / 22.0, 0.08, 1.35)
    hair_base_silver = np.clip(32.0 + (155.0 - gray_sub) * 0.65, 28.0, 145.0)
    hair_lum_sub = np.clip(hair_base_silver * strand_sheen * np.power(alpha_sub, 0.75), 0.0, 255.0)

    # Normal foreground luminance (warm skin & orange saree stay crisp)
    body_lum_sub = np.clip(gray_sub * alpha_sub, 0.0, 255.0)

    # Place back into full 1024x576 coordinate space
    body_full = np.zeros((H, W), dtype=np.float32)
    hair_full = np.zeros((H, W), dtype=np.float32)
    body_full[:, x_off:W] = body_lum_sub
    hair_full[:, x_off:W] = hair_lum_sub

    fg_canvas = np.zeros((H, W, 3), dtype=np.uint8)
    fg_canvas[:, x_off:W] = np.clip(sub.astype(np.float32) * alpha_sub[:, :, None], 0, 255).astype(np.uint8)
    return body_full, hair_full, fg_canvas

body_gray, hair_gray, fg_canvas = prepare_portrait_canvas(IMG_PATH)
img = Image.fromarray(body_gray.astype(np.uint8), mode='L')
smooth = img.filter(ImageFilter.GaussianBlur(radius=1.5))
raw_arr = body_gray.astype(float)
sm_arr = np.array(smooth, dtype=float)

hair_img = Image.fromarray(hair_gray.astype(np.uint8), mode='L')
hair_smooth = hair_img.filter(ImageFilter.GaussianBlur(radius=1.1))
hair_raw_arr = hair_gray.astype(float)
hair_sm_arr = np.array(hair_smooth, dtype=float)

# Rich ASCII density ramp matching reference aesthetic
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = Image.fromarray(cv2.cvtColor(fg_canvas, cv2.COLOR_BGR2RGB))
mdraw = ImageDraw.Draw(mask_img)

# Preview render
prev = Image.new('RGB', (1280, 720), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
try:
    font = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', int(720 / ROWS * 1.08))
except Exception:
    font = ImageFont.load_default()
sx_p, sy_p = 1280 / COLS, 720 / ROWS

region_counts = {1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0}

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        raw_v = 0.50 * val_sm + 0.35 * val_raw + 0.15 * val_p90

        # Check eye sockets first
        el = eye_local_coords(cx, cy, EYE_L)
        er = eye_local_coords(cx, cy, EYE_R)

        # Check bindi
        bd = ((cx - BINDI['cx']) / BINDI['rx']) ** 2 + ((cy - BINDI['cy']) / BINDI['ry']) ** 2

        region = R_HAIR
        extra = {}

        if el is not None:
            region = R_EYE_L
            extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
        elif er is not None:
            region = R_EYE_R
            extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
        elif bd <= 1.0:
            region = R_BINDI
        elif point_in_poly(cx, cy, TOP_HAND_POLY) or point_in_poly(cx, cy, LOWER_HAND_POLY):
            region = R_HAND
        elif point_in_poly(cx, cy, FACE_POLY):
            region = R_FACE
        elif point_in_poly(cx, cy, BODY_POLY):
            region = R_BODY
        else:
            region = R_HAIR

        # Region-specific tone shaping
        if region == R_HAIR:
            h_sm = hair_sm_arr[y0:y1, x0:x1].mean()
            h_raw = hair_raw_arr[y0:y1, x0:x1].mean()
            h_p90 = np.percentile(hair_raw_arr[y0:y1, x0:x1], 90)
            hv = 0.45 * h_sm + 0.35 * h_raw + 0.20 * h_p90
            v = max(0.0, (hv - 5.0) * 1.25)
            v = min(255.0, (v / 255.0) ** 0.90 * 255.0) if v > 0 else 0.0
            threshold = 9.0
        elif region in (R_EYE_L, R_EYE_R):
            # Include EVERY cell inside the eye socket so blinking/tracking animates seamlessly
            v = min(255.0, max(0.0, (raw_v - 4.0) * 1.28))
            threshold = -1.0
        elif region == R_BINDI:
            v = min(255.0, max(0.0, (raw_v - 18.0) * 0.9))
            threshold = 28.0
        else:
            v = min(255.0, max(0.0, (raw_v - 6.0) * 1.24))
            threshold = 12.0

        if v < threshold:
            continue

        # Hair metadata: strand ID, zone, and anchor weight (0 near scalp/face, 1 on free-flowing cascade)
        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            w_dist = min(1.0, d_face / 95.0)
            w_vert = min(1.0, max(0.0, (cy - 65.0) / 260.0))
            hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
            if cy > 340:
                hw = min(1.0, hw * 1.18)

            if cy < 115 and 555 < cx < 685:
                hz = 0
                hs = int((cx - 555) / 20) % 8
            elif cx <= 600:
                if cy > 300:
                    hz = 3
                else:
                    hz = 1
                wave_shift = math.sin(cy * 0.014) * 24.0
                hs = int(((cx + wave_shift) - 420) / 28.0) % 10
            else:
                if cy > 290:
                    hz = 4
                else:
                    hz = 2
                wave_shift = math.sin(cy * 0.016 + 1.2) * 20.0
                hs = (10 + int(((cx - 630) + wave_shift) / 26.0)) % 16

            outer_c = max(0, c - 2) if cx < 610 else min(COLS - 1, c + 2)
            ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
            is_edge = 1 if hair_sm_arr[y0:y1, ox0:ox1].mean() < 10.0 and cy > 85 else 0
            extra['edge'] = is_edge

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))

        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
        region_counts[region] += 1

        if idx > 0:
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

        colors = {
            R_HAIR: (40, 140, 255) if hz in (0, 1, 2) else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BINDI: (255, 40, 80),
            R_HAND: (230, 110, 255),
            R_BODY: (170, 170, 170),
        }
        col_rgb = colors[region]
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=col_rgb)

# Save diagnostic images
prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

# Write portrait-data.js
payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [618 / W, 165 / H],
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

with open(OUT_JS, 'w') as f:
    f.write('// Auto-generated from portrait image (220x92 grid)\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
