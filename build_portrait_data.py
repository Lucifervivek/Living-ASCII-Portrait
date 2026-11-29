"""Builds portrait-data.js from tools/cutout.png (background already removed).
All coordinates are fitted by hand to this one photo.  Needs: Pillow numpy opencv-python"""
import json, os
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
rgba = np.array(Image.open(os.path.join(HERE, 'cutout.png')).convert('RGBA'))
CROP = (30, 40, 606, 760)                 # head down to folded arms
W, H, COLS, ROWS = 640, 800, 160, 143
S = W / (CROP[2] - CROP[0])
x0, y0, x1, y1 = CROP
img = cv2.resize(rgba[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_LANCZOS4)
alpha = img[:, :, 3] / 255.0
gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
# fill the removed background from nearby subject pixels so edges don't produce halos
w = (alpha > 0.9).astype(float)
fill = cv2.GaussianBlur(gray * w, (0, 0), 9) / (cv2.GaussianBlur(w, (0, 0), 9) + 1e-6)
gray = np.where(alpha > 0.9, gray, fill).clip(0, 255).astype(np.uint8)
detail = gray.astype(float) - cv2.GaussianBlur(gray, (0, 0), 6).astype(float)

def zp(pts):   # points traced on a 4x head zoom whose origin is photo (180, 60)
    return np.array([[(x / 4 + 180 - x0) * S, (y / 4 + 60 - y0) * S] for x, y in pts], np.int32)
def pp(pts):   # points in original photo pixels
    return np.array([[(x - x0) * S, (y - y0) * S] for x, y in pts], np.int32)

HAIR = zp([(130,370),(150,230),(240,80),(400,30),(590,45),(735,160),(830,290),(850,380),(820,520),(785,500),(750,420),(660,305),(520,265),(360,275),(255,350),(205,470),(185,560),(155,450)])
FACE = zp([(205,470),(255,350),(360,275),(520,265),(660,305),(750,420),(800,540),(865,540),(860,650),(805,780),(745,930),(630,1030),(500,1055),(385,1025),(285,920),(230,805),(165,690),(145,570),(185,550)])
LENS_L = zp([(252,535),(330,512),(462,525),(455,590),(420,665),(370,690),(305,685),(272,630)])
LENS_R = zp([(540,515),(640,488),(750,500),(748,590),(705,652),(620,668),(578,645),(550,580)])
BRIDGE = zp([(462,535),(500,522),(540,527)])
ARM_L, ARM_R = zp([(252,540),(190,562),(175,575)]), zp([(752,505),(805,540)])
MOUTH = zp([(420,862),(470,848),(520,855),(570,842),(630,845)])
ARMS = pp([(100,600),(215,610),(450,590),(545,590),(545,700),(340,785),(110,740)])

def mask(poly):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [poly], 1); return m
m_hair, m_face, m_l, m_r, m_arms = map(mask, (HAIR, FACE, LENS_L, LENS_R, ARMS))
rim = np.zeros((H, W), np.uint8)
for poly in (LENS_L, LENS_R):
    cv2.polylines(rim, [poly], True, 1, 5)
for line in (BRIDGE, ARM_L, ARM_R):
    cv2.polylines(rim, [line], False, 1, 4)
mouth = np.zeros((H, W), np.uint8); cv2.polylines(mouth, [MOUTH], False, 1, 4)
edges = cv2.GaussianBlur(np.abs(detail), (0, 0), 1.2)

RAMP = " .,:;-~=+*!?#%@08&$"
R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_HAND, R_BODY = 1, 2, 3, 4, 6, 7
cells = []
CW, CH = W / COLS, H / ROWS
for r in range(ROWS):
    for c in range(COLS):
        ys, xs = slice(int(r*CH), int((r+1)*CH)), slice(int(c*CW), int((c+1)*CW))
        cy, cx = min(H-1, int((r+.5)*CH)), int((c+.5)*CW)
        if alpha[ys, xs].mean() < 0.45: continue
        g, d, ed = gray[ys, xs].mean(), detail[ys, xs].mean(), edges[ys, xs].mean()
        region, hw, hs, u, v = R_BODY, 0, 0, 0, 0
        if m_l[cy, cx] or m_r[cy, cx]:
            region = R_EYE_L if m_l[cy, cx] else R_EYE_R
            bx, by, bw, bh = cv2.boundingRect(LENS_L if m_l[cy, cx] else LENS_R)
            u, v = round(((cx-bx)/bw*2-1)*100), round(((cy-by)/bh*2-1)*100)
            val = 16
        elif m_face[cy, cx]:
            region = R_FACE
            val = 30 + (g - 75) * 1.12 + d * 1.6
        elif m_hair[cy, cx] or (cy < 190 and cx > 180 and cx < 450):
            region = R_HAIR
            val = 62 + (g - 30) * 0.6 + d * 2.4
            hw = int(100 * float(np.clip((150 - cy) / 110, 0.08, 0.55)))
            hs = int(cx / 30) % 8
            near = alpha[max(0, cy-11):cy, cx]
            u = 1 if near.size and near.min() < 0.3 and cy < 130 else 0
        else:
            if m_arms[cy, cx]: region = R_HAND
            # the white kurta is toned down so the face stays the focus; folds are boosted
            val = 56 + (g - 190) * 0.55 + ed * 3.4 + d * 0.6
            if region == R_HAND and g < 175: val = (g - 60) * 1.1 + ed * 2
        if cx > 0 and cy > 300:
            val *= 1.0 - 0.45 * np.clip((cy - 600) / 200, 0, 1)   # soft fade at bottom
        if rim[ys, xs].mean() > 0.3:
            region, val, u, v = R_FACE, 255, 0, 0
        elif mouth[ys, xs].mean() > 0.3 and region == R_FACE:
            val *= 0.4
        val = float(np.clip(val, 0, 255))
        lens = region in (R_EYE_L, R_EYE_R)
        if val < 14 and not lens: continue
        idx = max(1, min(len(RAMP)-1, int((val/255)**0.9 * (len(RAMP)-1))))
        if rim[ys, xs].mean() > 0.3: idx = RAMP.index('@')
        lum = int(min(255, 36 + val * 0.9))
        cells.append([c, r, idx, lum, region, hw, hs, 0, u, v])

def eye(poly):
    bx, by, bw, bh = cv2.boundingRect(poly)
    return {'cx': (bx+bw/2)/W, 'cy': (by+bh/2)/H, 'rx': bw/2/W, 'ry': bh/2/H}
nose = zp([(500,640)])[0]
data = {'cols': COLS, 'rows': ROWS, 'srcW': W, 'srcH': H, 'ramp': RAMP,
        'faceCenter': [float(nose[0])/W, float(nose[1])/H],
        'eyes': {'left': eye(LENS_L), 'right': eye(LENS_R)}, 'cells': cells}
with open(os.path.join(HERE, '..', 'portrait-data.js'), 'w') as f:
    f.write('// Auto-generated by tools/build_portrait_data.py\nwindow.PORTRAIT_DATA = ' + json.dumps(data, separators=(',', ':')) + ';\n')
print(len(cells), 'cells')
