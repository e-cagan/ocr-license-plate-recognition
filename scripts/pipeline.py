# scripts/pipeline.py
from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2, torch, re
from pathlib import Path
import numpy as np

# ---- NumPy 2.x uyumluluk shim (paddleocr det postprocess için) ----
if not hasattr(np, "int"):   np.int = int    # noqa
if not hasattr(np, "bool"):  np.bool = bool  # noqa
if not hasattr(np, "float"): np.float = float  # noqa

# -------- config --------
IMG_PATH  = 'dataset/test/images/20240309_135148_516_ATS018_7288_A_jpg.rf.23aabbb7082fd411d526a5dd037c1d88.jpg'
WEIGHTS   = 'models/best.pt'
IMG_SIZE  = 1280          # plakayı büyütmek için
CONF      = 0.25
IOU       = 0.6
PAD_RATIO = 0.25        # karakter kesilmesin diye biraz fazla
OUT_PATH  = 'results/out.jpg'
REC_MIN_SCORE = 0.50     # bunun altı için fallback det+rec dene
# ------------------------

device = 0 if torch.cuda.is_available() else 'cpu'
det_model = YOLO(WEIGHTS)

# OCR: rec-only (hızlı) ve CPU (cuDNN derdi yok)
ocr_rec = PaddleOCR(
    lang='en',
    det=False,
    rec=True,
    use_angle_cls=True,
    use_gpu=False,
    show_log=False,
    rec_image_shape='3,48,640',
    rec_batch_num=6,
    use_space_char=True
)


# Lazy oluşturulacak: det+rec (fallback için)
ocr_det = None

PLATE_RE = re.compile(r"[A-Z0-9\-]{4,10}")

ALLOWED = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

# ---------------- utils ----------------
def clamp_box(x1, y1, x2, y2, w, h):
    return max(0, x1), max(0, y1), min(w-1, x2), min(h-1, y2)

def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img

def resize_short_side(img, target=400):
    h, w = img.shape[:2]
    s = min(h, w)
    if s >= target: return img
    scale = target / float(s)
    return cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)

def unsharp(img, amount=1.0, radius=2):
    blur = cv2.GaussianBlur(img, (0,0), radius)
    return cv2.addWeighted(img, 1+amount, blur, -amount, 0)

def enforce_min_height(img, target_h=96):
    h, w = img.shape[:2]
    if h >= target_h: 
        return img
    scale = target_h / float(h)
    return cv2.resize(img, (int(w*scale), target_h), interpolation=cv2.INTER_CUBIC)

def rotate_keep(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def preproc_variants(bgr):
    """Renkli ağırlıklı, hafif keskinleştirme; threshold sadece 1 varyant."""
    outs = []
    # v0: renkli + hafif unsharp
    v0 = cv2.GaussianBlur(bgr, (0,0), 1.2)
    v0 = cv2.addWeighted(bgr, 1.35, v0, -0.35, 0)
    outs.append(v0)

    # v1: gri + CLAHE -> tekrar BGR
    g  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.createCLAHE(2.0, (8,8)).apply(g)
    outs.append(cv2.cvtColor(g1, cv2.COLOR_GRAY2BGR))

    # v2: zayıf adaptive threshold
    g2 = cv2.adaptiveThreshold(g1, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 25, 7)
    outs.append(cv2.cvtColor(g2, cv2.COLOR_GRAY2BGR))
    return outs

def clean_plate(text: str) -> str:
    t = (text or "").upper()
    t = "".join(c for c in t if c in ALLOWED)   # whitelist
    # basit düzeltmeler (karışan çiftler)
    if "O" in t and "0" not in t: t = t.replace("O", "0")
    if "I" in t and "1" not in t: t = t.replace("I", "1")
    return t

def pick_pairs(paddle_out):
    pairs = []
    if not paddle_out or not paddle_out[0]: return pairs
    for item in paddle_out[0]:
        if isinstance(item, tuple) and len(item)==2 and isinstance(item[0], str):
            pairs.append(item)                 # ('ABC123', 0.97)
        elif isinstance(item, list) and len(item)==2 and isinstance(item[1], tuple):
            pairs.append(item[1])              # [pts], ('ABC123', 0.97)
    return pairs

def ocr_best_of(crop_bgr):
    # 1) güvenli boyut
    base = enforce_min_height(crop_bgr, 96)

    # 2) küçük açı TTA
    angles = [-7, -4, -2, 0, 2, 4, 7]

    best_txt, best_sc = "", 0.0
    for ang in angles:
        rot = rotate_keep(base, ang) if ang != 0 else base
        for v in preproc_variants(rot):
            out = ocr_rec.ocr(v, cls=True, det=False)  # açı sınıflandırıcı açık
            if not out or not out[0]:
                continue
            pairs = []
            for item in out[0]:
                if isinstance(item, tuple) and len(item)==2 and isinstance(item[0], str):
                    pairs.append(item)
                elif isinstance(item, list) and len(item)==2 and isinstance(item[1], tuple):
                    pairs.append(item[1])
            if not pairs:
                continue
            txt, sc = max(pairs, key=lambda t: t[1])
            txt = clean_plate(txt)
            # plaka benzeri olmalı
            if sc > best_sc and len(txt) >= 4:
                best_txt, best_sc = txt, float(sc)
    return best_txt, best_sc


def draw_label(img, x1, y1, text, score):
    if not text: return
    label = f"{text} {score:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    y0 = max(0, y1 - 10 - th)
    cv2.rectangle(img, (x1, y0), (x1 + tw + 6, y0 + th + 6), (0,255,0), -1)
    cv2.putText(img, label, (x1 + 3, y0 + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2, cv2.LINE_AA)
# --------------------------------------

# ---- run ----
img = cv2.imread(IMG_PATH)
assert img is not None, f"Görüntü okunamadı: {IMG_PATH}"
H, W = img.shape[:2]

res = det_model.predict(source=img, imgsz=IMG_SIZE, conf=CONF, iou=IOU,
                        max_det=10, device=device, verbose=False)[0]

boxes = []
if res.boxes is not None:
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        pad = int(PAD_RATIO * max(x2 - x1, y2 - y1))
        xa, ya, xb, yb = clamp_box(x1 - pad, y1 - pad, x2 + pad, y2 + pad, W, H)
        boxes.append((x1, y1, x2, y2, xa, ya, xb, yb))

if not boxes:
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(OUT_PATH, img)
    print("Plaka bulunamadı; orijinal görüntü kaydedildi ->", OUT_PATH)
    raise SystemExit

for (x1, y1, x2, y2, xa, ya, xb, yb) in boxes:
    crop = img[ya:yb, xa:xb]

    # 1) çoklu ön-işleme + rec-only
    text, score = ocr_best_of(crop)

    # 2) skor düşükse: tek seferlik det+rec fallback (shim sayesinde NumPy 2.x'te de çalışır)
    if score < REC_MIN_SCORE or len(text) < 4:
        if ocr_det is None:
            ocr_det = PaddleOCR(lang='en', det=True, rec=True, use_angle_cls=True,
                                use_gpu=False, show_log=False)
        det_res = ocr_det.ocr(enforce_min_height(crop, 96), cls=True, det=True)
        cand = pick_pairs(det_res)
        if cand:
            t2, s2 = max(cand, key=lambda t: t[1])
            t2 = clean_plate(t2)
            if (len(t2) > len(text)) or (s2 > score and len(t2) >= 4):
                text, score = t2, float(s2)

    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
    draw_label(img, x1, y1, text, score)
    print(f"OCR -> '{text}' (score={score:.3f})  box=({x1},{y1},{x2},{y2})")

Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(OUT_PATH, img)
print("Kaydedildi ->", OUT_PATH)
