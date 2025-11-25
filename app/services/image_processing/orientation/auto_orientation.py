import cv2
import numpy as np
import pytesseract
from PIL import Image
from shutil import which
import logging
import os
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s %(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

def debug(msg):
    log.debug(msg)


# Configure Tesseract if present on PATH
def configure_tesseract():
    tpath = which("tesseract")
    if tpath is None:
        debug("Tesseract not found in PATH. OCR calls will likely fail.")
    else:
        pytesseract.pytesseract.tesseract_cmd = tpath
        debug(f"Tesseract path: {tpath}")


configure_tesseract()


def safe_rotate(image: np.ndarray, angle: float) -> np.ndarray:
    (h, w) = image.shape[:2]
    center = (w / 2, h / 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(
        image, M, (new_w, new_h), borderValue=(255, 255, 255)
    )
    return rotated


def center_crop(img: np.ndarray, ratio: float = 0.40) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    y = (h - ch) // 2
    x = (w - cw) // 2
    return img[y:y+ch, x:x+cw]


def run_osd(img: np.ndarray, label: str) -> Optional[dict]:
    debug(f"Running OSD on {label}...")
    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        return None
    pil = Image.fromarray(rgb)

    try:
        osd = pytesseract.image_to_osd(pil)
    except Exception as e:
        debug(f"OSD failed on {label}: {e}")
        return None

    rotate = None
    o_conf = 0.0
    script = None
    s_conf = 0.0

    for line in osd.split("\n"):
        if "Rotate:" in line:
            try:
                rotate = int(line.split(":")[1].strip())
            except Exception:
                rotate = 0
        if "Orientation confidence:" in line:
            try:
                o_conf = float(line.split(":")[1].strip())
            except Exception:
                o_conf = 0.0
        if "Script:" in line:
            try:
                script = line.split(":")[1].strip()
            except Exception:
                script = None
        if "Script confidence:" in line:
            try:
                s_conf = float(line.split(":")[1].strip())
            except Exception:
                s_conf = 0.0

    crop = center_crop(img)
    try:
        text = pytesseract.image_to_string(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        text_len = len(text.strip())
    except Exception:
        text_len = 0

    score = o_conf + s_conf + (text_len * 0.1)

    debug(f"[{label}] rotate={rotate}, Oconf={o_conf}, Sconf={s_conf}, text_len={text_len}, SCORE={score}")

    tested_angle = int(label.replace("deg", "")) if label.endswith("deg") else 0
    return {
        "label": label,
        "tested_angle": tested_angle,
        "rotate": rotate if rotate is not None else 0,
        "score": score,
        "text_len": text_len,
    }


def get_orientation(img: np.ndarray) -> int:
    rotations = {
        "0deg": img,
        "90deg": safe_rotate(img, 90),
        "180deg": safe_rotate(img, 180),
        "270deg": safe_rotate(img, 270),
    }

    results = []
    for label, rimg in rotations.items():
        res = run_osd(rimg, label)
        if res:
            results.append(res)

    if not results:
        debug("OSD failed for all orientations → using 0°")
        return 0

    best = max(results, key=lambda x: x["score"])

    needed = (best["tested_angle"] + best["rotate"]) % 360

    debug("--------- BRUTE FORCE RESULTS ---------")
    for r in results:
        debug(f"{r['label']} :: SCORE={r['score']} | OSD rotate={r['rotate']}")
    debug(f"Best tested={best['label']} → Final rotation needed={needed}")
    debug("----------------------------------------")

    return needed


def auto_fix_orientation(img: np.ndarray) -> np.ndarray:
    angle = get_orientation(img)
    debug(f"Final rotation needed: {angle}")
    if angle == 0:
        return img
    # the original code returned safe_rotate(img, -angle) because it assumed sign convention;
    # here we rotate by -angle to correct (clockwise) as in the source snippet
    return safe_rotate(img, -angle)


def fix_image_file(input_path: str, output_path: str = "corrected.png") -> np.ndarray:
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Failed to read input image: {input_path}")

    corrected = auto_fix_orientation(img)
    cv2.imwrite(output_path, corrected)
    debug(f"Saved corrected image → {output_path}")
    return corrected


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Auto orientation fixer using Tesseract OSD + brute-force verification")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("--output", "-o", help="Output image path", default=None)
    args = parser.parse_args()
    input_path = args.input
    out_path = args.output if args.output else os.path.splitext(os.path.basename(input_path))[0] + '_fixed.png'

    corrected = fix_image_file(input_path, out_path)
    print(f"Saved corrected image: {out_path}")
