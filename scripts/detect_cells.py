"""
세포가 여러 개 있는 현미경 사진에서 감염된 세포를 찾아 박스로 표시합니다.

순서:
  1) 사진에서 적혈구를 하나씩 찾기 (AI 없이 이미지 처리로)
  2) 세포마다 잘라내고 바깥은 검게 칠하기 (학습 사진 01/02 와 같은 모양으로)
  3) 학습된 모델로 감염/정상 판단
  4) 감염 = 빨간 박스, 정상 = 얇은 초록 박스 로 그려서 results/ 에 저장

사용법 (프로젝트 폴더에서):
  사진 1장:     .venv/Scripts/python.exe scripts/detect_cells.py "07 target/파일이름.png"
  폴더에서 몇 장: .venv/Scripts/python.exe scripts/detect_cells.py "07 target" --limit 10

옵션:
  --threshold 0.5   감염 확신이 이 값 이상일 때만 빨간 박스 (높이면 오경보 감소, 놓침 증가)
  --save-crops      잘라낸 세포(모델이 실제로 보는 흑백 사진)를 results/crops/ 에 저장
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from convert_gray import convert, read_image, write_image
from predict_cell import collect, load_model, preprocess_array

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


# ---------------------------------------------------------------------------
# 1) 적혈구 찾기
# ---------------------------------------------------------------------------
def fill_holes(mask: np.ndarray) -> np.ndarray:
    """세포 가운데 밝은 부분(구멍)을 메워서 꽉 찬 세포 모양으로 만듦"""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)          # 바깥 배경을 전부 칠함
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]       # 칠해지지 않은 곳 = 구멍
    return mask | holes


def find_cells(img: np.ndarray):
    """세포마다 (영역 마스크, 박스[x, y, w, h]) 목록을 돌려줌"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 배경(밝음)과 세포(어두움)를 자동으로 나누는 기준값 찾기 (Otsu 방법)
    _, fg = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)  # 작은 틈 메우기
    fg = fill_holes(fg)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=2)   # 작은 먼지 지우기

    # 보통 세포 크기 추정 (덩어리 넓이의 중간값)
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas > 500]
    if len(areas) == 0:
        return []
    typical_area = float(np.median(areas))
    radius = np.sqrt(typical_area / np.pi)

    # 붙어 있는 세포 떼어내기 (watershed):
    # 세포 중심 = 가장자리에서 충분히 먼 곳 -> 중심마다 하나씩 "씨앗"을 심고 넓혀감
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    seeds = (dist > 0.5 * radius).astype(np.uint8)
    n_seeds, markers = cv2.connectedComponents(seeds)
    markers = markers + 1                    # 배경 = 1, 세포 씨앗 = 2, 3, ...
    markers[(fg > 0) & (seeds == 0)] = 0     # 아직 누구 것인지 모르는 곳 = 0
    markers = cv2.watershed(img, markers)

    cells = []
    for label in range(2, n_seeds + 1):
        region = (markers == label).astype(np.uint8)
        area = int(region.sum())
        # 너무 작거나(먼지) 너무 큰(뭉친 덩어리) 것은 제외
        if not (0.3 * typical_area <= area <= 3.0 * typical_area):
            continue
        x, y, w, h = cv2.boundingRect(region)
        cells.append((region, (x, y, w, h)))
    return cells


# ---------------------------------------------------------------------------
# 2) 세포 잘라내기: 세포 바깥은 검은색 (학습 사진과 같은 모양)
# ---------------------------------------------------------------------------
def crop_cell(img: np.ndarray, region: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    crop = img[y:y + h, x:x + w].copy()
    crop[region[y:y + h, x:x + w] == 0] = 0
    # 세포 안의 아주 어두운 점(기생충)이 배경으로 착각되지 않게 최소 밝기 보장
    inside = region[y:y + h, x:x + w] > 0
    crop[inside] = np.maximum(crop[inside], 11)
    return crop


# ---------------------------------------------------------------------------
# 3, 4) 판단하고 박스 그리기
# ---------------------------------------------------------------------------
def draw(img, cells, probs, threshold):
    out = img.copy()
    thick = max(2, img.shape[1] // 400)
    for (_, (x, y, w, h)), p in zip(cells, probs):
        if p >= threshold:
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), thick * 2)
            cv2.putText(out, f"{p:.0%}", (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 255), thick)
        else:
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 160, 0), 1)
    return out


def main():
    parser = argparse.ArgumentParser(description="현미경 사진에서 감염 세포 찾기")
    parser.add_argument("paths", nargs="+", help="사진 파일 또는 폴더")
    parser.add_argument("--limit", type=int, default=0, help="폴더에서 앞에서부터 몇 장만 (0 = 전부)")
    parser.add_argument("--threshold", type=float, default=0.5, help="감염으로 표시할 최소 확신 (0~1)")
    parser.add_argument("--save-crops", action="store_true", help="잘라낸 세포 사진도 저장")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, img_size = load_model(device)
    infected_idx = classes.index("Parasitized")
    OUT_DIR.mkdir(exist_ok=True)

    for path in collect(args.paths, args.limit):
        img = read_image(path)
        if img is None:
            print(f"[건너뜀] {path.name}: 사진을 읽을 수 없음")
            continue

        cells = find_cells(img)
        if not cells:
            print(f"{path.name}: 세포를 찾지 못함")
            continue

        crops = [crop_cell(img, region, box) for region, box in cells]
        x = torch.cat([preprocess_array(c, img_size) for c in crops]).to(device)
        with torch.no_grad():
            probs = model(x).softmax(1)[:, infected_idx].cpu().numpy()

        n_inf = int((probs >= args.threshold).sum())
        out_path = OUT_DIR / (path.stem + ".jpg")
        ok, buf = cv2.imencode(".jpg", draw(img, cells, probs, args.threshold))
        buf.tofile(str(out_path))
        print(f"{path.name}: 세포 {len(cells)}개 중 감염 {n_inf}개  ->  {out_path.relative_to(ROOT)}")

        if args.save_crops:
            crop_dir = OUT_DIR / "crops" / path.stem
            crop_dir.mkdir(parents=True, exist_ok=True)
            for i, (c, p) in enumerate(zip(crops, probs)):
                tag = "inf" if p >= args.threshold else "ok"
                write_image(crop_dir / f"{i:03d}_{tag}_{p:.2f}.png", convert(c))


if __name__ == "__main__":
    main()
