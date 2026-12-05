"""
학습된 모델로 세포 1개 사진이 감염인지 정상인지 판단합니다.

사용법 (프로젝트 폴더에서):
  사진 1장:     .venv/Scripts/python.exe scripts/predict_cell.py "01 Parasitized/파일이름.png"
  여러 장:      .venv/Scripts/python.exe scripts/predict_cell.py 사진1.png 사진2.png
  폴더 통째로:  .venv/Scripts/python.exe scripts/predict_cell.py "02 Uninfected" --limit 20

넣는 사진은 01/02 같은 "컬러 원본 세포 사진"이어야 합니다.
(흑백 변환 + 대비 보정은 이 스크립트가 학습 때와 똑같이 해줍니다)
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from convert_gray import convert, read_image          # 학습 때와 같은 흑백 변환
from train_classifier import MODEL_PATH, build_model  # 학습 때와 같은 모델 구조


def load_model(device):
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model = build_model()
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt["img_size"]


def preprocess(path: Path, img_size: int) -> torch.Tensor:
    img = read_image(path)
    if img is None:
        raise ValueError("사진을 읽을 수 없음")
    return preprocess_array(img, img_size)


def preprocess_array(img, img_size: int) -> torch.Tensor:
    """컬러 세포 이미지(배경은 검은색) -> 모델 입력 텐서 (1, 1, size, size)"""
    gray = convert(img)                                   # 흑백 + 대비 보정 + 배경 검게
    x = torch.from_numpy(gray).float().div(255)           # 0~1 로
    x = x[None, None]                                     # (1, 1, H, W)
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", antialias=True)
    return (x - 0.5) / 0.5                                # 학습 때와 같은 정규화


def collect(paths, limit):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
            files += found[:limit] if limit else found
        else:
            files.append(p)
    return files


def main():
    parser = argparse.ArgumentParser(description="세포 사진 감염 여부 판단")
    parser.add_argument("paths", nargs="+", help="사진 파일 또는 폴더")
    parser.add_argument("--limit", type=int, default=0, help="폴더에서 앞에서부터 몇 장만 볼지 (0 = 전부)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, img_size = load_model(device)
    names_ko = {"Parasitized": "감염", "Uninfected": "정상"}

    counts = {c: 0 for c in classes}
    with torch.no_grad():
        for path in collect(args.paths, args.limit):
            try:
                x = preprocess(path, img_size).to(device)
            except ValueError as e:
                print(f"[건너뜀] {path.name}: {e}")
                continue
            prob = model(x).softmax(1)[0]
            idx = int(prob.argmax())
            counts[classes[idx]] += 1
            print(f"{names_ko[classes[idx]]}  (확신 {prob[idx]:.1%})   {path.name}")

    total = sum(counts.values())
    if total > 1:
        print(f"\n합계 {total}장: " + ", ".join(f"{names_ko[c]} {n}장" for c, n in counts.items()))


if __name__ == "__main__":
    main()
