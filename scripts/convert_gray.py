"""
01 Parasitized / 02 Uninfected 의 컬러 세포 사진을
흑백 + 대비 보정(CLAHE) 해서 data_gray/ 폴더에 저장합니다.
원본 사진은 건드리지 않습니다.

실행:  .venv/Scripts/python.exe scripts/convert_gray.py
"""
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent

# (원본 폴더, 저장할 폴더)
JOBS = [
    (ROOT / "01 Parasitized", ROOT / "data_gray" / "Parasitized"),
    (ROOT / "02 Uninfected", ROOT / "data_gray" / "Uninfected"),
]

# 대비 보정 도구. 사진을 4x4 칸으로 나눠 칸마다 명암을 늘려줌.
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

# 이 값 이하로 어두운 점은 "배경"으로 보고 완전한 검은색(0)으로 맞춤
BACKGROUND_THRESHOLD = 10


def read_image(path: Path) -> np.ndarray | None:
    # 한글 경로에서도 문제없이 읽기 위해 cv2.imread 대신 이 방식을 사용
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"저장 실패: {path}")
    buf.tofile(str(path))


def convert(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # 1) 흑백으로
    background = gray <= BACKGROUND_THRESHOLD       # 2) 검은 배경 위치 기억
    enhanced = CLAHE.apply(gray)                    # 3) 대비 보정
    enhanced[background] = 0                        # 4) 배경은 다시 완전한 검은색으로
    return enhanced


def main() -> None:
    for src_dir, dst_dir in JOBS:
        dst_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(src_dir.glob("*.png"))  # Thumbs.db 같은 파일은 제외
        failed = []
        for path in tqdm(files, desc=src_dir.name):
            img = read_image(path)
            if img is None:
                failed.append(path.name)
                continue
            write_image(dst_dir / path.name, convert(img))
        print(f"{src_dir.name}: {len(files) - len(failed)}장 변환 완료, 실패 {len(failed)}장")
        for name in failed:
            print("   읽기 실패:", name)


if __name__ == "__main__":
    main()
