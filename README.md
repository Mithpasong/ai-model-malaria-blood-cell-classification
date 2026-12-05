# 말라리아 감염 적혈구 찾기 (Malaria Blood Cell Classification)

혈액 도말 현미경 사진에서 **말라리아에 감염된 적혈구를 찾아 박스로 표시**하는 프로젝트입니다.
색이 아닌 **모양(기생충 점)** 에 집중하도록 모든 이미지를 **흑백**으로 바꿔 학습했습니다.

<p align="center">
  <img src="assets/result_1.jpg" width="80%">
  <br><sub>빨간 박스 = 감염으로 판단한 세포 (숫자는 모델의 확신), 초록 박스 = 정상</sub>
</p>

> ⚠️ 학습/연구용 프로젝트입니다. 실제 진단에 사용할 수 없습니다.

---

## 동작 방식

```
현미경 사진 (세포 여러 개)
  ① 적혈구 찾기      OpenCV 이미지 처리로 세포를 하나씩 찾고, 붙은 세포는 watershed로 분리
  ② 세포 잘라내기    세포마다 잘라내고 바깥은 검은색으로 (학습 데이터와 같은 형태)
  ③ 흑백 + 대비 보정  Grayscale + CLAHE
  ④ 감염/정상 분류   ResNet18 (흑백 1채널, ImageNet 사전학습 → 전이학습)
  ⑤ 박스 표시        감염 = 빨간 박스, 정상 = 초록 박스
```

## 학습 데이터

### 1. NIH Malaria Cell Images — 모델 학습에 사용

적혈구 **1개씩 잘라낸** 사진 27,558장 (감염 13,779 / 정상 13,779). 폴더 이름이 곧 라벨이라 별도 라벨링 없이 사용했습니다.

<table>
  <tr>
    <td align="center"><img src="assets/nih_parasitized.png" width="120"><br><sub>감염 (Parasitized)</sub></td>
    <td align="center"><img src="assets/nih_uninfected.png" width="120"><br><sub>정상 (Uninfected)</sub></td>
  </tr>
</table>

**원본(컬러) → 학습에 쓴 흑백 이미지 비교**

<img src="assets/training_samples.png" width="80%">

<sub>1·2줄: 감염 세포 (원본 / 흑백+대비보정), 3·4줄: 정상 세포 (원본 / 흑백+대비보정). 기생충이 흑백에서도 진한 점으로 보이고, 세포마다 달랐던 분홍/보라 색 차이는 사라집니다.</sub>

- 출처: U.S. National Library of Medicine (NLM), [Malaria Datasheet](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html)
- 논문: Rajaraman S. et al., *Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images*, PeerJ 6:e4568 (2018)

### 2. BBBC041 (P. vivax) — 테스트 입력으로 사용 (학습에는 미사용)

세포 여러 개가 담긴 현미경 사진 1,328장. 실제로 모델에 넣어 볼 대상입니다.

<table>
  <tr>
    <td align="center"><img src="assets/target_input_1.png" width="380"></td>
    <td align="center"><img src="assets/target_input_2.jpg" width="380"></td>
  </tr>
</table>

- 출처: Broad Bioimage Benchmark Collection, [BBBC041](https://bbbc.broadinstitute.org/BBBC041) (라이선스: CC BY-NC-SA 3.0)
- 논문: Ljosa V., Sokolnicki K. L., Carpenter A. E., *Annotated high-throughput microscopy image sets for validation*, Nature Methods 9(7):637 (2012)

> 데이터셋 이미지는 이 저장소에 포함되어 있지 않습니다. 위 링크에서 직접 받아주세요. (README 예시 이미지만 `assets/`에 포함)

## 결과

### 세포 1개 분류 (NIH 데이터, 학습에 쓰지 않은 환자로 시험)

같은 환자의 세포가 학습과 시험에 섞이지 않도록 **환자 단위**로 학습 80% / 검증 10% / 시험 10%로 나눴습니다.

| 지표 | 점수 | 의미 |
|---|---|---|
| 정확도 | **96.84%** | 전체 세포 중 맞힌 비율 |
| 민감도 | 93.98% | 감염 세포를 감염으로 찾은 비율 (432개 중 406개) |
| 특이도 | 97.74% | 정상 세포를 정상으로 맞힌 비율 (1,370개 중 1,339개) |

### 현미경 사진 전체 (BBBC041)

<table>
  <tr>
    <td align="center"><img src="assets/result_1.jpg" width="420"></td>
    <td align="center"><img src="assets/result_2.jpg" width="420"></td>
  </tr>
</table>

**잘 된 점**
- 실제로 감염된 세포(진한 보라색 기생충이 보이는 세포)는 **100% 확신**으로 찾아냈습니다.

**아직 부족한 점**
- **오경보가 많습니다.** 가운데에 주름(선)이 있는 정상 세포를 감염으로 판단하는 경우가 많습니다. 학습 데이터(NIH, 열대열 말라리아)와 테스트 사진(BBBC041, 삼일열 말라리아)의 촬영 환경과 해상도가 달라서 생기는 문제로 보입니다.
- 여러 세포가 겹쳐 있으면 **하나의 박스로 묶이거나** 아예 찾지 못하는 경우가 있습니다.
- BBBC041의 정답 라벨로 아직 정량 평가를 하지 않았습니다.

**개선 계획**
- BBBC041 정답 라벨(json)로 세포를 잘라 학습 데이터에 추가
- BBBC041 정답으로 정량 평가 (정확도, 민감도, 특이도)

## 사용 방법

### 설치

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # NVIDIA GPU용
pip install -r requirements.txt
```

### 감염 세포 찾기 (학습된 모델 포함: `models/cell_classifier.pt`)

```powershell
# 사진 1장
python scripts\detect_cells.py "사진경로.png"

# 폴더에서 10장, 감염 기준 확신 80% 이상만 표시
python scripts\detect_cells.py "사진폴더" --limit 10 --threshold 0.8
```
결과는 `results/` 폴더에 저장됩니다.

### 세포 1개 사진 분류

```powershell
python scripts\predict_cell.py "세포사진.png"
```

### 직접 학습하기

NIH 데이터를 받아 `01 Parasitized/`, `02 Uninfected/` 폴더에 넣은 뒤:

```powershell
python scripts\convert_gray.py       # 흑백 + 대비 보정 → data_gray/
python scripts\train_classifier.py   # 학습 → models/cell_classifier.pt
```
RTX 3060 Ti 기준 약 4분 걸립니다.

## 폴더 구조

```
├── scripts/
│   ├── convert_gray.py       # 학습 이미지 흑백 + 대비 보정
│   ├── train_classifier.py   # 분류 모델 학습
│   ├── predict_cell.py       # 세포 1개 사진 분류
│   └── detect_cells.py       # 현미경 사진에서 감염 세포 찾아 박스 표시
├── models/
│   └── cell_classifier.pt    # 학습된 모델
├── assets/                   # README 이미지
└── requirements.txt
```

## 라이선스

코드는 [MIT License](LICENSE)를 따릅니다. 데이터셋은 각 출처의 라이선스를 따릅니다 (BBBC041: CC BY-NC-SA 3.0, 비상업적 이용만 허용).
