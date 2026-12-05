"""
세포 1개 사진(흑백)을 보고 "감염 / 정상"을 맞히는 분류 모델을 학습합니다.

데이터:  data_gray/Parasitized, data_gray/Uninfected   (convert_gray.py 로 만든 것)
결과:    models/cell_classifier.pt

실행:  .venv/Scripts/python.exe scripts/train_classifier.py
"""
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_gray"
MODEL_PATH = ROOT / "models" / "cell_classifier.pt"

CLASSES = ["Uninfected", "Parasitized"]  # 0 = 정상, 1 = 감염
IMG_SIZE = 128     # 모든 세포 사진을 이 크기로 맞춤
BATCH_SIZE = 128   # 한 번에 AI에게 보여주는 사진 수
EPOCHS = 8         # 전체 데이터를 몇 바퀴 볼지
LR = 1e-3          # 학습 속도 (한 번에 얼마나 크게 고칠지)
SEED = 42


# ---------------------------------------------------------------------------
# 1. 데이터 나누기: 환자 단위로 학습 80% / 검증 10% / 시험 10%
# ---------------------------------------------------------------------------
def patient_id(filename: str) -> str:
    # "C100P61ThinF_IMG_..." -> "C100P61",  "C37BP2_thinF_IMG_..." -> "C37BP2"
    return re.split(r"_?[Tt]hin", filename)[0]


def split_by_patient():
    samples = []  # (경로, 라벨)
    for label, cls in enumerate(CLASSES):
        for p in sorted((DATA_DIR / cls).glob("*.png")):
            samples.append((p, label))

    patients = sorted({patient_id(p.name) for p, _ in samples})
    random.Random(SEED).shuffle(patients)
    n = len(patients)
    val_set = set(patients[: n // 10])
    test_set = set(patients[n // 10 : n // 5])

    split = {"train": [], "val": [], "test": []}
    for p, label in samples:
        pid = patient_id(p.name)
        key = "val" if pid in val_set else "test" if pid in test_set else "train"
        split[key].append((p, label))
    return split


# ---------------------------------------------------------------------------
# 2. 사진 읽기
# ---------------------------------------------------------------------------
class CellDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        img = torch.from_numpy(img).unsqueeze(0)  # (1, H, W) 흑백 1채널
        return self.transform(img), label


def make_transforms():
    common = [T.Resize((IMG_SIZE, IMG_SIZE), antialias=True), T.ToDtype(torch.float32, scale=True)]
    train = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        # --- 학습할 때만: 사진을 매번 조금씩 다르게 보여주기 ---
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(180),                         # 세포는 방향이 상관없음
        T.ToDtype(torch.float32, scale=True),
        T.ColorJitter(brightness=0.3, contrast=0.3),   # 밝기/대비 흔들기
        T.Normalize([0.5], [0.5]),
    ])
    test = T.Compose(common + [T.Normalize([0.5], [0.5])])
    return train, test


# ---------------------------------------------------------------------------
# 3. 모델: ImageNet으로 미리 학습된 ResNet18을 흑백 1채널용으로 고쳐서 사용
# ---------------------------------------------------------------------------
def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # 원래 첫 층은 컬러 3채널 입력 -> 3채널 가중치를 합쳐서 흑백 1채널용으로 변환
    old = model.conv1
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.conv1.weight.data = old.weight.data.sum(dim=1, keepdim=True)
    # 마지막 층: 1000가지 분류 -> 2가지(정상/감염)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


# ---------------------------------------------------------------------------
# 4. 학습 / 평가
# ---------------------------------------------------------------------------
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            tp += ((pred == 1) & (y == 1)).sum().item()
            fp += ((pred == 1) & (y == 0)).sum().item()
            fn += ((pred == 0) & (y == 1)).sum().item()
            tn += ((pred == 0) & (y == 0)).sum().item()
    return {
        "acc": correct / total,
        "sensitivity": tp / max(tp + fn, 1),  # 감염 세포 중 감염이라고 맞힌 비율
        "specificity": tn / max(tn + fp, 1),  # 정상 세포 중 정상이라고 맞힌 비율
        "confusion": (tp, fp, fn, tn),
    }


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("사용 장치:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    split = split_by_patient()
    for k, v in split.items():
        n_inf = sum(l for _, l in v)
        print(f"{k:5s}: {len(v):6d}장 (감염 {n_inf}, 정상 {len(v) - n_inf})")

    train_tf, test_tf = make_transforms()
    loaders = {
        k: DataLoader(CellDataset(v, train_tf if k == "train" else test_tf),
                      batch_size=BATCH_SIZE, shuffle=(k == "train"),
                      num_workers=4, pin_memory=True, persistent_workers=True)
        for k, v in split.items()
    }

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=EPOCHS * len(loaders["train"]))
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    MODEL_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * y.size(0)
        train_loss = running / len(split["train"])

        val = evaluate(model, loaders["val"], device)
        mark = ""
        if val["acc"] > best_acc:  # 검증 점수가 제일 좋을 때의 모델만 저장
            best_acc = val["acc"]
            torch.save({"model": model.state_dict(), "classes": CLASSES, "img_size": IMG_SIZE}, MODEL_PATH)
            mark = "  <- 저장"
        print(f"[{epoch}/{EPOCHS}] 학습 오차 {train_loss:.4f} | 검증 정확도 {val['acc']:.2%}{mark}")

    # 한 번도 보지 않은 시험용 환자들로 최종 채점
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True)["model"])
    test = evaluate(model, loaders["test"], device)
    tp, fp, fn, tn = test["confusion"]
    print("\n===== 최종 시험 결과 (처음 보는 환자) =====")
    print(f"정확도 {test['acc']:.2%}")
    print(f"민감도 {test['sensitivity']:.2%}  (감염 세포를 놓치지 않는 능력)")
    print(f"특이도 {test['specificity']:.2%}  (정상 세포를 감염이라 오해하지 않는 능력)")
    print(f"감염→감염 {tp} | 감염→정상(놓침) {fn} | 정상→감염(오경보) {fp} | 정상→정상 {tn}")
    print("모델 저장 위치:", MODEL_PATH)


if __name__ == "__main__":
    main()
