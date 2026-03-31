# 🐦 黑冠麻鷺 GAN 生成器

使用 **DCGAN** 學習並生成黑冠麻鷺（Malayan Night Heron）圖片。

## 生成結果

### 訓練進度對比

| Epoch 100 | Epoch 20,000 | Epoch 30,000 | Epoch 50,000 |
|:---------:|:------------:|:------------:|:------------:|
| ![100](results/images/epoch_100.png) | ![20000](results/images/epoch_20000.png) | ![30000](results/images/epoch_30000.png) | ![50000](results/images/epoch_50000.png) |

### 最終成果（64 張）

![最終生成結果](results/images/final_showcase.png)

### 損失曲線

![損失曲線](results/images/loss_curve.png)

## 架構

- **模型：** DCGAN（Deep Convolutional GAN）
- **Generator：** 5 層 ConvTranspose2d + BatchNorm + ReLU
- **Discriminator：** 5 層 Conv2d + InstanceNorm + LeakyReLU
- **圖片尺寸：** 64×64 RGB
- **潛在向量：** 100 維

## 訓練細節

| 項目 | 值 |
|------|------|
| 總 Epochs | 50,000 |
| 資料集大小 | 100 張 |
| Batch Size | 64 |
| Generator LR | 0.0002 |
| Discriminator LR | 0.0001 |
| LR Scheduler | StepLR (每 15,000 步 ×0.5) |
| 總訓練時間 | 9.2 小時 |

### 穩定訓練技巧

- **InstanceNorm**（Discriminator）— 比 BatchNorm 更穩定
- **Label smoothing** — real label 用 0.9 而非 1.0
- **標籤翻轉** — 5% 機率翻轉標籤
- **實例雜訊** — 前 10,000 epochs 逐漸衰減
- **不對稱學習率** — Discriminator 學得比 Generator 慢
- **資料增強** — RandomCrop、旋轉、色彩抖動

## 使用方式

### 訓練

```bash
# 安裝依賴
pip install torch torchvision matplotlib icrawler pillow numpy

# 開始訓練
python train.py
```

### 用訓練好的模型生成圖片

```python
import torch
from train import Generator, NZ

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
netG = Generator().to(device)
netG.load_state_dict(torch.load('results/checkpoint_50000.pth')['netG'])
netG.eval()

with torch.no_grad():
    noise = torch.randn(1, NZ, 1, 1, device=device)
    image = netG(noise)
```

## 檔案結構

```
├── train.py                     # 訓練腳本
├── README.md
├── dataset/                     # 訓練資料（自動下載）
│   └── heron/
└── results/
    ├── images/
    │   ├── epoch_100.png        # 第 100 次結果
    │   ├── epoch_20000.png      # 第 20,000 次結果
    │   ├── epoch_30000.png      # 第 30,000 次結果
    │   ├── epoch_50000.png      # 第 50,000 次結果
    │   ├── final_showcase.png   # 最終 64 張展示
    │   ├── loss_curve.png       # 損失曲線
    │   └── epoch_*/             # 各階段個別圖片
    └── checkpoint_*.pth         # 模型 checkpoint
```

## 授權

MIT
