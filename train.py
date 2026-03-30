"""
🐦 黑冠麻鷺 GAN 生成器
Malayan Night Heron DCGAN Generator

訓練 DCGAN 生成黑冠麻鷺圖片。
在第 100、20000、30000、50000 次迭代儲存生成結果。

用法:
    python train.py
"""

import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# 設定
# ============================================================
SEED = 42
IMAGE_SIZE = 64
BATCH_SIZE = 64
NZ = 100          # 潛在向量維度
NGF = 64          # Generator feature maps
NDF = 64          # Discriminator feature maps
NC = 3            # RGB
LR_G = 0.0002
LR_D = 0.0001
BETA1 = 0.5
NUM_EPOCHS = 50000
SAVE_EPOCHS = [100, 20000, 30000, 50000]
CHECKPOINT_INTERVAL = 5000
LOG_INTERVAL = 100

DATA_DIR = 'dataset'
OUTPUT_DIR = 'results'
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'images')

random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# 下載資料
# ============================================================
def download_images():
    """用 icrawler 下載黑冠麻鷺圖片"""
    heron_dir = os.path.join(DATA_DIR, 'heron')
    os.makedirs(heron_dir, exist_ok=True)

    existing = len([f for f in os.listdir(heron_dir)
                    if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))])
    if existing >= 50:
        print(f'已有 {existing} 張圖片，跳過下載')
        return

    try:
        from icrawler.builtin import BingImageCrawler, GoogleImageCrawler
    except ImportError:
        print('安裝 icrawler...')
        os.system('pip install -q icrawler')
        from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

    queries = [
        '黑冠麻鷺',
        'Malayan Night Heron',
        'Gorsachius melanolophus',
        '黑冠麻鷺 鳥',
        'Malayan Night Heron bird photo',
        '黑冠麻鷺 攝影',
    ]

    for query in queries:
        print(f'搜尋: {query}')
        try:
            crawler = BingImageCrawler(
                storage={'root_dir': heron_dir},
                log_level=40
            )
            crawler.crawl(keyword=query, max_num=100)
        except Exception as e:
            print(f'Bing 失敗: {e}，改用 Google')
            crawler = GoogleImageCrawler(
                storage={'root_dir': heron_dir},
                log_level=40
            )
            crawler.crawl(keyword=query, max_num=100)

    total = len([f for f in os.listdir(heron_dir)
                 if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))])
    print(f'共 {total} 張圖片')


def clean_images():
    """清理損壞的圖片"""
    heron_dir = os.path.join(DATA_DIR, 'heron')
    cleaned = 0
    for fname in os.listdir(heron_dir):
        fpath = os.path.join(heron_dir, fname)
        try:
            img = Image.open(fpath)
            img.verify()
        except Exception:
            os.remove(fpath)
            cleaned += 1
    if cleaned:
        print(f'清理了 {cleaned} 張損壞圖片')


# ============================================================
# 模型定義
# ============================================================
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1 or classname.find('InstanceNorm') != -1:
        if m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(NZ, NGF * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(NGF * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 8, NGF * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 4, NGF * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 2, NGF, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF),
            nn.ReLU(True),
            nn.ConvTranspose2d(NGF, NC, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.main(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(NC, NDF, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(NDF, NDF * 2, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(NDF * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(NDF * 2, NDF * 4, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(NDF * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(NDF * 4, NDF * 8, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(NDF * 8, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(NDF * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.main(x)


# ============================================================
# 訓練
# ============================================================
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'裝置: {device}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    # 資料
    transform = transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 1.1)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    dataset = ImageFolder(root=DATA_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=2, drop_last=True)

    print(f'資料集: {len(dataset)} 張')
    print(f'Batch 數/epoch: {len(dataloader)}')

    # 模型
    netG = Generator().to(device)
    netG.apply(weights_init)
    netD = Discriminator().to(device)
    netD.apply(weights_init)

    print(f'Generator 參數: {sum(p.numel() for p in netG.parameters()):,}')
    print(f'Discriminator 參數: {sum(p.numel() for p in netD.parameters()):,}')

    # 訓練設定
    criterion = nn.BCELoss()
    fixed_noise = torch.randn(16, NZ, 1, 1, device=device)

    optimizerG = optim.Adam(netG.parameters(), lr=LR_G, betas=(BETA1, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=LR_D, betas=(BETA1, 0.999))
    schedulerG = optim.lr_scheduler.StepLR(optimizerG, step_size=15000, gamma=0.5)
    schedulerD = optim.lr_scheduler.StepLR(optimizerD, step_size=15000, gamma=0.5)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    G_losses = []
    D_losses = []
    start_epoch = 1

    # 嘗試從最新 checkpoint 續訓
    checkpoints = sorted([f for f in os.listdir(OUTPUT_DIR) if f.startswith('checkpoint_') and f.endswith('.pth')])
    if checkpoints:
        latest_ckpt = os.path.join(OUTPUT_DIR, checkpoints[-1])
        print(f'載入 checkpoint: {latest_ckpt}')
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        netG.load_state_dict(ckpt['netG'])
        netD.load_state_dict(ckpt['netD'])
        if 'optimizerG' in ckpt:
            optimizerG.load_state_dict(ckpt['optimizerG'])
        if 'optimizerD' in ckpt:
            optimizerD.load_state_dict(ckpt['optimizerD'])
        if 'G_losses' in ckpt:
            G_losses = ckpt['G_losses']
        if 'D_losses' in ckpt:
            D_losses = ckpt['D_losses']
        start_epoch = ckpt['epoch'] + 1
        # 同步 scheduler
        for _ in range(start_epoch - 1):
            schedulerG.step()
            schedulerD.step()
        print(f'從 epoch {start_epoch} 續訓')

    start_time = time.time()
    print(f'\n開始訓練 {NUM_EPOCHS} epochs（從 {start_epoch} 開始）...')
    print(f'儲存節點: {SAVE_EPOCHS}')
    print('=' * 60, flush=True)

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        epoch_d_loss = 0
        epoch_g_loss = 0
        num_batches = 0

        for data in dataloader:
            # --- Discriminator ---
            netD.zero_grad()
            real = data[0].to(device)
            b_size = real.size(0)

            noise_factor = max(0, 0.1 * (1 - epoch / 10000))
            if noise_factor > 0:
                real = real + noise_factor * torch.randn_like(real)

            label = torch.full((b_size,), 0.9, dtype=torch.float, device=device)
            if random.random() < 0.05:
                label.fill_(0.0)

            output = netD(real).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()

            noise = torch.randn(b_size, NZ, 1, 1, device=device)
            fake = netG(noise)
            fake_input = fake.detach()
            if noise_factor > 0:
                fake_input = fake_input + noise_factor * torch.randn_like(fake_input)
            label.fill_(0.0)
            output = netD(fake_input).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            errD = errD_real + errD_fake
            optimizerD.step()

            # --- Generator ---
            netG.zero_grad()
            label.fill_(0.9)
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            optimizerG.step()

            epoch_d_loss += errD.item()
            epoch_g_loss += errG.item()
            num_batches += 1

        schedulerG.step()
        schedulerD.step()

        avg_d = epoch_d_loss / max(num_batches, 1)
        avg_g = epoch_g_loss / max(num_batches, 1)
        G_losses.append(avg_g)
        D_losses.append(avg_d)

        # 進度
        if epoch % LOG_INTERVAL == 0 or epoch in SAVE_EPOCHS or epoch == 1:
            elapsed = time.time() - start_time
            eta = elapsed / epoch * (NUM_EPOCHS - epoch)
            print(f'[{epoch:>5d}/{NUM_EPOCHS}]  '
                  f'D: {avg_d:.4f}  G: {avg_g:.4f}  '
                  f'LR: {schedulerG.get_last_lr()[0]:.6f}  '
                  f'ETA: {int(eta//3600)}h{int(eta%3600//60)}m', flush=True)

        # 儲存指定節點
        if epoch in SAVE_EPOCHS:
            save_results(netG, netD, optimizerG, optimizerD,
                         fixed_noise, device, epoch, G_losses, D_losses)

        # 定期 checkpoint
        if epoch % CHECKPOINT_INTERVAL == 0 and epoch not in SAVE_EPOCHS:
            torch.save({
                'epoch': epoch,
                'netG': netG.state_dict(),
                'netD': netD.state_dict(),
            }, os.path.join(OUTPUT_DIR, f'checkpoint_{epoch}.pth'))

    total_time = time.time() - start_time
    print(f'\n訓練完成！ 🎉  耗時: {total_time/3600:.1f} 小時')

    # 最終展示圖
    save_showcase(netG, device)

    # 損失曲線
    save_loss_curve(G_losses, D_losses)

    # 生成 README
    generate_readme(total_time, len(dataset))

    return G_losses, D_losses


def save_results(netG, netD, optimizerG, optimizerD,
                 fixed_noise, device, epoch, G_losses, D_losses):
    """儲存指定 epoch 的生成結果"""
    with torch.no_grad():
        fake = netG(fixed_noise).detach().cpu()

    # Grid 圖
    grid = vutils.make_grid(fake, padding=2, normalize=True, nrow=4)
    save_path = os.path.join(RESULTS_DIR, f'epoch_{epoch}.png')
    vutils.save_image(grid, save_path)

    # 個別圖片
    epoch_dir = os.path.join(RESULTS_DIR, f'epoch_{epoch}')
    os.makedirs(epoch_dir, exist_ok=True)
    for idx in range(fake.size(0)):
        vutils.save_image(
            fake[idx],
            os.path.join(epoch_dir, f'heron_{idx+1}.png'),
            normalize=True
        )

    # Checkpoint
    torch.save({
        'epoch': epoch,
        'netG': netG.state_dict(),
        'netD': netD.state_dict(),
        'optimizerG': optimizerG.state_dict(),
        'optimizerD': optimizerD.state_dict(),
        'G_losses': G_losses,
        'D_losses': D_losses,
    }, os.path.join(OUTPUT_DIR, f'checkpoint_{epoch}.pth'))

    print(f'  ✅ epoch {epoch} 結果已儲存')


def save_showcase(netG, device):
    """生成最終展示圖"""
    with torch.no_grad():
        noise = torch.randn(64, NZ, 1, 1, device=device)
        images = netG(noise).detach().cpu()

    grid = vutils.make_grid(images, padding=2, normalize=True, nrow=8)
    vutils.save_image(grid, os.path.join(RESULTS_DIR, 'final_showcase.png'))

    plt.figure(figsize=(12, 12))
    plt.axis('off')
    plt.title('黑冠麻鷺 GAN - 最終生成結果', fontsize=16)
    plt.imshow(np.transpose(grid.numpy(), (1, 2, 0)))
    plt.savefig(os.path.join(RESULTS_DIR, 'final_showcase_titled.png'),
                dpi=200, bbox_inches='tight')
    plt.close()
    print('最終展示圖已儲存')


def save_loss_curve(G_losses, D_losses):
    """儲存損失曲線"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

    ax1.plot(G_losses, label='Generator', alpha=0.7)
    ax1.plot(D_losses, label='Discriminator', alpha=0.7)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('損失曲線')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    for ep in SAVE_EPOCHS:
        ax1.axvline(x=ep-1, color='red', linestyle='--', alpha=0.3)

    window = min(500, len(G_losses) // 10)
    if window > 1:
        g_smooth = np.convolve(G_losses, np.ones(window)/window, mode='valid')
        d_smooth = np.convolve(D_losses, np.ones(window)/window, mode='valid')
        ax2.plot(g_smooth, label=f'Generator (MA-{window})')
        ax2.plot(d_smooth, label=f'Discriminator (MA-{window})')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('損失曲線（平滑）')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'loss_curve.png'), dpi=150)
    plt.close()
    print('損失曲線已儲存')


def generate_readme(total_time, dataset_size):
    """生成 README.md"""
    readme = f"""# 🐦 黑冠麻鷺 GAN 生成器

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
| 總 Epochs | {NUM_EPOCHS:,} |
| 資料集大小 | {dataset_size} 張 |
| Batch Size | {BATCH_SIZE} |
| Generator LR | {LR_G} |
| Discriminator LR | {LR_D} |
| LR Scheduler | StepLR (每 15,000 步 ×0.5) |
| 總訓練時間 | {total_time/3600:.1f} 小時 |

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
"""
    with open('README.md', 'w', encoding='utf-8') as f:
        f.write(readme)
    print('README.md 已生成')


# ============================================================
# 主程式
# ============================================================
if __name__ == '__main__':
    print('🐦 黑冠麻鷺 GAN 生成器')
    print('=' * 40)

    # 下載 & 清理資料
    download_images()
    clean_images()

    # 訓練
    train()
