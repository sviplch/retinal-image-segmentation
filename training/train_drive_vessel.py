#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

"""
DRIVE视网膜血管分割训练脚本 (完整可视化版)
数据: training 15张 / val 5张 / test 20张
特性: FOV遮罩加权、轻量U-Net、20x数据增强、实时loss曲线、预测可视化
"""

import sys, torch, torch.nn as nn, torch.optim as optim, numpy as np, cv2, random
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from torch.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler

# ==================== 轻量血管U-Net (~8M参数) ====================
class LightVesselUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, dropout_rate=0.3):
        super().__init__()
        self.dropout_rate = dropout_rate

        def cb(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(True),
                nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(True))

        self.enc1 = cb(in_channels, 32)
        self.enc2 = cb(32, 64)
        self.enc3 = cb(64, 128)
        self.enc4 = cb(128, 256)
        self.enc5 = cb(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.up5 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec5 = cb(512, 256)
        self.up4 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec4 = cb(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec3 = cb(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec2 = cb(64, 32)

        self.final = nn.Conv2d(32, out_channels, 1)
        if dropout_rate > 0:
            self.dropout = nn.Dropout2d(p=dropout_rate)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4))

        d5 = self.dec5(torch.cat([self.up5(e5), e4], 1))
        if self.dropout_rate > 0: d5 = self.dropout(d5)
        d4 = self.dec4(torch.cat([self.up4(d5), e3], 1))
        if self.dropout_rate > 0: d4 = self.dropout(d4)
        d3 = self.dec3(torch.cat([self.up3(d4), e2], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], 1))
        return self.final(d2)

# ==================== 数据增强 ====================
class VesselAugmentation:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, mask, fov):
        if random.random() < self.p:
            ang = random.uniform(-15, 15)
            image, mask, fov = self._rotate(image, mask, fov, ang)
        if random.random() < self.p:
            image, mask, fov = self._hflip(image, mask, fov)
        if random.random() < self.p:
            image, mask, fov = self._vflip(image, mask, fov)
        if random.random() < self.p:
            image = self._brightness(image, random.uniform(0.85, 1.15))
        if random.random() < self.p:
            image = self._contrast(image, random.uniform(0.85, 1.15))
        if random.random() < self.p * 0.4:
            image = self._clahe(image, random.uniform(1.5, 3.0))
        if random.random() < self.p * 0.3:
            image = self._gaussian_noise(image, random.uniform(0.005, 0.015))
        return image, mask, fov

    def _rotate(self, img, m, f, angle):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return (cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101),
                cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
                cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0))

    def _hflip(self, img, m, f):
        return np.ascontiguousarray(np.fliplr(img)), np.ascontiguousarray(np.fliplr(m)), np.ascontiguousarray(np.fliplr(f))
    def _vflip(self, img, m, f):
        return np.ascontiguousarray(np.flipud(img)), np.ascontiguousarray(np.flipud(m)), np.ascontiguousarray(np.flipud(f))
    def _brightness(self, img, factor):
        return np.clip(img * factor, 0, 1)
    def _contrast(self, img, factor):
        mean = np.mean(img)
        return np.clip((img - mean) * factor + mean, 0, 1)
    def _gaussian_noise(self, img, sigma):
        return np.clip(img + np.random.normal(0, sigma, img.shape), 0, 1)
    def _clahe(self, img, clip_limit):
        try:
            gray = (img.mean(axis=2) * 255).clip(0, 255).astype(np.uint8)
            en = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(gray)
            factor = (en.astype(np.float32) / 255.0) / (img.mean(axis=2) + 1e-8)
            return np.clip(img * factor[:, :, None], 0, 1)
        except:
            return img

# ==================== 损失函数 ====================
class VesselLoss(nn.Module):
    def __init__(self, dice_w=0.6, bce_w=0.4, pos_w=5.0):
        super().__init__()
        self.dice_w, self.bce_w, self.pos_w = dice_w, bce_w, pos_w

    def forward(self, pred, target, fov_mask=None):
        probs = torch.sigmoid(pred)
        if fov_mask is not None:
            probs, target = probs * fov_mask, target * fov_mask
        inter = (probs * target).sum()
        dice_loss = 1 - (2 * inter + 1e-6) / (probs.sum() + target.sum() + 1e-6)
        pw = torch.tensor([self.pos_w], device=pred.device)
        bce = nn.functional.binary_cross_entropy_with_logits(
            pred, target, pos_weight=pw,
            weight=fov_mask if fov_mask is not None else None)
        return self.dice_w * dice_loss + self.bce_w * bce

# ==================== 数据集 ====================
class DriveVesselDataset(Dataset):
    def __init__(self, root_dir, mode='train', augment=False, target_size=(320, 320)):
        self.root_dir, self.mode, self.augment, self.target_size = root_dir, mode, augment, target_size

        base = os.path.join(root_dir, mode if mode in ('val', 'test') else 'training')
        self.image_files = sorted([f for f in os.listdir(os.path.join(base, 'images')) if f.endswith('.tif')])
        self.img_dir = os.path.join(base, 'images')
        self.man_dir = os.path.join(base, '1st_manual')
        self.msk_dir = os.path.join(base, 'mask')
        self._fov_suffix = '_test_mask.gif' if mode == 'test' else '_training_mask.gif'

        self.augmentor = VesselAugmentation(p=0.55) if augment and mode == 'train' else None
        self._augment = augment
        print(f'DRIVE {mode}: {len(self.image_files)} images')

    def _base(self, f): return f.split('_')[0]

    def __len__(self):
        return len(self.image_files) * (20 if self._augment else 1)

    def __getitem__(self, idx):
        rid = idx % len(self.image_files)
        fn = self.image_files[rid]
        b = self._base(fn)

        img = cv2.imread(os.path.join(self.img_dir, fn), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        man = np.array(Image.open(os.path.join(self.man_dir, f'{b}_manual1.gif'))) > 0
        man = man.astype(np.float32)

        fov = np.array(Image.open(os.path.join(self.msk_dir, f'{b}{self._fov_suffix}'))) > 0
        fov = fov.astype(np.float32)

        if self.target_size:
            img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
            man = cv2.resize(man, self.target_size, interpolation=cv2.INTER_NEAREST)
            fov = cv2.resize(fov, self.target_size, interpolation=cv2.INTER_NEAREST)

        img = img.astype(np.float32) / 255.0

        if self.augmentor:
            img, man, fov = self.augmentor(img, man, fov)

        img = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        man = torch.from_numpy(np.ascontiguousarray(man)).unsqueeze(0).float()
        fov = torch.from_numpy(np.ascontiguousarray(fov)).unsqueeze(0).float()
        return img, man, fov

# ==================== 训练器 ====================
class VesselTrainer:
    def __init__(self, dropout_rate=0.3):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dropout_rate = dropout_rate
        self.num_epochs, self.batch_size, self.lr = 80, 16, 0.001
        print(f'设备: {self.device} | Dropout: {dropout_rate}')

    def _create_model(self):
        model = LightVesselUNet(3, 1, self.dropout_rate).to(self.device)
        opt = optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=12, T_mult=2, eta_min=1e-6)
        scaler = GradScaler('cuda') if self.device.type == 'cuda' else None
        return model, opt, sch, scaler

    def _train_epoch(self, model, opt, sch, scaler, loader, criterion):
        model.train()
        tl, n = 0, 0
        for im, mk, fv in loader:
            im, mk, fv = im.to(self.device), mk.to(self.device), fv.to(self.device)
            opt.zero_grad()
            loss = criterion(model(im), mk, fv)
            loss.backward(); opt.step()
            tl += loss.item() * im.size(0); n += im.size(0)
        return tl / max(n, 1)

    def _validate(self, model, loader, criterion):
        model.eval()
        vl, vn = 0, 0
        with torch.no_grad():
            for im, mk, fv in loader:
                im, mk, fv = im.to(self.device), mk.to(self.device), fv.to(self.device)
                vl += criterion(model(im), mk, fv).item() * im.size(0); vn += im.size(0)
        return vl / max(vn, 1)

    def train(self, train_loader, val_loader):
        model, opt, sch, scaler = self._create_model()
        criterion = VesselLoss(0.6, 0.4, 8.0)

        best_val, best_state, patience = float('inf'), None, 0
        train_ls, val_ls = [], []
        vis_interval = max(1, self.num_epochs // 8)
        fixed_batch = next(iter(val_loader))

        pbar = tqdm(range(self.num_epochs), desc='训练', file=sys.stdout, dynamic_ncols=True, mininterval=1.0)
        for epoch in pbar:
            tl = self._train_epoch(model, opt, sch, scaler, train_loader, criterion)
            vl = self._validate(model, val_loader, criterion)
            sch.step()
            train_ls.append(tl); val_ls.append(vl)

            if vl < best_val - 0.0005:
                best_val, best_state, patience = vl, model.state_dict().copy(), 0
            else:
                patience += 1

            pbar.set_postfix({
                'T': f'{tl:.5f}', 'V': f'{vl:.5f}',
                'best': f'{best_val:.5f}', 'lr': f'{opt.param_groups[0]["lr"]:.2e}'
            }, refresh=True)
            self._plot_curves(train_ls, val_ls, 'results/vessel_training/loss.png', 'Training', silent=True)
            if (epoch + 1) % vis_interval == 0:
                self._vis_predict(model, fixed_batch, 1, epoch + 1)
            if patience >= 20:
                pbar.set_description(f'训练 [早停@{epoch+1}]', refresh=True)
                break

        if best_state: model.load_state_dict(best_state)
        os.makedirs('models/saved', exist_ok=True)
        torch.save({'model_state_dict': best_state, 'val_loss': best_val, 'dropout_rate': self.dropout_rate},
                   'models/saved/vessel_drive_best.pth')
        print(f'模型已保存, 最佳验证损失: {best_val:.6f}')
        return model

    def _plot_curves(self, tl, vl, path, title='', silent=False):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Vessel Training - {title}', fontsize=14, fontweight='bold')
        ax1.plot(tl, color='#E63946', linewidth=2, label='Train Loss')
        if vl: ax1.plot(vl, color='#457B9D', linewidth=2, label='Val Loss')
        ax1.legend(); ax1.grid(alpha=0.3); ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
        ax2.plot(tl, color='#E63946', linewidth=2)
        if vl: ax2.plot(vl, color='#457B9D', linewidth=2)
        ax2.set_yscale('log'); ax2.grid(alpha=0.3); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss (log)')
        plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()

    def _vis_predict(self, model, batch, fold, epoch):
        os.makedirs('results/vessel_training', exist_ok=True)
        model.eval()
        im, mk, _ = batch
        im_g = im[:4].to(self.device)
        with torch.no_grad():
            pred = (torch.sigmoid(model(im_g)) > 0.5).float().cpu()
        im_np = im[:4].permute(0, 2, 3, 1).numpy()
        mk_np = mk[:4, 0].numpy(); pr_np = pred[:, 0].numpy()

        fig, axes = plt.subplots(4, 3, figsize=(12, 15))
        fig.suptitle(f'Fold {fold} - Epoch {epoch}', fontsize=14, fontweight='bold')
        for i in range(4):
            axes[i, 0].imshow(np.clip(im_np[i], 0, 1)); axes[i, 0].set_title('Image'); axes[i, 0].axis('off')
            axes[i, 1].imshow(np.clip(im_np[i], 0, 1))
            axes[i, 1].imshow(mk_np[i], cmap='Reds', alpha=0.5); axes[i, 1].set_title('GT'); axes[i, 1].axis('off')
            axes[i, 2].imshow(np.clip(im_np[i], 0, 1))
            axes[i, 2].imshow(pr_np[i], cmap='Blues', alpha=0.5); axes[i, 2].set_title('Pred'); axes[i, 2].axis('off')
        plt.tight_layout()
        plt.savefig(f'results/vessel_training/fold{fold}_epoch{epoch:04d}.png', dpi=100, bbox_inches='tight')
        plt.close()

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--dropout', type=float, default=0.3, help='Dropout率')
    p.add_argument('--epochs', type=int, default=80, help='训练轮数')
    p.add_argument('--batch', type=int, default=16, help='批次大小')
    args = p.parse_args()

    print('=' * 60)
    print('DRIVE视网膜血管分割训练')
    print('=' * 60)
    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'DRIVE')
    print(f'数据路径: {data}')

    train_ds = DriveVesselDataset(data, mode='train', augment=True, target_size=(320, 320))
    val_ds   = DriveVesselDataset(data, mode='val',   augment=False, target_size=(320, 320))

    trainer = VesselTrainer(dropout_rate=args.dropout)
    trainer.num_epochs = args.epochs
    trainer.batch_size = args.batch

    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0,
                          pin_memory=torch.cuda.is_available())
    val_ld   = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0,
                          pin_memory=torch.cuda.is_available())

    print(f'训练: {len(train_ds)//20}张原图(×20增强) | 验证: {len(val_ds)}张')
    trainer.train(train_ld, val_ld)

if __name__ == '__main__':
    main()
