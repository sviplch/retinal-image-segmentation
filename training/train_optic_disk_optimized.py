#!/usr/bin/env python
# -*- coding: utf-8 -*-
# 解决OpenMP冲突（必须在导入任何库之前设置）
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

"""
视杯视盘联合分割优化训练脚本
基于REFUGE数据集三分类（背景/视盘/视杯）
优化目标：
1. 提高视盘和视杯分割精确率（减少误检）
2. 保持较高的召回率（不减少正确检测）
3. 改善视杯-视盘边界精度
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import cv2
import random
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import math

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.optic_segmentation import OpticUNet

class StrongDataAugmentation:
    """数据增强策略（加速版，去除弹性变形等耗时操作）"""

    def __init__(self, p=0.5, target_size=(320, 320)):
        self.p = p
        self.target_size = target_size

    def __call__(self, image, mask):
        if isinstance(image, torch.Tensor):
            image = image.numpy().transpose(1, 2, 0)
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy().squeeze()

        if random.random() < self.p:
            angle = random.uniform(-20, 20)
            image, mask = self._rotate(image, mask, angle)
        if random.random() < self.p:
            image, mask = self._horizontal_flip(image, mask)
        if random.random() < self.p:
            image, mask = self._vertical_flip(image, mask)

        if random.random() < self.p:
            brightness = random.uniform(0.8, 1.2)
            image = self._adjust_brightness(image, brightness)
        if random.random() < self.p:
            contrast = random.uniform(0.8, 1.2)
            image = self._adjust_contrast(image, contrast)
        if random.random() < self.p * 0.5:
            gamma = random.uniform(0.8, 1.2)
            image = self._gamma_correction(image, gamma)
        if random.random() < self.p * 0.4:
            image = self._apply_clahe(image, clip_limit=random.uniform(1.5, 3.0))

        if random.random() < self.p * 0.3:
            image = self._add_gaussian_noise(image, sigma=random.uniform(0.005, 0.02))

        return image, mask

    def _rotate(self, image, mask, angle):
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        rotated_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return rotated_image, rotated_mask

    def _horizontal_flip(self, image, mask):
        return np.ascontiguousarray(np.fliplr(image)), np.ascontiguousarray(np.fliplr(mask))

    def _vertical_flip(self, image, mask):
        return np.ascontiguousarray(np.flipud(image)), np.ascontiguousarray(np.flipud(mask))

    def _scale(self, image, mask, scale):
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        scaled_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        scaled_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        if new_h < h or new_w < w:
            pad_top, pad_bottom = (h - new_h) // 2, h - new_h - (h - new_h) // 2
            pad_left, pad_right = (w - new_w) // 2, w - new_w - (w - new_w) // 2
            scaled_image = np.pad(scaled_image, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode='constant', constant_values=0)
            scaled_mask = np.pad(scaled_mask, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
        elif new_h > h or new_w > w:
            crop_top, crop_left = (new_h - h) // 2, (new_w - w) // 2
            scaled_image = scaled_image[crop_top:crop_top+h, crop_left:crop_left+w]
            scaled_mask = scaled_mask[crop_top:crop_top+h, crop_left:crop_left+w]
        return scaled_image, scaled_mask

    def _adjust_brightness(self, image, factor):
        return np.clip(image * factor, 0, 1)

    def _adjust_contrast(self, image, factor):
        mean = np.mean(image)
        return np.clip((image - mean) * factor + mean, 0, 1)

    def _gamma_correction(self, image, gamma):
        return np.clip(np.power(image, gamma), 0, 1)

    def _hsv_shift(self, image):
        hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-20, 20)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.7, 1.3), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.7, 1.3), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    def _add_gaussian_noise(self, image, sigma=0.01):
        noise = np.random.normal(0, sigma, image.shape)
        return np.clip(image + noise, 0, 1)

    def _add_speckle_noise(self, image):
        noise = np.random.randn(*image.shape).astype(np.float32)
        return np.clip(image + image * noise * 0.1, 0, 1)

    def _elastic_deformation(self, image, mask, alpha=512, sigma=20):
        h, w = image.shape[:2]
        dx = np.random.uniform(-1, 1, (h, w)).astype(np.float32) * alpha
        dy = np.random.uniform(-1, 1, (h, w)).astype(np.float32) * alpha
        dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=sigma, sigmaY=sigma)
        dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=sigma, sigmaY=sigma)
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
        deformed_image = np.zeros_like(image)
        for c in range(image.shape[2]):
            deformed_image[:, :, c] = cv2.remap(image[:, :, c], indices[1].reshape(h, w).astype(np.float32), indices[0].reshape(h, w).astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        deformed_mask = cv2.remap(mask, indices[1].reshape(h, w).astype(np.float32), indices[0].reshape(h, w).astype(np.float32), interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return deformed_image, deformed_mask

    def _cutout(self, image, mask, max_holes=3, max_size=64):
        h, w = image.shape[:2]
        num_holes = random.randint(1, max_holes)
        for _ in range(num_holes):
            hole_h = random.randint(16, max_size)
            hole_w = random.randint(16, max_size)
            y = random.randint(0, h - hole_h)
            x = random.randint(0, w - hole_w)
            image[y:y+hole_h, x:x+hole_w] = 0
            mask[y:y+hole_h, x:x+hole_w] = 0
        return image, mask

    def _channel_dropout(self, image):
        channels = image.shape[2]
        drop_ch = random.randint(0, channels - 1)
        image[:, :, drop_ch] = 0
        return image

    def _apply_clahe(self, image, clip_limit=2.0, grid_size=(8, 8)):
        try:
            result = np.zeros_like(image, dtype=np.float32)
            for c in range(image.shape[2]):
                channel_uint8 = (image[:, :, c] * 255).clip(0, 255).astype(np.uint8)
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
                enhanced = clahe.apply(channel_uint8)
                result[:, :, c] = enhanced.astype(np.float32) / 255.0
            return result
        except:
            return image

class PrecisionFocusedLoss(nn.Module):
    """针对视盘识别精确率优化的损失函数"""
    
    def __init__(self, disk_weight=2.5, boundary_weight=3.0, fp_penalty=10.0):
        """
        Args:
            disk_weight: 视盘类别权重（增加以减少误检）
            boundary_weight: 边界区域权重
            fp_penalty: 误检惩罚系数
        """
        super(PrecisionFocusedLoss, self).__init__()
        self.disk_weight = disk_weight
        self.boundary_weight = boundary_weight
        self.fp_penalty = fp_penalty
        
        # 基于REFUGE真实像素分布 (背景~98.4%, 视盘~1.1%, 视杯~0.5%)
        # 背景: 0.05 | 视盘: 2.5 | 视杯: 5.0
        class_weights = torch.tensor([0.05, 2.5, 5.0])
        self.class_weights = class_weights
        self.cross_entropy = nn.CrossEntropyLoss(weight=class_weights)
    
    def compute_boundary_mask(self, mask, kernel_size=3):
        """计算边界区域掩码"""
        if len(mask.shape) == 4:  # [B, C, H, W]
            mask = torch.argmax(mask, dim=1)
        
        # 转换为CPU numpy进行边界检测
        boundary_masks = []
        for i in range(mask.shape[0]):
            m = mask[i].cpu().numpy().astype(np.uint8)
            
            # 对每个类别计算边界
            all_boundaries = np.zeros_like(m, dtype=np.float32)
            for class_id in [1, 2]:  # 视盘和视杯
                class_mask = (m == class_id).astype(np.uint8)
                if np.sum(class_mask) > 0:
                    # 腐蚀和膨胀获取边界
                    kernel = np.ones((kernel_size, kernel_size), np.uint8)
                    eroded = cv2.erode(class_mask, kernel, iterations=1)
                    dilated = cv2.dilate(class_mask, kernel, iterations=1)
                    boundary = dilated - eroded
                    all_boundaries[boundary > 0] = 1.0
            
            boundary_masks.append(torch.from_numpy(all_boundaries).to(mask.device))
        
        return torch.stack(boundary_masks)
    
    def compute_fp_penalty(self, pred, target, disk_class=1):
        """计算误检惩罚（False Positive Penalty）"""
        # 将预测和真实值转换为类别掩码
        pred_mask = torch.argmax(pred, dim=1)
        target_mask = target
        
        # 计算视盘误检
        fp_mask = (pred_mask == disk_class) & (target_mask != disk_class)
        fp_ratio = torch.sum(fp_mask.float()) / torch.numel(fp_mask)
        
        # 惩罚误检
        fp_penalty = self.fp_penalty * fp_ratio
        
        return fp_penalty
    
    def forward(self, inputs, targets):
        device = inputs.device
        
        # 将权重移动到正确设备
        class_weights = self.class_weights.to(device)
        
        # 1. 加权交叉熵损失
        ce_loss = torch.nn.functional.cross_entropy(inputs, targets, weight=class_weights)
        
        # 2. 边界增强损失
        boundary_mask = self.compute_boundary_mask(targets)
        if torch.sum(boundary_mask) > 0:
            boundary_loss = torch.nn.functional.cross_entropy(
                inputs, targets, reduction='none'
            )
            boundary_loss = (boundary_loss * boundary_mask).sum() / (boundary_mask.sum() + 1e-8)
        else:
            boundary_loss = torch.tensor(0.0).to(device)
        
        # 3. 误检惩罚
        fp_penalty = self.compute_fp_penalty(inputs, targets)
        
        # 4. Dice损失（提升重叠度）
        probs = torch.softmax(inputs, dim=1)
        num_classes = inputs.shape[1]
        
        dice_loss = 0
        for class_id in [1, 2]:  # 仅针对视盘和视杯
            pred_class = probs[:, class_id]
            true_class = (targets == class_id).float()
            
            intersection = torch.sum(pred_class * true_class, dim=(1, 2))
            union = torch.sum(pred_class, dim=(1, 2)) + torch.sum(true_class, dim=(1, 2))
            
            dice = (2.0 * intersection + 1e-8) / (union + 1e-8)
            class_dice_loss = 1 - torch.mean(dice)
            
            # 视杯(小区域)权重更高
            weight = 3.0 if class_id == 2 else 1.5
            dice_loss += weight * class_dice_loss
        
        # 组合损失
        total_loss = (
            0.5 * ce_loss +           # 基础分类
            0.2 * boundary_loss +      # 边界精度
            0.2 * dice_loss +          # 重叠度
            0.1 * fp_penalty           # 误检惩罚
        )
        
        return total_loss

class EnhancedOpticUNet(nn.Module):
    """视杯视盘分割U-Net（轻量化版，~8M参数）"""

    def __init__(self, in_channels=3, out_channels=3, dropout_rate=0.3):
        super(EnhancedOpticUNet, self).__init__()

        self.enc1 = self._conv_block(in_channels, 32, dropout_rate)
        self.enc2 = self._conv_block(32, 64, dropout_rate)
        self.enc3 = self._conv_block(64, 128, dropout_rate)
        self.enc4 = self._conv_block(128, 256, dropout_rate)
        self.enc5 = self._conv_block(256, 512, dropout_rate)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up5 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec5 = self._conv_block(512, 256, dropout_rate)

        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec4 = self._conv_block(256, 128, dropout_rate)

        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = self._conv_block(128, 64, dropout_rate)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self._conv_block(64, 32, dropout_rate)

        self.final1 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.final_bn = nn.BatchNorm2d(16)
        self.final_relu = nn.ReLU(inplace=True)
        self.final2 = nn.Conv2d(16, out_channels, kernel_size=1)

        self.dropout = nn.Dropout2d(p=dropout_rate)
        
    def _conv_block(self, in_channels, out_channels, dropout_rate=0.3):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_rate * 0.5),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # 编码器
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        enc5 = self.enc5(self.pool(enc4))
        
        # 解码器
        dec5 = self.up5(enc5)
        dec5 = torch.cat([dec5, enc4], dim=1)
        dec5 = self.dec5(dec5)
        dec5 = self.dropout(dec5)
        
        dec4 = self.up4(dec5)
        dec4 = torch.cat([dec4, enc3], dim=1)
        dec4 = self.dec4(dec4)
        dec4 = self.dropout(dec4)
        
        dec3 = self.up3(dec4)
        dec3 = torch.cat([dec3, enc2], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.up2(dec3)
        dec2 = torch.cat([dec2, enc1], dim=1)
        dec2 = self.dec2(dec2)
        
        # 输出层
        out = self.final1(dec2)
        out = self.final_bn(out)
        out = self.final_relu(out)
        out = self.final2(out)
        
        return out

class DiskOptimizedTrainer:
    def __init__(self, k_folds=3, dropout_rate=0.4):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.k_folds = k_folds
        self.dropout_rate = dropout_rate
        print(f"使用设备: {self.device}")
        
        self.num_epochs = 45
        self.batch_size = 16
        self.learning_rate = 0.001
        self.gradient_accumulation_steps = 1
        self.use_amp = True if torch.cuda.is_available() else False
        
        self.criterion = PrecisionFocusedLoss(
            disk_weight=2.5,
            boundary_weight=3.0,
            fp_penalty=15.0
        )
        
        print(f"K折交叉验证: {self.k_folds}折")
        print(f"Dropout率: {self.dropout_rate}")
    
    def _create_model_and_optimizer(self):
        model = EnhancedOpticUNet(in_channels=3, out_channels=3, dropout_rate=self.dropout_rate).to(self.device)
        optimizer = optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=1e-6)
        scaler = GradScaler('cuda') if self.use_amp else None
        return model, optimizer, scheduler, scaler
    
    def _train_epoch(self, model, optimizer, scheduler, scaler, train_loader):
        model.train()
        total_loss = 0
        steps = 0
        optimizer.zero_grad()
        
        for images, masks in train_loader:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            if self.use_amp:
                with autocast('cuda'):
                    outputs = model(images)
                    loss = self.criterion(outputs, masks)
                    loss = loss / self.gradient_accumulation_steps
                scaler.scale(loss).backward()
                if (steps + 1) % self.gradient_accumulation_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                outputs = model(images)
                loss = self.criterion(outputs, masks)
                loss = loss / self.gradient_accumulation_steps
                loss.backward()
                if (steps + 1) % self.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            steps += 1
        
        return total_loss / max(steps, 1)
    
    def _validate(self, model, val_loader):
        model.eval()
        total_loss = 0
        steps = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                outputs = model(images)
                loss = self.criterion(outputs, masks)
                total_loss += loss.item() * images.size(0)
                steps += images.size(0)
        return total_loss / max(steps, 1)
    
    def _train_one_fold(self, train_loader, val_loader, fold_idx):
        print(f"\n{'='*70}")
        print(f"开始训练第 {fold_idx+1}/{self.k_folds} 折")
        print(f"{'='*70}")

        model, optimizer, scheduler, scaler = self._create_model_and_optimizer()
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"训练样本: {len(train_loader.dataset)}, 验证样本: {len(val_loader.dataset)}")

        best_val_loss = float('inf')
        best_state = None
        patience = 0
        max_patience = 15
        min_delta = 0.001
        train_losses, val_losses = [], []
        vis_interval = max(1, self.num_epochs // 10)
        fixed_batch = next(iter(val_loader))

        pbar = tqdm(range(self.num_epochs), desc=f"折 {fold_idx+1}/{self.k_folds}", ncols=110)
        for epoch in pbar:
            train_loss = self._train_epoch(model, optimizer, scheduler, scaler, train_loader)
            val_loss = self._validate(model, val_loader)
            scheduler.step()
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_state = model.state_dict().copy()
                patience = 0
            else:
                patience += 1

            lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'T': f'{train_loss:.5f}', 'V': f'{val_loss:.5f}',
                'best': f'{best_val_loss:.5f}', 'lr': f'{lr:.2e}'
            })

            self._plot_curves(train_losses, val_losses,
                              save_path=f'results/training_curves/disk_optimized/fold{fold_idx+1}_loss.png',
                              title=f'第{fold_idx+1}折训练曲线', silent=True)

            if (epoch + 1) % vis_interval == 0:
                self._save_sample_predictions(model, fixed_batch, fold_idx + 1, epoch + 1)

            if patience >= max_patience:
                pbar.set_description(f"折 {fold_idx+1}/{self.k_folds} [早停@{epoch+1}]")
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best_val_loss, train_losses, val_losses
    
    def train(self, train_loader, val_loader=None):
        if self.k_folds > 1 and hasattr(train_loader, 'dataset'):
            return self._train_kfold(train_loader.dataset, val_loader)
        
        print(f"开始训练，共{self.num_epochs}轮")
        model, optimizer, scheduler, scaler = self._create_model_and_optimizer()
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        
        best_val_loss = float('inf')
        best_state = None
        patience = 0
        max_patience = 15
        min_delta = 0.001
        train_losses, val_losses = [], []
        
        for epoch in range(self.num_epochs):
            train_loss = self._train_epoch(model, optimizer, scheduler, scaler, train_loader)
            train_losses.append(train_loss)
            
            if val_loader:
                val_loss = self._validate(model, val_loader)
                val_losses.append(val_loss)
                
                if val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    best_state = model.state_dict().copy()
                    patience = 0
                    print(f"[最佳模型更新] val_loss={best_val_loss:.6f}")
                else:
                    patience += 1
                    if patience >= max_patience:
                        print(f"⚠️ 早停触发（第{epoch+1}轮）")
                        break
            
            scheduler.step()
            lr = optimizer.param_groups[0]['lr']
            val_info = f", 验证损失: {val_loss:.6f}" if val_loader else ""
            print(f"轮次 {epoch+1}: 训练损失: {train_loss:.6f}{val_info}, 学习率: {lr:.2e}")
        
        if best_state is not None:
            model.load_state_dict(best_state)
        
        self._save_model(model, 'final', config={'k_folds': self.k_folds, 'dropout_rate': self.dropout_rate})
        self._plot_curves(train_losses, val_losses,
                          save_path='results/training_curves/disk_optimized/training_curves.png')
        return model
    
    def _train_kfold(self, train_dataset, val_loader):
        from torch.utils.data import Subset
        n = len(train_dataset)
        indices = list(range(n))
        random.shuffle(indices)
        fold_size = n // self.k_folds
        fold_models = []
        fold_val_losses = []
        all_fold_train_losses = []
        all_fold_val_losses = []

        for fold in range(self.k_folds):
            val_start = fold * fold_size
            val_end = (fold + 1) * fold_size if fold < self.k_folds - 1 else n
            val_idx_set = set(indices[val_start:val_end])
            train_idx = [i for i in indices if i not in val_idx_set]
            val_idx = list(val_idx_set)

            if len(train_idx) == 0 or len(val_idx) == 0:
                continue

            class AugmentedSubset(Subset):
                def __init__(self, dataset, indices, augment=True):
                    super().__init__(dataset, indices)
                    self.augment = augment
                    if augment:
                        self.augmentor = StrongDataAugmentation(p=0.5, target_size=320)
                def __getitem__(self, idx):
                    img, mask = self.dataset[self.indices[idx]]
                    if self.augment:
                        img_np = img.permute(1, 2, 0).numpy()
                        mask_np = mask.squeeze(0).numpy() if mask.ndim == 3 else mask.numpy()
                        img_np, mask_np = self.augmentor(img_np, mask_np)
                        img = torch.from_numpy(img_np).permute(2, 0, 1).float()
                        mask = torch.from_numpy(mask_np).long()
                    return img, mask
                def __getitems__(self, indices):
                    return [self.__getitem__(idx) for idx in indices]

            train_sub = AugmentedSubset(train_dataset, train_idx, augment=True)
            val_sub = AugmentedSubset(train_dataset, val_idx, augment=False)
            f_train_loader = DataLoader(train_sub, batch_size=self.batch_size, shuffle=True, num_workers=0)
            f_val_loader = DataLoader(val_sub, batch_size=self.batch_size, shuffle=False, num_workers=0)

            fold_model, val_loss, t_losses, v_losses = self._train_one_fold(f_train_loader, f_val_loader, fold)
            fold_models.append(fold_model)
            fold_val_losses.append(val_loss)
            all_fold_train_losses.append(t_losses)
            all_fold_val_losses.append(v_losses)

            os.makedirs('models/saved/disk_optimized', exist_ok=True)
            torch.save({
                'model_state_dict': fold_model.state_dict(),
                'val_loss': val_loss,
                'fold': fold + 1,
                'dropout_rate': self.dropout_rate,
            }, f'models/saved/disk_optimized/optic_kfold_fold{fold+1}.pth')
            print(f"第{fold+1}折模型已保存")

        self._plot_kfold_summary(all_fold_train_losses, all_fold_val_losses)

        print(f"\n{'='*70}")
        print(f"K折完成! 平均验证损失: {np.mean(fold_val_losses):.6f} ± {np.std(fold_val_losses):.6f}")

        print(f"\n训练最终模型（全量数据）")
        full_model, full_optimizer, full_scheduler, full_scaler = self._create_model_and_optimizer()
        full_loader = DataLoader(
            self._augment_dataset(train_dataset, augment=True),
            batch_size=self.batch_size, shuffle=True, num_workers=0
        )
        full_train_losses = []
        best_train_loss = float('inf')
        pbar = tqdm(range(self.num_epochs), desc="最终模型训练", ncols=100)
        for epoch in pbar:
            train_loss = self._train_epoch(full_model, full_optimizer, full_scheduler, full_scaler, full_loader)
            full_scheduler.step()
            full_train_losses.append(train_loss)
            if train_loss < best_train_loss:
                best_train_loss = train_loss
            pbar.set_postfix({'loss': f'{train_loss:.5f}', 'best': f'{best_train_loss:.5f}'})
            self._plot_curves(full_train_losses, None,
                              save_path='results/training_curves/disk_optimized/full_model_loss.png',
                              title='最终模型训练曲线', silent=True)

        self._save_model(full_model, 'kfold_final', config={
            'k_folds': self.k_folds, 'dropout_rate': self.dropout_rate,
            'fold_val_losses': fold_val_losses
        })

        if val_loader:
            final_val = self._validate(full_model, val_loader)
            print(f"最终模型在验证集上的损失: {final_val:.6f}")

        return full_model
    
    def _augment_dataset(self, dataset, augment=True):
        class AugDataset(torch.utils.data.Dataset):
            def __init__(self, base, augment):
                self.base = base
                self.augment = augment
                if augment:
                    self.augmentor = StrongDataAugmentation(p=0.5, target_size=320)
            def __len__(self):
                return len(self.base)
            def __getitem__(self, idx):
                img, mask = self.base[idx]
                if self.augment:
                    img_np = img.permute(1, 2, 0).numpy()
                    mask_np = mask.squeeze(0).numpy() if mask.ndim == 3 else mask.numpy()
                    img_np, mask_np = self.augmentor(img_np, mask_np)
                    img = torch.from_numpy(img_np).permute(2, 0, 1).float()
                    mask = torch.from_numpy(mask_np).long()
                return img, mask
        return AugDataset(dataset, augment)
    
    def _save_model(self, model, suffix, config=None):
        os.makedirs('models/saved/disk_optimized', exist_ok=True)
        save_path = f'models/saved/disk_optimized/optic_disk_optimized_{suffix}.pth'
        ckpt = {'model_state_dict': model.state_dict()}
        if config:
            ckpt['config'] = config
        torch.save(ckpt, save_path)
        print(f"模型已保存: {save_path}")
    
    def _plot_curves(self, train_losses, val_losses, save_path=None, title='训练和验证损失曲线', silent=False):
        os.makedirs('results/training_curves/disk_optimized', exist_ok=True)
        if save_path is None:
            save_path = 'results/training_curves/disk_optimized/training_curves.png'

        y_min = min(train_losses) * 0.9 if train_losses else 0
        y_max = max(train_losses) * 1.1 if train_losses else 1
        if val_losses:
            y_min = min(y_min, min(val_losses) * 0.9)
            y_max = max(y_max, max(val_losses) * 1.1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(title, fontsize=14, fontweight='bold')

        ax1.plot(train_losses, label='Train Loss', linewidth=2, color='#2E86AB')
        if val_losses:
            ax1.plot(val_losses, label='Val Loss', linewidth=2, color='#A23B72')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(y_min, y_max)

        ax2.plot(train_losses, label='Train Loss', linewidth=2, color='#2E86AB')
        if val_losses:
            ax2.plot(val_losses, label='Val Loss', linewidth=2, color='#A23B72')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss (log scale)')
        ax2.set_yscale('log')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        if not silent:
            print(f"  训练曲线已保存: {save_path}")

    def _save_sample_predictions(self, model, fixed_batch, fold, epoch):
        """保存模型在固定batch上的中间预测结果"""
        os.makedirs('results/training_vis/disk_optimized', exist_ok=True)
        save_dir = f'results/training_vis/disk_optimized/fold{fold}'
        os.makedirs(save_dir, exist_ok=True)

        model.eval()
        images, masks = fixed_batch
        images = images[:4].to(self.device)
        masks = masks[:4]
        with torch.no_grad():
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu()

        images_np = images.cpu().permute(0, 2, 3, 1).numpy()

        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        fig.suptitle(f'Fold {fold} - Epoch {epoch:3d} - 中间预测结果', fontsize=14, fontweight='bold')

        colormap = {0: [0, 0, 0], 1: [255, 0, 0], 2: [0, 0, 255]}
        for i in range(4):
            img = np.clip(images_np[i], 0, 1)
            axes[i, 0].imshow(img)
            axes[i, 0].set_title('原图')
            axes[i, 0].axis('off')

            axes[i, 1].imshow(img)
            gt_rgb = np.zeros((*masks[i].shape, 3), dtype=np.uint8)
            for k in range(3):
                gt_rgb[masks[i] == k] = colormap[k]
            axes[i, 1].imshow(gt_rgb, alpha=0.5)
            axes[i, 1].set_title('真值')
            axes[i, 1].axis('off')

            axes[i, 2].imshow(img)
            pr_rgb = np.zeros((*preds[i].shape, 3), dtype=np.uint8)
            for k in range(3):
                pr_rgb[preds[i] == k] = colormap[k]
            axes[i, 2].imshow(pr_rgb, alpha=0.5)
            axes[i, 2].set_title('预测')
            axes[i, 2].axis('off')

            axes[i, 3].imshow(pr_rgb)
            axes[i, 3].set_title('分割结果')
            axes[i, 3].axis('off')

        plt.tight_layout()
        plt.savefig(f'{save_dir}/epoch{epoch:04d}.png', dpi=100, bbox_inches='tight')
        plt.close()
        model.train()

    def _plot_kfold_summary(self, all_train_losses, all_val_losses):
        """绘制K折交叉验证综合摘要图"""
        num_folds = len(all_train_losses)
        colors = plt.cm.tab10(np.linspace(0, 1, num_folds))

        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        fig.suptitle('K折交叉验证综合训练摘要', fontsize=16, fontweight='bold')

        ax1 = axes[0, 0]
        for f in range(num_folds):
            ax1.plot(all_train_losses[f], color=colors[f], alpha=0.7, linewidth=1.5,
                     label=f'Fold {f+1}')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Train Loss')
        ax1.set_title('各折训练损失')
        ax1.legend(fontsize=8, ncol=2)
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]
        for f in range(num_folds):
            ax2.plot(all_val_losses[f], color=colors[f], alpha=0.7, linewidth=1.5,
                     label=f'Fold {f+1}')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Val Loss')
        ax2.set_title('各折验证损失')
        ax2.legend(fontsize=8, ncol=2)
        ax2.grid(True, alpha=0.3)

        ax3 = axes[1, 0]
        all_best_val = [min(v) for v in all_val_losses]
        x_pos = np.arange(1, num_folds + 1)
        bars = ax3.bar(x_pos, all_best_val, color=[colors[f] for f in range(num_folds)],
                       edgecolor='black', linewidth=0.8)
        for bar, val in zip(bars, all_best_val):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                     f'{val:.5f}', ha='center', va='bottom', fontsize=9)
        ax3.set_xlabel('Fold')
        ax3.set_ylabel('Best Val Loss')
        ax3.set_title('各折最佳验证损失')
        ax3.set_xticks(x_pos)
        ax3.grid(True, alpha=0.3, axis='y')

        ax4 = axes[1, 1]
        mean_train = np.mean([np.array(t) for t in all_train_losses], axis=0)
        mean_val = np.mean([np.array(v) for v in all_val_losses], axis=0)
        std_val = np.std([np.array(v) for v in all_val_losses], axis=0)
        epochs = range(1, len(mean_train) + 1)
        ax4.plot(epochs, mean_train, color='#2E86AB', linewidth=2, label='平均训练损失')
        ax4.plot(epochs, mean_val, color='#A23B72', linewidth=2, label='平均验证损失')
        ax4.fill_between(epochs, mean_val - std_val, mean_val + std_val,
                         alpha=0.2, color='#A23B72', label='±1 Std')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Loss')
        ax4.set_title('各折平均损失曲线')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs('results/training_curves/disk_optimized', exist_ok=True)
        save_path = 'results/training_curves/disk_optimized/kfold_summary.png'
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"\n  K折摘要图已保存: {save_path}")

class RefugeDataset(Dataset):
    """REFUGE数据集加载器（支持train/val/test三目录结构 + JPG图像）"""

    def __init__(self, root_dir, mode='train', augment=False, target_size=(320, 320)):
        self.root_dir = root_dir
        self.mode = mode
        self.augment = augment
        self.target_size = target_size
        self.image_dir = os.path.join(root_dir, mode, 'images')
        self.mask_dir = os.path.join(root_dir, mode, 'masks')

        self.image_files = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        print(f"REFUGE {mode}数据集: {len(self.image_files)}张图像 (来自 {self.image_dir})")

        if augment and mode == 'train':
            self.augmentor = StrongDataAugmentation(p=0.5, target_size=target_size)
        else:
            self.augmentor = None

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask_name = os.path.splitext(img_name)[0] + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask_idx = np.zeros_like(mask, dtype=np.int64)
            mask_idx[mask == 0] = 2    # 视杯
            mask_idx[mask == 128] = 1  # 视盘
            mask_idx[mask == 255] = 0  # 眼球背景
        else:
            mask_idx = np.zeros((image.shape[0], image.shape[1]), dtype=np.int64)

        if self.target_size:
            image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
            mask_idx = cv2.resize(mask_idx, self.target_size, interpolation=cv2.INTER_NEAREST)

        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        mask_idx = torch.from_numpy(mask_idx).long()

        if self.augmentor is not None and self.augment:
            img_np = image.permute(1, 2, 0).numpy()
            mask_np = mask_idx.numpy()
            img_np, mask_np = self.augmentor(img_np, mask_np)
            image = torch.from_numpy(img_np).permute(2, 0, 1).float()
            mask_idx = torch.from_numpy(mask_np).long()

        return image, mask_idx

def main():
    import argparse
    parser = argparse.ArgumentParser(description='视盘/视杯分割优化训练')
    parser.add_argument('--k_folds', type=int, default=3, help='K折交叉验证折数（默认3，设为1禁用）')
    parser.add_argument('--dropout_rate', type=float, default=0.4, help='Dropout率（默认0.4）')
    parser.add_argument('--epochs', type=int, default=45, help='训练轮数（默认45）')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小（默认16）')
    args = parser.parse_args()

    print("=" * 70)
    print("视杯视盘联合分割优化训练")
    print("=" * 70)

    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'refuge')
    print(f"数据路径: {data_path}")

    if not os.path.exists(data_path):
        print(f"错误: 数据路径不存在: {data_path}")
        return

    print("加载数据集...")
    train_dataset = RefugeDataset(
        root_dir=data_path,
        mode='train',
        augment=(args.k_folds <= 1),
        target_size=(320, 320)
    )
    val_dataset = RefugeDataset(
        root_dir=data_path,
        mode='val',
        augment=False,
        target_size=(320, 320)
    )

    trainer = DiskOptimizedTrainer(k_folds=args.k_folds, dropout_rate=args.dropout_rate)
    trainer.num_epochs = args.epochs
    trainer.batch_size = args.batch_size

    train_loader = DataLoader(
        train_dataset,
        batch_size=trainer.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=trainer.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    print(f"训练样本: {len(train_dataset)}, 验证样本: {len(val_dataset)}")
    print("=" * 70)

    trainer.train(train_loader, val_loader)

if __name__ == '__main__':
    main()