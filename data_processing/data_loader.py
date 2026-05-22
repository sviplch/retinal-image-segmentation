#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据加载器 - 根据新的数据集结构调整
DRIVE数据集: 图像(.tif)和血管标注(.gif)
REFUGE数据集: 图像(.png)和三分类掩码(.png)
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random
from PIL import Image

class DriveDataset(Dataset):
    """DRIVE视网膜血管分割数据集"""
    
    def __init__(self, root_dir, mode='training', transform=None, target_size=(512, 512)):
        """
        参数:
            root_dir: DRIVE数据集根目录
            mode: 'training' 或 'test'
            transform: 数据增强变换
            target_size: 目标图像大小
        """
        self.root_dir = root_dir
        self.mode = mode
        self.transform = transform
        self.target_size = target_size
        
        if mode == 'training':
            self.image_dir = os.path.join(root_dir, 'training', 'images')
            self.mask_dir = os.path.join(root_dir, 'training', '1st_manual')
        else:
            self.image_dir = os.path.join(root_dir, 'test', 'images')
            self.mask_dir = None  # 测试集没有标注
        
        # 获取图像文件列表
        self.image_files = sorted([f for f in os.listdir(self.image_dir) 
                                  if f.endswith('.tif') or f.endswith('.jpg') or f.endswith('.png')])
        
        print(f"DRIVE {mode} dataset: {len(self.image_files)} images")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # 读取.tif图像
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图像: {img_path}")
        
        # 转换为RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 加载标注（如果是训练模式）
        mask = None
        if self.mask_dir is not None:
            # 根据图像文件扩展名构建标注文件名
            if img_name.endswith('.tif'):
                # 原始DRIVE数据集格式: 21_training.tif -> 21_manual1.gif
                base_name = img_name.split('_')[0]
                mask_name = f"{base_name}_manual1.gif"
                mask_path = os.path.join(self.mask_dir, mask_name)
                
                if os.path.exists(mask_path):
                    # 读取.gif标注
                    mask = Image.open(mask_path)
                    mask = np.array(mask)
                    # 转换为二值掩码
                    mask = (mask > 0).astype(np.float32)
                else:
                    # 如果没有标注，创建全零掩码
                    mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
            else:
                # 新添加的.jpg/.png格式: Image_01L.jpg -> Image_01L_1stHO.png
                base_name = os.path.splitext(img_name)[0]  # 移除扩展名
                mask_name = f"{base_name}_1stHO.png"
                mask_path = os.path.join(self.mask_dir, mask_name)
                
                if os.path.exists(mask_path):
                    # 读取PNG标注
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    if mask is None:
                        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
                    else:
                        # 转换为二值掩码
                        mask = (mask > 0).astype(np.float32)
                else:
                    # 如果没有标注，创建全零掩码
                    mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
        
        # 调整大小
        if self.target_size:
            image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
            if mask is not None:
                mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
        
        # 归一化图像到[0, 1]
        image = image.astype(np.float32) / 255.0
        
        # 转换为张量
        image = torch.from_numpy(image).permute(2, 0, 1).float()  # [C, H, W]
        
        if mask is not None:
            mask = torch.from_numpy(mask).unsqueeze(0).float()  # [1, H, W]
            return image, mask
        else:
            return image
    
    def get_sample(self, idx):
        """获取样本用于可视化"""
        return self.__getitem__(idx)

class RefugeDataset(Dataset):
    """REFUGE视杯视盘分割数据集"""
    
    def __init__(self, root_dir, mode='training', transform=None, target_size=(512, 512)):
        """
        参数:
            root_dir: REFUGE数据集根目录
            mode: 'training' 或 'test'
            transform: 数据增强变换
            target_size: 目标图像大小
        """
        self.root_dir = root_dir
        self.mode = mode
        self.transform = transform
        self.target_size = target_size
        
        if mode == 'training':
            self.image_dir = os.path.join(root_dir, 'train', 'images')
            self.mask_dir = os.path.join(root_dir, 'train', 'masks')
        else:
            self.image_dir = os.path.join(root_dir, 'test', 'images')
            self.mask_dir = os.path.join(root_dir, 'test', 'mask')
        
        # 获取图像文件列表
        self.image_files = sorted([f for f in os.listdir(self.image_dir) 
                                  if f.endswith('.png')])
        
        print(f"REFUGE {mode} dataset: {len(self.image_files)} images")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # 读取PNG图像
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图像: {img_path}")
        
        # 转换为RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 加载掩码
        mask_name = img_name  # 假设图像和掩码文件名相同
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        if os.path.exists(mask_path):
            # 读取PNG掩码
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # REFUGE掩码: 0=视杯, 128=视盘, 255=眼球背景
            # 转换为类别索引: 0=背景, 1=视盘, 2=视杯
            mask_idx = np.zeros_like(mask, dtype=np.int64)
            mask_idx[mask == 0] = 2    # 视杯
            mask_idx[mask == 128] = 1  # 视盘
            mask_idx[mask == 255] = 0  # 眼球背景
        else:
            # 如果没有掩码，创建全零掩码（背景）
            mask_idx = np.zeros((image.shape[0], image.shape[1]), dtype=np.int64)
        
        # 调整大小
        if self.target_size:
            image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
            mask_idx = cv2.resize(mask_idx, self.target_size, interpolation=cv2.INTER_NEAREST)
        
        # 归一化图像到[0, 1]
        image = image.astype(np.float32) / 255.0
        
        # 转换为张量
        image = torch.from_numpy(image).permute(2, 0, 1).float()  # [C, H, W]
        mask_idx = torch.from_numpy(mask_idx).long()  # [H, W]
        
        return image, mask_idx
    
    def get_sample(self, idx):
        """获取样本用于可视化"""
        return self.__getitem__(idx)

class AugmentCompose:
    """支持增强参数的自定义变换组合"""
    
    def __init__(self, transforms_list):
        self.transforms_list = transforms_list
    
    def __call__(self, sample, augment=True):
        image, mask = sample
        
        for transform in self.transforms_list:
            if hasattr(transform, 'augment'):
                image, mask = transform(image, mask, augment=augment)
            else:
                image, mask = transform(image, mask)
        
        return image, mask

class RandomHorizontalFlip:
    """随机水平翻转"""
    
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, image, mask, augment=True):
        if augment and random.random() < self.p:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)
        return image, mask

class RandomVerticalFlip:
    """随机垂直翻转"""
    
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, image, mask, augment=True):
        if augment and random.random() < self.p:
            image = cv2.flip(image, 0)
            mask = cv2.flip(mask, 0)
        return image, mask

class RandomRotation:
    """随机旋转"""
    
    def __init__(self, angle_range=(-15, 15), p=0.5):
        self.angle_range = angle_range
        self.p = p
    
    def __call__(self, image, mask, augment=True):
        if augment and random.random() < self.p:
            angle = random.uniform(self.angle_range[0], self.angle_range[1])
            
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            
            # 创建旋转矩阵
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # 旋转图像和掩码
            image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        
        return image, mask

def get_dataloader(dataset_name, root_dir, batch_size=4, mode='training', 
                   num_workers=2, pin_memory=True, target_size=(512, 512)):
    """
    获取数据加载器
    
    参数:
        dataset_name: 'DRIVE' 或 'REFUGE'
        root_dir: 数据集根目录
        batch_size: 批次大小
        mode: 'training', 'validation' 或 'test'
        num_workers: 数据加载工作线程数
        pin_memory: 是否使用锁页内存
        target_size: 目标图像大小
    
    返回:
        DataLoader对象
    """
    
    # 创建数据集
    if dataset_name.upper() == 'DRIVE':
        dataset = DriveDataset(
            root_dir=root_dir,
            mode=mode,
            transform=None,  # 简化版本，不使用复杂增强
            target_size=target_size
        )
    elif dataset_name.upper() == 'REFUGE':
        dataset = RefugeDataset(
            root_dir=root_dir,
            mode=mode,
            transform=None,  # 简化版本，不使用复杂增强
            target_size=target_size
        )
    else:
        raise ValueError(f"未知数据集: {dataset_name}")
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(mode == 'training'),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(mode == 'training')
    )
    
    return dataloader

def test_dataloader():
    """测试数据加载器"""
    print("测试数据加载器...")
    
    # 测试DRIVE数据集
    print("\n1. 测试DRIVE训练集:")
    drive_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'DRIVE')
    if os.path.exists(drive_path):
        drive_loader = get_dataloader('DRIVE', drive_path, batch_size=2, mode='training')
        for i, (images, masks) in enumerate(drive_loader):
            print(f"  DRIVE批次 {i+1}: images shape={images.shape}, masks shape={masks.shape}")
            if i >= 1:
                break
    else:
        print(f"  DRIVE路径不存在: {drive_path}")
    
    # 测试REFUGE数据集
    print("\n2. 测试REFUGE训练集:")
    refuge_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'refuge')
    if os.path.exists(refuge_path):
        refuge_loader = get_dataloader('REFUGE', refuge_path, batch_size=2, mode='training')
        for i, (images, masks) in enumerate(refuge_loader):
            print(f"  REFUGE批次 {i+1}: images shape={images.shape}, masks shape={masks.shape}")
            if i >= 1:
                break
    else:
        print(f"  REFUGE路径不存在: {refuge_path}")
    
    print("\n数据加载器测试完成!")

if __name__ == '__main__':
    test_dataloader()