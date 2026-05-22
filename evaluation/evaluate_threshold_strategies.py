#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
评估不同阈值策略对血管分割模型性能的影响

评估固定阈值（0.5）与自适应阈值策略：
1. Otsu自适应阈值
2. 百分位数阈值
3. 均值+标准差阈值
"""

import os
import sys
import torch
import numpy as np
import cv2
from tqdm import tqdm
import json

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.data_loader import get_dataloader
from models.vessel_segmentation import VesselUNet

class ThresholdEvaluator:
    """
    阈值策略评估器
    
    比较不同阈值方法在血管分割任务上的性能
    """
    
    def __init__(self, device='cpu'):
        self.device = device
        
        # 定义要评估的阈值策略
        self.threshold_strategies = {
            'fixed_0.5': {'method': 'fixed', 'value': 0.5},
            'fixed_0.3': {'method': 'fixed', 'value': 0.3},
            'fixed_0.7': {'method': 'fixed', 'value': 0.7},
            'adaptive_otsu': {'method': 'adaptive_otsu'},
            'percentile_95': {'method': 'percentile', 'value': 95},
            'percentile_99': {'method': 'percentile', 'value': 99},
            'mean_std_1': {'method': 'mean_std', 'sigma': 1},
            'mean_std_2': {'method': 'mean_std', 'sigma': 2},
            'mean_std_3': {'method': 'mean_std', 'sigma': 3},
        }
    
    def compute_threshold(self, probabilities, strategy_name):
        """
        根据策略计算阈值
        
        参数:
            probabilities: 概率图 [H, W] 或 [B, H, W]
            strategy_name: 策略名称
        
        返回:
            计算得到的阈值（Python float标量）
        """
        strategy = self.threshold_strategies[strategy_name]
        method = strategy['method']
        
        if method == 'fixed':
            # 固定阈值
            return float(strategy['value'])
        
        elif method == 'adaptive_otsu':
            # Otsu自适应阈值
            if probabilities.ndim == 3:
                # 如果是批次数据，计算平均阈值
                thresholds = []
                for i in range(probabilities.shape[0]):
                    thresholds.append(self._compute_otsu_threshold(probabilities[i]))
                return float(np.mean(thresholds))
            else:
                return float(self._compute_otsu_threshold(probabilities))
        
        elif method == 'percentile':
            # 百分位数阈值
            percentile = strategy['value']
            # 展平数组计算百分位数
            flat_probs = probabilities.flatten()
            return float(np.percentile(flat_probs, percentile))
        
        elif method == 'mean_std':
            # 均值+标准差阈值
            sigma = strategy['sigma']
            mean = np.mean(probabilities)
            std = np.std(probabilities)
            return float(mean + sigma * std)
        
        else:
            # 默认固定阈值0.5
            return 0.5
    
    def _compute_otsu_threshold(self, prob_map):
        """使用Otsu方法计算阈值"""
        # 确保输入是2D数组
        if prob_map.ndim > 2:
            # 如果是3D或更高维度，取第一个2D切片
            # 对于形状为[H, W]的2D数组，保持不变
            # 对于形状为[B, H, W]的3D数组，取第一个批次
            # 对于形状为[B, C, H, W]的4D数组，取第一个批次和通道
            if prob_map.ndim == 3:
                prob_map = prob_map[0]  # 取第一个批次
            elif prob_map.ndim == 4:
                prob_map = prob_map[0, 0]  # 取第一个批次和通道
            else:
                # 其他情况，展平为2D
                prob_map = prob_map.reshape(-1, prob_map.shape[-1])
        
        # 将概率图转换为0-255的灰度图
        prob_uint8 = (prob_map * 255).astype(np.uint8)
        
        # 检查图像是否有多于一个灰度级
        if np.unique(prob_uint8).size > 1:
            _, threshold = cv2.threshold(prob_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # 确保threshold是标量
            if isinstance(threshold, np.ndarray):
                # 如果threshold是数组，取第一个元素
                if threshold.size > 0:
                    threshold = threshold.flat[0]
                else:
                    threshold = 128  # 默认值
            return float(threshold / 255.0)
        else:
            # 如果所有像素值相同，返回中值
            return 0.5
    
    def apply_threshold(self, probabilities, threshold):
        """
        应用阈值得到二值分割
        
        参数:
            probabilities: 概率图 [B, 1, H, W] 或 [H, W]
            threshold: 阈值（标量或与probabilities广播兼容的数组）
        
        返回:
            二值分割结果
        """
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.detach().cpu().numpy()
        
        if probabilities.ndim == 4:
            # 如果输入是 [B, 1, H, W]，压缩通道维度
            probabilities = probabilities.squeeze(1)
        
        # 处理阈值：确保是标量或可广播
        if isinstance(threshold, np.ndarray):
            if threshold.shape == probabilities.shape:
                # 形状相同，直接比较
                pass
            elif threshold.size == 1:
                # 单元素数组，转换为标量
                threshold = float(threshold)
            elif threshold.ndim == 1 and len(threshold) == probabilities.shape[0]:
                # 每个样本一个阈值，重塑为[B, 1, 1]以便广播
                threshold = threshold.reshape(-1, 1, 1)
            else:
                # 其他情况，使用平均值
                threshold = float(np.mean(threshold))
        
        # 应用阈值
        binary_mask = (probabilities > threshold).astype(np.float32)
        
        return binary_mask
    
    def calculate_metrics(self, y_pred_bin, y_true):
        """计算评估指标"""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        
        # 如果y_true是4维且通道维度为1，压缩为3维 [B, H, W]
        if y_true.ndim == 4 and y_true.shape[1] == 1:
            y_true = y_true.squeeze(1)
        
        # 真阳性、假阳性、真阴性、假阴性
        tp = np.sum(y_pred_bin * y_true)
        fp = np.sum(y_pred_bin * (1 - y_true))
        fn = np.sum((1 - y_pred_bin) * y_true)
        tn = np.sum((1 - y_pred_bin) * (1 - y_true))
        
        # 计算指标
        accuracy = float((tp + tn) / (tp + fp + tn + fn + 1e-7))
        precision = float(tp / (tp + fp + 1e-7)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn + 1e-7)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall + 1e-7)) if (precision + recall) > 0 else 0.0
        
        # 计算Dice系数
        intersection = np.sum(y_pred_bin * y_true)
        dice = float((2. * intersection + 1e-7) / (np.sum(y_pred_bin) + np.sum(y_true) + 1e-7))
        
        # 计算IoU
        union = np.sum(np.logical_or(y_pred_bin, y_true).astype(np.float32))
        iou = float((intersection + 1e-7) / (union + 1e-7))
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'dice': dice,
            'iou': iou,
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn),
            'threshold': float(np.mean(y_pred_bin) if y_pred_bin.size > 0 else 0)
        }
    
    def evaluate_model(self, model_path, data_root_dir, batch_size=4):
        """
        评估模型在不同阈值策略下的性能
        
        参数:
            model_path: 模型文件路径
            data_root_dir: 数据根目录
            batch_size: 批次大小
        """
        print("阈值策略评估系统")
        print("=" * 60)
        print(f"模型路径: {model_path}")
        print(f"数据集: {data_root_dir}")
        print(f"设备: {self.device}")
        print("=" * 60)
        
        # 加载模型
        model = VesselUNet(in_channels=3, out_channels=1)
        
        if not os.path.exists(model_path):
            print(f"错误: 模型文件不存在: {model_path}")
            return None
        
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            print(f"成功加载模型权重")
        except Exception as e:
            print(f"加载模型失败: {e}")
            return None
        
        model = model.to(self.device)
        model.eval()
        
        # 加载数据
        try:
            data_loader = get_dataloader(
                dataset_name='DRIVE',
                root_dir=data_root_dir,
                batch_size=batch_size,
                mode='training',  # 使用训练集进行评估
                num_workers=0,
                pin_memory=False,
                target_size=(512, 512)
            )
            print(f"成功加载数据，批次大小: {batch_size}")
        except Exception as e:
            print(f"加载数据失败: {e}")
            return None
        
        # 为每个策略初始化结果存储
        strategy_results = {name: {
            'metrics_sum': {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'dice': 0.0,
                'iou': 0.0
            },
            'confusion_sum': {
                'tp': 0,
                'fp': 0,
                'fn': 0,
                'tn': 0
            },
            'thresholds': [],
            'samples': 0
        } for name in self.threshold_strategies}
        
        print("开始评估不同阈值策略...")
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(tqdm(data_loader, desc="评估进度")):
                # 清理GPU内存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # 获取图像和掩码
                images, masks = batch_data
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # 前向传播
                outputs = model(images)
                
                # 应用sigmoid得到概率
                probs = torch.sigmoid(outputs)
                
                # 转换为numpy数组用于阈值计算
                probs_np = probs.detach().cpu().numpy()
                masks_np = masks.detach().cpu().numpy()
                
                # 对每个阈值策略进行评估
                for strategy_name in self.threshold_strategies:
                    # 计算阈值
                    threshold = self.compute_threshold(probs_np, strategy_name)
                    
                    # 应用阈值
                    pred_binary = self.apply_threshold(probs_np, threshold)
                    
                    # 计算指标
                    batch_metrics = self.calculate_metrics(pred_binary, masks_np)
                    
                    # 累加统计
                    batch_size_val = probs.size(0)
                    for key in strategy_results[strategy_name]['metrics_sum']:
                        strategy_results[strategy_name]['metrics_sum'][key] += batch_metrics[key] * batch_size_val
                    
                    # 累加混淆矩阵
                    strategy_results[strategy_name]['confusion_sum']['tp'] += batch_metrics['tp']
                    strategy_results[strategy_name]['confusion_sum']['fp'] += batch_metrics['fp']
                    strategy_results[strategy_name]['confusion_sum']['fn'] += batch_metrics['fn']
                    strategy_results[strategy_name]['confusion_sum']['tn'] += batch_metrics['tn']
                    
                    # 记录阈值（确保是标量）
                    if isinstance(threshold, np.ndarray):
                        threshold_scalar = float(np.mean(threshold))
                    else:
                        threshold_scalar = float(threshold)
                    strategy_results[strategy_name]['thresholds'].append(threshold_scalar)
                    strategy_results[strategy_name]['samples'] += batch_size_val
                
                # 释放内存
                del images, masks, outputs, probs
                
                # 每处理几个批次后强制垃圾回收
                if batch_idx % 5 == 0:
                    import gc
                    gc.collect()
        
        # 计算每个策略的平均指标
        final_results = {}
        for strategy_name, results in strategy_results.items():
            if results['samples'] == 0:
                continue
            
            # 计算平均指标
            avg_metrics = {}
            for key in results['metrics_sum']:
                avg_metrics[key] = results['metrics_sum'][key] / results['samples']
            
            # 计算总体指标
            tp = results['confusion_sum']['tp']
            fp = results['confusion_sum']['fp']
            fn = results['confusion_sum']['fn']
            tn = results['confusion_sum']['tn']
            
            overall_accuracy = float((tp + tn) / (tp + fp + tn + fn + 1e-7))
            overall_precision = float(tp / (tp + fp + 1e-7)) if (tp + fp) > 0 else 0.0
            overall_recall = float(tp / (tp + fn + 1e-7)) if (tp + fn) > 0 else 0.0
            overall_f1 = float(2 * overall_precision * overall_recall / (overall_precision + overall_recall + 1e-7)) if (overall_precision + overall_recall) > 0 else 0.0
            
            final_results[strategy_name] = {
                'strategy': strategy_name,
                'description': self._get_strategy_description(strategy_name),
                'samples': results['samples'],
                'average_metrics': avg_metrics,
                'overall_metrics': {
                    'accuracy': overall_accuracy,
                    'precision': overall_precision,
                    'recall': overall_recall,
                    'f1': overall_f1
                },
                'confusion_matrix': results['confusion_sum'],
                'threshold_stats': {
                    'mean': float(np.mean(results['thresholds'])),
                    'std': float(np.std(results['thresholds'])),
                    'min': float(np.min(results['thresholds'])),
                    'max': float(np.max(results['thresholds']))
                }
            }
        
        return final_results
    
    def _get_strategy_description(self, strategy_name):
        """获取策略描述"""
        strategy = self.threshold_strategies[strategy_name]
        method = strategy['method']
        
        if method == 'fixed':
            return f"固定阈值: {strategy['value']}"
        elif method == 'adaptive_otsu':
            return "Otsu自适应阈值"
        elif method == 'percentile':
            return f"百分位数阈值: {strategy['value']}%"
        elif method == 'mean_std':
            return f"均值+{strategy['sigma']}倍标准差阈值"
        else:
            return "未知策略"

def print_results(results):
    """打印评估结果"""
    if not results:
        print("无评估结果")
        return
    
    print("\n" + "="*80)
    print("阈值策略性能比较")
    print("="*80)
    
    # 按F1分数排序
    sorted_strategies = sorted(results.items(), 
                              key=lambda x: x[1]['average_metrics']['f1'], 
                              reverse=True)
    
    print(f"{'策略':<20} {'阈值范围':<15} {'Dice':<8} {'F1':<8} {'精确率':<8} {'召回率':<8} {'准确率':<8}")
    print("-" * 80)
    
    for strategy_name, result in sorted_strategies:
        avg = result['average_metrics']
        t_stats = result['threshold_stats']
        threshold_range = f"{t_stats['mean']:.3f}±{t_stats['std']:.3f}"
        
        print(f"{strategy_name:<20} {threshold_range:<15} "
              f"{avg['dice']:.4f}  {avg['f1']:.4f}  "
              f"{avg['precision']:.4f}  {avg['recall']:.4f}  "
              f"{avg['accuracy']:.4f}")
    
    print("="*80)
    
    # 打印最佳策略
    best_strategy_name, best_result = sorted_strategies[0]
    print(f"\n最佳策略: {best_strategy_name}")
    print(f"策略描述: {best_result['description']}")
    print(f"最佳F1分数: {best_result['average_metrics']['f1']:.4f}")
    print(f"最佳Dice系数: {best_result['average_metrics']['dice']:.4f}")
    print(f"阈值统计: 均值={best_result['threshold_stats']['mean']:.3f}, "
          f"标准差={best_result['threshold_stats']['std']:.3f}")
    
    # 打印详细混淆矩阵
    cm = best_result['confusion_matrix']
    print(f"\n最佳策略混淆矩阵:")
    print(f"  真阳性(TP): {cm['tp']:,}")
    print(f"  假阳性(FP): {cm['fp']:,}")
    print(f"  假阴性(FN): {cm['fn']:,}")
    print(f"  真阴性(TN): {cm['tn']:,}")
    
    print("="*80)

def main():
    """主函数"""
    # 模型路径
    model_path = r"c:\Users\20348\Documents\trae_projects\lunwen\models\saved\vessel_epoch50_loss0.6876.pth"
    
    # 数据目录
    data_root_dir = r"c:\Users\20348\Documents\trae_projects\lunwen\data\DRIVE"
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("血管分割模型阈值策略评估系统")
    print("="*60)
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    print(f"使用设备: {device}")
    print("="*60)
    
    # 创建评估器
    evaluator = ThresholdEvaluator(device=device)
    
    # 评估模型
    results = evaluator.evaluate_model(
        model_path=model_path,
        data_root_dir=data_root_dir,
        batch_size=4
    )
    
    if results:
        print_results(results)
        
        # 保存结果到文件
        output_file = "threshold_strategy_comparison.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            # 转换为可序列化的格式
            serializable_results = {}
            for key, value in results.items():
                serializable_results[key] = value
        
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {output_file}")
        
        # 生成建议
        print("\n阈值策略优化建议:")
        print("1. 如果模型输出概率分布较广，推荐使用自适应阈值方法（如Otsu）")
        print("2. 如果血管像素比例较低，可以尝试较高的固定阈值（如0.7）")
        print("3. 百分位数阈值适用于控制假阳性率")
        print("4. 均值+标准差阈值对异常值不敏感，稳定性较好")
    else:
        print("评估失败")

if __name__ == '__main__':
    main()