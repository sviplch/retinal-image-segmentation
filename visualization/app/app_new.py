"""
重构后的眼底图像多目标分割系统
设计目标：
1. 独立的预处理管道：血管分割和视杯视盘分割使用不同的预处理
2. 双输出：分别返回血管分割和视杯视盘分割结果
3. 稳定性：使用OpenCV代替PIL，避免内存问题
4. 模块化：清晰的函数分工和错误处理
"""

import sys
import os
import gc
import traceback
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
import torch
import base64
import io
from PIL import Image

# 导入模型
from models.vessel_segmentation import VesselUNet
from models.optic_segmentation import OpticUNet

# 导入新训练的轻量血管分割模型
try:
    from training.train_drive_vessel import LightVesselUNet
    LIGHT_VESSEL_AVAILABLE = True
    print("[MODEL-IMPORT] 成功导入LightVesselUNet")
except ImportError as e:
    LIGHT_VESSEL_AVAILABLE = False
    print(f"[MODEL-IMPORT] 无法导入LightVesselUNet: {e}")

# 尝试导入增强版视盘识别模型
try:
    from training.train_optic_disk_optimized import EnhancedOpticUNet
    ENHANCED_MODEL_AVAILABLE = True
    print("[MODEL-IMPORT] 成功导入EnhancedOpticUNet")
except ImportError as e:
    ENHANCED_MODEL_AVAILABLE = False
    print(f"[MODEL-IMPORT] 无法导入EnhancedOpticUNet: {e}")

# ==================== 初始化Flask应用 ====================
app = Flask(__name__)
CORS(app)  # 允许跨域请求

# ==================== 全局错误处理器 ====================
@app.errorhandler(Exception)
def handle_exception(e):
    error_traceback = traceback.format_exc()
    print(f"[ERROR] 全局异常处理器捕获错误: {str(e)}")
    print(f"[ERROR] 错误堆栈:\n{error_traceback}")
    
    # 清理内存
    cleanup_memory()
    
    return jsonify({
        'error': f'服务器内部错误: {str(e)}',
        'type': type(e).__name__
    }), 500

# ==================== 辅助函数 ====================
def cleanup_memory():
    """清理GPU和系统内存"""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print("[MEMORY] 内存清理完成")
    except Exception as mem_err:
        print(f"[MEMORY] 内存清理时发生错误: {mem_err}")

def safe_image_resize(image, target_size=(512, 512)):
    """安全的图像调整大小函数 - 使用PIL避免OpenCV崩溃"""
    try:
        print(f"[RESIZE] 输入图像形状: {image.shape}, 类型: {image.dtype}, 范围: [{image.min()}, {image.max()}]")
        
        # 使用PIL进行图像调整大小（更稳定）
        from PIL import Image as PILImage
        
        # 将numpy数组转换为PIL图像
        if image.dtype == np.uint16:
            print("[RESIZE] 检测到16位图像，转换为8位")
            if image.max() > 0:
                # 缩放16位图像到8位范围
                image = (image.astype(np.float32) / image.max() * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        elif image.dtype not in [np.uint8]:
            print(f"[RESIZE] 转换数据类型: {image.dtype} -> uint8")
            # 将图像数据缩放到0-255范围
            if image.max() > image.min():
                image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        # 根据图像维度处理
        if len(image.shape) == 2:
            # 灰度图像
            pil_img = PILImage.fromarray(image, mode='L')
        elif len(image.shape) == 3:
            if image.shape[2] == 3:
                # RGB图像
                pil_img = PILImage.fromarray(image, mode='RGB')
            elif image.shape[2] == 4:
                # RGBA图像
                pil_img = PILImage.fromarray(image, mode='RGBA')
                pil_img = pil_img.convert('RGB')  # 转换为RGB
            elif image.shape[2] == 1:
                # 单通道3D图像
                pil_img = PILImage.fromarray(image[:, :, 0], mode='L')
            else:
                raise ValueError(f"不支持的通道数: {image.shape[2]}")
        else:
            raise ValueError(f"不支持的图像维度: {image.shape}")
        
        # 调整大小
        pil_img_resized = pil_img.resize(target_size, PILImage.Resampling.LANCZOS)
        
        # 转换回numpy数组
        resized = np.array(pil_img_resized)
        
        print(f"[RESIZE] 输出图像形状: {resized.shape}, 类型: {resized.dtype}")
        return resized
    except Exception as e:
        print(f"[RESIZE] 图像调整大小失败: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

def ensure_3_channels(image):
    """确保图像为3通道"""
    if len(image.shape) == 2:
        # 灰度图像 -> 3通道
        return np.stack([image, image, image], axis=2)
    elif len(image.shape) == 3:
        if image.shape[2] == 1:
            # 单通道3D图像 -> 3通道
            return np.repeat(image, 3, axis=2)
        elif image.shape[2] == 4:
            # RGBA图像 -> RGB
            return image[:, :, :3]
        elif image.shape[2] == 3:
            # 已经是RGB
            return image
        else:
            # 其他通道数，取前3个通道
            return image[:, :, :3]
    else:
        raise ValueError(f"不支持的图像维度: {image.shape}")

def normalize_image(image):
    """图像归一化到[0, 1]范围"""
    print(f"[NORMALIZE] 归一化前 - 类型: {image.dtype}, 范围: [{image.min():.3f}, {image.max():.3f}]")
    
    if image.dtype == np.uint16:
        # 16位图像 -> [0, 1]
        normalized = image.astype(np.float32) / 65535.0
    elif image.dtype == np.uint8:
        # 8位图像 -> [0, 1]
        normalized = image.astype(np.float32) / 255.0
    elif image.dtype == np.float32 or image.dtype == np.float64:
        # 已经是浮点类型
        normalized = image.astype(np.float32)
        # 确保在[0, 1]范围内
        if normalized.max() > 1.0 or normalized.min() < 0.0:
            img_min = normalized.min()
            img_max = normalized.max()
            if img_max > img_min:
                normalized = (normalized - img_min) / (img_max - img_min)
    else:
        # 其他类型转换为float32
        normalized = image.astype(np.float32)
        if normalized.max() > 1.0:
            normalized = normalized / 255.0
    
    print(f"[NORMALIZE] 归一化后 - 范围: [{normalized.min():.3f}, {normalized.max():.3f}]")
    return normalized

def encode_image_to_base64(image, format='PNG'):
    """将任意格式图像编码为base64字符串"""
    try:
        image_uint8 = _to_uint8_rgb(image)
        if len(image_uint8.shape) == 2:
            img = Image.fromarray(image_uint8, mode='L')
        else:
            img = Image.fromarray(image_uint8, mode='RGB')
        buffer = io.BytesIO()
        img.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    except Exception as e:
        raise Exception(f'编码图像失败: {str(e)}')

def create_pseudo_color_vessel(vessel_mask, vessel_color=(0, 0, 0), bg_color=(255, 255, 255)):
    """创建血管伪彩色掩码：血管黑色，背景白色"""
    try:
        if vessel_mask.dtype != np.uint8:
            mask_u8 = (vessel_mask * 255).clip(0, 255).astype(np.uint8)
        else:
            mask_u8 = vessel_mask
        h, w = mask_u8.shape
        color = np.zeros((h, w, 3), dtype=np.uint8)
        color[:, :, 0] = bg_color[0]
        color[:, :, 1] = bg_color[1]
        color[:, :, 2] = bg_color[2]
        fg = mask_u8 > 0
        if np.any(fg):
            color[fg, 0] = vessel_color[0]
            color[fg, 1] = vessel_color[1]
            color[fg, 2] = vessel_color[2]
        return color
    except Exception:
        h, w = vessel_mask.shape[:2]
        return np.zeros((h, w, 3), dtype=np.uint8)

def _to_uint8_rgb(image):
    """将任意格式图像转换为 uint8 RGB (H×W×3)"""
    image = np.asarray(image)
    if image.dtype == np.float32 or image.dtype == np.float64:
        if image.max() <= 1.01:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    elif image.dtype == np.uint16:
        image = (image.astype(np.float32) / 65535.0 * 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = image.astype(np.uint8)
    if len(image.shape) == 2:
        image = np.stack([image, image, image], axis=2)
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.shape[2] == 1:
        image = image[:, :, :3]
    return np.ascontiguousarray(image)

def create_vessel_overlay(original_image, vessel_mask, color=(0, 255, 0), alpha=0.45):
    """将血管掩码半透明叠加到原图上"""
    try:
        base = _to_uint8_rgb(original_image).astype(np.float32)
        mask = np.asarray(vessel_mask)
        if mask.dtype == np.float32 or mask.dtype == np.float64:
            fg = (mask > 0.5)
        else:
            fg = (mask > 0)
        if mask.shape[:2] != base.shape[:2]:
            import cv2
            mask_resized = cv2.resize(mask.astype(np.uint8), (base.shape[1], base.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)
            fg = (mask_resized > 0)
        overlay = base.copy()
        if np.any(fg):
            c = np.array(color, dtype=np.float32)
            overlay[fg] = (1 - alpha) * base[fg] + alpha * c
        return np.clip(overlay, 0, 255).astype(np.uint8)
    except Exception as e:
        print(f"[OVERLAY-VESSEL] 叠加失败: {e}")
        return _to_uint8_rgb(original_image)

def create_optic_overlay(original_image, optic_mask, disc_color=(255, 0, 0),
                          cup_color=(0, 255, 0), alpha=0.45):
    """将视盘/视杯掩码叠加到原图上（视盘=红色，视杯=绿色）"""
    try:
        base = _to_uint8_rgb(original_image).astype(np.float32)
        mask = np.asarray(optic_mask)
        if mask.shape[:2] != base.shape[:2]:
            import cv2
            mask = cv2.resize(mask.astype(np.int32), (base.shape[1], base.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
        disc_fg = (mask == 1)
        cup_fg = (mask == 2)
        overlay = base.copy()
        dc, cc = np.array(disc_color, dtype=np.float32), np.array(cup_color, dtype=np.float32)
        if np.any(disc_fg):
            overlay[disc_fg] = (1 - alpha) * base[disc_fg] + alpha * dc
        if np.any(cup_fg):
            overlay[cup_fg] = (1 - alpha) * base[cup_fg] + alpha * cc
        return np.clip(overlay, 0, 255).astype(np.uint8)
    except Exception as e:
        print(f"[OVERLAY-OPTIC] 叠加失败: {e}")
        return _to_uint8_rgb(original_image)

def encode_mask_to_base64(mask, format='PNG'):
    """将分割掩码编码为base64字符串"""
    try:
        if mask.dtype == np.float32 or mask.dtype == np.float64:
            mask_uint8 = (mask * 255).clip(0, 255).astype(np.uint8)
        elif mask.dtype != np.uint8:
            mask_uint8 = mask.astype(np.uint8)
        else:
            mask_uint8 = mask
        if len(mask_uint8.shape) == 2:
            img = Image.fromarray(mask_uint8, mode='L')
        else:
            img = Image.fromarray(mask_uint8, mode='RGB')
        buffer = io.BytesIO()
        img.save(buffer, format=format)
        encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return encoded
    except Exception as e:
        raise Exception(f'编码分割结果失败: {str(e)}')

def create_layered_color_mask(disc_mask, cup_mask, disc_color=(255, 0, 0), cup_color=(0, 255, 0), background_color=(255, 255, 255)):
    """创建分层颜色掩码：视盘为红色，视杯为绿色，背景为白色"""
    try:
        # 确保掩码是二值掩码
        if disc_mask.dtype != np.uint8:
            disc_mask_uint8 = (disc_mask * 255).clip(0, 255).astype(np.uint8)
        else:
            disc_mask_uint8 = disc_mask
        
        if cup_mask.dtype != np.uint8:
            cup_mask_uint8 = (cup_mask * 255).clip(0, 255).astype(np.uint8)
        else:
            cup_mask_uint8 = cup_mask
        
        # 创建彩色图像
        height, width = disc_mask_uint8.shape
        color_mask = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 设置背景颜色
        color_mask[:, :, 0] = background_color[0]
        color_mask[:, :, 1] = background_color[1]
        color_mask[:, :, 2] = background_color[2]
        
        # 添加视盘（红色）
        disc_pixels = disc_mask_uint8 > 0
        if np.any(disc_pixels):
            color_mask[disc_pixels, 0] = disc_color[0]  # R通道
            color_mask[disc_pixels, 1] = disc_color[1]  # G通道
            color_mask[disc_pixels, 2] = disc_color[2]  # B通道
        
        # 添加视杯（绿色）
        cup_pixels = cup_mask_uint8 > 0
        if np.any(cup_pixels):
            # 如果像素同时属于视盘和视杯，使用视杯颜色（覆盖）
            color_mask[cup_pixels, 0] = cup_color[0]  # R通道
            color_mask[cup_pixels, 1] = cup_color[1]  # G通道
            color_mask[cup_pixels, 2] = cup_color[2]  # B通道
        
        print(f"[COLOR-MASK] 创建分层颜色掩码 - 视盘像素: {np.sum(disc_pixels)}, 视杯像素: {np.sum(cup_pixels)}")
        return color_mask
    except Exception as e:
        print(f"[COLOR-MASK] 创建分层颜色掩码失败: {str(e)}")
        import traceback
        traceback.print_exc()
        # 返回黑色图像作为后备
        height, width = disc_mask.shape
        return np.zeros((height, width, 3), dtype=np.uint8)

def create_disc_color_mask(disc_mask, disc_color=(255, 0, 0), background_color=(0, 0, 0)):
    """创建视盘彩色掩码：视盘为红色，背景为黑色"""
    try:
        # 确保掩码是二值掩码
        if disc_mask.dtype != np.uint8:
            disc_mask_uint8 = (disc_mask * 255).clip(0, 255).astype(np.uint8)
        else:
            disc_mask_uint8 = disc_mask
        
        # 创建彩色图像
        height, width = disc_mask_uint8.shape
        color_mask = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 设置背景颜色
        color_mask[:, :, 0] = background_color[0]
        color_mask[:, :, 1] = background_color[1]
        color_mask[:, :, 2] = background_color[2]
        
        # 添加视盘（红色）
        disc_pixels = disc_mask_uint8 > 0
        if np.any(disc_pixels):
            color_mask[disc_pixels, 0] = disc_color[0]  # R通道
            color_mask[disc_pixels, 1] = disc_color[1]  # G通道
            color_mask[disc_pixels, 2] = disc_color[2]  # B通道
        
        print(f"[COLOR-MASK] 创建视盘彩色掩码 - 视盘像素: {np.sum(disc_pixels)}")
        return color_mask
    except Exception as e:
        print(f"[COLOR-MASK] 创建视盘彩色掩码失败: {str(e)}")
        import traceback
        traceback.print_exc()
        # 返回黑色图像作为后备
        height, width = disc_mask.shape
        return np.zeros((height, width, 3), dtype=np.uint8)

def create_cup_color_mask(cup_mask, cup_color=(0, 255, 0), background_color=(0, 0, 0)):
    """创建视杯彩色掩码：视杯为绿色，背景为黑色"""
    try:
        # 确保掩码是二值掩码
        if cup_mask.dtype != np.uint8:
            cup_mask_uint8 = (cup_mask * 255).clip(0, 255).astype(np.uint8)
        else:
            cup_mask_uint8 = cup_mask
        
        # 创建彩色图像
        height, width = cup_mask_uint8.shape
        color_mask = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 设置背景颜色
        color_mask[:, :, 0] = background_color[0]
        color_mask[:, :, 1] = background_color[1]
        color_mask[:, :, 2] = background_color[2]
        
        # 添加视杯（绿色）
        cup_pixels = cup_mask_uint8 > 0
        if np.any(cup_pixels):
            color_mask[cup_pixels, 0] = cup_color[0]  # R通道
            color_mask[cup_pixels, 1] = cup_color[1]  # G通道
            color_mask[cup_pixels, 2] = cup_color[2]  # B通道
        
        print(f"[COLOR-MASK] 创建视杯彩色掩码 - 视杯像素: {np.sum(cup_pixels)}")
        return color_mask
    except Exception as e:
        print(f"[COLOR-MASK] 创建视杯彩色掩码失败: {str(e)}")
        import traceback
        traceback.print_exc()
        # 返回黑色图像作为后备
        height, width = cup_mask.shape
        return np.zeros((height, width, 3), dtype=np.uint8)

# ==================== CLAHE预处理 ====================
def _apply_clahe(image, clip_limit=2.0, grid_size=(8, 8)):
    """对图像应用CLAHE（对比度受限自适应直方图均衡化）"""
    try:
        if len(image.shape) == 2:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
            return clahe.apply(image)
        else:
            result = np.zeros_like(image, dtype=np.float32)
            for c in range(image.shape[2]):
                channel = image[:, :, c]
                if channel.dtype != np.uint8:
                    channel_uint8 = (channel * 255).clip(0, 255).astype(np.uint8)
                else:
                    channel_uint8 = channel
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
                enhanced = clahe.apply(channel_uint8)
                result[:, :, c] = enhanced.astype(np.float32) / 255.0
            print(f"[CLAHE] 应用CLAHE增强完成 - clip_limit={clip_limit}, grid={grid_size}")
            return result
    except Exception as e:
        print(f"[CLAHE] CLAHE增强失败: {e}，返回原始图像")
        return image

# ==================== TTA推理 ====================
def predict_with_tta(model, input_tensor, model_type='vessel'):
    """测试时增强 - 多方向翻转平均推理"""
    try:
        with torch.no_grad():
            pred_original = model(input_tensor)

            input_h = torch.flip(input_tensor, dims=[2])
            pred_h = model(input_h)
            pred_h = torch.flip(pred_h, dims=[2])

            input_w = torch.flip(input_tensor, dims=[3])
            pred_w = model(input_w)
            pred_w = torch.flip(pred_w, dims=[3])

            pred = (pred_original + pred_h + pred_w) / 3.0
            print(f"[TTA] {model_type} TTA推理完成 - 原始+水平翻转+垂直翻转平均")
            return pred
    except Exception as e:
        print(f"[TTA] {model_type} TTA推理失败: {e}，使用原始推理")
        with torch.no_grad():
            return model(input_tensor)

# ==================== 模型预处理函数 ====================
def preprocess_for_vessel_segmentation(image):
    """血管分割模型预处理 (LightVesselUNet: 320×320 RGB 3通道)"""
    print("[VESSEL-PREPROCESS] 开始血管分割预处理")
    print(f"[VESSEL-PREPROCESS] 输入图像形状: {image.shape}, 类型: {image.dtype}")
    
    try:
        # 1. 调整大小 (与训练一致: 320×320)
        resized = safe_image_resize(image, (320, 320))
        print(f"[VESSEL-PREPROCESS] 调整大小后形状: {resized.shape}, 类型: {resized.dtype}")
        
        # 2. 确保3通道RGB (训练使用RGB，不转灰度)
        rgb_image = ensure_3_channels(resized)
        print(f"[VESSEL-PREPROCESS] 3通道RGB图像形状: {rgb_image.shape}")
        
        # 3. 归一化到 [0, 1]
        normalized = normalize_image(rgb_image)
        
        # 4. 转换为PyTorch张量
        tensor = torch.from_numpy(np.ascontiguousarray(normalized)).permute(2, 0, 1).float().unsqueeze(0)
        print(f"[VESSEL-PREPROCESS] 输出张量形状: {tensor.shape}")
        
        return tensor
        
    except Exception as e:
        print(f"[VESSEL-PREPROCESS] 预处理失败: {str(e)}")
        default_tensor = torch.zeros(1, 3, 320, 320).float()
        print(f"[VESSEL-PREPROCESS] 返回默认张量: {default_tensor.shape}")
        return default_tensor

def preprocess_for_optic_segmentation(image):
    """视杯视盘分割模型预处理"""
    print("[OPTIC-PREPROCESS] 开始视杯视盘分割预处理")
    print(f"[OPTIC-PREPROCESS] 输入图像形状: {image.shape}, 类型: {image.dtype}")
    
    try:
        # 1. 调整大小
        resized = safe_image_resize(image, (512, 512))
        print(f"[OPTIC-PREPROCESS] 调整大小后形状: {resized.shape}, 类型: {resized.dtype}")
        
        # 2. 确保3通道（视杯视盘模型期望RGB输入）
        rgb_image = ensure_3_channels(resized)
        print(f"[OPTIC-PREPROCESS] 3通道图像形状: {rgb_image.shape}, 类型: {rgb_image.dtype}")
        
        # 3. 归一化
        normalized = normalize_image(rgb_image)
        
        # 4. 转换为PyTorch张量
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float().unsqueeze(0)
        print(f"[OPTIC-PREPROCESS] 输出张量形状: {tensor.shape}")
        
        return tensor
        
    except Exception as e:
        print(f"[OPTIC-PREPROCESS] 预处理失败: {str(e)}")
        # 返回安全的默认张量
        default_tensor = torch.zeros(1, 3, 512, 512).float()
        print(f"[OPTIC-PREPROCESS] 返回默认张量: {default_tensor.shape}")
        return default_tensor

# ==================== 模型加载 ====================
def load_segmentation_models():
    """加载分割模型"""
    print("[MODEL] 开始加载分割模型")
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    models_dir = os.path.join(project_root, 'models', 'saved')
    
    print(f"[MODEL] 项目根目录: {project_root}")
    print(f"[MODEL] 模型目录: {models_dir}")
    
    # 血管分割模型文件 - 新训练的LightVesselUNet (DRIVE best)
    vessel_model_paths = [
        os.path.join(models_dir, 'vessel_drive_best.pth'),
        os.path.join(models_dir, 'vessel_optimized_final.pth'),
    ]
    
    # 视杯视盘分割模型文件 - 优先使用 kfold 最终模型
    optic_model_paths = [
        os.path.join(models_dir, 'disk_optimized', 'optic_disk_optimized_kfold_final.pth'),
        os.path.join(models_dir, 'disk_optimized', 'optic_disk_optimized_best.pth'),
        os.path.join(models_dir, 'optic_optimized_final.pth'),
        os.path.join(models_dir, 'optic_optimized_best.pth'),
    ]
    
    # 加载血管分割模型
    vessel_loaded = False
    vessel_model = None
    
    for model_path in vessel_model_paths:
        try:
            print(f"[MODEL] 尝试加载血管模型: {model_path}")
            
            # 根据模型路径选择模型架构
            if 'vessel_drive_best' in model_path and LIGHT_VESSEL_AVAILABLE:
                print(f"[MODEL] 检测到新训练模型，使用LightVesselUNet架构 (dropout=0.3)")
                vessel_model = LightVesselUNet(in_channels=3, out_channels=1, dropout_rate=0.3)
            else:
                print(f"[MODEL] 使用标准VesselUNet架构")
                vessel_model = VesselUNet()
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
            
            # 检查检查点是否为字典，是否包含model_state_dict
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    print(f"[MODEL] 检查点包含'model_state_dict'键，使用它")
                    checkpoint = checkpoint['model_state_dict']
                elif 'best_model_state_dict' in checkpoint:
                    print(f"[MODEL] 检查点包含'best_model_state_dict'键，使用它")
                    checkpoint = checkpoint['best_model_state_dict']
            
            vessel_model.load_state_dict(checkpoint, strict=False)
            vessel_model.eval()
            vessel_loaded = True
            print(f"[MODEL] 成功加载血管模型: {model_path}")
            break
        except Exception as e:
            print(f"[MODEL] 加载血管模型失败 {model_path}: {e}")
            print(f"[MODEL] 尝试兼容性加载...")
            # 尝试使用strict=False加载（备用，此时checkpoint可能已改变）
            try:
                if vessel_model is None:
                    vessel_model = VesselUNet()
                vessel_model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'), weights_only=False), strict=False)
                vessel_model.eval()
                vessel_loaded = True
                print(f"[MODEL] 兼容性加载成功: {model_path}")
                break
            except Exception as e2:
                print(f"[MODEL] 兼容性加载也失败: {e2}")
                continue
    
    if not vessel_loaded:
        print("[MODEL] 警告: 使用随机初始化的血管模型")
        if LIGHT_VESSEL_AVAILABLE:
            vessel_model = LightVesselUNet(in_channels=3, out_channels=1, dropout_rate=0.3)
        else:
            vessel_model = VesselUNet()
    
    # 加载视杯视盘分割模型
    optic_loaded = False
    optic_model = None
    
    for model_path in optic_model_paths:
        try:
            print(f"[MODEL] 尝试加载视杯视盘模型: {model_path}")
            
            # 根据模型路径选择模型架构
            if 'disk_optimized' in model_path and ENHANCED_MODEL_AVAILABLE:
                print(f"[MODEL] 检测到视盘优化模型，使用EnhancedOpticUNet架构")
                optic_model = EnhancedOpticUNet(in_channels=3, out_channels=3, dropout_rate=0.0)
            else:
                print(f"[MODEL] 使用标准OpticUNet架构")
                optic_model = OpticUNet()
            
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
            
            # 检查检查点是否为字典，是否包含model_state_dict
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    print(f"[MODEL] 检查点包含'model_state_dict'键，使用它")
                    checkpoint = checkpoint['model_state_dict']
                elif 'best_model_state_dict' in checkpoint:
                    print(f"[MODEL] 检查点包含'best_model_state_dict'键，使用它")
                    checkpoint = checkpoint['best_model_state_dict']
            
            optic_model.load_state_dict(checkpoint, strict=False)
            optic_model.eval()
            optic_loaded = True
            print(f"[MODEL] 成功加载视杯视盘模型: {model_path}")
            break
        except Exception as e:
            print(f"[MODEL] 加载视杯视盘模型失败 {model_path}: {e}")
            print(f"[MODEL] 尝试兼容性加载...")
            # 尝试使用strict=False加载（重新从磁盘加载）
            try:
                optic_checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
                if isinstance(optic_checkpoint, dict):
                    if 'model_state_dict' in optic_checkpoint:
                        optic_checkpoint = optic_checkpoint['model_state_dict']
                    elif 'best_model_state_dict' in optic_checkpoint:
                        optic_checkpoint = optic_checkpoint['best_model_state_dict']
                optic_model.load_state_dict(optic_checkpoint, strict=False)
                optic_model.eval()
                optic_loaded = True
                print(f"[MODEL] 兼容性加载成功: {model_path}")
                break
            except Exception as e2:
                print(f"[MODEL] 兼容性加载也失败: {e2}")
                continue
    
    if not optic_loaded:
        print("[MODEL] 警告: 使用随机初始化的视杯视盘模型")
        optic_model = OpticUNet()
    
    print("[MODEL] 模型加载完成")
    return vessel_model, optic_model

# ==================== 后处理函数 ====================
def postprocess_segmentation_result(output_tensor, original_shape, model_type='vessel'):
    """后处理分割结果"""
    try:
        # 移除批次维度并转换为numpy
        output_np = output_tensor.squeeze(0).detach().numpy()
        print(f"[POSTPROCESS] {model_type} 后处理输入形状: {output_np.shape}")
        print(f"[POSTPROCESS] {model_type} 后处理输入值范围: [{output_np.min():.6f}, {output_np.max():.6f}]")
        
        # 血管分割：单通道输出 (LightVesselUNet 原始logits)
        if output_np.shape[0] == 1:
            print(f"[POSTPROCESS] 处理血管分割输出")
            raw_logits = output_np[0]
            print(f"[POSTPROCESS] 血管分割原始logits - min: {raw_logits.min():.4f}, max: {raw_logits.max():.4f}, mean: {raw_logits.mean():.4f}")
            
            # sigmoid转换为概率
            probs = 1.0 / (1.0 + np.exp(-raw_logits))
            print(f"[POSTPROCESS] sigmoid后概率 - min: {probs.min():.4f}, max: {probs.max():.4f}, mean: {probs.mean():.4f}")
            
            # 尝试Otsu自适应阈值
            try:
                from skimage.filters import threshold_otsu
                otsu_thresh = threshold_otsu(probs)
                binary_mask = (probs > otsu_thresh).astype(np.float32)
                print(f"[POSTPROCESS] Otsu阈值: {otsu_thresh:.4f}")
            except Exception:
                # fallback: 固定阈值 0.5
                binary_mask = (probs > 0.5).astype(np.float32)
                print(f"[POSTPROCESS] 使用固定阈值 0.5 (skimage不可用)")
            
            print(f"[POSTPROCESS] 血管分割二值化后 - 前景占比: {binary_mask.mean():.4f}")
            
            mask = binary_mask
            
        # 视杯视盘分割：3通道输出（背景、视盘、视杯）
        elif output_np.shape[0] == 3:
            print(f"[POSTPROCESS] 处理视杯视盘分割输出")
            print(f"[POSTPROCESS] 视杯视盘分割输出统计:")
            for i in range(3):
                channel = output_np[i]
                print(f"[POSTPROCESS]   通道{i}: 最小值: {channel.min():.6f}, 最大值: {channel.max():.6f}, 平均值: {channel.mean():.6f}")
            
            # 应用softmax将logits转换为概率
            # 为了数值稳定性，减去最大值
            output_np_stable = output_np - np.max(output_np, axis=0, keepdims=True)
            exp_output = np.exp(output_np_stable)
            probabilities = exp_output / np.sum(exp_output, axis=0, keepdims=True)
            
            print(f"[POSTPROCESS] softmax后概率统计:")
            for i in range(3):
                prob_channel = probabilities[i]
                print(f"[POSTPROCESS]   通道{i}: 最小值: {prob_channel.min():.6f}, 最大值: {prob_channel.max():.6f}, 平均值: {prob_channel.mean():.6f}")
            
            # 尝试多种策略来获得更好的分割结果
            print(f"[POSTPROCESS] 尝试多种分割策略...")
            
            # 策略1：标准argmax（原始方法）
            mask_argmax = np.argmax(probabilities, axis=0).astype(np.uint8)
            argmax_counts = np.bincount(mask_argmax.flatten(), minlength=3)
            print(f"[POSTPROCESS] 策略1(argmax): 类别分布 {argmax_counts.tolist()}")
            
            # 策略2：忽略背景，只在视盘和视杯之间选择
            disc_cup_probs = probabilities[1:]  # 只取通道1和2
            mask_disc_cup = np.argmax(disc_cup_probs, axis=0).astype(np.uint8)
            mask_disc_cup = mask_disc_cup + 1  # 转换回1和2（视盘和视杯）
            
            # 设置阈值：只有视盘或视杯概率超过0.3才视为有效
            threshold = 0.3
            disc_prob = probabilities[1]
            cup_prob = probabilities[2]
            
            mask_threshold = np.zeros_like(mask_argmax, dtype=np.uint8)
            mask_threshold[disc_prob > threshold] = 1  # 视盘
            mask_threshold[cup_prob > threshold] = 2   # 视杯
            # 如果像素同时满足视盘和视杯条件，选择概率更高的那个
            conflict_mask = (disc_prob > threshold) & (cup_prob > threshold)
            mask_threshold[conflict_mask] = np.argmax(probabilities[1:, conflict_mask], axis=0) + 1
            
            threshold_counts = np.bincount(mask_threshold.flatten(), minlength=3)
            print(f"[POSTPROCESS] 策略2(阈值{threshold}): 类别分布 {threshold_counts.tolist()}")
            
            # 策略3：温度缩放(T=2)使概率分布更均匀
            temperature = 2.0
            scaled_output = output_np / temperature
            scaled_stable = scaled_output - np.max(scaled_output, axis=0, keepdims=True)
            exp_scaled = np.exp(scaled_stable)
            scaled_probs = exp_scaled / np.sum(exp_scaled, axis=0, keepdims=True)
            mask_temperature = np.argmax(scaled_probs, axis=0).astype(np.uint8)
            temp_counts = np.bincount(mask_temperature.flatten(), minlength=3)
            print(f"[POSTPROCESS] 策略3(温度T={temperature}): 类别分布 {temp_counts.tolist()}")
            
            # 策略4：相对阈值 - 选择视盘和视杯中概率较高的，但要求其概率至少是背景概率的0.2%
            relative_threshold = 0.002  # 背景概率的0.2%
            bg_prob = probabilities[0]
            disc_cup_max = np.max(probabilities[1:], axis=0)
            disc_cup_class = np.argmax(probabilities[1:], axis=0) + 1  # 1或2
            
            mask_relative = np.zeros_like(mask_argmax, dtype=np.uint8)
            # 只有当视盘/视杯概率相对足够高时才保留
            valid_mask = disc_cup_max > (bg_prob * relative_threshold)
            mask_relative[valid_mask] = disc_cup_class[valid_mask]
            relative_counts = np.bincount(mask_relative.flatten(), minlength=3)
            print(f"[POSTPROCESS] 策略4(相对阈值{relative_threshold}): 类别分布 {relative_counts.tolist()}")
            
            # 主要策略：使用argmax然后进行形态学后处理
            mask_final = mask_argmax.copy()
            # 对视盘（类别1）和视杯（类别2）分别进行形态学处理
            for class_id in [1, 2]:
                class_mask = (mask_final == class_id).astype(np.uint8)
                if np.sum(class_mask) > 0:
                    # 开运算去除小噪声
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    class_mask_clean = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, kernel)
                    # 闭运算填充小孔洞
                    class_mask_clean = cv2.morphologyEx(class_mask_clean, cv2.MORPH_CLOSE, kernel)
                    # 只保留最大的连通区域（假设视盘和视杯都是单个区域）
                    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(class_mask_clean, connectivity=8)
                    if num_labels > 1:
                        # 找到面积最大的区域（跳过背景标签0）
                        areas = stats[1:, cv2.CC_STAT_AREA]
                        if len(areas) > 0:
                            max_area_idx = np.argmax(areas) + 1
                            # 只保留最大区域
                            class_mask_final = (labels == max_area_idx).astype(np.uint8)
                            mask_final[mask_final == class_id] = 0  # 清除原类别
                            mask_final[class_mask_final == 1] = class_id
            
            # 如果形态学处理后没有前景像素，则使用argmax策略
            if np.sum(mask_final > 0) == 0:
                print(f"[POSTPROCESS] 形态学处理后无前景像素，使用原始argmax策略")
                mask_final = mask_argmax
            
            final_counts = np.bincount(mask_final.flatten(), minlength=3)
            print(f"[POSTPROCESS] 最终策略(形态学优化): 类别分布 {final_counts.tolist()}")
            
            mask = mask_final
        else:
            raise ValueError(f"不支持的输出通道数: {output_np.shape[0]}")
        
        # 调整大小到原始图像尺寸
        resized_mask = cv2.resize(mask, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_NEAREST)
        print(f"[POSTPROCESS] {model_type} 后处理输出形状: {resized_mask.shape}")
        print(f"[POSTPROCESS] {model_type} 后处理输出值范围: [{resized_mask.min()}, {resized_mask.max()}]")
        
        unique_vals = np.unique(resized_mask)
        print(f"[POSTPROCESS] {model_type} 后处理输出唯一值: {unique_vals}")
        
        # 统计每个类别的像素数量
        for val in unique_vals:
            count = np.sum(resized_mask == val)
            print(f"[POSTPROCESS]   值{val}: {count}像素 ({100*count/resized_mask.size:.1f}%)")
        
        return resized_mask
    except Exception as e:
        print(f"[POSTPROCESS] {model_type} 后处理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        # 返回与原始图像相同大小的零掩码
        return np.zeros(original_shape[:2], dtype=np.float32)

# ==================== 全局模型实例 ====================
print("[INIT] 初始化多目标分割系统...")
VESSEL_MODEL, OPTIC_MODEL = load_segmentation_models()
print("[INIT] 系统初始化完成")

# ==================== API路由 ====================
@app.route('/')
def index():
    """提供前端页面"""
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    """静态文件服务"""
    return send_from_directory('.', path)

@app.route('/api/health')
def health_check():
    """健康检查API"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': True,
        'system': '眼底图像多目标分割系统',
        'version': '3.0',
        'features': ['血管分割 (LightVesselUNet)', '视杯视盘分割 (EnhancedOpticUNet)', '双输出'],
        'models': {
            'vessel': 'vessel_drive_best.pth (LightVesselUNet, 320×320)',
            'optic': 'optic_disk_optimized_kfold_final.pth (EnhancedOpticUNet)'
        }
    })

def read_image_safe(file):
    """安全读取图像文件，特别处理TIFF格式"""
    print(f"[IMAGE-READ] 开始读取图像: {file.filename}")
    
    # 确保Image模块可用
    from PIL import Image
    
    try:
        # 获取文件扩展名
        filename = file.filename.lower()
        
        # 如果是TIFF格式，使用专门的读取方法
        if filename.endswith(('.tif', '.tiff')):
            print("[IMAGE-READ] 检测到TIFF格式，使用专门处理方法")
            
            # 方法1: 尝试使用tifffile库（如果可用）
            try:
                import tifffile
                print("[IMAGE-READ] 使用tifffile库读取TIFF...")
                file.seek(0)  # 重置文件指针
                image = tifffile.imread(file)
                print(f"[IMAGE-READ] tifffile成功 - 形状: {image.shape}, 类型: {image.dtype}")
                return image
            except ImportError:
                print("[IMAGE-READ] tifffile库不可用，尝试其他方法")
            except Exception as e:
                print(f"[IMAGE-READ] tifffile读取失败: {str(e)}")
            
            # 方法2: 使用PIL的专门TIFF处理
            try:
                from PIL import Image, TiffImagePlugin
                file.seek(0)
                
                # 直接读取TIFF
                img_pil = Image.open(file)
                print(f"[IMAGE-READ] PIL TIFF信息 - 模式: {img_pil.mode}, 尺寸: {img_pil.size}, 格式: {img_pil.format}")
                
                # 处理16位图像
                if img_pil.mode == 'I;16':
                    print("[IMAGE-READ] 检测到16位TIFF图像")
                    # 转换为numpy数组
                    img_array = np.array(img_pil, dtype=np.uint16)
                    # 转换为8位以便处理
                    if img_array.max() > 0:
                        img_array = (img_array.astype(np.float32) / img_array.max() * 255).astype(np.uint8)
                    else:
                        img_array = img_array.astype(np.uint8)
                    
                    # 确保3通道
                    if len(img_array.shape) == 2:
                        img_array = np.stack([img_array, img_array, img_array], axis=2)
                    
                    print(f"[IMAGE-READ] 16位TIFF处理完成 - 形状: {img_array.shape}, 类型: {img_array.dtype}")
                    return img_array
                
                # 其他TIFF模式
                print(f"[IMAGE-READ] 处理TIFF模式: {img_pil.mode}")
                
                # 转换为RGB格式以确保兼容性
                if img_pil.mode != 'RGB':
                    print(f"[IMAGE-READ] 转换TIFF模式: {img_pil.mode} -> RGB")
                    img_pil = img_pil.convert('RGB')
                
                # 尝试多种方法读取TIFF
                print("[IMAGE-READ] 尝试方法1: 使用tobytes()")
                try:
                    # 方法1: 使用tobytes()
                    img_bytes = img_pil.tobytes()
                    channels = 3  # 因为是RGB模式
                    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
                    img_array = img_array.reshape((img_pil.size[1], img_pil.size[0], channels))
                    print("[IMAGE-READ] tobytes()方法成功")
                except Exception as e1:
                    print(f"[IMAGE-READ] tobytes()方法失败: {str(e1)}")
                    
                    # 方法2: 尝试getdata()作为备选
                    print("[IMAGE-READ] 尝试方法2: 使用getdata()")
                    try:
                        img_array = np.array(list(img_pil.getdata()), dtype=np.uint8)
                        img_array = img_array.reshape((img_pil.size[1], img_pil.size[0], 3))
                        print("[IMAGE-READ] getdata()方法成功")
                    except Exception as e2:
                        print(f"[IMAGE-READ] getdata()方法失败: {str(e2)}")
                        
                        # 方法3: 尝试保存到内存然后使用OpenCV
                        print("[IMAGE-READ] 尝试方法3: 使用OpenCV从内存读取")
                        try:
                            import io
                            # 将PIL图像保存到内存中的字节流
                            img_byte_arr = io.BytesIO()
                            img_pil.save(img_byte_arr, format='PNG')
                            img_byte_arr = img_byte_arr.getvalue()
                            
                            # 使用OpenCV从字节流读取
                            nparr = np.frombuffer(img_byte_arr, np.uint8)
                            img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                            
                            if img_array is None:
                                raise ValueError("OpenCV无法解码图像")
                            
                            # OpenCV使用BGR，转换为RGB
                            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                            print("[IMAGE-READ] OpenCV方法成功")
                        except Exception as e3:
                            print(f"[IMAGE-READ] OpenCV方法失败: {str(e3)}")
                            raise Exception(f"所有TIFF读取方法都失败: {str(e1)}, {str(e2)}, {str(e3)}")
                
                print(f"[IMAGE-READ] TIFF读取成功 - 形状: {img_array.shape}, 类型: {img_array.dtype}")
                return img_array
                
            except Exception as e:
                print(f"[IMAGE-READ] PIL TIFF读取失败: {str(e)}")
                import traceback
                traceback.print_exc()
        
        # 通用图像读取方法
        print("[IMAGE-READ] 使用通用图像读取方法")
        file.seek(0)
        
        # 方法1: 使用PIL读取
        try:
            img_pil = Image.open(file)
            print(f"[IMAGE-READ] PIL图像信息 - 模式: {img_pil.mode}, 尺寸: {img_pil.size}, 格式: {img_pil.format}")
            
            # 转换为RGB格式
            if img_pil.mode != 'RGB':
                print(f"[IMAGE-READ] 转换模式: {img_pil.mode} -> RGB")
                img_pil = img_pil.convert('RGB')
            
            # 直接获取图像数据，避免np.array()
            print("[IMAGE-READ] 使用getdata()方法获取图像数据")
            img_array = np.array(list(img_pil.getdata()), dtype=np.uint8)
            img_array = img_array.reshape((img_pil.size[1], img_pil.size[0], 3))
            
            print(f"[IMAGE-READ] 通用方法成功 - 形状: {img_array.shape}, 类型: {img_array.dtype}")
            return img_array
            
        except Exception as e:
            print(f"[IMAGE-READ] 通用方法失败: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # 方法2: 使用OpenCV作为后备
            try:
                print("[IMAGE-READ] 尝试使用OpenCV读取")
                file.seek(0)
                file_bytes = file.read()
                
                # 使用OpenCV从字节读取
                nparr = np.frombuffer(file_bytes, np.uint8)
                img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if img_array is None:
                    raise ValueError("OpenCV无法解码图像")
                
                # OpenCV使用BGR，转换为RGB
                img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                print(f"[IMAGE-READ] OpenCV读取成功 - 形状: {img_array.shape}, 类型: {img_array.dtype}")
                return img_array
                
            except Exception as e2:
                print(f"[IMAGE-READ] OpenCV读取失败: {str(e2)}")
                raise Exception(f"所有图像读取方法都失败: {str(e)}, {str(e2)}")
                
    except Exception as e:
        print(f"[IMAGE-READ] 图像读取完全失败: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

@app.route('/api/segment', methods=['POST'])
def segment_image():
    """图像分割API - 返回两个分割结果"""
    print("[API] 收到图像分割请求")
    
    try:
        # 1. 验证请求
        if 'image' not in request.files:
            return jsonify({'error': '没有上传图像文件'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        # 检查文件类型
        allowed_extensions = {'.png', '.jpg', '.jpeg', '.bmp'}
        if not any(file.filename.lower().endswith(ext) for ext in allowed_extensions):
            return jsonify({'error': '不支持的文件格式。请上传PNG、JPG或BMP格式的图像'}), 400
        
        print(f"[API] 处理图像: {file.filename}")
        
        # 2. 读取图像
        try:
            # 使用安全的图像读取函数
            original_image = read_image_safe(file)
            
            # 确保图像是有效的
            if original_image is None:
                return jsonify({'error': '图像读取失败: 返回了空图像'}), 400
            
            print(f"[API] 图像读取成功 - 形状: {original_image.shape}, 类型: {original_image.dtype}, 范围: [{original_image.min()}, {original_image.max()}]")
            
            # 确保图像是3通道RGB
            if len(original_image.shape) == 2:
                print("[API] 灰度图像转换为RGB")
                original_image = np.stack([original_image, original_image, original_image], axis=2)
            elif original_image.shape[2] == 1:
                print("[API] 单通道图像转换为RGB")
                original_image = np.repeat(original_image, 3, axis=2)
            elif original_image.shape[2] == 4:
                print("[API] RGBA图像转换为RGB")
                original_image = original_image[:, :, :3]
            
        except Exception as e:
            print(f"[API] 图像读取失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'无法读取图像: {str(e)}'}), 400
        
        # 3. 预处理图像
        print("[API] 开始预处理...")
        vessel_input = preprocess_for_vessel_segmentation(original_image.copy())
        optic_input = preprocess_for_optic_segmentation(original_image.copy())
        
        print(f"[API] 血管模型输入: {vessel_input.shape}")
        print(f"[API] 视杯视盘模型输入: {optic_input.shape}")
        
        # 4. 执行分割
        print("[API] 开始分割推理...")
        
        # 血管分割（使用TTA增强）
        try:
            vessel_output = predict_with_tta(VESSEL_MODEL, vessel_input, model_type='vessel')
            print(f"[API] 血管分割TTA输出形状: {vessel_output.shape}")
            vessel_mask = postprocess_segmentation_result(vessel_output, original_image.shape, model_type='vessel')
            print(f"[API] 血管分割结果形状: {vessel_mask.shape}")
        except Exception as e:
            print(f"[API] 血管分割失败: {str(e)}")
            traceback.print_exc()
            vessel_mask = np.zeros(original_image.shape[:2], dtype=np.float32)
        
        # 视杯视盘分割（使用TTA增强）
        try:
            optic_output = predict_with_tta(OPTIC_MODEL, optic_input, model_type='optic')
            print(f"[API] 视杯视盘分割TTA输出形状: {optic_output.shape}")
            optic_mask = postprocess_segmentation_result(optic_output, original_image.shape, model_type='optic')
            print(f"[API] 视杯视盘分割结果形状: {optic_mask.shape}")
        except Exception as e:
            print(f"[API] 视杯视盘分割失败: {str(e)}")
            optic_mask = np.zeros(original_image.shape[:2], dtype=np.float32)
        
        # 5. 后处理与伪彩色可视化
        print("[API] 后处理与伪彩色可视化...")
        try:
            # 血管分割可视化：伪彩色 + 叠加原图
            vessel_binary = (vessel_mask > 0.5).astype(np.float32)
            vessel_pseudo = create_pseudo_color_vessel(vessel_binary)
            vessel_pseudo_encoded = encode_image_to_base64(vessel_pseudo)
            print(f"[API] 血管伪彩色完成, shape={vessel_pseudo.shape}")

            vessel_overlay = create_vessel_overlay(original_image, vessel_binary, color=(0, 255, 0), alpha=0.45)
            vessel_overlay_encoded = encode_image_to_base64(vessel_overlay)
            print(f"[API] 血管叠加完成, shape={vessel_overlay.shape}")

            # 视杯视盘分割可视化：伪彩色 + 叠加原图
            if optic_mask.max() > 0:
                disc_mask_sep = (optic_mask == 1).astype(np.float32)
                cup_mask_sep = (optic_mask == 2).astype(np.float32)
                optic_pseudo = create_layered_color_mask(disc_mask_sep, cup_mask_sep)
                optic_pseudo_encoded = encode_image_to_base64(optic_pseudo)
                optic_overlay = create_optic_overlay(original_image, optic_mask,
                                                     disc_color=(255, 0, 0),
                                                     cup_color=(0, 255, 0), alpha=0.45)
                optic_overlay_encoded = encode_image_to_base64(optic_overlay)
            else:
                empty_color = np.zeros((*original_image.shape[:2], 3), dtype=np.uint8)
                optic_pseudo_encoded = encode_image_to_base64(empty_color)
                optic_overlay_encoded = encode_image_to_base64(empty_color)
            print(f"[API] 视盘视杯可视化完成")

        except Exception as e:
            print(f"[API] 可视化编码失败: {str(e)}")
            return jsonify({'error': f'编码分割结果失败: {str(e)}'}), 500

        # 6. 清理内存
        cleanup_memory()

        print("[API] 图像分割成功完成")

        # 7. 返回结果（每个模型仅伪彩色+叠加原图）
        return jsonify({
            'success': True,
            'message': '图像分割成功',
            'vessel': {
                'pseudo_color': vessel_pseudo_encoded,
                'overlay': vessel_overlay_encoded,
            },
            'optic': {
                'pseudo_color': optic_pseudo_encoded,
                'overlay': optic_overlay_encoded,
            }
        })
        
    except Exception as e:
        print(f"[API] 分割API未知错误: {str(e)}")
        traceback.print_exc()
        
        # 清理内存
        cleanup_memory()
        
        return jsonify({
            'error': f'服务器内部错误: {str(e)}',
            'type': type(e).__name__
        }), 500

# ==================== 导出API ====================
@app.route('/api/export', methods=['POST'])
def export_results():
    """导出分割结果API"""
    try:
        data = request.json
        if not data or 'masks' not in data:
            return jsonify({'error': '缺少掩码数据'}), 400
        
        # 这里可以添加导出功能，如保存为文件、生成报告等
        # 目前先返回成功响应
        return jsonify({
            'success': True,
            'message': '导出功能待实现',
            'export_formats': ['PNG', 'CSV', 'NIFTI']
        })
        
    except Exception as e:
        print(f"[API] 导出失败: {str(e)}")
        return jsonify({'error': f'导出失败: {str(e)}'}), 500

# ==================== 主程序 ====================
if __name__ == '__main__':
    print("[MAIN] 启动眼底图像多目标分割系统 v3.0...")
    print("[MAIN] 服务器地址: http://127.0.0.1:5000")
    print("[MAIN] 功能特性:")
    print("[MAIN]   - 血管分割 (LightVesselUNet ~7.8M, 320×320)")
    print("[MAIN]   - 视杯视盘分割 (EnhancedOpticUNet, kfold)")
    print("[MAIN]   - 双输出独立显示")
    print("[MAIN]   - 结果导出功能")
    
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)