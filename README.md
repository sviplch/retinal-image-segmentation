# 眼底图像多目标分割系统

> 🎓 2026 本科毕业设计 | Retinal Image Multi-Target Segmentation Based on Deep Learning

基于 U-Net 深度学习架构，对视网膜眼底图像同时完成**血管分割**和**视盘/视杯分割**，并提供 Flask Web 可视化系统。

---

## ✨ 特性

- 🔬 **双模型并行推理**：LightVesselUNet（血管）+ EnhancedOpticUNet（视盘/视杯）
- 📊 **多维评估**：Dice、IoU、PA、Precision、Recall、F1 六项指标
- 🌐 **Web 可视化**：Flask + 原生前端，伪彩色 + 原图叠加双视图
- ⚡ **轻量高效**：两个模型参数量均约 800 万，支持 CPU 推理
- 🔁 **完整训练流程**：数据增强、余弦退火、早停、TTA 推理增强

---

## 📈 性能

| 任务 | 数据集 | Dice | IoU | Recall |
|------|--------|------|-----|--------|
| 血管分割 | DRIVE (20张) | 0.772 | 0.629 | 0.861 |
| 视盘分割 | REFUGE (100张) | 0.831 | 0.711 | 0.889 |
| 视杯分割 | REFUGE (100张) | 0.807 | 0.677 | 0.748 |

---

## 🚀 快速开始

### 安装依赖

```bash
pip install torch torchvision flask flask-cors opencv-python pillow numpy tqdm matplotlib scikit-image
```

### 启动 Web 系统

```bash
cd visualization/app
python app_new.py
```

浏览器访问 `http://127.0.0.1:5000`，上传眼底图像即可获得分割结果。

### 训练模型

```bash
# 血管分割
cd training && python train_drive_vessel.py --epochs 80 --batch 16

# 视盘视杯分割（含3折交叉验证）
cd training && python train_optic_disk_optimized.py --k_folds 3 --epochs 45
```

### 模型评估

```bash
cd evaluation && python evaluate_models.py
```

---

## 📁 项目结构

```
├── data_processing/          # 数据加载与预处理
├── evaluation/               # 评估脚本（指标、阈值消融）
├── models/                   # 模型定义
├── training/                 # 训练脚本 + 损失函数
├── visualization/app/        # Flask Web 前后端
│   ├── app_new.py            # 后端 API
│   ├── index.html            # 前端页面
│   ├── script.js             # 交互逻辑
│   └── style.css             # 样式
├── results/                  # 训练曲线与评估图表
└── 使用文档.md               # 详细使用说明
```

---

## 🛠 技术栈

| 层级 | 技术 |
|------|------|
| 深度学习框架 | PyTorch |
| 模型架构 | U-Net (Encoder-Decoder + Skip Connection) |
| 后端 | Python Flask + RESTful API |
| 前端 | 原生 HTML5 + CSS3 + JavaScript |
| 图像处理 | OpenCV + Pillow + scikit-image |
| 可视化 | Matplotlib + Seaborn |

---

## 📄 详细文档

参见 [使用文档.md](./使用文档.md)
