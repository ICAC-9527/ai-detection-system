# AI Detection System

基于 **YOLO-World** 的通用目标检测系统，支持摄像头实时检测、图片识别和视频分析。使用双模型异步架构，兼顾速度与精度。

## 功能特性

- **📷 摄像头实时检测** — 双模型异步架构（s模型快速扫描 + m模型精细检测），流畅不卡顿
- **🖼 图片目标识别** — 超大图自动分块检测（tiling），低置信度 + NMS 去重，不漏检
- **🎬 视频目标检测** — 异步检测线程，输出带标注的视频
- **🖱 拖拽式 GUI** — 基于 tkinter 的图形界面，拖入文件即可检测
- **🎯 丰富类别覆盖** — 支持人物、车辆、动物、家具、电子产品、食物等 100+ 类别
- **🔧 灵活配置** — 不同场景自动选用不同模型（s/m/l/x）

## 快速开始

### 环境要求

- Python >= 3.9
- CUDA（可选，CPU 也能跑）

### 安装

```bash
# 克隆仓库
git clone https://github.com/CF-LIn/ai-detection-system.git
cd ai-detection-system

# 创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 下载模型

从 [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/) 下载预训练模型，放入 `models/` 目录：

| 模型 | 用途 | 大小 | 下载 |
|------|------|------|------|
| `yolov8s-worldv2.pt` | 摄像头（快速线程） | ~26MB | [下载](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s-worldv2.pt) |
| `yolov8m-worldv2.pt` | 摄像头（慢速线程） | ~57MB | [下载](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m-worldv2.pt) |
| `yolov8l-worldv2.pt` | 视频检测 | ~94MB | [下载](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8l-worldv2.pt) |
| `yolov8x-worldv2.pt` | 图片识别 | ~146MB | [下载](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x-worldv2.pt) |

```bash
# 一键下载所有模型（Linux/macOS）
mkdir -p models
wget -P models/ https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s-worldv2.pt
wget -P models/ https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m-worldv2.pt
wget -P models/ https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8l-worldv2.pt
wget -P models/ https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x-worldv2.pt
```

### 运行

```bash
python main_v3.py
```

启动后：
1. 选择模式：**图片识别** / **视频检测** / **摄像头**
2. 图片/视频模式：直接拖入文件
3. 摄像头模式：点击「启动摄像头」
4. 结果自动保存到 `results/` 目录

## 架构说明

```
┌─────────────────────────────────────────────────┐
│                  GUI (tkinter)                    │
│         拖拽文件 / 选择模式 / 控制摄像头            │
├─────────────────────────────────────────────────┤
│  Camera Mode         │  Image Mode │ Video Mode  │
│  ┌───────┐ ┌───────┐ │             │             │
│  │  Fast  │ │  Slow │ │  Tiling +  │  Async      │
│  │Thread(s)│ │Thread(m│ │  NMS       │  Detection  │
│  └───────┘ └───────┘ │             │             │
├─────────────────────────────────────────────────┤
│              YOLO-World Models                    │
│      s (fast) / m (balanced) / l / x (best)      │
└─────────────────────────────────────────────────┘
```

## 自定义检测类别

编辑 `main_v3.py` 中的类别列表：
- `CAMERA_CLASSES` — 摄像头检测类别
- `IMAGE_CLASSES` — 图片检测类别
- `VIDEO_CLASSES` — 视频检测类别

## 项目结构

```
ai-detection-system/
├── main_v3.py           # 主程序
├── requirements.txt     # Python 依赖
├── models/              # 模型文件（需自行下载）
├── images/              # 测试图片（可选）
├── videos/              # 测试视频（可选）
└── results/             # 检测结果输出
```

## 许可证

MIT License — 详见 [LICENSE](LICENSE)

## 致谢

- [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/) — 开放词汇目标检测模型
- [OpenCV](https://opencv.org/) — 计算机视觉库
