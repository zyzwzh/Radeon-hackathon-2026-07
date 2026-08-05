# FrameForge — AI 视频关键帧微调工坊

> **赛事**：AMD AI DevMaster 黑客松 2026 · 赛道一：多模态内容创作工具开发
> **硬件**：AMD Radeon GPU 48GB + ROCm 软件栈

像修图一样修视频——**生成、选帧、选区、重绘、传播、导出**。

生成视频后，用户可以选中任意一帧，通过点击画面中的智能识别区域选择要修改的部分，输入提示词进行局部重绘，系统自动将修改智能传播到相邻帧，保持时序一致性。

---

## 核心特性

- **双后端视频生成**：
  - **Wan2.1 Image-to-Video (14B)**：文本提示词 + 参考图生成 4–6s 视频
  - **MiniMax H3**：高质量视频生成，支持 instruction-guided editing，864x480 分辨率，原生音频
- **轮廓区域选择（替代画笔）**：Canny 边缘检测 + 连通域分析，自动分割画面为编号区域，用户点击选择即可生成精确 mask，无需手动涂抹
- **彩色标注可视化**：检测到的区域以半透明颜色覆盖并标注编号，选中区域高亮显示，支持多选
- **帧级局部重绘**：SDXL Inpainting / H3 instruction-guided edit + ControlNet (Canny/Depth) 在选定区域按新提示词重绘
- **灵活传播模式**：
  - **仅当前帧**：只修改选中的帧
  - **前向传播**：改一帧，后续帧自动跟随变化
  - **双向传播**：前后帧都跟随（RAFT 光流 warp + 羽化混合）
- **采样步数控制**：UI 滑块调节 5-50 步，步数越多越精细（H3 推荐 15-30，Wan2.1 推荐 20-40）
- **一键导出**：FFmpeg 合帧，可选保留原音轨

## 系统架构

```
Gradio Web UI ──HTTP──► FrameForge Orchestrator (Python)
                          ├── 视频生成模块   ─┐
                          ├── 帧级编辑模块   ─┼──► ComfyUI 推理后端 (ROCm)
                          ├── 编辑传播引擎   ─┘    Wan2.1 | MiniMax H3 | SDXL-Inpaint | ControlNet
                          └── 视频合成模块 ───► FFmpeg + OpenCV
```

## 目录结构

```
FrameForge/
├── app.py                  # Gradio 主程序入口
├── config.py               # 全局配置 + 后端工作流映射
├── requirements.txt
├── core/                   # 核心业务逻辑
│   ├── video_generator.py  # 视频生成 (Wan2.1 + H3)
│   ├── frame_editor.py     # 帧级编辑 (SDXL + H3 edit)
│   ├── edit_propagator.py  # 编辑传播 (RAFT, 支持 forward/backward/bidirectional)
│   ├── video_composer.py   # 视频合成导出
│   └── frame_utils.py      # 帧路径管理
├── backend/                # ComfyUI 后端交互
│   ├── comfyui_client.py   # ComfyUI API 客户端 (WebSocket 进度)
│   └── workflows/          # 工作流模板 (JSON)
│       ├── wan21_i2v.json
│       ├── minimax_h3_t2v.json
│       ├── minimax_h3_edit.json
│       ├── sdxl_inpaint.json
│       ├── sdxl_inpaint_controlnet.json
│       └── sdxl_txt2img.json
├── ui/                     # Gradio 界面
│   ├── components.py       # UI 组件 (双图布局 + 区域标注)
│   └── handlers.py         # 事件处理 (生成/选帧/选区/编辑/传播)
├── utils/                  # 工具函数
│   ├── gpu_monitor.py      # GPU 状态监控
│   ├── image_utils.py      # 轮廓提取 + 区域着色 + mask 生成
│   └── video_utils.py      # 帧读写 + 视频拆分/合成
└── tests/
```

## 环境配置 (ROCm)

详见 [docs/rocm_setup.md](docs/rocm_setup.md)。简要步骤：

```bash
# 1. 创建 conda 环境
conda create -n frameforge python=3.10 -y
conda activate frameforge

# 2. 安装 ROCm 版 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.3

# 3. 验证 GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. 安装 ComfyUI
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI && pip install -r requirements.txt

# 5. 安装 FrameForge 依赖
cd ../FrameForge
pip install -r requirements.txt

# 6. 下载模型 (见 docs/rocm_setup.md)
#    Wan2.1 i2v 14B       → ComfyUI/models/diffusion_models/
#    MiniMax H3 DiT       → ComfyUI/models/diffusion_models/
#    MiniMax H3 Text Enc  → ComfyUI/models/text_encoders/
#    MiniMax H3 Video VAE → ComfyUI/models/vae/
#    SDXL Inpainting      → ComfyUI/models/checkpoints/
#    ControlNet           → ComfyUI/models/controlnet/
#    RAFT                  → FrameForge/models/raft-things.pth

# 7. 启动 ComfyUI 后端
cd ../ComfyUI && python main.py --listen 0.0.0.0 --port 8188

# 8. 启动 FrameForge
cd ../FrameForge && python app.py
```

## 使用流程

### 新流程（轮廓选区模式）

1. **生成**：输入提示词 + 上传参考图（可选）+ 选择模型（Wan2.1 / MiniMax H3）+ 调整采样步数 → 点击「生成视频」
2. **选帧**：在时间轴上拖动滑块选择关键帧
3. **选区**：系统自动提取轮廓并显示彩色区域标注图 → 点击要修改的区域（可多选）
4. **编辑**：输入编辑提示词 → 选择传播模式（仅当前帧 / 前向传播 / 双向传播）→ 点击「应用编辑」
5. **传播**：系统自动将编辑传播到相邻帧
6. **对比**：左右对比修改前后效果
7. **导出**：满意后点击「导出视频」

### 采样步数建议

| 模型 | 快速预览 | 推荐质量 | 高质量 |
|------|---------|---------|--------|
| MiniMax H3 | 5 步 (~1min) | 15 步 (~8min) | 30 步 (~35min) |
| Wan2.1 | 10 步 | 20 步 | 40 步 |

> 注：步数越多画质越精细，但生成时间线性增加。H3 的帧数会随步数自动对齐扩展。

## 技术选型

| 模块 | 选型 |
|------|------|
| 视频生成 | Wan2.1 Image-to-Video 14B + MiniMax H3 (INT8 pruned) |
| 帧级重绘 | SDXL Inpainting + H3 instruction-guided edit |
| 结构控制 | ControlNet (Canny + Depth) |
| 区域提取 | Canny 边缘检测 + 形态学闭运算 + 连通域分析 (OpenCV) |
| 光流估计 | RAFT (torchvision 内置) |
| 推理后端 | ComfyUI v0.30+ |
| 前端 | Gradio 6.x |
| 视频处理 | FFmpeg + OpenCV |

## 许可证

本项目为 AMD AI DevMaster 黑客松 2026 参赛作品。

---

# FrameForge — AI Video Keyframe Tuning Workshop (English)

> **Event**: AMD AI DevMaster Hackathon 2026 · Track 1: Multimodal Content Creation Tools
> **Hardware**: AMD Radeon GPU 48GB + ROCm Software Stack

Edit videos like editing photos — **Generate, Select Frame, Select Region, Repaint, Propagate, Export**.

After generating a video, users can select any frame, choose regions to modify by clicking on auto-detected areas, enter a prompt for local repaint, and the system automatically propagates edits to adjacent frames while maintaining temporal consistency.

---

## Key Features

- **Dual-Backend Video Generation**:
  - **Wan2.1 Image-to-Video (14B)**: Text prompt + reference image → 4–6s video
  - **MiniMax H3**: High-quality generation with instruction-guided editing, 864x480 resolution, native audio
- **Contour Region Selection (replaces brush painting)**: Canny edge detection + connected component analysis auto-segments frames into numbered regions. Users click to select and generate precise masks — no manual painting required
- **Color Annotation Visualization**: Detected regions are overlaid with semi-transparent colors and numbered labels. Selected regions are highlighted. Multi-selection supported
- **Frame-Level Local Repaint**: SDXL Inpainting / H3 instruction-guided edit + ControlNet (Canny/Depth) in selected regions
- **Flexible Propagation Modes**:
  - **Current frame only**: Modify only the selected frame
  - **Forward propagation**: Edit one frame, subsequent frames auto-follow
  - **Bidirectional propagation**: Both forward and backward frames follow (RAFT optical flow warp + feathered blending)
- **Sampling Steps Control**: UI slider to adjust 5-50 steps. More steps = finer quality (H3 recommended 15-30, Wan2.1 recommended 20-40)
- **One-Click Export**: FFmpeg frame composition, optional original audio track

## System Architecture

```
Gradio Web UI ──HTTP──► FrameForge Orchestrator (Python)
                          ├── Video Generator    ─┐
                          ├── Frame Editor       ─┼──► ComfyUI Inference Backend (ROCm)
                          ├── Edit Propagator    ─┘    Wan2.1 | MiniMax H3 | SDXL-Inpaint | ControlNet
                          └── Video Composer    ───► FFmpeg + OpenCV
```

## Directory Structure

```
FrameForge/
├── app.py                  # Gradio main entry
├── config.py               # Global config + backend workflow mapping
├── requirements.txt
├── core/                   # Core business logic
│   ├── video_generator.py  # Video generation (Wan2.1 + H3)
│   ├── frame_editor.py     # Frame editing (SDXL + H3 edit)
│   ├── edit_propagator.py  # Edit propagation (RAFT, supports forward/backward/bidirectional)
│   ├── video_composer.py   # Video composition & export
│   └── frame_utils.py      # Frame path management
├── backend/                # ComfyUI backend interaction
│   ├── comfyui_client.py   # ComfyUI API client (WebSocket progress)
│   └── workflows/          # Workflow templates (JSON)
├── ui/                     # Gradio interface
│   ├── components.py       # UI components (dual-image layout + region annotation)
│   └── handlers.py         # Event handlers (generate/select/click/edit/propagate)
├── utils/                  # Utility functions
│   ├── gpu_monitor.py      # GPU status monitor
│   ├── image_utils.py      # Contour extraction + region coloring + mask generation
│   └── video_utils.py      # Frame I/O + video split/compose
└── tests/
```

## Environment Setup (ROCm)

See [docs/rocm_setup.md](docs/rocm_setup.md). Quick start:

```bash
# 1. Create conda environment
conda create -n frameforge python=3.10 -y
conda activate frameforge

# 2. Install ROCm PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.3

# 3. Verify GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Install ComfyUI
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI && pip install -r requirements.txt

# 5. Install FrameForge dependencies
cd ../FrameForge
pip install -r requirements.txt

# 6. Download models (see docs/rocm_setup.md)
#    Wan2.1 i2v 14B       → ComfyUI/models/diffusion_models/
#    MiniMax H3 DiT       → ComfyUI/models/diffusion_models/
#    MiniMax H3 Text Enc  → ComfyUI/models/text_encoders/
#    MiniMax H3 Video VAE → ComfyUI/models/vae/
#    SDXL Inpainting      → ComfyUI/models/checkpoints/
#    ControlNet           → ComfyUI/models/controlnet/
#    RAFT                  → FrameForge/models/raft-things.pth

# 7. Start ComfyUI backend
cd ../ComfyUI && python main.py --listen 0.0.0.0 --port 8188

# 8. Start FrameForge
cd ../FrameForge && python app.py
```

## Usage Workflow

### New Workflow (Contour Selection Mode)

1. **Generate**: Enter prompt + upload reference image (optional) + select model (Wan2.1 / MiniMax H3) + adjust sampling steps → Click "Generate Video"
2. **Select Frame**: Drag the timeline slider to choose a keyframe
3. **Select Region**: System auto-extracts contours and displays a color-annotated region map → Click regions to modify (multi-select supported)
4. **Edit**: Enter edit prompt → Select propagation mode (current only / forward / bidirectional) → Click "Apply Edit"
5. **Propagate**: System automatically propagates edits to adjacent frames
6. **Compare**: Side-by-side before/after comparison
7. **Export**: Click "Export Video" when satisfied

### Sampling Steps Guide

| Model | Quick Preview | Recommended | High Quality |
|-------|--------------|-------------|--------------|
| MiniMax H3 | 5 steps (~1min) | 15 steps (~8min) | 30 steps (~35min) |
| Wan2.1 | 10 steps | 20 steps | 40 steps |

> Note: More steps = finer quality, but generation time increases linearly. H3 frame count auto-expands based on step alignment.

## Tech Stack

| Module | Technology |
|--------|-----------|
| Video Generation | Wan2.1 Image-to-Video 14B + MiniMax H3 (INT8 pruned) |
| Frame Repaint | SDXL Inpainting + H3 instruction-guided edit |
| Structure Control | ControlNet (Canny + Depth) |
| Region Extraction | Canny edge + morphological closing + connected components (OpenCV) |
| Optical Flow | RAFT (torchvision built-in) |
| Inference Backend | ComfyUI v0.30+ |
| Frontend | Gradio 6.x |
| Video Processing | FFmpeg + OpenCV |

## License

This project is an entry for the AMD AI DevMaster Hackathon 2026.
