# FrameForge — AI 视频关键帧微调工坊

> **赛事**：AMD AI DevMaster 黑客松 2026 · 赛道一：多模态内容创作工具开发
> **硬件**：AMD Radeon GPU 48GB + ROCm 软件栈

像修图一样修视频——**生成、选帧、涂抹、重绘、传播、导出**。

生成视频后，用户可以选中任意一帧，对其中不满意的部分进行局部重绘，系统自动将修改智能传播到相邻帧，保持时序一致性。

---

## 核心特性

- **视频生成**：基于 Wan2.1 Image-to-Video (14B)，文本提示词 + 参考图生成 4–6s 视频
- **帧级局部重绘**：SDXL Inpainting + ControlNet (Canny/Depth) 在涂抹区域按新提示词重绘
- **智能分割**：SAM2 对粗略涂抹精化为目标边界（可选）
- **编辑传播**：RAFT 光流将关键帧编辑 warp 到前后 N 帧，羽化混合保持时序一致
- **一键导出**：FFmpeg 合帧，可选保留原音轨

## 系统架构

```
Gradio Web UI ──HTTP──► FrameForge Orchestrator (Python)
                          ├── 视频生成模块   ─┐
                          ├── 帧级编辑模块   ─┼──► ComfyUI 推理后端 (ROCm)
                          ├── 编辑传播引擎   ─┘    Wan2.1 | SDXL-Inpaint | ControlNet | SAM2
                          └── 视频合成模块 ───► FFmpeg + OpenCV
```

## 目录结构

```
FrameForge/
├── app.py                  # Gradio 主程序入口
├── config.py               # 全局配置
├── requirements.txt
├── core/                   # 核心业务逻辑
│   ├── video_generator.py
│   ├── frame_editor.py
│   ├── edit_propagator.py
│   ├── video_composer.py
│   └── frame_utils.py
├── backend/                # ComfyUI 后端交互
│   ├── comfyui_client.py
│   └── workflows/          # 工作流模板 (JSON)
├── ui/                     # Gradio 界面
│   ├── components.py
│   └── handlers.py
├── utils/                  # 工具函数
│   ├── gpu_monitor.py
│   ├── image_utils.py
│   └── video_utils.py
└── tests/
```

## 环境配置 (ROCm)

详见 [docs/rocm_setup.md](docs/rocm_setup.md)。简要步骤：

```bash
# 1. 创建 conda 环境
conda create -n frameforge python=3.10 -y
conda activate frameforge

# 2. 安装 ROCm 版 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2

# 3. 验证 GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. 安装 ComfyUI
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI && pip install -r requirements.txt

# 5. 安装 FrameForge 依赖
cd ../FrameForge
pip install -r requirements.txt

# 6. 下载模型 (见 docs/rocm_setup.md)
#    Wan2.1 i2v 14B  → ComfyUI/models/diffusion_models/
#    SDXL Inpainting → ComfyUI/models/checkpoints/
#    ControlNet      → ComfyUI/models/controlnet/
#    SAM2            → ComfyUI/models/sams/
#    RAFT            → FrameForge/models/raft-things.pth

# 7. 启动 ComfyUI 后端
cd ../ComfyUI && python main.py --listen 0.0.0.0 --port 8188

# 8. 启动 FrameForge
cd ../FrameForge && python app.py
```

## 使用流程

1. **生成**：输入提示词 + 上传参考图（可选）→ 点击「生成视频」
2. **选帧**：在时间轴上拖动滑块选择关键帧
3. **涂抹**：在画板上拖动鼠标涂抹要修改的区域
4. **编辑**：输入编辑提示词 → 点击「应用编辑」 → 该帧局部重绘
5. **传播**：系统自动将编辑传播到前后 8 帧
6. **对比**：左右对比修改前后效果
7. **导出**：满意后点击「导出视频」

## MVP 版本

时间紧张时可降级到 MVP：跳过 SAM2 自动分割（直接涂抹）、二次修复、多帧批量编辑、音频处理，传播范围缩到前后各 3 帧，确保核心闭环可演示。

## 技术选型

| 模块 | 选型 |
|------|------|
| 视频生成 | Wan2.1 Image-to-Video 14B（备选 CogVideoX-5B） |
| 帧级重绘 | SDXL Inpainting |
| 结构控制 | ControlNet (Canny + Depth) |
| 对象分割 | SAM2 |
| 光流估计 | RAFT (torchvision 内置) |
| 推理后端 | ComfyUI |
| 前端 | Gradio |
| 视频处理 | FFmpeg + OpenCV |

## 许可证

本项目为 AMD AI DevMaster 黑客松 2026 参赛作品。
