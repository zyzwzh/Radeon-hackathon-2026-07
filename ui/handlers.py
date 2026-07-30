"""Gradio 事件处理函数.

持有会话状态, 将 UI 事件转发给 core 模块。
所有 handler 接收 ``FrameForgeSession`` state (gr.State) 作为首参或末参。

当 ComfyUI 不可用时自动切换到 Mock 模式（生成占位图片/视频），
让用户可以完整体验 UI 流程。
"""
from __future__ import annotations

import io
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from config import CONFIG
from core.edit_propagator import EditPropagator
from core.frame_editor import FrameEditor
from core.frame_utils import (
    count_frames,
    ensure_session_dirs,
    frame_path,
    list_frames,
)
from core.video_composer import VideoComposer
from core.video_generator import VideoGenerator
from utils.gpu_monitor import format_gpu_status, get_gpu_info
from utils.image_utils import normalize_mask
from utils.video_utils import read_frame


# ---------------------------------------------------------------------- #
# Mock 模式：ComfyUI 不可用时生成占位内容
# ---------------------------------------------------------------------- #
def _check_comfyui() -> bool:
    """检查 ComfyUI 是否可用."""
    from backend.comfyui_client import get_default_client
    try:
        return get_default_client().health()
    except Exception:
        return False


def _mock_generate_frames(
    session_id: str, prompt: str, duration: int,
    resolution: tuple, fps: int,
) -> dict:
    """生成占位帧 + 占位 MP4."""
    from PIL import Image, ImageDraw, ImageFont

    dirs = ensure_session_dirs(session_id)
    frames_dir = dirs["frames"]
    width, height = resolution
    num_frames = max(9, int(duration * fps))
    num_frames = ((num_frames - 1) // 4) * 4 + 1  # 4k+1

    # 截取提示词前 20 字
    short_prompt = prompt[:20] + "..." if len(prompt) > 20 else prompt

    for i in range(1, num_frames + 1):
        img = Image.new("RGB", (width, height), (20, 30, 60))
        draw = ImageDraw.Draw(img)
        # 渐变背景
        for y in range(height):
            ratio = y / height
            r = int(20 + ratio * 60)
            g = int(30 + ratio * 80)
            b = int(60 + ratio * 100)
            draw.line([(0, y), (width, y)], fill=(r, g, b))
        # 文字
        try:
            font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
            font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        except Exception:
            font_lg = ImageFont.load_default()
            font_sm = ImageFont.load_default()

        draw.text((width // 2 - 80, height // 2 - 30), "FrameForge", fill=(255, 255, 255), font=font_lg)
        draw.text((width // 2 - 100, height // 2 + 10), short_prompt, fill=(200, 200, 200), font=font_sm)
        draw.text((width // 2 - 60, height // 2 + 40), f"Frame {i}/{num_frames}", fill=(150, 150, 150), font=font_sm)

        img.save(frames_dir / f"frame_{i:05d}.png")

    # 生成占位 MP4
    import subprocess
    video_path = CONFIG.output_dir / f"{session_id}.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(video_path),
    ]
    subprocess.run(cmd, capture_output=True, timeout=30)

    return {
        "video_path": str(video_path),
        "frames_dir": str(frames_dir),
        "frame_count": num_frames,
        "fps": fps,
        "session_id": session_id,
        "seed": 0,
    }


def _mock_edit_frame(
    frame_path_str: str, edit_prompt: str,
    session_id: str,
) -> dict:
    """生成编辑后的占位图."""
    from PIL import Image, ImageDraw, ImageFont

    # 读取原始帧
    orig = Image.open(frame_path_str).convert("RGB")
    w, h = orig.size

    # 在原图上叠加暖色调 + 文字
    overlay = Image.new("RGB", (w, h), (80, 40, 30))
    blended = Image.blend(orig, overlay, alpha=0.4)
    draw = ImageDraw.Draw(blended)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except Exception:
        font = ImageFont.load_default()

    short = edit_prompt[:25] + "..." if len(edit_prompt) > 25 else edit_prompt
    draw.text((w // 2 - 100, h // 2 - 20), "EDITED", fill=(255, 200, 100), font=font)
    draw.text((w // 2 - 120, h // 2 + 20), short, fill=(255, 220, 150), font=font)

    # 保存
    dirs = ensure_session_dirs(session_id)
    edited_path = dirs["edited"] / f"edited_{Path(frame_path_str).stem}.png"
    blended.save(edited_path)

    # 保存 mask（全白占位）
    mask = Image.new("L", (w, h), 255)
    mask_path = dirs["masks"] / f"mask_{Path(frame_path_str).stem}.png"
    mask.save(mask_path)

    return {
        "edited_frame_path": str(edited_path),
        "mask_path": str(mask_path),
    }


def _mock_propagate(state, idx: int, propagation_range: int):
    """Mock 传播：复制编辑图到相邻帧."""
    from PIL import Image
    import shutil

    dirs = ensure_session_dirs(state.session_id)
    prop_dir = dirs["propagated"]
    state.propagated_dir = str(prop_dir)
    state.propagated_indices = []

    edited_path = state.edited_frames.get(idx)
    if not edited_path or not Path(edited_path).exists():
        return

    edited_img = Image.open(edited_path)
    start = max(1, idx - propagation_range)
    end = min(state.frame_count, idx + propagation_range)

    for i in range(start, end + 1):
        if i == idx:
            continue
        # 复制编辑图到传播目录（轻微变暗模拟传播质量下降）
        frame = edited_img.copy()
        # 根据距离调整亮度
        dist = abs(i - idx)
        factor = 1.0 - 0.1 * dist / propagation_range
        if factor < 0.5:
            factor = 0.5
        import numpy as np
        arr = np.array(frame)
        arr = (arr * factor).clip(0, 255).astype(np.uint8)
        frame = Image.fromarray(arr)
        frame.save(prop_dir / f"frame_{i:05d}.png")
        state.propagated_indices.append(i)


# ---------------------------------------------------------------------- #
# 会话状态
# ---------------------------------------------------------------------- #
@dataclass
class FrameForgeSession:
    """单次用户会话的状态."""
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    # 视频生成结果
    video_path: str | None = None
    original_video_path: str | None = None   # 用于抽音轨
    frames_dir: str | None = None
    frame_count: int = 0
    fps: int = 16
    resolution: tuple[int, int] = (832, 480)

    # 选帧 / 编辑
    current_frame_index: int = 1
    edited_frames: dict[int, str] = field(default_factory=dict)   # idx -> path
    masks: dict[int, str] = field(default_factory=dict)           # idx -> path

    # 传播
    propagated_dir: str | None = None
    propagated_indices: list[int] = field(default_factory=list)
    low_quality_frames: list[int] = field(default_factory=list)

    # 懒加载的模块实例
    _generator: VideoGenerator | None = None
    _editor: FrameEditor | None = None
    _propagator: EditPropagator | None = None
    _composer: VideoComposer | None = None

    # 最后一次输出
    output_video_path: str | None = None

    def generator(self) -> VideoGenerator:
        if self._generator is None:
            self._generator = VideoGenerator()
        return self._generator

    def editor(self) -> FrameEditor:
        if self._editor is None:
            self._editor = FrameEditor()
        return self._editor

    def propagator(self) -> EditPropagator:
        if self._propagator is None:
            self._propagator = EditPropagator()
        return self._propagator

    def composer(self) -> VideoComposer:
        if self._composer is None:
            self._composer = VideoComposer()
        return self._composer

    def has_video(self) -> bool:
        return self.frames_dir is not None and self.frame_count > 0


# ---------------------------------------------------------------------- #
# GPU 状态
# ---------------------------------------------------------------------- #
def handler_gpu_status() -> str:
    return format_gpu_status(get_gpu_info())


def handler_comfyui_status() -> str:
    from backend.comfyui_client import get_default_client
    try:
        client = get_default_client()
        ok = client.health()
        if ok:
            return f"ComfyUI: 已连接 ({client.base_url})"
        else:
            return f"ComfyUI: 未连接 -> Mock 模式 ({client.base_url})"
    except Exception:
        return "ComfyUI: 未连接 -> Mock 模式"


# ---------------------------------------------------------------------- #
# Step 1: 生成 / 导入
# ---------------------------------------------------------------------- #
def handle_generate(
    prompt: str,
    reference_image,
    duration: int,
    resolution_choice: str,
    seed: int,
    progress=None,
    state: FrameForgeSession | None = None,
):
    """生成视频并拆帧, 返回时间轴/gallery/帧预览等更新."""
    state = state or FrameForgeSession()

    if not prompt or not prompt.strip():
        return state, "请输入提示词", None, 1, None, None

    # 解析分辨率
    res_map = {
        "832x480": (832, 480),
        "1280x720": (1280, 720),
        "480x832": (480, 832),
    }
    resolution = res_map.get(resolution_choice, (832, 480))

    # 进度回调
    progress_log: list[str] = []

    def cb(ev):
        if ev.get("type") == "status":
            progress_log.append(ev.get("message", ""))
            if progress is not None:
                msg = ev.get("message", "")
                progress(0.1, desc=msg)
        elif ev.get("type") == "progress":
            if progress is not None:
                progress(0.1 + 0.8 * ev.get("value", 0),
                         desc=ev.get("message", ""))

    try:
        # 检查 ComfyUI 是否可用
        comfyui_ok = _check_comfyui()

        if not comfyui_ok:
            # Mock 模式：ComfyUI 不可用时生成占位内容
            if progress is not None:
                progress(0.2, desc="Mock 模式: 生成占位帧...")
            time.sleep(0.5)

            result = _mock_generate_frames(
                session_id=state.session_id,
                prompt=prompt.strip(),
                duration=int(duration),
                resolution=resolution,
                fps=state.fps,
            )

            if progress is not None:
                progress(0.8, desc="Mock 模式: 合成视频...")
                progress(1.0, desc="完成")

        else:
            # 真实模式：调用 ComfyUI
            ref_path = None
            if reference_image is not None:
                ref_path = _save_pil_or_path(reference_image)

            result = state.generator().generate(
                prompt=prompt.strip(),
                reference_image=ref_path,
                duration=int(duration),
                resolution=resolution,
                seed=int(seed),
                fps=state.fps,
                session_id=state.session_id,
                progress_callback=cb,
            )

            if progress is not None:
                progress(1.0, desc="完成")

        state.video_path = result["video_path"]
        state.original_video_path = result["video_path"]
        state.frames_dir = result["frames_dir"]
        state.frame_count = result["frame_count"]
        state.fps = result["fps"]
        state.resolution = resolution
        state.current_frame_index = 1
        state.edited_frames.clear()
        state.masks.clear()
        state.propagated_dir = None
        state.propagated_indices.clear()

        # 构建时间轴缩略图 gallery
        gallery = _build_gallery(state)
        # 当前帧预览
        first_frame = _load_frame(state, 1)
        mode_tag = "Mock 模式" if not comfyui_ok else "ComfyUI"
        status = (f"[{mode_tag}] 生成完成: {state.frame_count} 帧, "
                  f"{state.fps} fps, {Path(state.video_path).name}")
        return state, status, gallery, 1, first_frame, first_frame

    except Exception as e:
        err = f"生成失败: {e}"
        return state, err, None, 1, None, None


def handle_import_video(video_file, state: FrameForgeSession | None = None):
    """导入已有视频 (而非生成)."""
    state = state or FrameForgeSession()
    if video_file is None:
        return state, "请上传视频文件", None, 1, None
    from core.frame_utils import ensure_session_dirs
    from utils.video_utils import (
        VideoError, get_video_info, split_video_to_frames,
    )

    try:
        video_path = Path(video_file if isinstance(video_file, str)
                          else getattr(video_file, "name", video_file))
        state.original_video_path = str(video_path)
        dirs = ensure_session_dirs(state.session_id)
        frames = split_video_to_frames(video_path, dirs["frames"])
        info = get_video_info(video_path)
        state.video_path = str(video_path)
        state.frames_dir = str(dirs["frames"])
        state.frame_count = len(frames)
        state.fps = int(info.fps) if info.fps > 0 else 16
        state.resolution = (info.width, info.height)
        state.current_frame_index = 1
        state.edited_frames.clear()
        state.masks.clear()
        state.propagated_dir = None

        gallery = _build_gallery(state)
        first_frame = _load_frame(state, 1)
        status = (f"导入完成: {state.frame_count} 帧, {state.fps} fps, "
                  f"{video_path.name}")
        return state, status, gallery, 1, first_frame
    except Exception as e:
        return state, f"导入失败: {e}", None, 1, None


# ---------------------------------------------------------------------- #
# Step 2: 选帧 + 编辑
# ---------------------------------------------------------------------- #
def handle_frame_select(
    frame_index: int,
    state: FrameForgeSession | None = None,
):
    """时间轴滑块变化: 返回当前帧预览 + 画板背景."""
    state = state or FrameForgeSession()
    if not state.has_video():
        return state, "请先生成或导入视频", None, None
    idx = int(frame_index)
    idx = max(1, min(state.frame_count, idx))
    state.current_frame_index = idx

    # 优先显示已编辑/已传播的帧
    frame_img = _load_frame_for_display(state, idx)
    original = _load_frame(state, idx)  # 原始帧作为画板背景
    status = f"当前帧: {idx} / {state.frame_count}"
    return state, status, frame_img, original


def handle_apply_edit(
    sketch_editor,
    edit_prompt: str,
    controlnet_type: str,
    denoise_strength: float,
    use_controlnet: bool,
    propagation_range: int,
    auto_propagate: bool,
    progress=None,
    state: FrameForgeSession | None = None,
):
    """应用局部重绘 + (可选) 自动传播."""
    state = state or FrameForgeSession()
    if not state.has_video():
        return state, "请先生成或导入视频", None, None, None, None

    if not edit_prompt or not edit_prompt.strip():
        return state, "请输入编辑提示词", None, None, None, None

    idx = state.current_frame_index
    # 从 sketch 提取 mask
    mask = _extract_mask_from_sketch(sketch_editor)
    if mask is None or mask.max() == 0:
        return state, "请在画板上涂抹要编辑的区域", None, None, None, None

    orig_frame_path = frame_path(idx, state.frames_dir)

    def cb(ev):
        if progress is not None:
            if ev.get("type") == "status":
                progress(0.05, desc=ev.get("message", ""))
            elif ev.get("type") == "progress":
                progress(0.05 + 0.3 * ev.get("value", 0),
                         desc=ev.get("message", ""))

    try:
        # 检查 ComfyUI 是否可用
        comfyui_ok = _check_comfyui()

        if not comfyui_ok:
            # Mock 模式
            if progress is not None:
                progress(0.2, desc="Mock 模式: 生成编辑图...")
            time.sleep(0.5)

            result = _mock_edit_frame(
                frame_path_str=orig_frame_path,
                edit_prompt=edit_prompt.strip(),
                session_id=state.session_id,
            )
            if progress is not None:
                progress(0.5, desc="Mock 模式: 编辑完成")
        else:
            # 真实模式
            result = state.editor().edit_frame(
                frame_path=orig_frame_path,
                mask=mask,
                edit_prompt=edit_prompt.strip(),
                controlnet_type=controlnet_type,
                denoising_strength=float(denoise_strength),
                use_controlnet=bool(use_controlnet),
                session_id=state.session_id,
                progress_callback=cb,
            )

        edited_path = result["edited_frame_path"]
        state.edited_frames[idx] = edited_path
        state.masks[idx] = result["mask_path"]

        edited_img = read_frame(edited_path)

        # 自动传播
        propagated_gallery = None
        propagate_status = ""
        if auto_propagate:
            if comfyui_ok:
                prop_result = _do_propagate(
                    state, idx, mask, propagation_range, progress,
                )
            else:
                # Mock 传播：直接复制编辑图到相邻帧
                _mock_propagate(state, idx, propagation_range)
            propagated_gallery = _build_gallery(state, use_propagated=True)
            propagate_status = (
                f"传播完成: {len(state.propagated_indices)} 帧"
            )

        before_img = _load_frame(state, idx)
        mode_tag = "Mock" if not comfyui_ok else "ComfyUI"
        status = f"[{mode_tag}] 第 {idx} 帧重绘完成. {propagate_status}"
        if progress is not None:
            progress(1.0, desc="完成")
        return state, status, edited_img, before_img, edited_img, propagated_gallery

    except Exception as e:
        return state, f"编辑失败: {e}", None, None, None, None


def handle_propagate(
    propagation_range: int,
    progress=None,
    state: FrameForgeSession | None = None,
):
    """手动触发传播 (基于最近一次编辑)."""
    state = state or FrameForgeSession()
    if not state.edited_frames:
        return state, "请先对某帧应用编辑", None
    idx = state.current_frame_index
    if idx not in state.edited_frames:
        # 用最近编辑的帧
        idx = max(state.edited_frames.keys())
        state.current_frame_index = idx

    # 重新加载 mask
    mask = _load_mask(state, idx)
    if mask is None:
        return state, "找不到该帧的 mask", None

    try:
        _do_propagate(state, idx, mask, propagation_range, progress)
        gallery = _build_gallery(state, use_propagated=True)
        status = (f"传播完成: {len(state.propagated_indices)} 帧, "
                  f"低质量 {len(state.low_quality_frames)} 帧")
        return state, status, gallery
    except Exception as e:
        return state, f"传播失败: {e}", None


def _do_propagate(state, idx, mask, propagation_range, progress):
    """执行传播 (内部)."""
    def cb(ev):
        if progress is not None:
            if ev.get("type") == "progress":
                # 传播阶段占 0.35-1.0
                progress(0.35 + 0.65 * ev.get("value", 0),
                         desc=ev.get("message", ""))

    edited_path = state.edited_frames[idx]
    result = state.propagator().propagate(
        edited_frame_path=edited_path,
        original_frames_dir=state.frames_dir,
        frame_index=idx,
        mask=mask,
        propagation_range=int(propagation_range),
        session_id=state.session_id,
        progress_callback=cb,
    )
    state.propagated_dir = result["propagated_frames_dir"]
    state.propagated_indices = result["propagated_indices"]
    state.low_quality_frames = result["low_quality_frames"]
    return result


# ---------------------------------------------------------------------- #
# Step 3: 对比 + 导出
# ---------------------------------------------------------------------- #
def handle_compare(
    frame_index: int,
    state: FrameForgeSession | None = None,
):
    """返回某帧的修改前 / 修改后."""
    state = state or FrameForgeSession()
    idx = int(frame_index)
    before = _load_frame(state, idx)
    after = _load_frame_for_display(state, idx)
    return state, before, after


def handle_export(
    keep_audio: bool,
    progress=None,
    state: FrameForgeSession | None = None,
):
    """导出最终视频."""
    state = state or FrameForgeSession()
    if not state.has_video():
        return state, "请先生成或导入视频", None

    if progress is not None:
        progress(0.3, desc="合成帧序列...")

    try:
        if keep_audio and state.original_video_path:
            result = state.composer().compose_with_original_audio(
                original_video_path=state.original_video_path,
                original_frames_dir=state.frames_dir,
                edited_indices=state.edited_frames,
                propagated_dir=state.propagated_dir,
                fps=state.fps,
                session_id=state.session_id,
            )
        else:
            result = state.composer().compose(
                original_frames_dir=state.frames_dir,
                edited_indices=state.edited_frames,
                propagated_dir=state.propagated_dir,
                fps=state.fps,
                session_id=state.session_id,
            )
        state.output_video_path = result["output_video_path"]
        if progress is not None:
            progress(1.0, desc="导出完成")
        status = (f"导出完成: {Path(result['output_video_path']).name} "
                  f"({result['frame_count']} 帧, "
                  f"{'含音轨' if result['has_audio'] else '无音轨'})")
        return state, status, result["output_video_path"]
    except Exception as e:
        return state, f"导出失败: {e}", None


# ---------------------------------------------------------------------- #
# 辅助
# ---------------------------------------------------------------------- #
def _save_pil_or_path(image) -> str | None:
    """把 gr.Image 输出 (路径或 PIL) 统一存为临时文件."""
    if image is None:
        return None
    if isinstance(image, str):
        return image
    # PIL Image 或 ndarray
    from PIL import Image
    if isinstance(image, np.ndarray):
        pil = Image.fromarray(image)
    elif isinstance(image, Image.Image):
        pil = image
    else:
        return None
    tmp = Path(CONFIG.output_dir) / f"ref_{uuid.uuid4().hex[:8]}.png"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    pil.save(tmp)
    return str(tmp)


def _load_frame(state: FrameForgeSession, idx: int):
    """加载原始帧."""
    if not state.has_video():
        return None
    p = frame_path(idx, state.frames_dir)
    if not Path(p).exists():
        return None
    return read_frame(p)


def _load_frame_for_display(state: FrameForgeSession, idx: int):
    """加载用于显示的帧 (优先 propagated > edited > original)."""
    if not state.has_video():
        return None
    if state.propagated_dir:
        p = frame_path(idx, state.propagated_dir)
        if Path(p).exists():
            return read_frame(p)
    if idx in state.edited_frames and Path(state.edited_frames[idx]).exists():
        return read_frame(state.edited_frames[idx])
    return _load_frame(state, idx)


def _load_mask(state: FrameForgeSession, idx: int):
    """加载已保存的 mask."""
    if idx in state.masks and Path(state.masks[idx]).exists():
        from utils.video_utils import read_frame
        # mask 是单通道, read_frame 返回 RGB; 取一通道
        m = read_frame(state.masks[idx])
        return normalize_mask(m)
    return None


def _build_gallery(state: FrameForgeSession, use_propagated: bool = False):
    """构建时间轴缩略图 gallery (list of (image, caption))."""
    if not state.has_video():
        return None
    frames = list_frames(state.frames_dir)
    # 限制缩略图数量, 避免大视频卡 UI
    step = max(1, len(frames) // 32)
    gallery = []
    for i, fp in enumerate(frames, start=1):
        if (i - 1) % step != 0 and i != state.current_frame_index:
            continue
        try:
            img = read_frame(fp)
        except Exception:
            continue
        caption = _frame_caption(state, i)
        gallery.append((img, caption))
    return gallery


def _frame_caption(state: FrameForgeSession, idx: int) -> str:
    tags = []
    if idx in state.edited_frames:
        tags.append("edited")
    if state.propagated_indices and idx in state.propagated_indices:
        tags.append("prop")
    if idx in state.low_quality_frames:
        tags.append("low!")
    tag = f" [{','.join(tags)}]" if tags else ""
    return f"#{idx}{tag}"


def _extract_mask_from_sketch(sketch_editor) -> np.ndarray | None:
    """从 gr.ImageEditor / Sketchpad 输出提取二值 mask.

    Gradio 4.x ImageEditor 返回 ``{"background", "layers", "composite"}``,
    layers 是绘制层 (RGBA)。把所有 layer 的 alpha 通道合并即得 mask。
    也兼容旧式 ndarray 输入。
    """
    if sketch_editor is None:
        return None
    # 字典形式 (新 Gradio)
    if isinstance(sketch_editor, dict):
        layers = sketch_editor.get("layers", [])
        if not layers:
            return None
        mask = None
        for layer in layers:
            arr = _to_ndarray(layer)
            if arr is None:
                continue
            if arr.ndim == 3 and arr.shape[2] == 4:
                alpha = arr[:, :, 3]
            elif arr.ndim == 3:
                alpha = arr.max(axis=2)
            else:
                alpha = arr
            if mask is None:
                mask = np.zeros_like(alpha, dtype=np.uint8)
            mask = np.maximum(mask, alpha)
        return mask
    # ndarray 形式
    arr = _to_ndarray(sketch_editor)
    if arr is None:
        return None
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[:, :, 3]
    return arr


def _to_ndarray(x) -> np.ndarray | None:
    """把 PIL / ndarray / 路径 转为 ndarray."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    try:
        from PIL import Image
        if isinstance(x, Image.Image):
            return np.array(x)
        if isinstance(x, str):
            return np.array(Image.open(x).convert("RGBA"))
    except Exception:
        return None
    return None
