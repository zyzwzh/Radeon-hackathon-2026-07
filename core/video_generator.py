"""模块一: 视频生成模块.

接收提示词和参考图, 通过 ComfyUI 调用 Wan2.1 i2v 生成视频,
再用 FFmpeg 拆为帧序列。
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from backend.comfyui_client import ComfyUIClient, ComfyUIError
from config import CONFIG, GenerationConfig
from core.frame_utils import ensure_session_dirs
from utils.video_utils import (
    VideoError,
    get_video_info,
    split_video_to_frames,
)


# wan21_i2v.json 中可修改的节点 ID
NODE_PROMPT_POS = "6"
NODE_PROMPT_NEG = "7"
NODE_SEED = "12"          # WanImageToVideo 节点含 seed 输入
NODE_LOAD_IMAGE = "11"
NODE_WIDTH = "12"         # WanImageToVideo 节点 width
NODE_HEIGHT = "12"
NODE_NUM_FRAMES = "12"    # WanImageToVideo 节点 num_frames
NODE_STEPS = "12"         # WanImageToVideo 节点 steps
NODE_CFG = "12"           # WanImageToVideo 节点 cfg
NODE_VIDEO_OUT = "21"     # VHS_VideoCombine

# Wan2.1 i2v 节点的各输入键 (位于同一节点 "12")
_WAN_NODE = "12"


class VideoGenerator:
    """视频生成模块 (Wan2.1 i2v)."""

    def __init__(self, comfyui_url: str | None = None,
                 client: ComfyUIClient | None = None):
        self.client = client or ComfyUIClient(
            comfyui_url or CONFIG.comfyui_url,
            output_dir=CONFIG.output_dir / "raw",
        )

    def generate(
        self,
        prompt: str,
        reference_image: str | Path | None = None,
        duration: int = 4,
        resolution: tuple[int, int] = (832, 480),
        seed: int = -1,
        negative_prompt: str | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        fps: int = 16,
        session_id: str | None = None,
        progress_callback=None,
    ) -> dict:
        """生成视频并自动拆帧.

        Parameters
        ----------
        progress_callback : callable, optional
            ``cb(event_dict) -> None``, 用于 UI 进度显示。
        session_id : str, optional
            会话 ID; 不提供则自动生成。

        Returns
        -------
        dict
            ``{"video_path", "frames_dir", "frame_count", "fps", "session_id"}``
        """
        def _cb(ev):
            if progress_callback:
                progress_callback(ev)

        session_id = session_id or uuid.uuid4().hex[:12]
        dirs = ensure_session_dirs(session_id)

        _cb({"type": "status", "message": "加载 Wan2.1 工作流..."})
        workflow = self.client.load_workflow("wan21_i2v.json")

        # 设置提示词
        gen_cfg = GenerationConfig()
        self.client.set_node_param(workflow, NODE_PROMPT_POS, "text", prompt)
        self.client.set_node_param(
            workflow, NODE_PROMPT_NEG, "text",
            negative_prompt or gen_cfg.negative_prompt,
        )

        # 设置分辨率与帧数
        width, height = resolution
        num_frames = max(9, int(duration * fps))
        # Wan2.1 要求 num_frames = 4k+1
        num_frames = ((num_frames - 1) // 4) * 4 + 1
        self.client.set_node_param(workflow, _WAN_NODE, "width", width)
        self.client.set_node_param(workflow, _WAN_NODE, "height", height)
        self.client.set_node_param(workflow, _WAN_NODE, "num_frames", num_frames)

        # 步数与 CFG
        self.client.set_node_param(
            workflow, _WAN_NODE, "steps",
            steps if steps is not None else gen_cfg.num_inference_steps,
        )
        self.client.set_node_param(
            workflow, _WAN_NODE, "cfg",
            cfg if cfg is not None else gen_cfg.guidance_scale,
        )

        # 输出帧率
        self.client.set_node_param(workflow, NODE_VIDEO_OUT, "frame_rate", fps)

        # 参考图
        if reference_image is not None:
            _cb({"type": "status", "message": "上传参考图..."})
            ref_name = self.client.upload_image(reference_image)
            self.client.set_node_param(workflow, NODE_LOAD_IMAGE, "image", ref_name)

        # 种子
        actual_seed = seed if seed is not None and seed >= 0 else int(time.time()) % (2**31)
        self.client.set_node_param(workflow, _WAN_NODE, "seed", actual_seed)

        # 提交
        _cb({"type": "status", "message": f"提交生成任务 (seed={actual_seed})..."})
        prompt_id = self.client.queue_prompt(workflow)

        # 等待 (用进度迭代器)
        _cb({"type": "status", "message": "Wan2.1 生成中..."})
        outputs: list[Path] = []
        for ev in self.client.iter_progress(prompt_id, timeout=1800):
            if ev["type"] == "progress":
                _cb({"type": "progress", "value": ev["value"],
                     "message": f"采样中 {int(ev['value'] * 100)}%"})
            elif ev["type"] == "executing":
                _cb({"type": "status", "message": f"执行节点 {ev.get('node')}"})
            elif ev["type"] == "done":
                outputs = ev["outputs"]
                _cb({"type": "progress", "value": 1.0, "message": "生成完成"})
            elif ev["type"] == "error":
                raise ComfyUIError(f"生成失败: {ev.get('message')}")

        if not outputs:
            raise ComfyUIError("未获得输出文件")

        # 找到 mp4 / webp
        video_path = _pick_video(outputs)
        if video_path is None:
            # 若只有 webp/gif, 用 ffmpeg 转 mp4
            video_path = _to_mp4(outputs[0], CONFIG.output_dir / f"{session_id}.mp4")

        # 拆帧
        _cb({"type": "status", "message": "FFmpeg 拆帧..."})
        frames = split_video_to_frames(video_path, dirs["frames"])

        info = get_video_info(video_path)
        _cb({"type": "done", "message": "视频生成与拆帧完成"})
        return {
            "video_path": str(video_path),
            "frames_dir": str(dirs["frames"]),
            "frame_count": len(frames),
            "fps": int(info.fps) if info.fps > 0 else fps,
            "session_id": session_id,
            "seed": actual_seed,
        }


def _pick_video(outputs: list[Path]) -> Path | None:
    """从输出中挑选视频文件 (mp4/webm/mov)."""
    for p in outputs:
        if p.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
            return p
    return None


def _to_mp4(src: Path, dst: Path) -> Path:
    """用 ffmpeg 将任意媒体转为 mp4 (无音轨)."""
    import subprocess
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise VideoError(f"转 mp4 失败: {r.stderr[-300:]}")
    return dst
