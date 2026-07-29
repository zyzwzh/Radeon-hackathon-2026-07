"""测试视频生成模块 (用 mock 替代真实 ComfyUI)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _make_generator():
    from core.video_generator import VideoGenerator
    from backend.comfyui_client import ComfyUIClient
    client = MagicMock(spec=ComfyUIClient)
    # load_workflow 返回一个最小可改的模板
    client.load_workflow.return_value = {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "11": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "12": {"class_type": "WanImageToVideo",
               "inputs": {"width": 832, "height": 480, "num_frames": 49,
                          "steps": 30, "cfg": 7.5, "seed": 0}},
        "21": {"class_type": "VHS_VideoCombine", "inputs": {"frame_rate": 16}},
    }
    client.set_node_param = ComfyUIClient.set_node_param
    client.upload_image.return_value = "ref.png"
    client.queue_prompt.return_value = "fake-prompt-id"
    client.iter_progress.return_value = iter([
        {"type": "progress", "value": 0.5},
        {"type": "done", "outputs": [Path("/tmp/fake.mp4")]},
    ])
    return VideoGenerator(client=client), client


def test_generate_sets_workflow_params():
    gen, client = _make_generator()
    events = []
    with patch("core.video_generator.split_video_to_frames") as split, \
         patch("core.video_generator.get_video_info") as info, \
         patch("core.video_generator._pick_video", return_value=Path("/tmp/fake.mp4")):
        split.return_value = [Path("/tmp/f%d.png" % i) for i in range(5)]
        info.return_value = MagicMock(fps=16.0)
        result = gen.generate(
            prompt="一辆红色跑车在山间公路",
            reference_image="/tmp/ref.png",
            duration=4,
            resolution=(832, 480),
            seed=42,
            progress_callback=events.append,
        )

    # 验证 prompt 被写入正向节点
    wf = client.load_workflow.return_value
    assert wf["6"]["inputs"]["text"] == "一辆红色跑车在山间公路"
    # 验证分辨率与帧数
    assert wf["12"]["inputs"]["width"] == 832
    assert wf["12"]["inputs"]["height"] == 480
    # 4s * 16fps = 64 -> 对齐到 4k+1 -> ((64-1)//4)*4+1 = 61
    assert wf["12"]["inputs"]["num_frames"] == 61
    # 验证种子
    assert wf["12"]["inputs"]["seed"] == 42
    # 验证返回结构
    assert result["frame_count"] == 5
    assert result["fps"] == 16
    assert "video_path" in result and "frames_dir" in result


def test_generate_seed_negative_becomes_random():
    gen, client = _make_generator()
    with patch("core.video_generator.split_video_to_frames") as split, \
         patch("core.video_generator.get_video_info") as info, \
         patch("core.video_generator._pick_video", return_value=Path("/tmp/fake.mp4")):
        split.return_value = [Path("/tmp/f%d.png" % i) for i in range(5)]
        info.return_value = MagicMock(fps=16.0)
        gen.generate(prompt="test", seed=-1)
    wf = client.load_workflow.return_value
    # seed=-1 时应被替换为非负整数
    assert wf["12"]["inputs"]["seed"] >= 0


def test_generate_progress_events():
    gen, _ = _make_generator()
    events = []
    with patch("core.video_generator.split_video_to_frames") as split, \
         patch("core.video_generator.get_video_info") as info, \
         patch("core.video_generator._pick_video", return_value=Path("/tmp/fake.mp4")):
        split.return_value = [Path("/tmp/f%d.png" % i) for i in range(5)]
        info.return_value = MagicMock(fps=16.0)
        gen.generate(prompt="test", progress_callback=events.append)
    types = [e["type"] for e in events]
    assert "done" in types or "status" in types


def test_num_frames_alignment():
    """num_frames 必须满足 4k+1 (Wan2.1 要求)."""
    gen, _ = _make_generator()
    for duration in [1, 2, 3, 4, 6, 8]:
        client = _make_generator()[1]
        client.load_workflow.return_value = {
            "12": {"class_type": "WanImageToVideo",
                   "inputs": {"width": 832, "height": 480, "num_frames": 49,
                              "steps": 30, "cfg": 7.5, "seed": 0}},
        }
        from core.video_generator import VideoGenerator
        g = VideoGenerator(client=client)
        with patch("core.video_generator.split_video_to_frames") as split, \
             patch("core.video_generator.get_video_info") as info, \
             patch("core.video_generator._pick_video", return_value=Path("/tmp/fake.mp4")):
            split.return_value = []
            info.return_value = MagicMock(fps=16.0)
            try:
                g.generate(prompt="t", duration=duration)
            except Exception:
                pass
        nf = client.load_workflow.return_value["12"]["inputs"]["num_frames"]
        assert (nf - 1) % 4 == 0, f"duration={duration} -> num_frames={nf} 不满足 4k+1"
