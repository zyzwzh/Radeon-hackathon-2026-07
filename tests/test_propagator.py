"""测试编辑传播引擎.

部分测试用 mock RAFT (避免依赖 torch); 一个端到端测试在 torch 可用时运行。
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from utils.image_utils import warp_by_flow


def _make_propagator_with_mock_flow():
    """构造一个 Propagator, compute_flow 被 mock 为常量位移."""
    from core.edit_propagator import EditPropagator
    prop = EditPropagator.__new__(EditPropagator)
    prop.cfg = MagicMock(
        propagation_range=3, feather_sigma=5.0,
        ssim_threshold=0.6, raft_model_path="",
    )
    prop.device = "cpu"
    prop._raft = MagicMock()  # 跳过真实加载

    def fake_flow(a, b):
        h, w = a.shape[:2]
        # 简单常量位移 (0.5px), 保证一致性检查通过
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = 0.5
        return flow

    prop.compute_flow = fake_flow
    return prop


def _make_frames(tmp_path: Path, n: int = 7):
    """创建 n 帧测试序列, 每帧为不同灰度的方块."""
    from core.frame_utils import frame_name
    d = tmp_path / "frames"
    d.mkdir()
    paths = []
    for i in range(1, n + 1):
        img = np.full((80, 80, 3), 100, dtype=np.uint8)
        # 每帧中央放一个不同颜色的方块, 模拟运动
        cv2.rectangle(img, (30, 30), (50, 50),
                      (i * 30, 0, 0), -1)
        p = d / frame_name(i)
        cv2.imwrite(str(p), img)
        paths.append(p)
    return d, paths


def test_propagate_creates_outputs_for_all_targets(tmp_path: Path):
    prop = _make_propagator_with_mock_flow()
    frames_dir, frames = _make_frames(tmp_path, n=9)

    # 关键帧第 5 帧, 编辑后中央变蓝
    edited = tmp_path / "edited_5.png"
    edited_img = np.full((80, 80, 3), 100, dtype=np.uint8)
    cv2.rectangle(edited_img, (30, 30), (50, 50), (0, 0, 255), -1)
    cv2.imwrite(str(edited), edited_img)

    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[30:50, 30:50] = 255

    # 把会话目录固定到 tmp_path
    with patch("core.edit_propagator.ensure_session_dirs") as ed, \
         patch("core.edit_propagator.list_frames",
               return_value=sorted(frames_dir.glob("frame_*.png"))), \
         patch("core.edit_propagator.read_frame", side_effect=_read_patch), \
         patch("core.edit_propagator.write_frame", side_effect=_write_patch), \
         patch("core.edit_propagator.PROPAGATED_DIR", tmp_path / "prop"):
        ed.return_value = {"propagated": tmp_path / "prop"}
        (tmp_path / "prop").mkdir(exist_ok=True)

        # read_frame 需要能读真实文件 (用于 orig 与 edited)
        from utils.video_utils import read_frame as real_read
        with patch("core.edit_propagator.read_frame", side_effect=real_read):
            result = prop.propagate(
                edited_frame_path=str(edited),
                original_frames_dir=str(frames_dir),
                frame_index=5,
                mask=mask,
                propagation_range=3,
                session_id="test",
            )

    # 应覆盖前后各 3 帧 + 关键帧 = 7 帧
    assert len(result["propagated_indices"]) == 7
    assert 5 in result["propagated_indices"]
    assert 2 in result["propagated_indices"] and 8 in result["propagated_indices"]
    # 边界外的帧不应被传播
    assert 1 not in result["propagated_indices"]
    assert 9 not in result["propagated_indices"]


def test_propagate_respects_range_bounds(tmp_path: Path):
    prop = _make_propagator_with_mock_flow()
    frames_dir, _ = _make_frames(tmp_path, n=5)

    edited = tmp_path / "edited_1.png"  # 第 1 帧 (左边界)
    cv2.imwrite(str(edited), np.full((80, 80, 3), 200, dtype=np.uint8))
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:60, 20:60] = 255

    from utils.video_utils import read_frame as real_read
    result = prop.propagate(
        edited_frame_path=str(edited),
        original_frames_dir=str(frames_dir),
        frame_index=1,
        mask=mask,
        propagation_range=8,  # 但只有右边有帧
        session_id="test",
    )
    # 只能向后传播到第 2-5 帧 + 关键帧 = 5 帧
    assert len(result["propagated_indices"]) == 5


def test_warp_by_flow_preserves_masked_region():
    """warp 后的编辑区域应大致保留编辑内容."""
    base = np.zeros((60, 60, 3), dtype=np.uint8)
    overlay = np.full((60, 60, 3), 255, dtype=np.uint8)
    flow = np.zeros((60, 60, 2), dtype=np.float32)
    warped = warp_by_flow(overlay, flow)
    # 零位移, warp 后保持白色
    assert warped[30, 30, 0] == 255


@pytest.mark.skipif(
    not _torch_available(),
    reason="torch 不可用, 跳过 RAFT 端到端测试",
)
def test_propagator_real_raft_flow(tmp_path: Path):
    """torch 可用时, 验证 RAFT 真实加载与光流计算 (CPU 慢, 小图)."""
    import torch
    from core.edit_propagator import EditPropagator
    prop = EditPropagator(device="cpu")
    a = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    b = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    flow = prop.compute_flow(a, b)
    assert flow.shape == (64, 64, 2)
    assert flow.dtype == np.float32


def _torch_available() -> bool:
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


def _read_patch(p):
    from utils.video_utils import read_frame
    return read_frame(p)


def _write_patch(p, img):
    from utils.video_utils import write_frame
    return write_frame(p, img)
