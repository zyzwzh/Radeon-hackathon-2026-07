"""图像处理工具.

mask 处理、羽化、光流 warp 后的混合、SSIM 评估等。
供 frame_editor 与 edit_propagator 共用。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------- #
# Mask 操作
# ---------------------------------------------------------------------- #
def normalize_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """将任意 mask 二值化为 {0, 255} uint8.

    接受单通道或含 alpha 的 RGBA; 若为彩色图取最大通道。
    """
    if mask.ndim == 3:
        if mask.shape[2] == 4:
            mask = mask[:, :, 3]  # alpha
        else:
            mask = mask.max(axis=2)
    mask = mask.astype(np.uint8)
    _, binary = cv2.threshold(mask, threshold, 255, cv2.THRESH_BINARY)
    return binary


def dilate_mask(mask: np.ndarray, pixels: int = 5) -> np.ndarray:
    """膨胀 mask (扩大编辑区域)."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (pixels * 2 + 1, pixels * 2 + 1)
    )
    return cv2.dilate(mask, kernel, iterations=1)


def erode_mask(mask: np.ndarray, pixels: int = 5) -> np.ndarray:
    """腐蚀 mask (缩小编辑区域)."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (pixels * 2 + 1, pixels * 2 + 1)
    )
    return cv2.erode(mask, kernel, iterations=1)


def feather_mask(mask: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """对 mask 边缘做高斯羽化, 返回 [0, 255] 的软 mask."""
    blurred = cv2.GaussianBlur(
        mask.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma,
    )
    return np.clip(blurred, 0, 255).astype(np.uint8)


def mask_to_alpha(mask: np.ndarray) -> np.ndarray:
    """mask 归一化到 [0, 1] float."""
    return mask.astype(np.float32) / 255.0


# ---------------------------------------------------------------------- #
# 混合
# ---------------------------------------------------------------------- #
def alpha_blend(base: np.ndarray, overlay: np.ndarray,
                mask: np.ndarray) -> np.ndarray:
    """按 mask 将 overlay 混合到 base 上.

    三者尺寸需一致。mask 为单通道 (0-255)。
    """
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    a = mask_to_alpha(mask)
    if a.ndim == 2:
        a = a[:, :, None]
    base_f = base.astype(np.float32)
    over_f = overlay.astype(np.float32)
    out = base_f * (1 - a) + over_f * a
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_feather_blend(
    base: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
    sigma: float = 5.0,
) -> np.ndarray:
    """带高斯羽化的混合 (mask 边缘软化后再混合)."""
    soft = feather_mask(mask, sigma=sigma)
    return alpha_blend(base, overlay, soft)


# ---------------------------------------------------------------------- #
# 光流 warp
# ---------------------------------------------------------------------- #
def warp_by_flow(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """按光流 warp 图像 (后向采样).

    flow 为 (H, W, 2) 的 (dx, dy) 偏移场, 表示 ``image`` 中每个像素
    在目标坐标系中的位移 (即像素 p 移动到 p + flow(p))。
    为了在目标坐标系重建图像, 目标位置 X 处采样源位置 ``X - flow(X)``。
    """
    h, w = image.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x - flow[..., 0]).astype(np.float32)
    map_y = (grid_y - flow[..., 1]).astype(np.float32)
    return cv2.remap(
        image, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def forward_backward_consistency(flow_fwd: np.ndarray,
                                 flow_bwd: np.ndarray,
                                 threshold: float = 1.0) -> np.ndarray:
    """前后向光流一致性检查, 返回可靠性 mask (255=可靠).

    一致像素: ``|F(x) + B(x + F(x))| < threshold``。
    """
    h, w = flow_fwd.shape[:2]
    warped_bwd = warp_by_flow(flow_bwd, flow_fwd)
    diff = flow_fwd + warped_bwd
    mag = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)
    reliable = (mag < threshold).astype(np.uint8) * 255
    return reliable


# ---------------------------------------------------------------------- #
# 结构提取 (ControlNet 预处理)
# ---------------------------------------------------------------------- #
def extract_canny(image: np.ndarray,
                  low_threshold: float = 0.4,
                  high_threshold: float = 0.8) -> np.ndarray:
    """提取 Canny 边缘 (输入 RGB, 返回单通道边缘图 0-255)."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    lt = int(low_threshold * 255)
    ht = int(high_threshold * 255)
    edges = cv2.Canny(gray, lt, ht)
    return edges


def extract_depth(image: np.ndarray) -> np.ndarray:
    """简化深度估计 (MiDaS 由 ComfyUI 节点处理; 此处仅占位回退).

    本地回退使用灰度图作为弱深度近似, 真正深度图由 ComfyUI
    ``MiDaS-DepthMapPreprocessor`` 节点产生。
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


# ---------------------------------------------------------------------- #
# 质量评估
# ---------------------------------------------------------------------- #
def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """计算两图的整体 SSIM (0-1)."""
    from skimage.metrics import structural_similarity as ssim

    if img_a.ndim == 3:
        img_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
    if img_b.ndim == 3:
        img_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)
    return float(ssim(img_a, img_b, data_range=255))


def compute_local_ssim(img_a: np.ndarray, img_b: np.ndarray,
                       mask: np.ndarray | None = None) -> float:
    """在 mask 区域内计算 SSIM; mask 为 None 时同 compute_ssim."""
    if mask is None:
        return compute_ssim(img_a, img_b)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    ys, xs = np.where(mask > 127)
    if len(xs) < 4:
        return 0.0
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    a = img_a[y0:y1 + 1, x0:x1 + 1]
    b = img_b[y0:y1 + 1, x0:x1 + 1]
    return compute_ssim(a, b)


# ---------------------------------------------------------------------- #
# IO
# ---------------------------------------------------------------------- #
def save_mask(mask: np.ndarray, path: str | Path) -> Path:
    """保存 mask 为 PNG (单通道)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    cv2.imwrite(str(path), mask)
    return path


def load_rgb(path: str | Path) -> np.ndarray:
    """读取图像为 RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"读取失败: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
