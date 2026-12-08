"""Render 3DGS hole + streaky-Gaussian masks along the ml-sharp camera trajectory."""

from __future__ import annotations

import copy
import dataclasses
import logging
from pathlib import Path

import click
import cv2
import numpy as np
import torch

from sharp.utils import camera, gsplat
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply

LOGGER = logging.getLogger(__name__)

def get_anchor_indices(trajectory) -> list[int]:
    """從相機軌跡中找出 X/Y 偏移量最大的 4 個極端視角 index"""
    pts = np.array([
        p.detach().cpu().numpy() if torch.is_tensor(p) else np.asarray(p)
        for p in trajectory
    ])
    # 兼容 (N, 3) 或 (N, 1, 3)
    pts = pts.reshape(len(trajectory), -1)
    indices = {
        int(np.argmin(pts[:, 0])),  # 最左
        int(np.argmax(pts[:, 0])),  # 最右
        int(np.argmin(pts[:, 1])),  # 最下
        int(np.argmax(pts[:, 1])),  # 最上
    }
    return sorted(indices)

def get_streaky_mask_3d(
    scales: torch.Tensor,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
) -> torch.Tensor:
    """在 3D 空間抓出拉絲 / 針狀變形的 Gaussian"""
    s_max = scales.max(dim=-1).values
    s_min = scales.min(dim=-1).values.clamp(min=1e-6)
    ratio = s_max / s_min
    scale_limit = torch.quantile(s_max, max_scale_percentile / 100.0)
    return (ratio > ratio_thresh) | (s_max > scale_limit)


def filter_streaky_gaussians(
    gaussians: Gaussians3D,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
) -> Gaussians3D:
    """建立一份將拉絲 Gaussian 的 opacity 歸零的複本（不更動原始物件）"""
    # ml-sharp 的 Gaussians3D 通常用 singular_values 存軸長，保留 scales 相容
    scales = getattr(gaussians, "singular_values", None)
    if scales is None:
        scales = getattr(gaussians, "scales")

    is_streaky = get_streaky_mask_3d(scales, ratio_thresh, max_scale_percentile)
    LOGGER.info(
        "過濾掉的拉絲 Gaussian 數量: %d / %d (%.2f%%)",
        int(is_streaky.sum().item()),
        is_streaky.numel(),
        100.0 * is_streaky.float().mean().item(),
    )

    new_opacities = gaussians.opacities.clone()
    new_opacities[is_streaky] = 0.0
    if dataclasses.is_dataclass(gaussians):
        return dataclasses.replace(gaussians, opacities=new_opacities)
    elif hasattr(gaussians, "_replace"):  # NamedTuple
        return gaussians._replace(opacities=new_opacities)
    else:  # 一般 class
        g_copy = copy.copy(gaussians)
        g_copy.opacities = new_opacities
        return g_copy
    #return dataclasses.replace(gaussians, opacities=new_opacities)


def postprocess_mask(
    mask_bool: np.ndarray, open_ksize: int = 3, dilate_ksize: int = 11
) -> np.ndarray:
    """形態學後處理：開運算去雜訊 -> 膨脹吃掉軟邊"""
    mask_u8 = mask_bool.astype(np.uint8) * 255
    if open_ksize > 0:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
    if dilate_ksize > 0:
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
        mask_u8 = cv2.dilate(mask_u8, k_dilate, iterations=1)
    return mask_u8


def overlay_mask_red(rgb: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """將 Mask 以半透明紅色疊加在原圖上"""
    vis = rgb.copy()
    red_layer = np.zeros_like(rgb)
    red_layer[..., 0] = 255
    m = mask_u8 > 127
    vis[m] = (vis[m] * (1.0 - alpha) + red_layer[m] * alpha).astype(np.uint8)
    return vis


def extract_alpha(rendering_output) -> np.ndarray:
    """從 GSplatRenderer 輸出安全取出 (H, W) 的 alpha 陣列"""
    alpha_tensor = getattr(rendering_output, "alpha", None)
    if alpha_tensor is None:
        raise AttributeError(
            f"rendering_output 沒有 alpha 屬性，現有屬性: {dir(rendering_output)}"
        )
    # 轉成 (H, W) numpy float
    return alpha_tensor[0].squeeze().detach().cpu().numpy()


def render_masks(
    gaussians: Gaussians3D,
    metadata: SceneMetaData,
    output_dir: Path,
    params: camera.TrajectoryParams,
    step: int = 10,
    tau_alpha: float = 0.90,
    ratio_thresh: float = 15.0,
) -> None:
    (width, height) = metadata.resolution_px
    f_px = metadata.focal_length_px
    device = torch.device("cuda")

    output_dir.mkdir(parents=True, exist_ok=True)

    intrinsics = torch.tensor(
        [
            [f_px, 0, (width - 1) / 2.0, 0],
            [0, f_px, (height - 1) / 2.0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        device=device,
        dtype=torch.float32,
    )
    camera_model = camera.create_camera_model(
        gaussians, intrinsics, resolution_px=metadata.resolution_px
    )
    trajectory = camera.create_eye_trajectory(
        gaussians, params, resolution_px=metadata.resolution_px, f_px=f_px
    )
    renderer = gsplat.GSplatRenderer(color_space=metadata.color_space)

    gaussians_gpu = gaussians.to(device)
    gaussians_filtered_gpu = filter_streaky_gaussians(
        gaussians_gpu, ratio_thresh=ratio_thresh
    )

    '''
    for idx, eye_position in enumerate(trajectory):
        if idx % step != 0:
            continue
    '''
    anchor_indices = get_anchor_indices(trajectory)
    LOGGER.info("自動選取的極端關鍵視角 index: %s", anchor_indices)

    for idx in anchor_indices:

        eye_position = trajectory[idx]
        camera_info = camera_model.compute(eye_position)
        ext = camera_info.extrinsics[None].to(device)
        intr = camera_info.intrinsics[None].to(device)

        with torch.no_grad():
            out_orig = renderer(
                gaussians_gpu,
                extrinsics=ext,
                intrinsics=intr,
                image_width=camera_info.width,
                image_height=camera_info.height,
            )
            out_filt = renderer(
                gaussians_filtered_gpu,
                extrinsics=ext,
                intrinsics=intr,
                image_width=camera_info.width,
                image_height=camera_info.height,
            )

        rgb_orig = (
            (out_orig.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0)
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )
        alpha_orig = extract_alpha(out_orig)
        alpha_filt = extract_alpha(out_filt)

        mask_alpha_only = (alpha_orig < tau_alpha).astype(np.uint8) * 255
        mask_final = postprocess_mask(
            alpha_filt < tau_alpha, open_ksize=3, dilate_ksize=11
        )

        vis_alpha = overlay_mask_red(rgb_orig, mask_alpha_only)
        vis_final = overlay_mask_red(rgb_orig, mask_final)
        comparison = np.concatenate([rgb_orig, vis_alpha, vis_final], axis=1)

        '''
        cv2.imwrite(
            str(output_dir / f"comp_{idx:03d}.png"),
            cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(str(output_dir / f"mask_{idx:03d}.png"), mask_final)
        '''

        cv2.imwrite(
            str(output_dir / f"rgb_{idx:03d}.png"),
            cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(output_dir / f"comp_{idx:03d}.png"),
            cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(str(output_dir / f"mask_{idx:03d}.png"), mask_final)

    LOGGER.info("完成！結果已存至: %s", output_dir)


@click.command()
@click.option("-i", "--input-path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("-o", "--output-path", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--step", type=int, default=10, show_default=True, help="每隔幾幀輸出一次對比圖")
@click.option("--tau-alpha", type=float, default=0.90, show_default=True)
@click.option("--ratio-thresh", type=float, default=15.0, show_default=True)
def main(
    input_path: Path,
    output_path: Path,
    max_disparity: float,
    step: int,
    tau_alpha: float,
    ratio_thresh: float,
):
    logging_utils.configure(logging.INFO)
    if not torch.cuda.is_available():
        LOGGER.error("Requires CUDA.")
        exit(1)

    params = camera.TrajectoryParams(max_disparity=max_disparity)
    scene_paths = [input_path] if input_path.suffix == ".ply" else list(input_path.glob("*.ply"))

    for scene_path in scene_paths:
        LOGGER.info("Processing %s", scene_path)
        gaussians, metadata = load_ply(scene_path)
        render_masks(
            gaussians=gaussians,
            metadata=metadata,
            output_dir=output_path / f"{scene_path.stem}_masks",
            params=params,
            step=step,
            tau_alpha=tau_alpha,
            ratio_thresh=ratio_thresh,
        )


if __name__ == "__main__":
    main()