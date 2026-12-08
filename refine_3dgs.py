"""Test-time 3DGS refinement: Depth inpainting -> Unproject new Gaussians -> gsplat optimization."""

from __future__ import annotations

import logging
from pathlib import Path

from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply, save_ply
import click
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sharp.utils import camera, gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply

LOGGER = logging.getLogger(__name__)


def inpaint_depth(depth: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """用 OpenCV Telea 演算法將周圍已知深度平滑延拓進 Mask 區域"""
    valid = (mask_u8 < 127) & (depth > 1e-3) & np.isfinite(depth)
    if not np.any(valid):
        return np.full_like(depth, 2.0, dtype=np.float32)

    d_min = float(np.percentile(depth[valid], 1))
    d_max = float(np.percentile(depth[valid], 99))
    d_range = max(d_max - d_min, 1e-4)

    # cv2.inpaint 需要 uint8，先正規化到 [0, 255]
    depth_norm = np.clip((depth - d_min) / d_range, 0.0, 1.0)
    depth_u8 = (depth_norm * 255.0).astype(np.uint8)

    inpaint_mask = (mask_u8 > 127).astype(np.uint8) * 255
    depth_filled_u8 = cv2.inpaint(depth_u8, inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    depth_filled = (depth_filled_u8.astype(np.float32) / 255.0) * d_range + d_min
    # 僅替換 Mask 區域，保留原本精確深度
    out = depth.copy()
    out[mask_u8 > 127] = depth_filled[mask_u8 > 127]
    return out


def unproject_masked_pixels(
    rgb_u8: np.ndarray,
    depth: np.ndarray,
    mask_u8: np.ndarray,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    stride: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """將 Mask 內的像素依延拓深度反投影回 3D 世界座標，回傳 (means, colors, scales)"""
    device = extrinsics.device
    H, W = mask_u8.shape

    # 降採樣避免一次塞入過多冗餘點
    ys, xs = np.where(mask_u8[::stride, ::stride] > 127)
    ys = ys * stride
    xs = xs * stride
    if len(xs) == 0:
        return (
            torch.empty((0, 3), device=device),
            torch.empty((0, 3), device=device),
            torch.empty((0, 3), device=device),
        )

    z = torch.tensor(depth[ys, xs], dtype=torch.float32, device=device).clamp(min=0.1)
    u = torch.tensor(xs, dtype=torch.float32, device=device)
    v = torch.tensor(ys, dtype=torch.float32, device=device)

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    # 相機座標系
    x_cam = (u - cx) * z / fx
    y_cam = (v - cy) * z / fy
    pts_cam = torch.stack([x_cam, y_cam, z, torch.ones_like(z)], dim=-1)  # (M, 4)

    # 轉回世界座標系 (C2W = inv(W2C))
    c2w = torch.linalg.inv(extrinsics)
    pts_world = (pts_cam @ c2w.T)[:, :3]  # (M, 3)

    # 顏色 [0, 1]
    colors = torch.tensor(rgb_u8[ys, xs], dtype=torch.float32, device=device) / 255.0

    # 依據像素在該深度的實體尺寸初始化 Gaussian 軸長
    base_scale = (z / fx) * stride * 0.85
    scales = base_scale[:, None].repeat(1, 3)

    return pts_world, colors, scales


def concat_gaussians(
    orig: Gaussians3D,
    new_means: torch.Tensor,
    new_scales: torch.Tensor,
    new_quats: torch.Tensor,
    new_colors: torch.Tensor,
    new_opacities: torch.Tensor,
) -> Gaussians3D:
    """自動相容 (1, N, C) 或 (N, C) 維度，將新點併入原始 Gaussians3D"""
    has_batch = orig.mean_vectors.ndim == 3
    if has_batch:
        new_means = new_means[None]
        new_scales = new_scales[None]
        new_quats = new_quats[None]
        new_colors = new_colors[None]
        new_opacities = new_opacities[None]
        cat_dim = 1
    else:
        cat_dim = 0

    return orig._replace(
        mean_vectors=torch.cat([orig.mean_vectors, new_means], dim=cat_dim),
        singular_values=torch.cat([orig.singular_values, new_scales], dim=cat_dim),
        quaternions=torch.cat([orig.quaternions, new_quats], dim=cat_dim),
        colors=torch.cat([orig.colors, new_colors], dim=cat_dim),
        opacities=torch.cat([orig.opacities, new_opacities], dim=cat_dim),
    )


@click.command()
@click.option("-p", "--ply-path", type=click.Path(exists=True, path_type=Path), required=True, help="原始 .ply 路徑")
@click.option("-m", "--mask-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True, help="render_mask.py 輸出資料夾")
@click.option("-l", "--lama-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True, help="run_lama.py 輸出資料夾")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True, help="結果輸出資料夾")
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--steps", type=int, default=250, show_default=True, help="3DGS 微調步數")
@click.option("--stride", type=int, default=3, show_default=True, help="反投影補點降採樣間隔")
@click.option("--lr", type=float, default=0.01, show_default=True, help="學習率")
def main(
    ply_path: Path,
    mask_dir: Path,
    lama_dir: Path,
    output_dir: Path,
    max_disparity: float,
    steps: int,
    stride: int,
    lr: float,
):
    logging_utils.configure(logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 載入原始 3DGS 與相機軌跡
    gaussians, metadata = load_ply(ply_path)
    gaussians_gpu = gaussians.to(device)
    (width, height) = metadata.resolution_px
    f_px = metadata.focal_length_px

    intrinsics_base = torch.tensor(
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
        gaussians, intrinsics_base, resolution_px=metadata.resolution_px
    )
    params = camera.TrajectoryParams(max_disparity=max_disparity)
    trajectory = camera.create_eye_trajectory(
        gaussians, params, resolution_px=metadata.resolution_px, f_px=f_px
    )
    renderer = gsplat.GSplatRenderer(color_space=metadata.color_space)

    # 2. 取得第 0 幀（原始安全視角）作為錨點，防止微調破壞原圖
    cam0 = camera_model.compute(trajectory[0])
    ext0 = cam0.extrinsics[None].to(device)
    intr0 = cam0.intrinsics[None].to(device)
    with torch.no_grad():
        anchor_rgb = renderer(
            gaussians_gpu, extrinsics=ext0, intrinsics=intr0,
            image_width=cam0.width, image_height=cam0.height
        ).color[0].detach()  # (3, H, W)

    # 3. 讀取所有 LaMa 修補關鍵視角並反投影補點
    inpaint_files = sorted(
        list(lama_dir.glob("inpaint_*.png")) + list(lama_dir.glob("inpaint_*.jpg"))
    )
    #inpaint_files = sorted(lama_dir.glob("inpaint_*.png"))
    if not inpaint_files:
        LOGGER.error("在 %s 找不到 inpaint_*.png", lama_dir)
        return

    views = []
    all_new_means, all_new_colors, all_new_scales = [], [], []

    for inp_path in inpaint_files:
        idx = int(inp_path.stem.replace("inpaint_", ""))
        mask_path = mask_dir / f"mask_{idx:03d}.png"
        if not mask_path.exists() or idx >= len(trajectory):
            continue

        cam_info = camera_model.compute(trajectory[idx])
        ext = cam_info.extrinsics.to(device)
        intr = cam_info.intrinsics.to(device)

        with torch.no_grad():
            out_orig = renderer(
                gaussians_gpu, extrinsics=ext[None], intrinsics=intr[None],
                image_width=cam_info.width, image_height=cam_info.height
            )
        depth_np = out_orig.depth[0].squeeze().cpu().numpy()

        #rgb_u8 = cv2.cvtColor(cv2.imread(str(inp_path)), cv2.COLOR_BGR2RGB)
        #mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        rgb_u8 = cv2.cvtColor(cv2.imread(str(inp_path)), cv2.COLOR_BGR2RGB)
        if rgb_u8.shape[1] != cam_info.width or rgb_u8.shape[0] != cam_info.height:
            rgb_u8 = cv2.resize(rgb_u8, (cam_info.width, cam_info.height), interpolation=cv2.INTER_LANCZOS4)

        mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        # 填平遮罩內部小洞，確保整塊修補區域都能完整反投影成 3D 點
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_close)

        # 深度延拓 + 反投影補點
        depth_filled = inpaint_depth(depth_np, mask_u8)
        pts, cols, scs = unproject_masked_pixels(
            rgb_u8, depth_filled, mask_u8, ext, intr, stride=stride
        )
        all_new_means.append(pts)
        all_new_colors.append(cols)
        all_new_scales.append(scs)

        target_rgb = torch.tensor(rgb_u8, dtype=torch.float32, device=device).permute(2, 0, 1) / 255.0
        views.append({
            "idx": idx,
            "ext": ext[None],
            "intr": intr[None],
            "w": cam_info.width,
            "h": cam_info.height,
            "target_rgb": target_rgb,
        })

    init_means = torch.cat(all_new_means, dim=0)
    init_colors = torch.cat(all_new_colors, dim=0)
    init_scales = torch.cat(all_new_scales, dim=0)
    M = len(init_means)
    LOGGER.info("從 %d 個關鍵視角反投影生成了 %d 個新 Gaussians", len(views), M)

    # 4. 建立可微調參數（只優化新生成的 Gaussians，凍結原本的點）
    p_means = torch.nn.Parameter(init_means.clone())
    p_log_scales = torch.nn.Parameter(torch.log(init_scales.clamp(min=1e-5)))
    init_quats = torch.zeros((M, 4), device=device)
    init_quats[:, 0] = 1.0
    p_quats = torch.nn.Parameter(init_quats)
    p_colors_logit = torch.nn.Parameter(torch.logit(init_colors.clamp(0.01, 0.99)))
    p_opacities_logit = torch.nn.Parameter(torch.full((M,), 1.5, device=device))  # sigmoid(1.5) ≈ 0.82

    optimizer = torch.optim.Adam([
        {"params": [p_means], "lr": lr * 0.2},
        {"params": [p_log_scales], "lr": lr * 0.5},
        {"params": [p_quats], "lr": lr * 0.5},
        {"params": [p_colors_logit], "lr": lr * 2.0},
        {"params": [p_opacities_logit], "lr": lr * 2.0},
    ])

    # 5. 短步數 3DGS 微調
    LOGGER.info("開始 3DGS 微調 (%d steps)...", steps)
    for step in range(1, steps + 1):
        optimizer.zero_grad()

        cur_scales = torch.exp(p_log_scales).clamp(max=0.5)
        cur_quats = F.normalize(p_quats, dim=-1)
        cur_colors = torch.sigmoid(p_colors_logit)
        cur_opacities = torch.sigmoid(p_opacities_logit)

        combined_gs = concat_gaussians(
            gaussians_gpu, p_means, cur_scales, cur_quats, cur_colors, cur_opacities
        )

        # 隨機抽一個關鍵視角算 Loss
        v = views[step % len(views)]
        pred_rgb = renderer(
            combined_gs, extrinsics=v["ext"], intrinsics=v["intr"],
            image_width=v["w"], image_height=v["h"]
        ).color[0]
        loss_view = F.l1_loss(pred_rgb, v["target_rgb"])

        # 每 2 步加上原始第 0 幀的錨點 Loss，鎖住原圖清晰度
        loss_anchor = torch.tensor(0.0, device=device)
        if step % 2 == 0:
            pred_anchor = renderer(
                combined_gs, extrinsics=ext0, intrinsics=intr0,
                image_width=cam0.width, image_height=cam0.height
            ).color[0]
            loss_anchor = F.l1_loss(pred_anchor, anchor_rgb) * 2.0

        loss = loss_view + loss_anchor
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == 1:
            LOGGER.info("Step %3d/%d | view_L1: %.4f | anchor_L1: %.4f", step, steps, loss_view.item(), loss_anchor.item())

    # 6. 組合最終 Gaussians 並直接渲染成影片
    with torch.no_grad():
        final_gs = concat_gaussians(
            gaussians_gpu,
            p_means.detach(),
            torch.exp(p_log_scales.detach()).clamp(max=0.5),
            F.normalize(p_quats.detach(), dim=-1),
            torch.sigmoid(p_colors_logit.detach()),
            torch.sigmoid(p_opacities_logit.detach()),
        )

    refined_ply_path = output_dir / f"{ply_path.stem}_refined.ply"
    try:
        save_ply(final_gs.to("cpu"), f_px, (height, width), refined_ply_path)
        LOGGER.info("已存出修補後的 3DGS: %s", refined_ply_path)
    except TypeError as e:
        LOGGER.warning("save_ply 參數簽名不符 (%s)，請檢查 sharp/utils/gaussians.py 的 save_ply 定義", e)

    video_path = output_dir / f"{ply_path.stem}_refined.mp4"
    LOGGER.info("渲染修補後影片至 %s ...", video_path)
    video_writer = io.VideoWriter(video_path)
    with torch.no_grad():
        for eye_position in trajectory:
            cam_info = camera_model.compute(eye_position)
            out = renderer(
                final_gs,
                extrinsics=cam_info.extrinsics[None].to(device),
                intrinsics=cam_info.intrinsics[None].to(device),
                image_width=cam_info.width,
                image_height=cam_info.height,
            )
            color = (out.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).to(dtype=torch.uint8)
            depth = out.depth[0]
            video_writer.add_frame(color, depth)
    video_writer.close()
    LOGGER.info("全部完成！請檢視影片: %s", video_path)


if __name__ == "__main__":
    main()