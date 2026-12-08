"""Recursive SHARP Fusion: Scale-align & crop a second SHARP .ply into the original scene."""

from __future__ import annotations

import logging
from pathlib import Path

import click
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sharp.utils import camera, gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, load_ply, save_ply

LOGGER = logging.getLogger(__name__)

def get_streaky_mask_3d(
    scales: torch.Tensor,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
) -> torch.Tensor:
    s_max = scales.max(dim=-1).values
    s_min = scales.min(dim=-1).values.clamp(min=1e-6)
    ratio = s_max / s_min
    scale_limit = torch.quantile(s_max, max_scale_percentile / 100.0)
    return (ratio > ratio_thresh) | (s_max > scale_limit)


def rebuild_gs(template: Gaussians3D, means, scales, quats, colors, opacities) -> Gaussians3D:
    """依原本是否帶 batch 維度，重新打包 Gaussians3D"""
    if template.mean_vectors.ndim == 3:
        return template._replace(
            mean_vectors=means[None],
            singular_values=scales[None],
            quaternions=quats[None],
            colors=colors[None],
            opacities=opacities[None],
        )
    return template._replace(
        mean_vectors=means,
        singular_values=scales,
        quaternions=quats,
        colors=colors,
        opacities=opacities,
    )

def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """將 (3, 3) 旋轉矩陣轉為 (4,) 四元數 (w, x, y, z)"""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = torch.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = torch.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = torch.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = torch.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = torch.stack([w, x, y, z])
    return F.normalize(q, dim=-1)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """四元數乘法 (w, x, y, z)，支援廣播"""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def squeeze_gs(gs: Gaussians3D):
    """取出 (N, C) 形式的張量，方便裁切與座標轉換"""
    if gs.mean_vectors.ndim == 3:
        return (
            gs.mean_vectors[0],
            gs.singular_values[0],
            gs.quaternions[0],
            gs.colors[0],
            gs.opacities[0],
        )
    return gs.mean_vectors, gs.singular_values, gs.quaternions, gs.colors, gs.opacities


def concat_gaussians(
    orig: Gaussians3D,
    new_means: torch.Tensor,
    new_scales: torch.Tensor,
    new_quats: torch.Tensor,
    new_colors: torch.Tensor,
    new_opacities: torch.Tensor,
) -> Gaussians3D:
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
@click.option("-p", "--orig-ply", type=click.Path(exists=True, path_type=Path), required=True, help="原始場景 .ply")
@click.option("-n", "--new-ply", type=click.Path(exists=True, path_type=Path), required=True, help="修補圖跑 SHARP 產出的新 .ply")
@click.option("-i", "--inpaint-img", type=click.Path(exists=True, path_type=Path), required=True, help="修補後的 2D 圖片")
@click.option("-m", "--mask-img", type=click.Path(exists=True, path_type=Path), required=True, help="對應的二值遮罩")
@click.option("--frame-idx", type=int, required=True, help="這張修補圖對應的軌跡幀編號 (例如 44)")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--steps", type=int, default=150, show_default=True, help="接縫微調步數 (設 0 可直接看純融合效果)")
@click.option("--prune-streaky/--no-prune-streaky", default=True, show_default=True, help="永久剔除原始點雲中的拉絲點")
@click.option("--unfreeze-mask-opacity/--no-unfreeze-mask-opacity", default=True, show_default=True, help="解凍落在 Mask 視錐內舊點的 Opacity")
def main(
    orig_ply: Path,
    new_ply: Path,
    inpaint_img: Path,
    mask_img: Path,
    frame_idx: int,
    output_dir: Path,
    max_disparity: float,
    steps: int,
    prune_streaky: bool, 
    unfreeze_mask_opacity: bool
):
    logging_utils.configure(logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 載入原始 .ply 與新 .ply
    orig_gs, orig_meta = load_ply(orig_ply)
    new_gs, new_meta = load_ply(new_ply)
    orig_gs_gpu = orig_gs.to(device)
    new_gs_gpu = new_gs.to(device)
    if prune_streaky:
            m_o, s_o, q_o, c_o, o_o = squeeze_gs(orig_gs_gpu)
            is_streaky = get_streaky_mask_3d(s_o, ratio_thresh=15.0, max_scale_percentile=99.5)
            keep_orig = ~is_streaky
            orig_gs_gpu = rebuild_gs(
                orig_gs_gpu, m_o[keep_orig], s_o[keep_orig], q_o[keep_orig], c_o[keep_orig], o_o[keep_orig]
            )
            LOGGER.info("已永久剔除原始拉絲點: %d / %d", int(is_streaky.sum().item()), len(m_o))

    (W, H) = orig_meta.resolution_px
    f_px = orig_meta.focal_length_px

    intrinsics_base = torch.tensor(
        [
            [f_px, 0, (W - 1) / 2.0, 0],
            [0, f_px, (H - 1) / 2.0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        device=device,
        dtype=torch.float32,
    )
    camera_model = camera.create_camera_model(orig_gs, intrinsics_base, resolution_px=(W, H))
    params = camera.TrajectoryParams(max_disparity=max_disparity)
    trajectory = camera.create_eye_trajectory(orig_gs, params, resolution_px=(W, H), f_px=f_px)
    renderer = gsplat.GSplatRenderer(color_space=orig_meta.color_space)

    # 2. 取得目標視角與第 0 幀錨點的相機參數
    cam_t = camera_model.compute(trajectory[frame_idx])
    ext_t = cam_t.extrinsics.to(device)      # W2C (4, 4)
    intr_t = cam_t.intrinsics.to(device)     # (4, 4)

    cam0 = camera_model.compute(trajectory[0])
    ext0 = cam0.extrinsics[None].to(device)
    intr0 = cam0.intrinsics[None].to(device)

    # 3. 讀取並整理 Mask（閉運算填平蜂窩洞）
    mask_raw = cv2.imread(str(mask_img), cv2.IMREAD_GRAYSCALE)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    mask_clean = cv2.morphologyEx(mask_raw, cv2.MORPH_CLOSE, k_close)
    if mask_clean.shape[:2] != (cam_t.height, cam_t.width):
        mask_clean = cv2.resize(mask_clean, (cam_t.width, cam_t.height), interpolation=cv2.INTER_NEAREST)

    # 4. 尺度對齊：比較「非遮罩區」的原始深度與新 SHARP 深度
    (nW, nH) = new_meta.resolution_px
    nf_px = new_meta.focal_length_px
    new_intr = torch.tensor(
        [
            [nf_px, 0, (nW - 1) / 2.0, 0],
            [0, nf_px, (nH - 1) / 2.0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        device=device,
        dtype=torch.float32,
    )
    eye_ext = torch.eye(4, device=device, dtype=torch.float32)

    with torch.no_grad():
        anchor_rgb = renderer(
            orig_gs_gpu, extrinsics=ext0, intrinsics=intr0,
            image_width=cam0.width, image_height=cam0.height
        ).color[0].detach()

        out_orig_t = renderer(
            orig_gs_gpu, extrinsics=ext_t[None], intrinsics=intr_t[None],
            image_width=cam_t.width, image_height=cam_t.height
        )
        out_new_t = renderer(
            new_gs_gpu, extrinsics=eye_ext[None], intrinsics=new_intr[None],
            image_width=nW, image_height=nH
        )

    d_orig = out_orig_t.depth[0].squeeze().cpu().numpy()
    d_new = out_new_t.depth[0].squeeze().cpu().numpy()
    if d_new.shape != d_orig.shape:
        d_new = cv2.resize(d_new, (d_orig.shape[1], d_orig.shape[0]), interpolation=cv2.INTER_LINEAR)

    # 只在未遮罩且深度有效的區域算中位數縮放比 (對離群值最穩健)
    valid = (mask_clean < 127) & (d_orig > 0.1) & (d_new > 0.1) & np.isfinite(d_orig) & np.isfinite(d_new)
    scale_factor = float(np.median(d_orig[valid] / d_new[valid])) if np.any(valid) else 1.0
    LOGGER.info("計算出的深度對齊縮放比 scale_factor = %.4f", scale_factor)

    # 5. 裁切新 .ply：只保留投影落在 Mask 區域內的 Gaussians
    m_new, s_new, q_new, c_new, o_new = squeeze_gs(new_gs_gpu)

    # 投影到新圖 2D 座標 (u, v)
    z_cam = m_new[:, 2].clamp(min=1e-4)
    u = (m_new[:, 0] * nf_px / z_cam) + (nW - 1) / 2.0
    v = (m_new[:, 1] * nf_px / z_cam) + (nH - 1) / 2.0

    mask_for_new = cv2.resize(mask_clean, (nW, nH), interpolation=cv2.INTER_NEAREST)
    mask_tensor = torch.tensor(mask_for_new > 127, device=device)

    u_idx = u.round().long()
    v_idx = v.round().long()
    in_bounds = (m_new[:, 2] > 0.05) & (u_idx >= 0) & (u_idx < nW) & (v_idx >= 0) & (v_idx < nH)

    keep = torch.zeros(len(m_new), dtype=torch.bool, device=device)
    valid_ids = torch.where(in_bounds)[0]
    keep[valid_ids] = mask_tensor[v_idx[valid_ids], u_idx[valid_ids]]

    m_keep = m_new[keep] * scale_factor
    s_keep = s_new[keep] * scale_factor
    q_keep = q_new[keep]
    c_keep = c_new[keep]
    o_keep = o_new[keep]
    LOGGER.info("從新 .ply 裁切保留了 %d / %d 個 Mask 區 Gaussians", len(m_keep), len(m_new))

    # 6. 座標系還原：從 frame_idx 相機座標轉回原始世界座標 (C2W = inv(W2C))
    c2w = torch.linalg.inv(ext_t)
    R_c2w = c2w[:3, :3]
    t_c2w = c2w[:3, 3]
    q_c2w = rotmat_to_quat_wxyz(R_c2w)

    m_world = (m_keep @ R_c2w.T) + t_c2w
    q_world = F.normalize(quat_mul_wxyz(q_c2w[None], q_keep), dim=-1)

    # 7. (選配) 輕量接縫微調：只微調新合併進來的點，鎖住原始主視角
    if steps > 0 and len(m_world) > 0:
        rgb_u8 = cv2.cvtColor(cv2.imread(str(inpaint_img)), cv2.COLOR_BGR2RGB)
        if rgb_u8.shape[1] != cam_t.width or rgb_u8.shape[0] != cam_t.height:
            rgb_u8 = cv2.resize(rgb_u8, (cam_t.width, cam_t.height), interpolation=cv2.INTER_LANCZOS4)
        target_rgb = torch.tensor(rgb_u8, dtype=torch.float32, device=device).permute(2, 0, 1) / 255.0

        # 找出投影落在 frame_idx Mask 內的舊點 index
        m_o, s_o, q_o, c_o, o_o = squeeze_gs(orig_gs_gpu)
        unfreeze_idx = torch.empty((0,), dtype=torch.long, device=device)
        if unfreeze_mask_opacity:
            m_o_cam = (m_o @ ext_t[:3, :3].T) + ext_t[:3, 3]
            z_o = m_o_cam[:, 2].clamp(min=1e-4)
            u_o = (m_o_cam[:, 0] * intr_t[0, 0] / z_o) + intr_t[0, 2]
            v_o = (m_o_cam[:, 1] * intr_t[1, 1] / z_o) + intr_t[1, 2]

            u_idx_o = u_o.round().long()
            v_idx_o = v_o.round().long()
            in_b = (m_o_cam[:, 2] > 0.05) & (u_idx_o >= 0) & (u_idx_o < cam_t.width) & (v_idx_o >= 0) & (v_idx_o < cam_t.height)

            mask_t_tensor = torch.tensor(mask_clean > 127, device=device)
            in_mask_o = torch.zeros(len(m_o), dtype=torch.bool, device=device)
            v_ids = torch.where(in_b)[0]
            in_mask_o[v_ids] = mask_t_tensor[v_idx_o[v_ids], u_idx_o[v_ids]]
            unfreeze_idx = torch.where(in_mask_o)[0]
            LOGGER.info("局部解凍 Mask 視錐內舊點 Opacity 數量: %d / %d", len(unfreeze_idx), len(m_o))

        p_means = torch.nn.Parameter(m_world.clone())
        p_log_scales = torch.nn.Parameter(torch.log(s_keep.clamp(min=1e-5)))
        p_quats = torch.nn.Parameter(q_world.clone())
        p_colors_logit = torch.nn.Parameter(torch.logit(c_keep.clamp(0.01, 0.99)))
        p_opacities_logit = torch.nn.Parameter(torch.logit(o_keep.clamp(0.01, 0.99)))

        param_groups = [
            {"params": [p_means], "lr": 0.001},
            {"params": [p_log_scales], "lr": 0.003},
            {"params": [p_quats], "lr": 0.003},
            {"params": [p_colors_logit], "lr": 0.01},
            {"params": [p_opacities_logit], "lr": 0.01},
        ]

        p_orig_op_logit = None
        if len(unfreeze_idx) > 0:
            p_orig_op_logit = torch.nn.Parameter(torch.logit(o_o[unfreeze_idx].clamp(0.01, 0.99)))
            # 給予稍高的 lr，讓擋在前面的灰霧舊點能快速被壓到透明
            param_groups.append({"params": [p_orig_op_logit], "lr": 0.05})

        optimizer = torch.optim.Adam(param_groups)
        has_batch = orig_gs_gpu.mean_vectors.ndim == 3

        LOGGER.info("開始輕量接縫微調 (%d steps)...", steps)
        for step in range(1, steps + 1):
            optimizer.zero_grad()

            if p_orig_op_logit is not None:
                cur_o_o = o_o.clone()
                cur_o_o[unfreeze_idx] = torch.sigmoid(p_orig_op_logit)
                cur_orig_gs = orig_gs_gpu._replace(opacities=cur_o_o[None] if has_batch else cur_o_o)
            else:
                cur_orig_gs = orig_gs_gpu

            combined_gs = concat_gaussians(
                cur_orig_gs,
                p_means,
                torch.exp(p_log_scales).clamp(max=0.5),
                F.normalize(p_quats, dim=-1),
                torch.sigmoid(p_colors_logit),
                torch.sigmoid(p_opacities_logit),
            )
            pred_t = renderer(
                combined_gs, extrinsics=ext_t[None], intrinsics=intr_t[None],
                image_width=cam_t.width, image_height=cam_t.height
            ).color[0]
            loss_t = F.l1_loss(pred_t, target_rgb)

            loss_anchor = torch.tensor(0.0, device=device)
            if step % 2 == 0:
                pred_0 = renderer(
                    combined_gs, extrinsics=ext0, intrinsics=intr0,
                    image_width=cam0.width, image_height=cam0.height
                ).color[0]
                loss_anchor = F.l1_loss(pred_0, anchor_rgb) * 2.0

            (loss_t + loss_anchor).backward()
            optimizer.step()

            if step % 50 == 0 or step == 1:
                LOGGER.info("Step %3d/%d | view_L1: %.4f | anchor_L1: %.4f", step, steps, loss_t.item(), loss_anchor.item())

        with torch.no_grad():
            if p_orig_op_logit is not None:
                final_o_o = o_o.clone()
                final_o_o[unfreeze_idx] = torch.sigmoid(p_orig_op_logit.detach())
                final_orig_gs = orig_gs_gpu._replace(opacities=final_o_o[None] if has_batch else final_o_o)
            else:
                final_orig_gs = orig_gs_gpu

            final_gs = concat_gaussians(
                final_orig_gs,
                p_means.detach(),
                torch.exp(p_log_scales.detach()).clamp(max=0.5),
                F.normalize(p_quats.detach(), dim=-1),
                torch.sigmoid(p_colors_logit.detach()),
                torch.sigmoid(p_opacities_logit.detach()),
            )
    else:
            final_gs = concat_gaussians(orig_gs_gpu, m_world, s_keep, q_world, c_keep, o_keep)
    '''
    if steps > 0 and len(m_world) > 0:
        rgb_u8 = cv2.cvtColor(cv2.imread(str(inpaint_img)), cv2.COLOR_BGR2RGB)
        if rgb_u8.shape[1] != cam_t.width or rgb_u8.shape[0] != cam_t.height:
            rgb_u8 = cv2.resize(rgb_u8, (cam_t.width, cam_t.height), interpolation=cv2.INTER_LANCZOS4)
        target_rgb = torch.tensor(rgb_u8, dtype=torch.float32, device=device).permute(2, 0, 1) / 255.0

        p_means = torch.nn.Parameter(m_world.clone())
        p_log_scales = torch.nn.Parameter(torch.log(s_keep.clamp(min=1e-5)))
        p_quats = torch.nn.Parameter(q_world.clone())
        p_colors_logit = torch.nn.Parameter(torch.logit(c_keep.clamp(0.01, 0.99)))
        p_opacities_logit = torch.nn.Parameter(torch.logit(o_keep.clamp(0.01, 0.99)))

        optimizer = torch.optim.Adam([
            {"params": [p_means], "lr": 0.001},
            {"params": [p_log_scales], "lr": 0.003},
            {"params": [p_quats], "lr": 0.003},
            {"params": [p_colors_logit], "lr": 0.01},
            {"params": [p_opacities_logit], "lr": 0.01},
        ])

        LOGGER.info("開始輕量接縫微調 (%d steps)...", steps)
        for step in range(1, steps + 1):
            optimizer.zero_grad()
            combined_gs = concat_gaussians(
                orig_gs_gpu,
                p_means,
                torch.exp(p_log_scales).clamp(max=0.5),
                F.normalize(p_quats, dim=-1),
                torch.sigmoid(p_colors_logit),
                torch.sigmoid(p_opacities_logit),
            )
            pred_t = renderer(
                combined_gs, extrinsics=ext_t[None], intrinsics=intr_t[None],
                image_width=cam_t.width, image_height=cam_t.height
            ).color[0]
            loss_t = F.l1_loss(pred_t, target_rgb)

            loss_anchor = torch.tensor(0.0, device=device)
            if step % 2 == 0:
                pred_0 = renderer(
                    combined_gs, extrinsics=ext0, intrinsics=intr0,
                    image_width=cam0.width, image_height=cam0.height
                ).color[0]
                loss_anchor = F.l1_loss(pred_0, anchor_rgb) * 2.0

            (loss_t + loss_anchor).backward()
            optimizer.step()

            if step % 50 == 0 or step == 1:
                LOGGER.info("Step %3d/%d | view_L1: %.4f | anchor_L1: %.4f", step, steps, loss_t.item(), loss_anchor.item())

        with torch.no_grad():
            final_gs = concat_gaussians(
                orig_gs_gpu,
                p_means.detach(),
                torch.exp(p_log_scales.detach()).clamp(max=0.5),
                F.normalize(p_quats.detach(), dim=-1),
                torch.sigmoid(p_colors_logit.detach()),
                torch.sigmoid(p_opacities_logit.detach()),
            )
    else:
        final_gs = concat_gaussians(orig_gs_gpu, m_world, s_keep, q_world, c_keep, o_keep)
    '''
    # 8. 存出融合後的 .ply 並渲染對比影片
    fused_ply_path = output_dir / f"{orig_ply.stem}_fused.ply"
    try:
        save_ply(final_gs.to("cpu"), f_px, (H, W), fused_ply_path)
        LOGGER.info("已存出融合後的 3DGS: %s", fused_ply_path)
    except TypeError as e:
        LOGGER.warning("save_ply 參數簽名不符: %s", e)

    video_path = output_dir / f"{orig_ply.stem}_fused.mp4"
    LOGGER.info("渲染融合後影片至 %s ...", video_path)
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
    LOGGER.info("完成！請檢視影片: %s", video_path)


if __name__ == "__main__":
    main()