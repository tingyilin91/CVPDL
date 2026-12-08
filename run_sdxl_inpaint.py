from pathlib import Path
import click
import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import AutoPipelineForInpainting


def resize_to_multiple_of_8(img: Image.Image, target_long_side: int = 1024) -> Image.Image:
    """等比例縮放至長邊約 target_long_side，且寬高皆為 8 的倍數"""
    w, h = img.size
    scale = target_long_side / max(w, h)
    new_w = max(8, int(round(w * scale / 8)) * 8)
    new_h = max(8, int(round(h * scale / 8)) * 8)
    return img.resize((new_w, new_h), Image.LANCZOS)

def clean_mask_for_sdxl(mask_u8: np.ndarray, close_ksize: int = 31, min_area: int = 400) -> np.ndarray:
    """1. 閉運算填平遮罩內部的蜂窩黑洞  2. 濾掉面積太小的零星雜點"""
    # 填平內部黑洞
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_close)

    # 只保留面積大於 min_area 的連通區塊（清掉背景零星小紅點）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cleaned = np.zeros_like(closed)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255

    # 再稍微膨脹一點，吃掉原本殘留的灰霧邊緣
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    cleaned = cv2.dilate(cleaned, k_dilate, iterations=1)
    return cleaned

@click.command()
@click.option("-i", "--input-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--prompt", type=str, default="high quality, sharp texture, natural lighting, photorealistic, seamless background", show_default=True)
@click.option("--neg-prompt", type=str, default="blurry, smeared, foggy, artifacts, distorted, low quality", show_default=True)
@click.option("--steps", type=int, default=30, show_default=True)
@click.option("--guidance", type=float, default=7.5, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def main(
    input_dir: Path,
    output_dir: Path,
    prompt: str,
    neg_prompt: str,
    steps: int,
    guidance: float,
    seed: int,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pipe = AutoPipelineForInpainting.from_pretrained(
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        torch_dtype=torch.float16,
        variant="fp16",
    ).to(device)
    pipe.vae.enable_slicing()

    mask_paths = sorted(input_dir.glob("mask_*.png"))
    if not mask_paths:
        print(f"在 {input_dir} 找不到 mask_*.png")
        return

    for mask_path in mask_paths:
        idx_str = mask_path.stem.replace("mask_", "")
        rgb_path = input_dir / f"rgb_{idx_str}.png"
        comp_path = input_dir / f"comp_{idx_str}.png"

        mask_pil = Image.open(mask_path).convert("L")
        mask_np_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask_np_clean = clean_mask_for_sdxl(mask_np_raw, close_ksize=31, min_area=400)
        mask_pil = Image.fromarray(mask_np_clean)
        orig_w, orig_h = mask_pil.size
        orig_w, orig_h = mask_pil.size

        

        # 優先讀 rgb_xxx.png，若無則從 comp_xxx.png 左側切出
        if rgb_path.exists():
            orig_rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
        elif comp_path.exists():
            comp_bgr = cv2.imread(str(comp_path))
            orig_rgb = cv2.cvtColor(comp_bgr[:, :orig_w], cv2.COLOR_BGR2RGB)
        else:
            continue

        orig_pil = Image.fromarray(orig_rgb)

        # 縮放至 SDXL 適合的尺寸 (8 的倍數)
        in_img = resize_to_multiple_of_8(orig_pil, target_long_side=1024)
        in_mask = mask_pil.resize(in_img.size, Image.NEAREST)

        generator = torch.Generator(device=device).manual_seed(seed)
        out_pil = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=in_img,
            mask_image=in_mask,
            num_inference_steps=steps,
            guidance_scale=guidance,
            strength= 1,#0.99,
            generator=generator,
        ).images[0]

        # 縮回原圖尺寸，並只將 Mask 區域做輕微羽化貼回原圖（保護非遮罩區畫質）
        out_rgb = np.array(out_pil.resize((orig_w, orig_h), Image.LANCZOS))
        mask_np = np.array(mask_pil, dtype=np.float32) / 255.0
        soft_mask = cv2.GaussianBlur(mask_np, (9, 9), 0)[..., None]
        blended_rgb = (out_rgb * soft_mask + orig_rgb * (1.0 - soft_mask)).astype(np.uint8)

        # 存純修補圖（給 refine_3dgs.py 用）
        cv2.imwrite(
            str(output_dir / f"inpaint_{idx_str}.png"),
            cv2.cvtColor(blended_rgb, cv2.COLOR_RGB2BGR),
        )

        # 存三欄對比圖：原圖 | 遮罩疊圖 | SDXL 修補結果
        if comp_path.exists():
            comp_bgr = cv2.imread(str(comp_path))
            vis_mask = cv2.cvtColor(comp_bgr[:, 2 * orig_w : 3 * orig_w], cv2.COLOR_BGR2RGB)
        else:
            vis_mask = orig_rgb
        side_by_side = np.concatenate([orig_rgb, vis_mask, blended_rgb], axis=1)
        cv2.imwrite(
            str(output_dir / f"sdxl_comp_{idx_str}.png"),
            cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR),
        )
        print(f"已完成 frame {idx_str}")

    print(f"全部完成！結果已存至 {output_dir}")


if __name__ == "__main__":
    main()