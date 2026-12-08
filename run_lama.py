from pathlib import Path
import click
import cv2
import numpy as np
from PIL import Image
from simple_lama_inpainting import SimpleLama


@click.command()
@click.option(
    "-i", "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="render_mask.py 輸出的資料夾 (內含 comp_xxx.png 與 mask_xxx.png)",
)
@click.option(
    "-o", "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    required=True,
    help="LaMa 修補結果的輸出資料夾",
)
def main(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    simple_lama = SimpleLama()

    mask_paths = sorted(input_dir.glob("mask_*.png"))
    if not mask_paths:
        print(f"在 {input_dir} 找不到 mask_*.png")
        return

    for mask_path in mask_paths:
        idx_str = mask_path.stem.replace("mask_", "")
        comp_path = input_dir / f"comp_{idx_str}.png"
        if not comp_path.exists():
            continue

        # 讀取 mask 與 comp，並從 comp 最左側 1/3 切出原始 RGB 圖
        mask_img = Image.open(mask_path).convert("L")
        comp_bgr = cv2.imread(str(comp_path))
        w = mask_img.width
        rgb_orig = cv2.cvtColor(comp_bgr[:, :w], cv2.COLOR_BGR2RGB)
        orig_pil = Image.fromarray(rgb_orig)

        # 執行 LaMa 2D Inpainting
        result_pil = simple_lama(orig_pil, mask_img)
        result_rgb = np.array(result_pil)

        # LaMa 有時會因 padding 讓輸出尺寸差幾像素，保險起見裁回原尺寸
        result_rgb = result_rgb[: rgb_orig.shape[0], : rgb_orig.shape[1]]

        # 存下純修補圖（給下一步 3DGS 回寫用）
        cv2.imwrite(
            str(output_dir / f"inpaint_{idx_str}.png"),
            cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR),
        )

        # 存下三欄對比圖：原圖 | 最終遮罩 | LaMa 修補結果
        vis_mask = cv2.cvtColor(comp_bgr[:, 2 * w : 3 * w], cv2.COLOR_BGR2RGB)
        side_by_side = np.concatenate([rgb_orig, vis_mask, result_rgb], axis=1)
        cv2.imwrite(
            str(output_dir / f"lama_comp_{idx_str}.png"),
            cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR),
        )
        print(f"已完成 frame {idx_str}")

    print(f"全部完成！結果已存至 {output_dir}")


if __name__ == "__main__":
    main()