# 已知問題、程式碼待修項目與後續討論清單

本文件整理目前實驗階段發現的 **Bug、潛在幾何誤差、程式碼清理項目**，以及接下來需要團隊一起決定或分工的 **專題推進事項**。

---

## 一、核心技術問題（建議優先修正）

### 1. 全域剔除拉絲點導致「未修補視角出現黑洞」（高優先）
* **現象**：對比 `deer/deer.mp4` 與 `deer/deer_fused_v2.mp4` 開頭（00:00 左上角樹幹後方），`v2` 多出了原本沒有的黑色破洞。
* **原因**：`fuse_sharp_ply.py`（約第 169–176 行）開啟 `--prune-streaky` 時，會一次將**整個場景**所有拉絲 Gaussians 永久刪除；但目前僅融合了右側的 frame 44，導致左側拉絲點被刪掉卻沒有新點填補。
* **建議修法**：
  * 將剔除條件改成「**同時滿足是拉絲點，且投影落在當前修補視角 Mask 視錐內**」（作法同第 298–311 行的 `unfreeze_idx`），避免誤傷其他尚未修補的角度。

### 2. 第 0 幀錨點 `anchor_rgb` 在剔除拉絲點之後才渲染（中優先）
* **原因**：`fuse_sharp_ply.py` 在第 169 行先修改了 `orig_gs_gpu`（刪除拉絲點），第 228 行才拿已被刪除後的 `orig_gs_gpu` 渲染第 0 幀錨點圖 `anchor_rgb`。若有正常細長物體被誤判刪除，Loss 反而會把破洞鎖住。
* **建議修法**：在執行 `prune_streaky` 之前，先用未改動的原始 `orig_gs_gpu` 渲染並快取 `anchor_rgb`（或直接以原始輸入圖作為錨點）。

### 3. 兩次 SHARP 推論的焦距差異（中優先）
* **原因**：將 2D 修補圖（通常不含原本的 EXIF 資訊）再次輸入 SHARP 推論時，SHARP 估計出的新焦距 `nf_px` 可能與原相機內參 `intr_t` 不同。目前 `fuse_sharp_ply.py` 第 271 行直接對 `m_new` 乘以單一深度縮放比 `scale_factor`，未針對 `(nf_px / f_t)` 做 X/Y 視角校正，目前主要靠後續 150 steps 微調拉回。
* **建議研究方向**：
  * 檢查兩次 `.ply` 的 `focal_length_px` 是否一致；若不同，在座標轉換時依焦距比例對齊 X/Y，或強制以相同焦距推論 SHARP。
  * 後續流程直接送入 `render_mask.py` 產出的單張 `rgb_xxx.png`（避免從三欄組圖裁切造成像素位移），並在丟進第二次 SHARP 前將非 Mask 區域貼回原圖，確保非遮罩區深度中位數對齊更準確。

### 4. 尚未支援多視角（4 個極端視角）自動融合（高優先）
* **現況**：`render_mask.py` 會自動取出上、下、左、右 4 個極端視角，但目前 `fuse_sharp_ply.py` 只能一次處理單一 `--frame-idx` 與單一 `--new-ply`。
* **建議方向**：
  * 支援「迭代式融合（依序融合 4 個視角，每融完一個視角重新渲染檢查剩餘遮罩）」或「多視角聯合微調（同時對 4 個極端視角 + 第 0 幀計算 Loss）」，並注意多個新視角在重疊區域的點雲冗餘問題。

---

## 二、程式碼小整理項目（不影響核心邏輯）

| 檔案 | 位置 | 待清理內容 |
| :--- | :--- | :--- |
| `fuse_sharp_ply.py` | 第 170–176 行 | `if prune_streaky:` 區塊內縮排為 8 格，建議統一為 4 格。 |
| `fuse_sharp_ply.py` | 第 394–457 行 | 保留了一大段多行字串註解掉的 v1 舊版微調程式碼，整理完版控後可刪除。 |
| `render_mask.py` | 第 122、229 行 | `--step` 參數已因改用 `get_anchor_indices()` 而失效，建議移除或改為可選模式（例如 `--mode anchors / interval`）。 |
| `run_sdxl_inpaint.py` | 第 73–78 行 | `mask_pil` 與 `orig_w, orig_h = mask_pil.size` 重複寫了兩次。 |
| `run_sdxl_inpaint.py` | 第 122–127 行 | 輸出的 `sdxl_comp_xxx.png` 中欄貼的是 `render_mask.py` 的原始碎遮罩，而非 `clean_mask_for_sdxl()` 清理後的實際輸入遮罩，建議改為顯示清理後的遮罩避免誤判。 |
| `refine_3dgs.py` | 第 8、17 行 | 重複 import 了 `Gaussians3D, SceneMetaData, load_ply`。 |
| `refine_3dgs.py` | 第 253 行 | 將 `rgb_u8 / 255.0`（sRGB）直接寫入 `colors`，需確認當 `metadata.color_space` 為 linearRGB 時是否會產生輕微色偏。 |
| `檔案版本紀錄.txt` | 第 6 行 | 錯字修正：「剃除」→「剔除」、「路的後腿」→「鹿的後腿」。 |

---

## 三、專題後續可能方向


1. **自動化 2D Inpainting 管線（去除人工操作）**
   * 目前表現最好的 Gemini 是手動貼圖生成，專題展示時若能做到 **End-to-End 自動化**會加分很多：
     * 方向 A：直接串接 Gemini Image Editing API（自動傳原圖 + Mask + Prompt）。
     * 方向 B：測試更強的開源本地 Inpainting 模型（如 **FLUX.1 Fill** 或 **SDXL + ControlNet Inpaint**），並與 Gemini 比較畫質與成本。
2. **多視角融合與一致性優化**
   * 修正全域拉絲刪除問題，完成 4 視角（上/下/左/右）自動化融合，並測試更大視角（如 `max_disparity=0.35` 或自由相機軌跡）。
3. **擴充測試場景與定量評估指標**
   * 準備 3～5 種不同類型場景（如：前後景遮擋強的戶外、室內空間、建築物、人物）。
   * 建立評估腳本：
     * **原視角保真度**：第 0 幀計算 PSNR / SSIM / LPIPS，證明修補不會破壞原視角品質。
     * **新視角畫質**：計算無參考影像畫質指標（如 NIQE / BRISQUE / MUSIQ 或 CLIP-IQA），搭配定性視覺對比（Baseline vs Refine vs Fuse v1 vs Fuse v2）。
     * **效能分析**：紀錄各階段推論與微調耗時，凸顯 SHARP 快速預測的優勢。
4. **環境文件補齊**
   * 補上一份 `requirements.txt`（或 `environment.yml`）並註明 `render.py` 對應的官方 `ml-sharp` commit 版本，方便所有組員一鍵重現。
