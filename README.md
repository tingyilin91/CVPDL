# CVPDL 期末專題： Apple SHARP 的大視角 3DGS 破洞與拉絲修補

針對 Apple 單圖前向 3D Gaussian Splatting 模型 **[ml-sharp](https://apple.github.io/ml-sharp/)** 進行延伸實驗。

當相機移動範圍超出官方預設的安全視角（例如將 `max_disparity` 調高至 `0.25`）時，原本在單一輸入視角中被前景遮擋的區域（Disocclusion）會裸露出來，導致渲染畫面出現**黑色破洞**或**長條狀 3D 拉絲（Streaky Gaussians）**。本專案嘗試透過「**3D 遮罩偵測 → 2D 生成修補 → 3DGS 幾何回推與融合**」的流程，補全超出安全範圍的場景缺口。

---

## 核心想法與流程總覽

```mermaid
flowchart LR
    A["單張輸入圖<br/>(deer.jpg)"] --> B["1. 官方 SHARP 推論<br/>產出原始 .ply"]
    B --> C["2. 極端視角遮罩偵測<br/>(render_mask.py)"]
    C --> D["3. 2D 影像修補<br/>(LaMa / SDXL / Gemini)"]
    D --> E1["路線 A：2D 深度延拓 + 3DGS 微調<br/>(refine_3dgs.py)"]
    D --> E2["路線 B（現行主力）：Recursive SHARP Fusion<br/>修補圖再跑一次 SHARP → 尺度對齊融合<br/>(fuse_sharp_ply.py)"]
```

### 各階段說明
1. **原始 3DGS 預測與大視角渲染**：照 `ml-sharp` 官方流程產生原始 `.ply`，並於 [`render.py`](render.py) 中將相機軌跡參數改為 `max_disparity=0.25`，觀察大視角下的遮擋破洞與拉絲現象。
2. **3D 拉絲偵測與極端視角遮罩（[`render_mask.py`](render_mask.py)）**：
   * 自動從相機軌跡中找出 X/Y 偏移量最大的 **4 個極端視角（最左、最右、最上、最下）**。
   * 在 **3D 空間**偵測異常拉長的 Gaussians（長短軸比 `ratio > 15` 或最大軸長超過 `99.5%` 分位數），暫時將其透明度歸零後重新渲染。
   * 依據渲染後的累積 Alpha 值（`< 0.90`）搭配形態學開運算與膨脹，產生同時涵蓋「黑色破洞」與「拉絲區域」的 2D 遮罩。
3. **2D Inpainting 修補遮罩區域**：
   * 測試了三種方案：**LaMa**（[`run_lama.py`](run_lama.py)）、**SDXL Inpainting**（[`run_sdxl_inpaint.py`](run_sdxl_inpaint.py)）與 **外部 Gemini 影像生成修補**。
4. **3DGS 幾何回推與場景融合（兩條實驗路線）**：
   * **路線 A — 2D 深度延拓反投影（[`refine_3dgs.py`](refine_3dgs.py)）**：使用 OpenCV Telea 演算法將周圍深度平滑延拓進 Mask，反投影生成新 Gaussians，再鎖定第 0 幀原視角做短步數微調。
   * **路線 B — Recursive SHARP Fusion（[`fuse_sharp_ply.py`](fuse_sharp_ply.py)，現行最佳）**：善用 SHARP 單張影像深度預測精準且推論快速的優勢，將修補後的 2D 極端視角圖**再次輸入官方 SHARP** 產生新 `.ply`，接著：
     1. 比較非遮罩區深度中位數，計算縮放比 `scale_factor` 對齊兩者尺度；
     2. 僅裁切投影落在 Mask 內的全新 Gaussians，並從該幀相機座標還原回世界座標；
     3. 剔除原始拉絲點並局部解凍 Mask 視錐內舊點的 Opacity，搭配第 0 幀錨點 Loss 做輕量接縫微調。

---

## 實驗進度與結果對比（以 `deer` 場景 frame 44 為例）

### 1. 2D Inpainting 方案比較（Step 3）

| 方案 | 預覽圖 | 觀察結果 |
| :--- | :---: | :--- |
| **原圖（輸入 SHARP）** | ![deer](deer/deer.jpg) | 單張原始輸入影像，右側前景樹幹遮擋了後方鹿的後腿、地板與背景。 |
| **LaMa** (`run_lama.py`) | ![lama](deer/lama_comp_044.png) | 速度快、不破壞非遮罩區，但在大面積遮擋區僅能做模糊延展，無法生出合理語意結構（鹿腿與背景呈灰霧狀）。 |
| **SDXL Inpainting** (`run_sdxl_inpaint.py`) | ![sdxl](deer/sdxl_comp_044.png) | 在通用 prompt 與 `strength=1` 下容易產生散點雜訊或與原場景不連貫的紋理。 |
| **Gemini 修補（現行採用）** | ![gemini](deer/gemini_inpaint_044.jpg) | 語意與結構補全最完整（成功補出鹿後腿、磁磚地面、長椅與遠方樹幹），但目前為手動外部生成，後續需改為自動串接流程。 |

> 對比圖中三欄由左至右依序為：`原始渲染圖`｜`偵測遮罩疊圖`｜`2D 修補結果`。

---

### 2. 3DGS 回推與融合版本演進（Step 4，皆使用 Gemini 修補圖測試單一視角 frame 44）

| 版本影片 | 使用方法 | 觀察結果與演進重點 |
| :--- | :--- | :--- |
| [deer.mp4](deer/deer.mp4) | 官方 SHARP 加大視角直出 (`max_disparity=0.25`) | **Baseline**：右側樹幹後方與左側背景出現明顯拉絲與灰霧破洞。 |
| [deer_refined_refined.mp4](deer/deer_refined_refined.mp4) | `refine_3dgs.py`（2D 深度延拓 + 3DGS 微調） | 雖然顏色補上去了，但因 2D 深度延拓不懂前景/背景邊界，**鹿後腿周圍地板的 3D 深度預測明顯不準**，移動視角時會出現立體錯位。 |
| [deer_fused.mp4](deer/deer_fused.mp4) | `fuse_sharp_ply.py` v1（Recursive SHARP 融合，未刪舊拉絲點） | 新補進來的 3D 幾何深度準確許多，但因原始拉絲點未清除，**仍殘留部分舊點遮擋**（鹿後腿附近可見灰霧）。 |
| [deer_fused_v2.mp4](deer/deer_fused_v2.mp4) | `fuse_sharp_ply.py` v2（加入剔除拉絲點 + 局部解凍 Mask 視錐內舊點 Opacity） | **目前最佳效果**：右側修補區域（鹿後腿、地面、長椅、遠景）立體感自然且乾淨無遮擋。*(註：因目前全域剔除拉絲點且只補了右側單一視角，左側尚未修補處會出現黑洞，待修正，詳見 [`ISSUES_AND_TODO.md`](ISSUES_AND_TODO.md))* |

---

## 專案檔案結構

```text
CVPDL/
├── README.md                  # 本專案說明與進度總覽
├── ISSUES_AND_TODO.md         # 目前發現的技術問題、程式碼待修項目與後續分工建議
├── render.py                  # 修改自 ml-sharp 官方 render 腳本（僅調高 max_disparity=0.25）
├── render_mask.py             # 自動選取 4 個極端視角，透過 3D 拉絲過濾 + Alpha 產生遮罩
├── run_lama.py                # 2D 修補實驗：LaMa Inpainting
├── run_sdxl_inpaint.py        # 2D 修補實驗：SDXL Inpainting
├── refine_3dgs.py             # 3D 回推路線 A：OpenCV Telea 深度延拓 + 反投影 + 3DGS 微調
├── fuse_sharp_ply.py          # 3D 回推路線 B：Recursive SHARP 尺度對齊融合 + 接縫微調（現行主力）
├── SHARP.txt                  # 初期概念筆記
├── 檔案版本紀錄.txt             # 實驗影片版本簡記
└── deer/                      # 代表性測試場景（輸入圖、2D 修補對比圖、4 版渲染影片）
```

> 註：`.ply` 3DGS 模型檔與大型權重檔體積較大，未直接納入版本庫，僅保留程式碼與代表性視覺結果。

---

## 環境需求與指令參考

### 基本環境
* Python 3.10+、CUDA GPU（渲染與 3DGS 微調皆需 CUDA）
* 官方 **[apple/ml-sharp](https://github.com/apple/ml-sharp)** 環境（含 `sharp`、`gsplat`、`torch`、`click`）
* 額外套件：`opencv-python`、`numpy`、`pillow`
* 選配（依 2D 修補方案安裝）：`simple-lama-inpainting`、`diffusers`、`transformers`、`accelerate`

### 執行步驟範例

**1. 產生原始 `.ply` 與大視角 Baseline 影片**
```bash
# 先以官方 ml-sharp predict 產出 orig.ply，再用修改版 render.py 輸出大視角影片
python render.py -i path/to/deer.ply -o outputs/baseline
```

**2. 擷取 4 個極端視角並產生破洞/拉絲遮罩**
```bash
python render_mask.py -i path/to/deer.ply -o outputs/masks --max-disparity 0.25 --tau-alpha 0.90 --ratio-thresh 15.0
```

**3. 2D 影像修補（擇一）**
```bash
# 方案 A：LaMa
python run_lama.py -i outputs/masks/deer_masks -o outputs/lama

# 方案 B：SDXL Inpainting
python run_sdxl_inpaint.py -i outputs/masks/deer_masks -o outputs/sdxl

# 方案 C：將 outputs/masks/deer_masks/rgb_044.png 與 mask_044.png 交由外部 Gemini 修補
```

**4. 3DGS 融合回推（現行主力：Recursive SHARP Fusion）**
```bash
# 先將修補後的 2D 圖（例如 gemini_inpaint_044.jpg）再跑一次官方 SHARP 得到 new_044.ply
python fuse_sharp_ply.py \
  -p path/to/deer.ply \
  -n path/to/new_044.ply \
  -i deer/gemini_inpaint_044.jpg \
  -m outputs/masks/deer_masks/mask_044.png \
  --frame-idx 44 \
  -o outputs/fused \
  --max-disparity 0.25 \
  --steps 150 \
  --prune-streaky \
  --unfreeze-mask-opacity
```

*(若要重現路線 A 的深度延拓微調，則執行：)*
```bash
python refine_3dgs.py \
  -p path/to/deer.ply \
  -m outputs/masks/deer_masks \
  -l outputs/inpaint_dir \
  -o outputs/refined \
  --steps 250
```

---

## 後續方向

目前已完成**單一極端視角（frame 44）**的流程驗證，接下來需要討論與推進的方向整理在 **[`ISSUES_AND_TODO.md`](ISSUES_AND_TODO.md)**。
