# 多模態影像處理作業一：基礎演算法實作
# MMIP Assignment 1: Implementation of Fundamental Algorithms

## 專案描述 (Project Description)

本專案為多模態影像處理課程的作業一。主要目標為使用 Python 從零開始實作數項基礎影像處理演算法，包含影像讀取、影像增強與影像縮放等。所有功能均未使用高階便利函式庫 (如 OpenCV)，以深入理解演算法底層原理。

## 專案結構 (Project Structure)
```
.
├── main.py            # 主要的 Python 執行腳本
├── launch.sh          # Linux/macOS 環境下的快速啟動腳本
├── README.md          # 本說明檔案
├── data/              # 存放所有原始圖片的資料夾
└── results/           # 程式執行後，所有結果圖會儲存於此
```

## 功能實現 (Features Implemented)

- **任務 A: 影像讀取**
  - 支援讀取 512x512 的 RAW 格式灰階影像。
  - 支援讀取標準 BMP 格式影像並轉為灰階。
  - 分析並提取影像中央 10x10 的像素值。

- **任務 B: 影像增強**
  - 負片效果 (Image Negative)
  - 對數轉換 (Log Transform)
  - 伽瑪轉換 (Gamma Transform)

- **任務 C: 影像縮放**
  - 最近鄰內插法 (Nearest-neighbor Interpolation)
  - 雙線性內插法 (Bilinear Interpolation)

## 環境需求 (Requirements)

本程式需要在已安裝以下 Python 函式庫的環境中執行：
- `numpy`
- `matplotlib`
- `Pillow`

## 如何執行 (How to Run)

1. **確認環境**: 確認 Python 環境已安裝上述所需函式庫。
2. **確認資料夾**: 將所有測試圖片檔案 (.raw, .bmp) 放入 `data` 資料夾中。
3. **執行程式**: 在專案根目錄下，於終端機中執行以下任一指令：

   **方法一 (直接使用 Python):**
   ```bash
   python main.py
   ```

   **方法二 (使用啟動腳本，適用於 Linux/macOS):**
   ```bash
   # 首先，給予腳本執行權限 (只需做一次)
   chmod +x launch.sh

   # 接著，執行腳本
   ./launch.sh
   ```
4. **檢查結果**: 程式執行完畢後，所有處理過的圖片將會自動儲存於 results 資料夾中。
