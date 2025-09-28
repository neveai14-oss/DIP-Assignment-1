# ===================================================================
# 多模態影像處理 作業一 (Digital Image Processing Assignment 1)
#
# 學生：洪瑋雪
# 學號：314833009
#
# 程式功能：
#   - 任務 A: 讀取 RAW 與 BMP 格式影像，並分析中央像素值。
#   - 任務 B: 實作負片、對數、伽瑪等影像增強演算法。
#   - 任務 C: 實作最近鄰與雙線性內插法進行影像縮放。
#
# 環境備註：
#   此程式專為無法顯示 GUI 視窗的 container 環境設計。
#   所有視覺化結果將儲存到 'results' 資料夾中。
# ===================================================================

# --- 1. 函式庫匯入區 (Library Imports) ---
import numpy as np
import matplotlib
import math
import os
from PIL import Image

# 由於在無 GUI 的 container 環境中執行，強制使用 'Agg' 非互動式後端。
# 這可以確保程式在儲存圖片時不會試圖開啟 GUI 視窗而導致錯誤。
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --- 2. 核心功能函式區 (Core Function Definitions) ---

# ===================================================================
# 任務 A: 影像讀取與分析 (Image Reading and Analysis)
# ===================================================================


def read_raw_image(file_path, width=512, height=512):
    """
    從指定路徑讀取 RAW 格式的灰階圖片。
    RAW 檔被視為純二進位像素資料流。

    Args:
        file_path (str): 圖片檔案的路徑。
        width (int): 圖片寬度。
        height (int): 圖片高度。

    Returns:
        numpy.ndarray: 代表影像的 2D NumPy 陣列，若失敗則回傳 None。
    """
    try:
        # 使用 'rb' 模式以二進位格式讀取檔案
        with open(file_path, "rb") as f:
            # 讀取所有位元組資料
            raw_data = f.read()
            # 將二進位資料流轉換為 NumPy 陣列，資料型態指定為 uint8 (0-255 的灰階值)
            image_array = np.frombuffer(raw_data, dtype=np.uint8)
            # 根據 row-major 順序，將一維陣列重塑為指定的 (高, 寬) 二維影像
            image_array = image_array.reshape((height, width))
        return image_array
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 {file_path}")
        return None
    except ValueError:
        print(f"錯誤：檔案 '{file_path}' 的大小與指定的維度({width}x{height})不符。")
        return None


def read_bmp_image(file_path):
    """
    從指定路徑讀取 BMP 圖片並轉換為灰階。
    使用 Pillow 函式庫來處理標準圖片格式的解碼。

    Args:
        file_path (str): 圖片檔案的路徑。

    Returns:
        numpy.ndarray: 代表影像的 2D NumPy 陣列，若失敗則回傳 None。
    """
    try:
        # 使用 Pillow 的 Image.open() 開啟圖片
        img = Image.open(file_path)
        # 使用 .convert('L') 將圖片轉換為 8-bit 灰階模式
        grayscale_img = img.convert("L")
        # 將 Pillow 圖片物件轉換為 NumPy 陣列以便後續處理
        image_array = np.array(grayscale_img)
        return image_array
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 {file_path}")
        return None


def process_and_save_image(image_array, name, output_dir):
    """
    (任務 A 輔助函式)
    負責分析影像（印出中央像素）並將其視覺化結果儲存成檔案。

    Args:
        image_array (numpy.ndarray): 要處理的影像陣列。
        name (str): 圖片的基礎名稱，用於命名。
        output_dir (str): 儲存結果的資料夾路徑。
    """
    if image_array is None:
        return

    print(f"--- 正在處理圖片: {name} ---")

    # 1. 提取並印出中央 10x10 像素值
    height, width = image_array.shape
    # 計算中央 10x10 區域的起始與結束座標
    start_y, start_x = height // 2 - 5, width // 2 - 5
    end_y, end_x = height // 2 + 5, width // 2 + 5
    center_pixels = image_array[start_y:end_y, start_x:end_x]

    print(f"其中央 10x10 像素值為：")
    print(center_pixels)
    print("-" * (len(name) + 20))
    print()

    # 2. 儲存原始圖片的視覺化結果
    output_path = os.path.join(output_dir, f"{name}.png")
    plt.figure()
    plt.imshow(image_array, cmap="gray", vmin=0, vmax=255)
    plt.title(name)
    plt.savefig(output_path)
    plt.close()  # 處理完一張圖後關閉畫布，可以節省記憶體


# ===================================================================
# 任務 B: 影像增強技術實作 (Image Enhancement)
# ===================================================================


def image_negative(image_array):
    """計算影像的負片效果 (Image Negative)"""
    # 對於 8-bit 灰階影像 (0-255)，最大值 L-1 為 255。
    # 轉換公式為 s = 255 - r，直接對整個 NumPy 陣列進行矩陣運算。
    negative_image = 255 - image_array
    return negative_image.astype(np.uint8)


def log_transform(image_array):
    """對影像進行對數轉換 (Log Transform)"""
    # 轉換公式為 s = c * log(1 + r)。
    # 常數 c 的作用是將轉換後的值域動態地擴展到 [0, 255]。
    # 加上一個極小值 1e-5 是為了避免當 max_val 為 0 時 log(1) 導致分母為 0 的情況。
    c = 255 / (np.log(1 + np.max(image_array) + 1e-5))
    # 進行 log 運算前，需將 uint8 陣列轉為 float，避免溢位。
    log_image = c * np.log(1 + image_array.astype(np.float64))
    return log_image.astype(np.uint8)


def gamma_transform(image_array, gamma=0.5):
    """對影像進行伽瑪轉換 (Gamma Transform)"""
    # 轉換公式為 s = c * r^gamma。
    # 標準實作方法是先將像素值標準化至 [0, 1] 範圍，
    # 進行次方運算後，再將結果縮放回 [0, 255]。
    normalized_image = image_array / 255.0
    gamma_corrected = np.power(normalized_image, gamma)
    output_image = gamma_corrected * 255.0
    return output_image.astype(np.uint8)


# ===================================================================
# 任務 C: 影像縮放技術實作 (Image Resizing/Interpolation)
# ===================================================================


def nearest_neighbor_resize(image_array, new_height, new_width):
    """使用最近鄰內插法 (Nearest Neighbor) 縮放圖片。"""
    old_height, old_width = image_array.shape
    # 建立一個所需尺寸的空白 (全黑) 影像
    resized_image = np.zeros((new_height, new_width), dtype=np.uint8)

    # 計算原圖與新圖的尺寸比例
    y_scale = old_height / new_height
    x_scale = old_width / new_width

    # 遍歷新影像的每一個像素點
    for y_new in range(new_height):
        for x_new in range(new_width):
            # 根據比例，反向計算對應在原圖上的座標
            # 使用 round() 找到最接近的整數座標
            y_old = int(round(y_new * y_scale))
            x_old = int(round(x_new * x_scale))

            # 進行邊界檢查，防止計算出的座標超出原圖範圍
            y_old = min(y_old, old_height - 1)
            x_old = min(x_old, old_width - 1)

            # 將找到的原圖像素值，直接複製到新影像對應的位置
            resized_image[y_new, x_new] = image_array[y_old, x_old]

    return resized_image


def bilinear_interpolation_resize(image_array, new_height, new_width):
    """使用雙線性內插法 (Bilinear Interpolation) 縮放圖片。"""
    old_height, old_width = image_array.shape
    resized_image = np.zeros((new_height, new_width), dtype=np.uint8)

    y_scale = old_height / new_height
    x_scale = old_width / new_width

    for y_new in range(new_height):
        for x_new in range(new_width):
            # 反向計算對應在原圖上的「浮點數」座標
            y_old_float = y_new * y_scale
            x_old_float = x_new * x_scale

            # 找出浮點數座標左上方的整數點 (x1, y1)
            y1 = int(math.floor(y_old_float))
            x1 = int(math.floor(x_old_float))
            # 找出右下方的點 (x2, y2)，並進行邊界檢查
            y2 = min(y1 + 1, old_height - 1)
            x2 = min(x1 + 1, old_width - 1)

            # 計算浮點數座標與左上角點的距離，此距離將作為內插的權重
            dy = y_old_float - y1
            dx = x_old_float - x1

            # 取得周圍四個像素點 (Q11, Q12, Q21, Q22) 的值
            Q11 = image_array[y1, x1]
            Q12 = image_array[y2, x1]
            Q21 = image_array[y1, x2]
            Q22 = image_array[y2, x2]

            # 進行雙線性內插：
            # 1. 先在 x 方向上對頂部和底部進行線性內插
            R1 = (1 - dx) * Q11 + dx * Q21
            R2 = (1 - dx) * Q12 + dx * Q22
            # 2. 再在 y 方向上對 R1 和 R2 進行線性內插
            P = (1 - dy) * R1 + dy * R2

            # 將計算出的像素值 (四捨五入) 填入新影像
            resized_image[y_new, x_new] = int(round(P))

    return resized_image


# --- 3. 主程式執行區 (Main Execution Block) ---

if __name__ == "__main__":

    # --- 全域設定 (Global Settings) ---
    DATA_DIR = "data"
    OUTPUT_DIR = "results"

    # 定義要處理的圖片檔案
    RAW_FILES = {
        "goldhill": "goldhill.raw",
        "lena": "lena.raw",
        "peppers": "peppers.raw",
    }
    BMP_FILES = {"baboon": "baboon.bmp", "boat": "boat.bmp", "F16": "F16.bmp"}

    # --- 程式啟動 ---
    print("程式開始執行：任務 A, B & C\n")

    # 檢查並建立儲存結果的資料夾
    if not os.path.exists(OUTPUT_DIR):
        print(f"建立資料夾: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR)

    # 將 RAW 和 BMP 字典合併，方便統一處理
    all_images = {**RAW_FILES, **BMP_FILES}

    # --- 執行任務 A & B ---
    # 透過迴圈，為 all_images 中的每一張圖執行任務 A 和 B
    for name, filename in all_images.items():

        file_path = os.path.join(DATA_DIR, filename)

        # 根據副檔名動態選擇合適的讀取函式
        if filename.endswith(".raw"):
            image_data = read_raw_image(file_path)
        else:
            image_data = read_bmp_image(file_path)

        # 確保圖片成功讀取後才進行處理
        if image_data is not None:
            # 執行任務 A
            process_and_save_image(image_data, name, OUTPUT_DIR)

            # 執行任務 B
            print("執行任務 B: 影像增強...")

            # 1. 負片效果
            negative_result = image_negative(image_data)
            plt.figure()
            plt.imshow(negative_result, cmap="gray", vmin=0, vmax=255)
            plt.title(f"{name} - Negative")
            plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_negative.png"))
            plt.close()

            # 2. 對數轉換
            log_result = log_transform(image_data)
            plt.figure()
            plt.imshow(log_result, cmap="gray", vmin=0, vmax=255)
            plt.title(f"{name} - Log Transform")
            plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_log.png"))
            plt.close()

            # 3. 伽瑪轉換
            gamma_val = 0.5
            gamma_result = gamma_transform(image_data, gamma=gamma_val)
            plt.figure()
            plt.imshow(gamma_result, cmap="gray", vmin=0, vmax=255)
            plt.title(f"{name} - Gamma (y={gamma_val})")
            plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_gamma_{gamma_val}.png"))
            plt.close()

            print(f"圖片 {name} 的所有處理已完成。\n")

    # --- 執行任務 C ---
    # 任務 C 只需對一張代表性圖片進行，以展示演算法效果
    print("\n===== 開始執行任務 C: 影像縮放 =====")
    resize_test_image_name = "lena"
    resize_test_image_path = os.path.join(DATA_DIR, RAW_FILES[resize_test_image_name])
    base_image = read_raw_image(resize_test_image_path)

    if base_image is not None:
        # 執行作業指定的五組縮放實驗
        # C.i: 512x512 -> 128x128
        print("執行任務 C.i: 512x512 -> 128x128...")
        img_nn_i = nearest_neighbor_resize(base_image, 128, 128)
        img_bl_i = bilinear_interpolation_resize(base_image, 128, 128)
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_i_128x128_nn.png"),
            img_nn_i,
            cmap="gray",
        )
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_i_128x128_bl.png"),
            img_bl_i,
            cmap="gray",
        )

        # C.ii: 512x512 -> 32x32
        print("執行任務 C.ii: 512x512 -> 32x32...")
        img_nn_ii = nearest_neighbor_resize(base_image, 32, 32)
        img_bl_ii = bilinear_interpolation_resize(base_image, 32, 32)
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_ii_32x32_nn.png"),
            img_nn_ii,
            cmap="gray",
        )
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_ii_32x32_bl.png"),
            img_bl_ii,
            cmap="gray",
        )

        # C.iii: (32x32) -> 512x512
        print("執行任務 C.iii: (32x32) -> 512x512...")
        img_nn_iii = nearest_neighbor_resize(img_bl_ii, 512, 512)
        img_bl_iii = bilinear_interpolation_resize(img_bl_ii, 512, 512)
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_iii_32_to_512_nn.png"),
            img_nn_iii,
            cmap="gray",
        )
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_iii_32_to_512_bl.png"),
            img_bl_iii,
            cmap="gray",
        )

        # C.iv: 512x512 -> 1024x512
        print("執行任務 C.iv: 512x512 -> 1024x512...")
        img_nn_iv = nearest_neighbor_resize(base_image, 512, 1024)
        img_bl_iv = bilinear_interpolation_resize(base_image, 512, 1024)
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_iv_1024x512_nn.png"),
            img_nn_iv,
            cmap="gray",
        )
        plt.imsave(
            os.path.join(OUTPUT_DIR, f"{resize_test_image_name}_iv_1024x512_bl.png"),
            img_bl_iv,
            cmap="gray",
        )

        # C.v: (128x128) -> 256x512
        print("執行任務 C.v: (128x128) -> 256x512...")
        img_nn_v = nearest_neighbor_resize(img_bl_i, 512, 256)
        img_bl_v = bilinear_interpolation_resize(img_bl_i, 512, 256)
        plt.imsave(
            os.path.join(
                OUTPUT_DIR, f"{resize_test_image_name}_v_128_to_256x512_nn.png"
            ),
            img_nn_v,
            cmap="gray",
        )
        plt.imsave(
            os.path.join(
                OUTPUT_DIR, f"{resize_test_image_name}_v_128_to_256x512_bl.png"
            ),
            img_bl_v,
            cmap="gray",
        )

        print("任務 C 執行完畢。")

    # --- 程式結束 ---
    print("\n所有圖片處理完畢！")
    print(f"視覺化結果已儲存於 '{OUTPUT_DIR}' 資料夾中。")
    print("任務 A, B & C 全部完成！")
