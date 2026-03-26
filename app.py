import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from sklearn.metrics import pairwise_distances_argmin
import io

# ==========================================
# 1. 定义色卡数据库 (根据你提供的图片完整录入)
# ==========================================
COLOR_PALETTE = {
    # --- A 系列 ---
    "A1": (250, 245, 205), "A2": (252, 254, 214), "A3": (252, 255, 146), "A4": (247, 236, 92),
    "A5": (240, 216, 58), "A6": (253, 169, 81), "A7": (250, 140, 79), "A8": (251, 218, 77),
    "A9": (247, 157, 95), "A10": (244, 126, 56), "A11": (254, 219, 153), "A12": (253, 162, 118),
    "A13": (254, 198, 103), "A14": (247, 88, 66), "A15": (251, 246, 94), "A16": (254, 255, 151),
    "A17": (253, 225, 115), "A18": (252, 191, 128), "A19": (253, 126, 119), "A20": (249, 214, 110),
    "A21": (250, 227, 147), "A22": (237, 248, 120), "A23": (228, 200, 186), "A24": (243, 246, 169),
    "A25": (255, 215, 133), "A26": (255, 199, 52),
    # --- B 系列 ---
    "B1": (223, 241, 59), "B2": (100, 243, 67), "B3": (161, 245, 134), "B4": (95, 223, 52),
    "B5": (57, 225, 88), "B6": (100, 224, 164), "B7": (62, 174, 124), "B8": (29, 155, 84),
    "B9": (42, 80, 55), "B10": (154, 209, 186), "B11": (98, 112, 50), "B12": (26, 110, 61),
    "B13": (200, 132, 125), "B14": (171, 232, 79), "B15": (48, 83, 53), "B16": (192, 237, 79),
    "B17": (158, 179, 62), "B18": (230, 237, 79), "B19": (38, 138, 142), "B20": (203, 236, 207),
    "B21": (24, 97, 106), "B22": (10, 66, 65), "B23": (52, 59, 26), "B24": (232, 250, 166),
    "B25": (78, 132, 109), "B26": (144, 124, 53), "B27": (208, 224, 175), "B28": (158, 229, 187),
    "B29": (198, 223, 95), "B30": (227, 251, 177), "B31": (180, 230, 145), "B32": (146, 176, 96),
    # --- C 系列 ---
    "C1": (240, 254, 228), "C2": (171, 248, 254), "C3": (26, 224, 247), "C4": (68, 205, 251),
    "C5": (6, 170, 223), "C6": (84, 167, 233), "C7": (57, 119, 202), "C8": (15, 82, 189),
    "C9": (51, 73, 195), "C10": (60, 188, 227), "C11": (42, 222, 211), "C12": (30, 51, 78),
    "C13": (205, 231, 254), "C14": (213, 252, 247), "C15": (33, 197, 196), "C16": (24, 88, 162),
    "C17": (2, 209, 243), "C18": (24, 134, 157), "C19": (24, 134, 157), "C20": (26, 112, 169),
    "C21": (188, 221, 252), "C22": (107, 177, 187), "C23": (200, 226, 253), "C24": (126, 197, 249),
    "C25": (169, 232, 224), "C26": (66, 173, 207), "C27": (208, 222, 249), "C28": (189, 206, 232),
    "C29": (54, 74, 137),
    # --- D 系列 ---
    "D1": (172, 183, 239), "D2": (134, 141, 211), "D3": (53, 84, 175), "D4": (22, 45, 123),
    "D5": (179, 78, 198), "D6": (179, 123, 220), "D7": (135, 88, 169), "D8": (227, 210, 254),
    "D9": (213, 185, 244), "D10": (48, 26, 73), "D11": (190, 185, 226), "D12": (220, 153, 206),
    "D13": (181, 13, 141), "D14": (134, 41, 147), "D15": (47, 31, 140), "D16": (226, 228, 240),
    "D17": (199, 211, 249), "D18": (154, 100, 184), "D19": (216, 194, 217), "D20": (154, 53, 173),
    "D21": (148, 5, 149), "D22": (56, 56, 154), "D23": (234, 219, 248), "D24": (118, 138, 225),
    "D25": (73, 80, 194), "D26": (214, 198, 235),
    # --- E 系列 ---
    "E1": (246, 212, 203), "E2": (252, 193, 221), "E3": (246, 189, 232), "E4": (232, 100, 158),
    "E5": (240, 86, 159), "E6": (235, 65, 114), "E7": (197, 54, 116), "E8": (253, 219, 233),
    "E9": (227, 118, 199), "E10": (209, 59, 149), "E11": (247, 218, 212), "E12": (246, 147, 191),
    "E13": (181, 1, 106), "E14": (250, 212, 191), "E15": (245, 201, 202), "E16": (251, 244, 236),
    "E17": (247, 227, 236), "E18": (249, 200, 219), "E19": (246, 187, 209), "E20": (215, 198, 206),
    "E21": (192, 157, 164), "E22": (179, 140, 159), "E23": (147, 125, 138), "E24": (222, 190, 129),
    # --- F 系列 ---
    "F1": (254, 147, 129), "F2": (246, 61, 75), "F3": (238, 78, 62), "F4": (251, 42, 64),
    "F5": (225, 3, 40), "F6": (145, 54, 53), "F7": (145, 25, 50), "F8": (187, 1, 38),
    "F9": (224, 103, 122), "F10": (135, 70, 40), "F11": (89, 35, 35), "F12": (243, 83, 107),
    "F13": (244, 92, 69), "F14": (252, 173, 178), "F15": (213, 5, 39), "F16": (248, 192, 169),
    "F17": (232, 155, 125), "F18": (208, 127, 74), "F19": (190, 69, 74), "F20": (198, 148, 149),
    "F21": (242, 184, 198), "F22": (247, 195, 208), "F23": (237, 128, 108), "F24": (224, 157, 175),
    "F25": (232, 72, 84),
    # --- G 系列 ---
    "G1": (255, 228, 211), "G2": (252, 198, 172), "G3": (241, 196, 165), "G4": (220, 179, 135),
    "G5": (231, 179, 78), "G6": (227, 160, 20), "G7": (152, 92, 58), "G8": (113, 61, 47),
    "G9": (228, 182, 133), "G10": (218, 140, 66), "G11": (218, 200, 152), "G12": (254, 201, 147),
    "G13": (178, 113, 75), "G14": (139, 104, 76), "G15": (246, 248, 227), "G16": (242, 216, 193),
    "G17": (119, 84, 78), "G18": (255, 227, 213), "G19": (221, 125, 65), "G20": (165, 69, 47),
    "G21": (179, 133, 97),
    # --- H 系列 ---
    "H1": (255, 255, 255), "H2": (251, 251, 251), "H3": (180, 180, 180), "H4": (135, 135, 135),
    "H5": (70, 70, 72), "H6": (44, 44, 44), "H7": (1, 1, 1), "H8": (231, 214, 220),
    "H9": (239, 237, 238), "H10": (235, 235, 235), "H11": (205, 205, 205), "H12": (253, 246, 238),
    "H13": (244, 239, 209), "H14": (206, 215, 212), "H15": (154, 166, 166), "H16": (27, 18, 19),
    "H17": (240, 238, 239), "H18": (252, 255, 246), "H19": (242, 238, 229), "H20": (150, 160, 159),
    "H21": (248, 251, 230), "H22": (202, 202, 210), "H23": (155, 156, 148),
    # --- M 系列 ---
    "M1": (187, 198, 182), "M2": (144, 153, 148), "M3": (105, 126, 128), "M4": (224, 212, 188),
    "M5": (209, 204, 175), "M6": (176, 170, 134), "M7": (176, 167, 150), "M8": (174, 127, 130),
    "M9": (166, 136, 98), "M10": (196, 179, 187), "M11": (158, 117, 146), "M12": (100, 74, 81),
    "M13": (199, 146, 102), "M14": (194, 116, 100), "M15": (116, 125, 122),
}

# 将色号字典转换为 numpy 数组以便计算
PALETTE_CODES = list(COLOR_PALETTE.keys())
PALETTE_RGB = np.array([COLOR_PALETTE[code] for code in PALETTE_CODES])

# ==========================================
# 2. 核心处理函数
# ==========================================
def process_image(image, pixel_size, show_codes):
    # 1. 预处理：裁剪为像素大小的整数倍
    width, height = image.size
    new_width = (width // pixel_size) * pixel_size
    new_height = (height // pixel_size) * pixel_size

    if new_width == 0 or new_height == 0:
        return None, None, "图片太小或豆子设置太大，请调整参数。"

    # 裁剪居中
    left = (width - new_width) / 2
    top = (height - new_height) / 2
    right = (width + new_width) / 2
    bottom = (height + new_height) / 2
    img_cropped = image.crop((left, top, right, bottom))

    # 缩小 (像素化)
    small_w = new_width // pixel_size
    small_h = new_height // pixel_size
    img_small = img_cropped.resize((small_w, small_h), resample=Image.Resampling.NEAREST)

    # 2. 颜色匹配 (匹配到真实色号)
    img_array = np.array(img_small)
    h, w, _ = img_array.shape

    # 将像素数据重塑为二维数组
    pixel_data = img_array.reshape(-1, 3)

    # 计算每个像素点距离哪个色卡颜色最近 (关键修改)
    closest_color_indices = pairwise_distances_argmin(pixel_data, PALETTE_RGB)

    # 获取匹配后的颜色
    quantized_pixels = PALETTE_RGB[closest_color_indices].reshape(h, w, 3)

    # 获取对应的色号代码 (用于画图)
    code_map = np.array(PALETTE_CODES)[closest_color_indices].reshape(h, w)

    # 统计用到的色号 (用于生成图例)
    used_codes = set(code_map.flatten())

    # 3. 放大回原尺寸
    result_large = Image.fromarray(quantized_pixels.astype(np.uint8)).resize(
        (new_width, new_height), resample=Image.Resampling.NEAREST
    )

    # 4. 绘制网格和色号
    draw = ImageDraw.Draw(result_large)
    grid_color = "black"

    # 尝试加载字体
    try:
        # 尝试加载系统字体，如果失败则使用默认
        font_size = max(8, pixel_size // 2)  # 字体大小随格子大小变化
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    for y in range(h):
        for x in range(w):
            # 计算格子坐标
            left = x * pixel_size
            top = y * pixel_size
            right = left + pixel_size
            bottom = top + pixel_size

            # 填充颜色 (使用匹配后的颜色)
            color_tuple = tuple(quantized_pixels[y, x])
            draw.rectangle([left, top, right, bottom], fill=color_tuple, outline=grid_color)

            # 绘制文字
            if show_codes:
                current_code = code_map[y, x]
                # 自动判断文字颜色 (深色背景用白字，浅色背景用黑字)
                brightness = np.mean(color_tuple)
                text_color = "white" if brightness < 128 else "black"

                # 计算文字位置居中
                try:
                    # 新版 Pillow 使用 textbbox
                    bbox = draw.textbbox((0, 0), current_code, font=font)
                    text_w = bbox[2] - bbox[0]
                    text_h = bbox[3] - bbox[1]
                except:
                    # 旧版 Pillow 兼容
                    text_w, text_h = draw.textsize(current_code, font=font)

                text_x = left + (pixel_size - text_w) / 2
                text_y = top + (pixel_size - text_h) / 2 - 1  # 微调垂直居中

                draw.text((text_x, text_y), current_code, fill=text_color, font=font)

    # 5. 生成色卡图 (图例)
    # 创建一个宽图来放色卡
    legend_height = 120
    legend_width = new_width
    legend_img = Image.new('RGB', (legend_width, legend_height), 'white')
    legend_draw = ImageDraw.Draw(legend_img)

    # 计算每个色块的宽度
    valid_codes = sorted(list(used_codes))  # 对用到的色号排序
    num_used = len(valid_codes)
    if num_used == 0:
        num_used = 1  # 防止除以0

    block_w = legend_width // num_used

    for i, code in enumerate(valid_codes):
        r, g, b = COLOR_PALETTE[code]
        x_start = i * block_w
        x_end = (i + 1) * block_w

        # 画色块
        legend_draw.rectangle([x_start, 10, x_end, 60], fill=(r, g, b), outline="black")

        # 写代码 (如 A1, B2)
        if show_codes:
            try:
                bbox = legend_draw.textbbox((0, 0), code, font=font)
                text_w = bbox[2] - bbox[0]
            except:
                text_w, _ = legend_draw.textsize(code, font=font)

            text_x = x_start + (block_w - text_w) / 2
            legend_draw.text((text_x, 70), code, fill="black", font=font)

    return result_large, legend_img, None


# ==========================================
# 3. Streamlit 界面逻辑
# ==========================================
st.set_page_config(page_title="专业拼豆图纸生成器", layout="wide")
st.title("🎨 专业拼豆图纸生成器 (真实色号版)")
st.markdown("上传照片，自动生成带有 **真实色号**（如 A1, H7）的拼豆图纸。")

# --- 侧边栏：参数设置 ---
st.sidebar.header("⚙️ 参数设置")
uploaded_file = st.sidebar.file_uploader("📤 上传图片", type=["jpg", "jpeg", "png"])
pixel_size = st.sidebar.slider("豆子大小 (像素)", min_value=5, max_value=50, value=15, step=1)
show_codes = st.sidebar.checkbox("在格子里显示色号", value=True)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    # 简单的图片压缩，防止大图卡顿
    max_width = 800
    if image.width > max_width:
        ratio = max_width / image.width
        image = image.resize((max_width, int(image.height * ratio)))

    with st.spinner('正在计算最接近的色号并生成图纸...'):
        final_img, legend_img, error = process_image(image, pixel_size, show_codes)

    if error:
        st.error(error)
    else:
        st.subheader("生成的拼豆图纸")
        st.image(final_img, caption="带色号的图纸", use_column_width=True)

        st.subheader("🎨 颜色对照表 (图例)")
        st.image(legend_img, caption="本图使用的色号", use_column_width=True)

        # --- 下载功能 ---
        # 把图纸和图例拼在一起下载
        combined_img = Image.new('RGB', (final_img.width, final_img.height + legend_img.height + 50), color='white')
        combined_img.paste(final_img, (0, 0))
        combined_img.paste(legend_img, (0, final_img.height + 10))

        buf = io.BytesIO()
        combined_img.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            label="📥 下载完整图纸 (含下方图例)",
            data=byte_im,
            file_name="perler_pattern_full.png",
            mime="image/png"
        )
else:
    st.info("请在左侧上传一张图片开始生成。")

st.markdown("---")
st.caption("提示：程序会自动将图片颜色匹配到最接近的真实豆子颜色。")