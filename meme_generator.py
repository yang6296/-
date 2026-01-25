# meme_generator.py
# 包含创建熊猫表情包的核心函数

import cv2
import numpy as np
from PIL import Image
from face_processor import extract_face_features
from config import PANDA_TEMPLATE_PATH


# 这个值可能需要微调以达到最佳效果。
FEATURES_SCALE_FACTOR = 0.3

def create_panda_meme(user_image: np.ndarray):
    """
    主函数，接收用户上传的图片，返回合成后的表情包。

    :param user_image: Gradio传入的Numpy数组格式的图片 (RGB)
    :return: PIL.Image 格式的最终表情包
    """
    # --- 准备工作 ---
    panda_template = cv2.imread(PANDA_TEMPLATE_PATH)
    if panda_template is None:
        raise FileNotFoundError(f"错误：找不到 '{PANDA_TEMPLATE_PATH}'。请确保它在正确的路径下。")

    user_image_bgr = cv2.cvtColor(user_image, cv2.COLOR_RGB2BGR)

    # --- 提取五官 ---
    features_styled, mask, hull = extract_face_features(user_image_bgr)
    
    # --- 【关键修正】调整五官和遮罩的大小 ---

    # 1. 获取五官区域的边界框 (x, y, width, height)
    x, y, w, h = cv2.boundingRect(hull)

    # 2.【核心步骤】从全尺寸图像中裁剪出仅包含五官的紧凑矩形区域。
    #    这是保证等比例缩放的关键！
    if w == 0 or h == 0:
        raise ValueError("无法提取有效的五官区域，请检查照片质量。")
        
    cropped_features = features_styled[y : y+h, x : x+w]
    cropped_mask = mask[y : y+h, x : x+w]

    # 3. 获取熊猫模板的尺寸
    panda_h, panda_w, _ = panda_template.shape

    # 4. 计算缩放后的目标宽度
    target_features_w = int(panda_w * FEATURES_SCALE_FACTOR)
    
    # 5. 计算缩放比例 (基于裁剪后图像的宽度 w)
    scale_ratio = target_features_w / w
    
    # 6. 根据比例计算新的高度，保持正确的宽高比
    target_features_h = int(h * scale_ratio)
    
    # 7. 对裁剪后的紧凑图像进行缩放
    resized_features = cv2.resize(
        cropped_features, (target_features_w, target_features_h), interpolation=cv2.INTER_AREA
    )
    # 对遮罩也进行同样尺寸的缩放
    resized_mask = cv2.resize(
        cropped_mask, (target_features_w, target_features_h), interpolation=cv2.INTER_AREA
    )
    # --- 调整大小部分结束 ---

    # --- 图像融合 ---
    # 定义在熊猫模板上的目标中心位置
    target_center = (panda_w // 2, int(panda_h * 0.45))

    # 使用泊松融合，传入调整大小后的图像和遮罩
    final_image = cv2.seamlessClone(
        resized_features,
        panda_template,
        resized_mask,
        target_center,
        cv2.NORMAL_CLONE
    )
    
    # --- 返回结果 ---
    final_image_rgb = cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(final_image_rgb)