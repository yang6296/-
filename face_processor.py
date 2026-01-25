# face_processor.py
# 封装所有与人脸检测、关键点定位和五官提取相关的操作

import cv2
import dlib
import numpy as np
from config import DLIB_PREDICTOR_PATH

# --- 1. 初始化模型 (在模块加载时执行一次) ---
try:
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(DLIB_PREDICTOR_PATH)
except RuntimeError:
    raise FileNotFoundError(f"错误: 找不到 Dlib 模型文件 '{DLIB_PREDICTOR_PATH}'。请确保它已下载并放在正确的 'assets' 目录下。")


def extract_face_features(image_bgr: np.ndarray):
    """
    从BGR格式的图像中检测人脸，并提取风格化的五官区域。

    :param image_bgr: 使用OpenCV读取的BGR格式图像。
    :return: a tuple containing:
             - features_styled_3ch (np.ndarray): 风格化处理后的三通道五官图像。
             - mask_3ch (np.ndarray): 五官区域的三通道遮罩。
             - hull (np.ndarray): 包围五官的凸包(convex hull)。
    """
    gray_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    
    # --- 人脸和关键点检测 ---
    faces = detector(gray_image)
    if not faces:
        raise ValueError("未检测到人脸，请上传一张清晰的正面人脸照片！")

    face = faces[0]
    landmarks = predictor(gray_image, face)
    points = np.array([(p.x, p.y) for p in landmarks.parts()], dtype=np.int32)

    # --- 提取五官区域 ---
    # 选取眉毛、眼睛、鼻子和嘴巴外轮廓的点
    feature_indices = list(range(17, 68))
    feature_points = points[feature_indices]
    
    # 创建一个凸包来包围所有五官点
    hull = cv2.convexHull(feature_points)

    # 创建一个遮罩
    mask = np.zeros_like(gray_image)
    cv2.fillConvexPoly(mask, hull, 255)
    
    # --- 五官图像处理 ---
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    features_isolated = cv2.bitwise_and(image_bgr, mask_3ch)

    # 风格化处理：转为黑白并增强对比度
    features_gray = cv2.cvtColor(features_isolated, cv2.COLOR_BGR2GRAY)
    features_styled = cv2.equalizeHist(features_gray)
    features_styled_3ch = cv2.cvtColor(features_styled, cv2.COLOR_GRAY2BGR)
    
    return features_styled_3ch, mask_3ch, hull