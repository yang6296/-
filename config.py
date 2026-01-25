# config.py
# 存放项目的所有配置，例如文件路径

import os

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 定义资源文件夹路径
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# Dlib 模型文件路径
DLIB_PREDICTOR_PATH = os.path.join(ASSETS_DIR, "shape_predictor_68_face_landmarks.dat")

# 熊猫模板图片路径
PANDA_TEMPLATE_PATH = os.path.join(ASSETS_DIR, "panda_template.png")