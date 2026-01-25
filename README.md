# 🐼 熊猫表情包生成器

基于 Dlib 68 点模型实现人脸特征提取，开发了 OpenCV 泊松融合算法与 Gradio 交互系统。设计了局部特征裁剪缩放算法，完成人脸检测、特征提取、图像融合等核心模块。

## 项目简介
基于Dlib和OpenCV的人脸特征识别系统，可将用户上传的照片与熊猫模板融合生成趣味表情包。包含人脸检测、关键点定位、图像融合三大核心模块。

## 环境要求
- Python 3.8+
- 依赖库：
opencv-python 4.11.0.86
dlib   20.0.0
numpy   1.26.4
Pillow   10.4.0
gradio   5.33.0

## 系统环境
- win11
- 集成开发环境：Visual Studio Code

## 快速开始
```bash
python app.py# -
