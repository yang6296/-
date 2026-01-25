# app.py
# Gradio 用户界面和应用启动入口

import gradio as gr
from meme_generator import create_panda_meme

# 定义一个错误处理函数，以便在界面上显示更友好的错误信息
def safe_create_panda_meme(user_image):
    if user_image is None:
        raise gr.Error("请先上传一张图片！")
    try:
        return create_panda_meme(user_image)
    except (ValueError, FileNotFoundError) as e:
        # 将程序中抛出的异常转换为Gradio的错误提示
        raise gr.Error(str(e))
    except Exception as e:
        # 捕获其他未知错误
        print(f"An unexpected error occurred: {e}")
        raise gr.Error("发生未知错误，请检查后台日志或联系管理员。")

def main():
    """主函数，创建并启动 Gradio 应用"""
    iface = gr.Interface(
        fn=safe_create_panda_meme,
        inputs=gr.Image(type="numpy", label="上传你的人脸照片"),
        outputs=gr.Image(type="pil", label="生成的熊猫表情包"),
        title="🐼 熊猫表情包生成器 🐼",
        description="上传一张清晰的正面人脸照片，程序会自动识别五官并为你制作一个专属的熊猫表情包。基于 Dlib 和 OpenCV。",
        allow_flagging="never",
        examples=[
            ["assets/example_face.jpg"] # 你可以放一张示例图片在 assets 文件夹
        ]
    )

    # 启动Web服务
    iface.launch()

if __name__ == "__main__":
    main()