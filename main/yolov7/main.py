from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib import font_manager, pyplot as plt
from ultralytics.utils.plotting import Annotator
import ultralytics.utils.callbacks as callbacks
import os
from pathlib import Path
import ultralytics.utils.metrics as met
if __name__ == '__main__':
    fontPath=r"C:\Users\ASUS\AppData\Roaming\Ultralytics\msyh.ttc" #字体路径
    # font = font_manager.FontProperties(fname=fontPath)
    # font_manager.fontManager.ttflist = []
    # font_manager.fontManager.addfont(fontPath)
    # plt.rcParams['font.family'] = font.get_name()
    if os.path.exists(fontPath):
        font_manager.fontManager.addfont(fontPath)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=fontPath).get_name()
    else:
        print(f"字体文件 {fontPath} 不存在，请检查路径。")
    # model = YOLO(r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\main\test1\test1\weights\best.pt")
    # model = YOLO(r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\ultralytics\cfg\models\11\yolo11n.yaml")

    model = YOLO(r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\ultralytics\cfg\models\v7\yolov7n.yaml")
    # model=YOLO()

    model.train(
        # model=r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\ultralytics\cfg\models\v7\yolov7n.yaml",
        # data="ultralytics/cfg/datasets/mydataset.yaml",  # 数据集 YAML 路径
        data=r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\ultralytics\cfg\datasets\mydataset.yaml",
        epochs=80,  # 训练轮次
        imgsz=640,  # 训练图像尺寸
        device="cuda",
        name="test5",
        project="test2",
        classes=[0,1,2,3],
        plots=True,
        batch=8,
        close_mosaic=15,
        workers=16,
    )
    model.eval()
    metrics = model.val()