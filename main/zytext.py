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

    model = YOLO(r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\main\test1\test1\weights\best.pt")
    model.eval()
    results = model.val(data=r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\ultralytics\cfg\datasets\mydataset.yaml", imgsz=640)
    ap = results.box.ap.reshape(4,1)
    print(results.box.r_curve,results.box.r_curve.shape)
    # print(results.box.ap.shape,results.box.r_curve.shape,results.box.p_curve.shape)
    met.plot_pr_curve(results.box.r_curve,results.box.p_curve,ap,save_dir=Path("pr_curve.png"),names=results.names, on_plot=None)

    # print(dir(model))
    # bestmet=model.val(data=r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\ultralytics\cfg\datasets\mydataset.yaml",imgsz=640)
    # mymetrics=met.DetMetrics(save_dir=r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\main\test1\test1\weights",plot=True)
    # mymetrics.add_model(model)
    # mymetrics.
    # model = YOLO(r"ultralytics-main/main/test1/test5/weights/best.pt")

    # train_results = model.train(
    #     # data="ultralytics/cfg/datasets/mydataset.yaml",  # 数据集 YAML 路径
    #     data=r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\ultralytics\cfg\datasets\mydataset.yaml",
    #     epochs=80,  # 训练轮次
    #     imgsz=640,  # 训练图像尺寸
    #     device="cuda",
    #     name="test5",
    #     project="test2",
    #     classes=[0,1,2,3],
    #     plots=True,
    #     batch=8,
    # )
    #
    # metrics = model.val()
    # 在图像上执行对象检测

    # results = model([r"D:\ZY_code\ancondatext\pythonProject22\text\361.jpg",r"D:\ZY_code\ancondatext\pythonProject22\text\362.jpg"],save=True, imgsz=(640,480), conf=0.5,show=True)
    # results = model([r"D:\ZY_code\ancondatext\yolov11\ultralytics-main\main\307.jpg"],save=True, imgsz=(640,480), conf=0.5,show=True)
    # for r in results:
    #     print(r.boxes)
    # results[0].show()
    # 将模型导出为 ONNX 格式
    # path = model.export(format="onnx")

    # path: /mnt/d/ZY_code/ancondatext/yolov11/ultralytics-main/main/dataset # dataset root dir
    # train: train/images # train images (relative to 'path') 1052 images
    # val: val/images # val images (relative to 'path') 225 images
    # test: test/images # test images (relative to 'path') 227 images