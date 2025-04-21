import os
import xml.etree.ElementTree as ET
# 定义类别映射
class_mapping = {
    "针孔": 0,
    "划痕": 1,
    "脏污": 2,
    "褶皱": 3
}
# 输入路径
xml_dir = r"D:\ZY_code\ancondatext\pythonProject22\DatasetId_1780645_1678715680\Annotations"  # XML 文件所在目录
output_dir = r"D:\ZY_code\ancondatext\pythonProject22\DatasetId_1780645_1678715680\labels"  # 输出 TXT 文件目录

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 遍历所有 XML 文件
for xml_file in os.listdir(xml_dir):
    if not xml_file.endswith(".xml"):
        continue

    # 解析 XML 文件
    tree = ET.parse(os.path.join(xml_dir, xml_file))
    root = tree.getroot()

    # 获取图像尺寸
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    # 存储转换后的标注信息
    yolo_annotations = []

    # 遍历所有 object 标签
    for obj in root.findall("object"):
        name = obj.find("name").text
        bndbox = obj.find("bndbox")

        # 获取边界框坐标
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # 计算归一化坐标
        x_center = (xmin + xmax) / 2.0 / width
        y_center = (ymin + ymax) / 2.0 / height
        bbox_width = (xmax - xmin) / width
        bbox_height = (ymax - ymin) / height

        # 获取类别 ID
        class_id = class_mapping[name]

        # 添加到标注列表
        yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}")

    # 写入 TXT 文件
    txt_file = os.path.splitext(xml_file)[0] + ".txt"
    with open(os.path.join(output_dir, txt_file), "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_annotations))

print("XML 转换完成！")