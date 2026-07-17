<metadata>

name: yolo_dataset_generation

description:
读取Qwen3-VL与YOLO比对结果，自动提取YOLO漏检目标(FN)，生成YOLOv26可训练数据集，包括图片、标签以及dataset.yaml配置文件

input:
compare_yolo_result.json路径str,
原始图片目录str,
类别映射文件yaml路径str

output:
YOLO训练数据集目录str

dependency:
pyyaml,
opencv-python,
pillow

</metadata>


<instruction>


1.
校验输入compare_yolo_result.json、图片目录、类别映射文件是否存在


2.
读取skills2生成的compare_yolo_result.json


3.
筛选FN_objects:

    Qwen发现
    YOLO未检测


作为新增训练样本


4.
复制对应图片到dataset/images目录


5.
根据YOLO格式生成labels:

格式:

class_id
x_center
y_center
width
height


所有bbox必须为0-1归一化坐标


6.
根据class_mapping.yaml:

完成:

Qwen类别
        ↓
YOLO类别ID


7.
自动生成dataset.yaml:

包含:

path
train
val
names


8.
返回YOLO数据集绝对路径


</instruction>