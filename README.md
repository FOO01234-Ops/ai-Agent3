## 1. 项目简介

SKILLS 是一套**Qwen3VL 视觉大模型 + YOLO 目标检测**全自动闭环训练工单系统。
解决传统检测模型人工标注成本高、难迭代、漏检错检样本无法自动回流训练的痛点。

### 核心闭环链路

原始图像推理 → YOLO 生成初始标注 → Qwen3VL 校验修正标签 → 筛选难例坏样本 → 增量数据集构建 → YOLO 增量训练 → 指标评估自动判定是否下一轮迭代

### 适用场景

工业缺陷检测、通用目标识别、自动驾驶感知、小样本物体检测迭代

## 2. 项目简介

### 硬件最低配置

- GPU 显存 ≥16GB，推荐 24GB+（同时加载 Qwen3VL + YOLO）
- CUDA >= 12.1
- Python 3.10 ~ 3.11

一键安装依赖

pip install -r requirements.txt

requirements.txt 核心依赖清单

torch>=2.4.0
torchvision>=0.19.0
ultralytics>=8.2.0
transformers>=4.48.0
accelerate
opencv-python
pillow
numpy
pandas
matplotlib
pyyaml
tqdm
scikit-learn
bitsandbytes

## 3. SKILLS 工单完整流程

### Stage 1 图像输入 & YOLO 初次推理

1. 将业务原始图片放入 `data/raw_images`
2. 执行 YOLO 批量推理，生成 txt 格式临时标注
3. 过滤低置信度检测框，输出基础检测结果

### Stage 2 Qwen3VL 多模态校验修正（核心能力）

1. 原图 + YOLO 检测框送入 Qwen3VL 多模态模型
2. 固定 Prompt 校验三类问题：漏检目标、分类错误、边界框偏移
3. 输出标准 YOLO 归一化坐标 + 类别，自动修复错误标签
4. 过滤模型置信度过低的不可信标注样本

### Stage 3 难例坏样本自动归集

1. 对比原始 YOLO 标签与 Qwen 修正标签差异
2. 将存在漏检、错分、大幅框偏移图像存入坏样本池
3. 自动去重、剔除模糊、过度遮挡无效样本

### Stage 4 增量数据集自动化构建

1. 合并优质原始样本 + Qwen 修正难例样本
2. 按配置比例自动划分训练 / 验证 / 测试集
3. 自动生成 YOLO 所需 `dataset.yaml` 类别配置文件

### Stage 5 YOLO 增量闭环训练

1. 加载上一轮迭代最优权重作为预训练权重
2. 读取增量数据集启动增量训练
3. 自动保存每轮最优权重，记录 Loss、mAP、Precision、Recall

### Stage 6 模型评估 & 迭代判定

1. 在独立测试集完成推理评估，输出量化指标表格
2. 对比预设 mAP 阈值：
   - 达标：终止工单，导出最终权重与完整报告
   - 未达标：自动进入下一轮闭环迭代
3. 所有指标、日志、可视化结果归档至 `outputs`

## 4. 快速启动项目

### 4.1 修改配置文件

1. `config/pipeline.yaml`：设置最大迭代轮次、mAP 停止阈值、数据集划分比例
2. `config/qwen3vl_infer.yaml`：配置模型本地路径、4/8bit 量化、推理 batch
3. `config/yolo_train.yaml`：调整批次、学习率、类别数量、训练轮数

### 4.2 一键启动完整闭环工单

# Python 直接启动总流水线
python src/main_pipeline.py

### 4.3 单模块独立调试

# 仅执行YOLO推理生成初始标注
python src/yolo_infer.py

# 仅执行Qwen3VL标签修正
python src/qwen3vl_corrector.py

# 单独运行增量训练
python src/yolo_train_loop.py

6. 输出文件说明

- `outputs/images/`：视频流切帧后存储的图片
- `outputs/qwen_compare/compare.json`：切帧后的json文件
- `runs/train1 - 5/`：训练后轮数的记录

## 5. 后续扩展方向

- 接入摄像头 / 图片流实时在线闭环训练
- 支持多工单并行分布式调度
- 增加简易 Web 前端展示迭代曲线、样本可视化
- 权重一键导出 ONNX / TensorRT 部署格式
- 对接对象存储，支持百万级海量图像分布式处理