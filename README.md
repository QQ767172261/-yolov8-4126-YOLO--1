如何使用深度学习框架训练使用 船舶类 遥感图像船舶检测数据集】nc=1 标签names: ['ship',] 名称：【‘船’】共4126张，8:1:1比例划分，（train;3300张，val：412张，test：414张标注文件为YOLO适用的txt格式。可以直接用于模型训练。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/640993d58cc5499aaf1ea3fb5ffd61c1.jpeg)
【遥感图像船舶检测数据集】nc=1 标签names: ['ship',]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/60b3babdbc97452b88665ff3db5b244c.png)

名称：【‘船’】共4126张，8:1:1比例划分，（train;3300张，val：412张，test：414张标注文件为YOLO适用的txt格式。可以直接用于模型训练。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fb2f0b648c794fc68b81643e700d427f.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b5757b54482140f38aab8c40b0fce0d2.png)
如何使用遥感图像船舶检测数据集（包含4126张图像和YOLO格式的标注文件）来训练一个目标检测模型。具体来说，我们将使用YOLOv8架构来进行目标检测任务。以下是完整的步骤和代码示例。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4641b950b0c64d0288c621fc926e0012.jpeg)

### 项目结构

```
ship_detection/
├── main.py
├── train.py
├── evaluate.py
├── infer.py
├── visualize.py
├── datasets/
│   ├── ship_images/
│   │   ├── images/
│   │   ├── labels/
│   │   ├── train.txt
│   │   ├── val.txt
│   │   └── test.txt
├── best_ship_model.pt
├── requirements.txt
└── data.yaml
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bdb5f77675114dd0bc7fc73c5e62fd93.jpeg)

### 文件内容

#### requirements.txt
```plaintext
opencv-python==4.5.3.56
torch==2.0.0+cu117
matplotlib
numpy
pandas
albumentations
ultralytics
```

#### data.yaml
```yaml
train: ./datasets/ship_images/images/train
val: ./datasets/ship_images/images/val
test: ./datasets/ship_images/images/test

nc: 1
names: ['ship']
```

### 数据准备

1. **划分数据集**:
    将你的图像和标注文件分别放入 `datasets/ship_images/images` 和 `datasets/ship_images/labels` 目录中。
    使用脚本划分数据集为训练集、验证集和测试集，并生成 `train.txt`、`val.txt` 和 `test.txt` 文件。

    示例脚本 `split_dataset.py`:
    ```python
    import os
    import random
    import shutil

    def split_dataset(image_dir, label_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
        images = [f for f in os.listdir(image_dir) if f.endswith(('.bmp', '.jpg', '.jpeg', '.png'))]
        num_train = int(len(images) * train_ratio)
        num_val = int(len(images) * val_ratio)
        num_test = len(images) - num_train - num_val
        
        train_images = images[:num_train]
        val_images = images[num_train:num_train + num_val]
        test_images = images[num_train + num_val:]
        
        if not os.path.exists(os.path.join(output_dir, 'images')):
            os.makedirs(os.path.join(output_dir, 'images'))
        if not os.path.exists(os.path.join(output_dir, 'labels')):
            os.makedirs(os.path.join(output_dir, 'labels'))
        if not os.path.exists(os.path.join(output_dir, 'images/train')):
            os.makedirs(os.path.join(output_dir, 'images/train'))
        if not os.path.exists(os.path.join(output_dir, 'images/val')):
            os.makedirs(os.path.join(output_dir, 'images/val'))
        if not os.path.exists(os.path.join(output_dir, 'images/test')):
            os.makedirs(os.path.join(output_dir, 'images/test'))
        if not os.path.exists(os.path.join(output_dir, 'labels/train')):
            os.makedirs(os.path.join(output_dir, 'labels/train'))
        if not os.path.exists(os.path.join(output_dir, 'labels/val')):
            os.makedirs(os.path.join(output_dir, 'labels/val'))
        if not os.path.exists(os.path.join(output_dir, 'labels/test')):
            os.makedirs(os.path.join(output_dir, 'labels/test'))

        with open(os.path.join(output_dir, 'train.txt'), 'w') as train_f:
            with open(os.path.join(output_dir, 'val.txt'), 'w') as val_f:
                with open(os.path.join(output_dir, 'test.txt'), 'w') as test_f:
                    for img_name in train_images:
                        src_img_path = os.path.join(image_dir, img_name)
                        dst_img_path = os.path.join(output_dir, 'images/train', img_name)
                        shutil.copy(src_img_path, dst_img_path)
                        train_f.write(dst_img_path + '\n')
                        
                        label_name = img_name.replace('.bmp', '.txt').replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
                        src_label_path = os.path.join(label_dir, label_name)
                        dst_label_path = os.path.join(output_dir, 'labels/train', label_name)
                        shutil.copy(src_label_path, dst_label_path)
                        train_f.write(dst_label_path + '\n')
                    
                    for img_name in val_images:
                        src_img_path = os.path.join(image_dir, img_name)
                        dst_img_path = os.path.join(output_dir, 'images/val', img_name)
                        shutil.copy(src_img_path, dst_img_path)
                        val_f.write(dst_img_path + '\n')
                        
                        label_name = img_name.replace('.bmp', '.txt').replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
                        src_label_path = os.path.join(label_dir, label_name)
                        dst_label_path = os.path.join(output_dir, 'labels/val', label_name)
                        shutil.copy(src_label_path, dst_label_path)
                        val_f.write(dst_label_path + '\n')
                    
                    for img_name in test_images:
                        src_img_path = os.path.join(image_dir, img_name)
                        dst_img_path = os.path.join(output_dir, 'images/test', img_name)
                        shutil.copy(src_img_path, dst_img_path)
                        test_f.write(dst_img_path + '\n')
                        
                        label_name = img_name.replace('.bmp', '.txt').replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
                        src_label_path = os.path.join(label_dir, label_name)
                        dst_label_path = os.path.join(output_dir, 'labels/test', label_name)
                        shutil.copy(src_label_path, dst_label_path)
                        test_f.write(dst_label_path + '\n')

    # 示例用法
    image_dir = './datasets/ship_images/images'
    label_dir = './datasets/ship_images/labels'
    output_dir = './datasets/ship_images'
    split_dataset(image_dir, label_dir, output_dir)
    ```

2. **运行数据集划分脚本**:
    ```bash
    python split_dataset.py
    ```

### 训练脚本

#### train.py
```python
from ultralytics import YOLO

# 设置随机种子以保证可重复性
import torch
torch.manual_seed(42)

# 定义数据集路径
dataset_config = 'data.yaml'

# 加载预训练的YOLOv8模型
model = YOLO('yolov8n.pt')

# 训练模型
results = model.train(
    imgsz=640,
    batch=16,
    epochs=50,
    data=dataset_config,
    weights='yolov8n.pt',
    name='ship_detection',
    project='runs/train'
)

# 打印训练结果
print(results)
```

### 评估脚本

#### evaluate.py
```python
from ultralytics import YOLO

# 初始化YOLOv8模型
model_path = 'runs/train/ship_detection/weights/best.pt'

# 加载模型
model = YOLO(model_path)

# 评估模型
metrics = model.val(data='data.yaml', imgsz=640)

# 打印评估结果
print(metrics)
```

### 推理脚本

#### infer.py
```python
from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 初始化YOLOv8模型
model_path = 'runs/train/ship_detection/weights/best.pt'
model = YOLO(model_path)

def detect_and_visualize(image_path):
    results = model.predict(source=image_path, conf=0.25, iou=0.45, agnostic_nms=False)
    
    for result in results:
        boxes = result.boxes.cpu().numpy()
        im_array = result.orig_img
        
        for box in boxes:
            r = box.xyxy[0].astype(int)
            cls = int(box.cls[0])
            conf = box.conf[0]
            label = f'{model.names[cls]} {conf:.2f}'
            
            # 绘制边界框
            cv2.rectangle(im_array, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)
            # 绘制标签
            cv2.putText(im_array, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # 显示图像
        plt.imshow(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

if __name__ == "__main__":
    image_path = 'path/to/your/image.jpg'  # 替换为你的图像路径
    detect_and_visualize(image_path)
```

### 可视化脚本

#### visualize.py
```python
from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

# 初始化YOLOv8模型
model_path = 'runs/train/ship_detection/weights/best.pt'
model = YOLO(model_path)

def visualize_dataset(dataset_path, num_samples=5):
    with open(dataset_path, 'r') as f:
        lines = f.readlines()
    
    sample_paths = random.sample(lines, num_samples)
    
    for path in sample_paths:
        path = path.strip()
        results = model.predict(source=path, conf=0.25, iou=0.45, agnostic_nms=False)
        
        for result in results:
            boxes = result.boxes.cpu().numpy()
            im_array = result.orig_img
            
            for box in boxes:
                r = box.xyxy[0].astype(int)
                cls = int(box.cls[0])
                conf = box.conf[0]
                label = f'{model.names[cls]} {conf:.2f}'
                
                # 绘制边界框
                cv2.rectangle(im_array, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)
                # 绘制标签
                cv2.putText(im_array, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # 显示图像
            plt.imshow(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.show()

if __name__ == "__main__":
    dataset_path = 'datasets/ship_images/val.txt'  # 替换为你的验证集路径
    visualize_dataset(dataset_path)
```

### 运行步骤总结

1. **克隆项目仓库（如果有的话）**:
    ```bash
    git clone https://github.com/yourusername/ship_detection.git
    cd ship_detection
    ```

2. **安装依赖项**:
    ```bash
    conda create --name ship_det_env python=3.8
    conda activate ship_det_env
    pip install -r requirements.txt
    ```

3. **准备数据集**:
    - 将你的遥感图像放入 `datasets/ship_images/images` 目录。
    - 将对应的YOLO格式标注文件放入 `datasets/ship_images/labels` 目录。
    - 使用脚本划分数据集为训练集、验证集和测试集，并生成 `train.txt`、`val.txt` 和 `test.txt` 文件。

    示例脚本 `split_dataset.py` 已经提供在上面。

    运行数据集划分脚本:
    ```bash
    python split_dataset.py
    ```

4. **训练模型**:
    ```bash
    python train.py
    ```

5. **评估模型**:
    ```bash
    python evaluate.py
    ```

6. **运行推理**:
    ```bash
    python infer.py
    ```

7. **可视化数据集**:
    ```bash
    python visualize.py
    ```

### 操作界面

- **选择图片进行检测**: 修改 `infer.py` 中的 `image_path` 变量指向你要检测的图片路径，然后运行 `python infer.py`。
- **批量检测**: 在 `visualize.py` 中设置 `dataset_path` 为你想要可视化的数据集路径，然后运行 `python visualize.py`。

### 详细解释

#### requirements.txt
列出项目所需的所有Python包及其版本。

#### data.yaml
配置数据集路径和类别信息，用于YOLOv8模型训练。

#### split_dataset.py
将数据集划分为训练集、验证集和测试集，并生成相应的文本文件。

#### train.py
加载预训练的YOLOv8模型并使用自定义数据集进行训练。训练完成后打印训练结果。

#### evaluate.py
加载训练好的YOLOv8模型并对验证集进行评估，打印评估结果。

#### infer.py
对单张图像进行预测并可视化检测结果。

#### visualize.py
对数据集中的一些样本进行预测并可视化检测结果。

希望这些详细的信息和代码能够帮助你顺利实施和优化你的遥感图像船舶检测系统
