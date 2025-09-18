import os
import shutil
from PIL import Image

def convert_yolo_to_resnet_format(yolo_dataset_path, output_path, class_names):
    """
    将YOLO格式数据集转换为ResNet分类格式
    
    Args:
        yolo_dataset_path: YOLO数据集路径
        output_path: 输出路径
        class_names: 类别名称列表，索引对应YOLO标签中的类别ID
    """
    
    # 创建输出目录结构
    train_dir = os.path.join(output_path, 'train')
    test_dir = os.path.join(output_path, 'test')
    
    for class_name in class_names:
        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)
    
    # 处理训练集
    process_yolo_split(
        os.path.join(yolo_dataset_path, 'train'), 
        train_dir, 
        class_names
    )
    
    # 处理测试集
    process_yolo_split(
        os.path.join(yolo_dataset_path, 'test'), 
        test_dir, 
        class_names
    )

def process_yolo_split(yolo_split_path, output_split_path, class_names):
    """处理YOLO数据集的单个分割（train/test）"""
    
    images_path = os.path.join(yolo_split_path, 'images')
    labels_path = os.path.join(yolo_split_path, 'labels')
    
    if not os.path.exists(images_path) or not os.path.exists(labels_path):
        print(f"警告: 路径不存在 {images_path} 或 {labels_path}")
        return
    
    # 遍历所有图像文件
    for image_file in os.listdir(images_path):
        if not image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
            
        image_path = os.path.join(images_path, image_file)
        label_file = image_file.rsplit('.', 1)[0] + '.txt'
        label_path = os.path.join(labels_path, label_file)
        
        if os.path.exists(label_path):
            # 读取YOLO标签文件
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            # 如果有多个目标，选择第一个或按面积最大选择
            if lines:
                # 这里简单选择第一个标签
                class_id = int(lines[0].split()[0])
                
                if 0 <= class_id < len(class_names):
                    class_name = class_names[class_id]
                    
                    # 复制图像到对应类别文件夹
                    dest_path = os.path.join(output_split_path, class_name, image_file)
                    shutil.copy2(image_path, dest_path)
                    print(f"复制 {image_file} 到 {class_name}")

# 使用示例
if __name__ == "__main__":
    # 定义您的类别名称
    class_names = ['AngelFish', 'BlueTang', 'ButterflyFish', 'ClownFish', 'GoldFish', 'Gourami', 'MorishIdol', 'PlatyFish', 'RibbonedSweetlips', 'ThreeStripedDamselfish', 'YellowCichlid', 'YellowTang', 'ZebraFish']  # 根据您的数据集修改
    
    # 转换数据集
    convert_yolo_to_resnet_format(
        yolo_dataset_path='/home/maoluois/mindspore/mindyolo/FishData',  # 修改为您的YOLO数据集路径
        output_path='/home/maoluois/mindspore/resnet/resnet_dataset',
        class_names=class_names
    )