"""
LLVIP 数据集 XML 标注转换为 YOLO 格式

使用说明：
1. 确保已经激活了包含 ultralytics 和 torch 的环境（如 anaconda 的 yolo 环境）
2. 在命令行中运行：python scripts/convert_llvip_to_yolo.py

功能：
- 读取 LLVIP/Annotations 目录下的 XML 标注文件
- 转换为 YOLO 格式的 txt 文件
- 生成训练集和验证集的目录结构
"""

import os
import xml.etree.ElementTree as ET
import shutil
import random
from pathlib import Path

# 类别映射（根据 LLVIP 数据集的实际类别调整）
class_mapping = {
    'person': 0,  # 假设主要目标是行人
}

def convert_xml_to_yolo(xml_path, output_path, image_width, image_height):
    """将单个 XML 文件转换为 YOLO 格式"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    yolo_lines = []
    
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        if class_name not in class_mapping:
            print(f"  警告：未知类别 '{class_name}'，跳过")
            continue
        
        class_id = class_mapping[class_name]
        
        # 获取边界框
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        
        # 计算归一化坐标
        center_x = (xmin + xmax) / (2 * image_width)
        center_y = (ymin + ymax) / (2 * image_height)
        width = (xmax - xmin) / image_width
        height = (ymax - ymin) / image_height
        
        # 确保坐标在有效范围内
        center_x = max(0, min(1, center_x))
        center_y = max(0, min(1, center_y))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        yolo_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
    
    # 写入 YOLO 格式文件
    with open(output_path, 'w') as f:
        f.write('\n'.join(yolo_lines))
    
    return len(yolo_lines)

def get_image_size_from_xml(xml_path):
    """从 XML 文件中获取图像尺寸"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    size = root.find('size')
    image_width = int(size.find('width').text)
    image_height = int(size.find('height').text)
    
    return image_width, image_height

def setup_dataset_structure(base_path, val_split=0.2):
    """设置数据集目录结构"""
    # 创建目录
    dirs = [
        'images/train', 'images/val',
        'labels/train', 'labels/val'
    ]
    
    for dir_name in dirs:
        os.makedirs(os.path.join(base_path, dir_name), exist_ok=True)
        print(f"创建目录: {os.path.join(base_path, dir_name)}")

def process_dataset(xml_dir, visible_dir, infrared_dir, output_base, val_split=0.2):
    """处理整个数据集"""
    
    # 设置目录结构
    setup_dataset_structure(output_base, val_split)
    
    # 获取所有 XML 文件
    xml_files = [f for f in os.listdir(xml_dir) if f.endswith('.xml')]
    print(f"\n找到 {len(xml_files)} 个标注文件")
    
    # 随机打乱并划分训练集和验证集
    random.shuffle(xml_files)
    val_size = int(len(xml_files) * val_split)
    val_files = xml_files[:val_size]
    train_files = xml_files[val_size:]
    
    print(f"训练集: {len(train_files)} 个文件")
    print(f"验证集: {len(val_files)} 个文件")
    
    # 处理训练集
    print("\n处理训练集...")
    process_split(train_files, xml_dir, visible_dir, infrared_dir, 
                  output_base, 'train')
    
    # 处理验证集
    print("\n处理验证集...")
    process_split(val_files, xml_dir, visible_dir, infrared_dir, 
                  output_base, 'val')
    
    print("\n数据集转换完成！")

def process_split(xml_files, xml_dir, visible_dir, infrared_dir, output_base, split_name):
    """处理训练集或验证集"""
    
    processed_count = 0
    skipped_count = 0
    
    for xml_file in xml_files:
        base_name = xml_file.replace('.xml', '')
        
        # 检查对应的图像文件是否存在（优先使用可见光图像）
        visible_path = os.path.join(visible_dir, f"{base_name}.jpg")
        infrared_path = os.path.join(infrared_dir, f"{base_name}.jpg")
        
        # 选择存在的图像（优先可见光）
        if os.path.exists(visible_path):
            src_image_path = visible_path
            image_type = "visible"
        elif os.path.exists(infrared_path):
            src_image_path = infrared_path
            image_type = "infrared"
        else:
            print(f"  跳过 {base_name}: 未找到对应的图像文件")
            skipped_count += 1
            continue
        
        # 复制图像到输出目录
        dst_image_path = os.path.join(output_base, 'images', split_name, f"{base_name}.jpg")
        shutil.copy2(src_image_path, dst_image_path)
        
        # 转换标注
        xml_path = os.path.join(xml_dir, xml_file)
        
        try:
            # 获取图像尺寸
            image_width, image_height = get_image_size_from_xml(xml_path)
            
            # 转换为 YOLO 格式
            label_path = os.path.join(output_base, 'labels', split_name, f"{base_name}.txt")
            num_objects = convert_xml_to_yolo(xml_path, label_path, image_width, image_height)
            
            processed_count += 1
            
            if processed_count % 100 == 0:
                print(f"  已处理 {processed_count} 个文件...")
                
        except Exception as e:
            print(f"  错误处理 {xml_file}: {e}")
            skipped_count += 1
    
    print(f"  {split_name}集处理完成: {processed_count} 个成功, {skipped_count} 个跳过")

def create_yaml_config(output_base):
    """创建 YOLO 数据集配置文件"""
    yaml_content = f"""# LLVIP Dataset Configuration
# 用于低光环境下的行人检测

# 训练集和验证集路径
train: {output_base}/images/train
val: {output_base}/images/val

# 类别数
nc: 1

# 类别名称
names: ['person']
"""
    
    yaml_path = os.path.join(output_base, 'llvip.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n配置文件已创建: {yaml_path}")

def main():
    # 定义路径
    base_dir = os.path.join(os.getcwd(), 'datasets', 'LLVIP', 'LLVIP')
    
    xml_dir = os.path.join(base_dir, 'Annotations')
    visible_dir = os.path.join(base_dir, 'visible', 'train')
    infrared_dir = os.path.join(base_dir, 'infrared', 'train')
    
    # 输出目录（YOLO格式）
    output_base = os.path.join(os.getcwd(), 'datasets', 'LLVIP_YOLO')
    
    # 检查必要目录是否存在
    if not os.path.exists(xml_dir):
        print(f"错误：标注目录不存在: {xml_dir}")
        return
    
    if not os.path.exists(visible_dir) and not os.path.exists(infrared_dir):
        print(f"错误：图像目录不存在")
        return
    
    print("开始转换 LLVIP 数据集...")
    print(f"标注目录: {xml_dir}")
    print(f"可见光图像目录: {visible_dir}")
    print(f"红外图像目录: {infrared_dir}")
    print(f"输出目录: {output_base}")
    
    # 处理数据集
    process_dataset(xml_dir, visible_dir, infrared_dir, output_base, val_split=0.2)
    
    # 创建配置文件
    create_yaml_config(output_base)
    
    print("\n" + "="*50)
    print("转换完成！")
    print("="*50)
    print(f"\nYOLO 格式数据集保存在: {output_base}")
    print("\n训练命令示例:")
    print(f"  yolo train model=yolo11m.pt data={output_base}/llvip.yaml epochs=100 imgsz=640")

if __name__ == "__main__":
    main()
