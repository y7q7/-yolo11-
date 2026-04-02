"""
图像增强脚本 - Retinex + CLAHE

使用说明：
1. 确保已经安装了必要的库：pip install opencv-python numpy
2. 在命令行中运行：python scripts/enhance_images.py

功能：
- 使用 Retinex 算法增强图像细节
- 使用 CLAHE 增强对比度
- 处理 LLVIP 数据集中的炫光问题
"""

import cv2
import numpy as np
import os
from pathlib import Path


def single_scale_retinex(img, sigma=300):
    """
    单尺度 Retinex 算法
    
    参数：
        img: 输入图像
        sigma: 高斯模糊的标准差，越大细节保留越多
    """
    # 转换为 float32
    img_float = np.float32(img)
    
    # 对数变换
    img_log = np.log1p(img_float)
    
    # 高斯模糊
    gaussian = cv2.GaussianBlur(img_float, (0, 0), sigma)
    gaussian_log = np.log1p(gaussian)
    
    # Retinex 计算
    retinex = img_log - gaussian_log
    
    # 归一化到 0-255
    retinex = cv2.normalize(retinex, None, 0, 255, cv2.NORM_MINMAX)
    
    return np.uint8(retinex)


def multi_scale_retinex(img, sigmas=[15, 80, 250]):
    """
    多尺度 Retinex 算法 (MSR)
    
    参数：
        img: 输入图像
        sigmas: 多个尺度的高斯模糊标准差
    """
    retinex_results = []
    
    for sigma in sigmas:
        retinex = single_scale_retinex(img, sigma)
        retinex_results.append(np.float32(retinex))
    
    # 多尺度加权平均
    msr = np.mean(retinex_results, axis=0)
    
    # 归一化
    msr = cv2.normalize(msr, None, 0, 255, cv2.NORM_MINMAX)
    
    return np.uint8(msr)


def apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    应用 CLAHE (对比度受限的自适应直方图均衡化)
    
    参数：
        img: 输入图像
        clip_limit: 对比度限制阈值
        tile_grid_size: 网格大小
    """
    # 创建 CLAHE 对象
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    # 如果是彩色图像，对每个通道分别处理
    if len(img.shape) == 3:
        # 转换到 LAB 色彩空间
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # 对 L 通道应用 CLAHE
        l_enhanced = clahe.apply(l)
        
        # 合并通道
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        
        # 转换回 BGR
        result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    else:
        # 灰度图像直接应用
        result = clahe.apply(img)
    
    return result


def enhance_image(img, use_retinex=True, use_clahe=True, 
                  retinex_sigma=300, clahe_clip=2.0):
    """
    综合图像增强
    
    参数：
        img: 输入图像
        use_retinex: 是否使用 Retinex
        use_clahe: 是否使用 CLAHE
        retinex_sigma: Retinex 高斯模糊参数
        clahe_clip: CLAHE 对比度限制
    """
    result = img.copy()
    
    # 应用 Retinex
    if use_retinex:
        result = multi_scale_retinex(result, sigmas=[15, 80, retinex_sigma])
    
    # 应用 CLAHE
    if use_clahe:
        result = apply_clahe(result, clip_limit=clahe_clip)
    
    return result


def process_dataset(input_dir, output_dir, use_retinex=True, use_clahe=True):
    """
    处理整个数据集
    
    参数：
        input_dir: 输入图像目录
        output_dir: 输出图像目录
        use_retinex: 是否使用 Retinex
        use_clahe: 是否使用 CLAHE
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 支持的图像格式
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    # 获取所有图像文件
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f'*{ext}'))
        image_files.extend(Path(input_dir).glob(f'*{ext.upper()}'))
    
    print(f"找到 {len(image_files)} 个图像文件")
    print(f"增强方法: Retinex={use_retinex}, CLAHE={use_clahe}")
    print("开始处理...\n")
    
    processed_count = 0
    
    for img_path in image_files:
        try:
            # 读取图像
            img = cv2.imread(str(img_path))
            
            if img is None:
                print(f"  警告：无法读取图像 {img_path.name}")
                continue
            
            # 应用增强
            enhanced = enhance_image(img, use_retinex=use_retinex, use_clahe=use_clahe)
            
            # 保存增强后的图像
            output_path = os.path.join(output_dir, img_path.name)
            cv2.imwrite(output_path, enhanced)
            
            processed_count += 1
            
            if processed_count % 100 == 0:
                print(f"  已处理 {processed_count}/{len(image_files)} 个文件...")
                
        except Exception as e:
            print(f"  错误处理 {img_path.name}: {e}")
    
    print(f"\n处理完成！成功处理 {processed_count} 个文件")
    print(f"增强后的图像保存在: {output_dir}")


def compare_enhancement(image_path):
    """
    对比不同增强方法的效果
    
    参数：
        image_path: 图像路径
    """
    # 读取图像
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"无法读取图像: {image_path}")
        return
    
    # 应用不同的增强方法
    retinex_only = enhance_image(img, use_retinex=True, use_clahe=False)
    clahe_only = enhance_image(img, use_retinex=False, use_clahe=True)
    combined = enhance_image(img, use_retinex=True, use_clahe=True)
    
    # 显示对比结果
    cv2.imshow('Original', img)
    cv2.imshow('Retinex Only', retinex_only)
    cv2.imshow('CLAHE Only', clahe_only)
    cv2.imshow('Retinex + CLAHE', combined)
    
    print("按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # 保存对比结果
    output_dir = os.path.join(os.getcwd(), 'datasets', 'enhancement_comparison')
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = Path(image_path).stem
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_original.jpg'), img)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_retinex.jpg'), retinex_only)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_clahe.jpg'), clahe_only)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_combined.jpg'), combined)
    
    print(f"对比结果已保存到: {output_dir}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='图像增强工具 - Retinex + CLAHE')
    parser.add_argument('--mode', choices=['process', 'compare'], default='process',
                       help='运行模式: process=处理数据集, compare=对比效果')
    parser.add_argument('--input', type=str, 
                       default='datasets/LLVIP_YOLO/images/train',
                       help='输入图像目录')
    parser.add_argument('--output', type=str,
                       default='datasets/LLVIP_YOLO/images_enhanced/train',
                       help='输出图像目录')
    parser.add_argument('--no-retinex', action='store_true',
                       help='不使用 Retinex 增强')
    parser.add_argument('--no-clahe', action='store_true',
                       help='不使用 CLAHE 增强')
    parser.add_argument('--image', type=str,
                       help='对比模式下的单张图像路径')
    
    args = parser.parse_args()
    
    if args.mode == 'compare':
        # 对比模式
        if args.image:
            compare_enhancement(args.image)
        else:
            # 默认使用训练集中的第一张图像
            train_dir = os.path.join(os.getcwd(), 'datasets', 'LLVIP_YOLO', 'images', 'train')
            if os.path.exists(train_dir):
                image_files = [f for f in os.listdir(train_dir) if f.endswith(('.jpg', '.png'))]
                if image_files:
                    compare_enhancement(os.path.join(train_dir, image_files[0]))
                else:
                    print("未找到图像文件")
            else:
                print(f"目录不存在: {train_dir}")
    else:
        # 处理模式
        use_retinex = not args.no_retinex
        use_clahe = not args.no_clahe
        
        # 处理训练集
        train_input = os.path.join(os.getcwd(), args.input)
        train_output = os.path.join(os.getcwd(), args.output)
        
        if os.path.exists(train_input):
            print("=" * 50)
            print("处理训练集")
            print("=" * 50)
            process_dataset(train_input, train_output, use_retinex, use_clahe)
        else:
            print(f"输入目录不存在: {train_input}")
        
        # 处理验证集
        val_input = train_input.replace('train', 'val')
        val_output = train_output.replace('train', 'val')
        
        if os.path.exists(val_input):
            print("\n" + "=" * 50)
            print("处理验证集")
            print("=" * 50)
            process_dataset(val_input, val_output, use_retinex, use_clahe)


if __name__ == "__main__":
    main()
