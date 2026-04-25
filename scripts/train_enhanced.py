#!/usr/bin/env python3
"""
训练LLVIP增强数据的脚本 - YOLO11m
使用增强后的图像数据训练YOLO模型
"""

import os
import sys
import argparse

# 获取脚本所在目录的父目录
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

# 添加父目录到系统路径，确保能够找到ultralytics
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from ultralytics import YOLO

def main():
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    parser = argparse.ArgumentParser(description='训练LLVIP增强数据 - YOLO11m')
    parser.add_argument('--model', type=str, 
                       default=os.path.join(script_dir, 'yolo11m.pt'),
                       help='模型配置文件或预训练权重')
    parser.add_argument('--data', type=str, 
                       default=os.path.join(parent_dir, 'datasets/LLVIP_enhanced/data_enhanced.yaml'),
                       help='数据配置文件')
    parser.add_argument('--epochs', type=int, default=50, 
                       help='训练轮数')
    parser.add_argument('--batch', type=int, default=24, 
                       help='批量大小（YOLO11m推荐16-24）')
    parser.add_argument('--imgsz', type=int, default=640, 
                       help='图像大小（推荐640-800）')
    parser.add_argument('--workers', type=int, default=64, 
                       help='数据加载线程数（推荐64-96）')
    parser.add_argument('--name', type=str, default='yolo11m_enhanced_50', 
                       help='实验名称')
    parser.add_argument('--project', type=str, default='runs/train', 
                       help='项目目录')
    
    args = parser.parse_args()
    
    # 检查数据配置文件是否存在
    if not os.path.exists(args.data):
        print(f"错误: 数据配置文件 {args.data} 不存在!")
        return
    
    print("=" * 60)
    print("开始训练LLVIP增强数据")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"数据: {args.data}")
    print(f"轮数: {args.epochs}")
    print(f"批量大小: {args.batch}")
    print(f"图像大小: {args.imgsz}")
    print(f"线程数: {args.workers}")
    print(f"实验名称: {args.name}")
    print("=" * 60)
    
    # 加载模型
    model = YOLO(args.model)
    
    # 开始训练
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        name=args.name,
        project=args.project,
        device=0,  # 使用第一个GPU
        optimizer='SGD',  # 使用SGD优化器
        lr0=0.01,  # 初始学习率
        patience=10,  # 早停耐心值
        save_period=10,  # 每10轮保存一次
        exist_ok=True  # 覆盖现有实验
    )
    
    print("=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"训练结果保存于: {os.path.join(args.project, args.name)}")
    print(f"最佳模型: {os.path.join(args.project, args.name, 'weights/best.pt')}")
    print("=" * 60)

if __name__ == '__main__':
    main()
