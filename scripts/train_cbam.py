#!/usr/bin/env python3
"""
训练LLVIP增强数据 + CBAM注意力机制 - YOLO11m
用于消融实验：增强数据 + CBAM vs 增强数据
"""

import os
import sys
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='训练LLVIP增强数据 + CBAM - YOLO11m')
    parser.add_argument('--model', type=str,
                       default=os.path.join(script_dir, 'yolo11m_cbam.yaml'),
                       help='模型配置文件')
    parser.add_argument('--data', type=str,
                       default=os.path.join(parent_dir, 'datasets/LLVIP_enhanced/data_enhanced.yaml'),
                       help='数据配置文件')
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--batch', type=int, default=24,
                       help='批量大小')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='图像大小')
    parser.add_argument('--workers', type=int, default=64,
                       help='数据加载线程数')
    parser.add_argument('--name', type=str, default='yolo11m_enhanced_cbam',
                       help='实验名称')
    parser.add_argument('--project', type=str, default='runs/train',
                       help='项目目录')
    parser.add_argument('--pretrained', type=str,
                       default=os.path.join(script_dir, 'yolo11m.pt'),
                       help='预训练权重')

    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"错误: 数据配置文件 {args.data} 不存在!")
        return

    print("=" * 60)
    print("开始训练LLVIP增强数据 + CBAM")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"数据: {args.data}")
    print(f"轮数: {args.epochs}")
    print(f"批量大小: {args.batch}")
    print(f"图像大小: {args.imgsz}")
    print(f"线程数: {args.workers}")
    print(f"实验名称: {args.name}")
    print("=" * 60)

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        name=args.name,
        project=args.project,
        device=0,
        optimizer='SGD',
        lr0=0.01,
        patience=10,
        save_period=10,
        exist_ok=True,
        pretrained=args.pretrained
    )

    print("=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"训练结果保存于: {os.path.join(args.project, args.name)}")
    print(f"最佳模型: {os.path.join(args.project, args.name, 'weights/best.pt')}")
    print("=" * 60)


if __name__ == '__main__':
    main()
