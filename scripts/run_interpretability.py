# scripts/run_interpretability.py
import torch
import os
import sys
import argparse
import logging

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.interpretability import CAParCInterpreter, setup_logging
from utils.data import get_dataset
from hardware.device import get_device


def parse_interpretability_args():
    parser = argparse.ArgumentParser(description='CAParC-UNet可解释性分析')

    # 模型参数
    parser.add_argument('--model-path', type=str, required=True,
                        help='训练好的模型路径 (.pth 文件)')
    parser.add_argument('--network', type=str, default='caparc_unet',
                        help='网络类型: caparc_unet, seres_unet, carep_unet, sknet')

    # 数据参数
    parser.add_argument('--dataset', type=str, default='cornell',
                        help='数据集名称')
    parser.add_argument('--dataset-path', type=str,
                        default='E:\SE-ResUNet\SE-ResUNet\SE-ResUNet\dataset\dataset_cornell1',
                        help='数据集路径')
    parser.add_argument('--use-depth', type=int, default=1,
                        help='使用深度图像')
    parser.add_argument('--use-rgb', type=int, default=1,
                        help='使用RGB图像')

    # 分析参数
    parser.add_argument('--num-samples', type=int, default=20,
                        help='分析的样本数量')
    parser.add_argument('--start-idx', type=int, default=0,
                        help='起始样本索引')
    parser.add_argument('--output-dir', type=str, default='interpretability_results',
                        help='输出目录')
    parser.add_argument('--force-cpu', action='store_true', default=False,
                        help='强制使用CPU')
    parser.add_argument('--single-sample', type=int, default=None,
                        help='分析单个样本（指定索引）')

    return parser.parse_args()


def load_model(model_path, network_type, device):
    """加载模型"""
    try:
        # 方法1: 直接加载整个模型
        if model_path.endswith('.pth'):
            model = torch.load(model_path, map_location=device)
            logging.info(f"模型加载成功: {model_path}")
            return model
        else:
            logging.error("不支持的模型格式，请提供 .pth 文件")
            return None

    except Exception as e:
        logging.error(f"模型加载失败: {e}")
        return None


def main():
    args = parse_interpretability_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 设置日志
    setup_logging(args.output_dir)
    logger = logging.getLogger(__name__)

    # 设置设备
    device = get_device(args.force_cpu)
    logger.info(f"使用设备: {device}")

    # 加载模型
    logger.info("加载模型...")
    model = load_model(args.model_path, args.network, device)
    if model is None:
        return

    # 加载数据集
    logger.info("加载数据集...")
    try:
        Dataset = get_dataset(args.dataset)
        dataset = Dataset(
            args.dataset_path,
            include_depth=bool(args.use_depth),
            include_rgb=bool(args.use_rgb),
            random_rotate=False,  # 分析时关闭数据增强
            random_zoom=False
        )
        logger.info(f"数据集加载成功: {len(dataset)} 个样本")
    except Exception as e:
        logger.error(f"数据集加载失败: {e}")
        return

    # 创建解释器
    interpreter = CAParCInterpreter(model, device)

    if args.single_sample is not None:
        # 分析单个样本
        logger.info(f"分析单个样本 {args.single_sample}...")
        try:
            if hasattr(dataset, '__getitem__'):
                data = dataset[args.single_sample]
                if isinstance(data, (list, tuple)) and len(data) >= 1:
                    image_tensor = data[0]
                else:
                    image_tensor = data

                sample_output_dir = os.path.join(args.output_dir, f"single_sample_{args.single_sample:03d}")
                results = interpreter.comprehensive_analysis(
                    image_tensor, sample_output_dir, args.single_sample
                )

                if results:
                    logger.info(f"单个样本分析完成! 结果保存在: {sample_output_dir}")
                else:
                    logger.error("单个样本分析失败")

            else:
                logger.error("数据集不支持索引访问")

        except Exception as e:
            logger.error(f"单个样本分析失败: {e}")

    else:
        # 批量分析
        success_count, failed_samples = interpreter.batch_analysis(
            dataset, args.output_dir, args.num_samples, args.start_idx
        )

        logger.info(f"批量分析完成! 成功分析 {success_count}/{args.num_samples} 个样本")
        if failed_samples:
            logger.info(f"失败样本: {failed_samples}")
        logger.info(f"所有结果保存在: {args.output_dir}")


if __name__ == '__main__':
    main()