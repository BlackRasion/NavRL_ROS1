#!/usr/bin/env python3

import rospy
from navigation import Navigation
import hydra
import os
import torch

# 获取配置文件所在的路径
FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts/cfg")

@hydra.main(config_path=FILE_PATH, config_name="train", version_base=None)
def main(cfg):
    """
    导航节点主函数
    使用 hydra 管理配置参数
    自动检测 CUDA 设备，如果没有则回退到 CPU
    """
    if not torch.cuda.is_available():
        rospy.logwarn("No NVIDIA GPU found, falling back to CPU.")
        cfg.device = "cpu"
        if hasattr(cfg, "sim"):
            cfg.sim.device = "cpu"
            cfg.sim.use_gpu = False
            cfg.sim.use_gpu_pipeline = False

    # 初始化 ROS 节点
    rospy.init_node("navigation_node", anonymous=True)
    
    # 实例化导航类
    nav = Navigation(cfg)
    
    # 运行导航逻辑
    nav.run()
    
    # 保持节点运行
    rospy.spin()


if __name__ == "__main__":
    main()
