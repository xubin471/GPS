from torch import nn
import torch.nn.functional as F
import torch


class CenterCoordinate(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, sim, temperature=0.1):
        """
        Args:
            sim: Tensor (H, W) 相似度响应图
            temperature: 温度系数。越小越倾向于最亮点，越大越平滑。
        Returns:
            y_c, x_c: 质心坐标
        """
        H, W = sim.shape
        device = sim.device

        # 1. 归一化为概率分布 (B, H*W) -> (H, W)
        # 增加温度系数使分布更集中
        probs = F.softmax(sim.view(-1) / temperature, dim=0).view(H, W)

        # 2. 生成坐标网格 (H, W)
        # y_grid 存储每个位置的行索引，x_grid 存储列索引
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=device).float(),
            torch.arange(W, device=device).float(),
            indexing='ij'
        )

        # 3. 计算加权平均 (即期望坐标)
        centroid_y = torch.sum(probs * y_grid)
        centroid_x = torch.sum(probs * x_grid)

        return centroid_y, centroid_x