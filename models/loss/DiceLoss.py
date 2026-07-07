import torch
import torch.nn as nn


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        """
        Args:
            smooth: 一个极小的正数，用于防止分母为 0。
        """
        super(SoftDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        计算可微的 Dice Loss

        输入 (Inputs):
            pred: 模型输出的概率图，形状为 (B, 1, H, W)。
                  在你的任务中，这是 DifferentiableShapeRenderer 渲染出来的 Soft Mask。
                  值范围在 [0, 1] 之间。
            target: 真实的二值掩码 (Ground Truth)，形状为 (B, 1, H, W)。
                    值只能是 0 或 1。

        输出 (Outputs):
            dice_loss: 一个标量 Tensor。
        """
        # 确保维度匹配
        if target.dim() == 3:
            target = target.unsqueeze(1)

        # 1. 展平 (Flatten) 为 (B, -1)
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        # 2. 计算交集 (Intersection): 逐像素相乘后求和
        intersection = (pred_flat * target_flat).sum(dim=1)

        # 3. 计算并集/分母 (Union): 预测值的总和 + 真实值的总和
        # 使用 Soft Dice 公式：sum(A^2) + sum(B^2) 或者直接 sum(A) + sum(B)
        # 医学影像中常用直接求和法
        cardinality = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        # 4. 计算 Dice 系数并转为 Loss
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1 - dice_score

        # 返回整个 Batch 的平均 Loss
        return dice_loss.mean()