from torch import nn
import numpy as np
import cv2
import torch
from scipy.ndimage import distance_transform_edt

class BorderLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def _get_ie_msk(self, msk):
        """
        Args:
            msk: (1 H W)
        Return:
            ie_msk: (1 H W)
        """
        ie_msk = msk.squeeze(0) - torch.tensor(
            cv2.erode(msk.float().squeeze(0).cpu().numpy(), np.ones((3, 3), dtype=np.uint8), iterations=2)).to(
            msk.device)
        ie_msk = ie_msk.unsqueeze(0)
        return ie_msk


    def _get_oe_msk(self, msk):
        """
        Args:
            msk: (1 H W)
        Return:
            ie_msk: (1 H W)
        """
        oe_msk = torch.tensor(
            cv2.dilate(msk.float().squeeze(0).cpu().numpy(), np.ones((3, 3), dtype=np.uint8), iterations=2)).to(
            msk.device) - msk.squeeze(0)
        oe_msk = oe_msk.unsqueeze(0)
        return oe_msk

    def forward(self, pred_softmax, gt):
        """
        Args:
            pred_softmax: (1 2 256 256)
            gt: (1 256 256)
        Returns:
        """
        def oe_bd(pred_softmax, gt):
            pred_bd = self._get_oe_msk(torch.argmax(pred_softmax,dim=1))[0]
            gt_bd = self._get_oe_msk(gt[0])

            pred_prob = pred_softmax[0,1]
            pred_boundary = pred_bd * pred_prob

            # 计算GT边界的距离变换
            # 距离边界越近的值越小，越远越大
            gt_dist = distance_transform_edt(1 - gt_bd.cpu().numpy())
            weight = torch.from_numpy(gt_dist).float().to(pred_boundary.device)

            # 只有在预测为“边界”的地方应用权重惩罚
            loss = pred_boundary * weight
            return loss.mean()

        def ie_bd(pred_softmax, gt):
            pred_bd = self._get_ie_msk(torch.argmax(pred_softmax, dim=1))[0]
            gt_bd = self._get_ie_msk(gt[0])

            pred_prob = pred_softmax[0, 1]
            pred_boundary = pred_bd * pred_prob

            # 计算GT边界的距离变换
            # 距离边界越近的值越小，越远越大
            gt_dist = distance_transform_edt(1 - gt_bd.cpu().numpy())
            weight = torch.from_numpy(gt_dist).float().to(pred_boundary.device)
            # 只有在预测为“边界”的地方应用权重惩罚
            loss = pred_boundary * weight
            return loss.mean()

        return 0.5*oe_bd(pred_softmax,gt) + 0.5*ie_bd(pred_softmax,gt)