from torch import nn
import torch
import cv2
import numpy as np
class MaskBorder(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, mask):
        """
        Args:
            mask (torch.Tensor): shape [1, H, W]
        Returns:
            ie_mask (torch.Tensor): shape [1, H, W]
        """
        mask = mask.float()
        ie_mask = mask.squeeze(0) - torch.tensor(cv2.erode(mask.squeeze(0).cpu().numpy(), np.ones((3, 3), dtype=np.uint8), iterations=2)).to(mask.device)
        return ie_mask.unsqueeze(0)
