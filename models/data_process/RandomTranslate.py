import torch
import torch.nn.functional as F
from utils import show_img
import random

class RandomTranslate(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def translate_torch(self, img, mask, ty, tx):
        """
        img:  [B, C, H, W] 的 Tensor
        mask: [B, 1, H, W] 的 Tensor
        tx:   水平平移比例 (-1.0 到 1.0)，0.1 表示向右移动宽度的 10%
        ty:   垂直平移比例 (-1.0 到 1.0)
        """
        ty, tx = -ty, -tx
        B = img.shape[0]

        # 1. 构造平移矩阵 (2x3)
        # 矩阵格式: [[1, 0, tx],
        #           [0, 1, ty]]
        matrix = torch.tensor([
            [1.0, 0.0, tx],
            [0.0, 1.0, ty]
        ], dtype=torch.float).unsqueeze(0).repeat(B, 1, 1).to(img.device)

        # 2. 生成采样网格
        grid = F.affine_grid(matrix, img.size(), align_corners=False)

        # 3. 执行平移采样
        # 图像：用双线性插值 (bilinear)
        img_t = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        # 掩码：必须用最近邻插值 (nearest)，防止标签变模糊
        mask_t = F.grid_sample(mask, grid, mode='nearest', padding_mode='zeros', align_corners=False)

        return img_t, mask_t
    def forward(self, img, mask):
        """
        Args:
            img: tensor (1 C H W)
            mask: tensor (1 H W)
        Returns:
            img: tensor (1 C H W)
            mask: tensor (1 H W)
        """
        mask = mask.unsqueeze(0)
        ty = 0.1 * (random.random() * 2 - 1)
        tx = 0.1 * (random.random() * 2 - 1)
        img, mask = self.translate_torch(img, mask, ty, tx)
        return img, mask.squeeze(0)


# from utils import read_img
# lb = read_img("liver.png")
# lb = torch.from_numpy(lb).float()[None,None,:,:]
# img = read_img("img1.png")
# img = torch.from_numpy(img).float()[None,None,:,:].expand(-1,3,-1,-1)
# print("hello")
# model = RandomTranslate()
# a, b = model(img,lb)
# show_img([img,a, lb, b],row=2)