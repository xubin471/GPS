from torch import nn
import torch
import math
from models.config import _GET_VALUE


class PartitionedMasksExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_protos =  _GET_VALUE("n_protos") # 必须是平方数，如 16 (4x4)

    def forward(self, sup_msk):
        """
        Args:
            sup_msk: Tensor (1, 64, 64), 值为 0 或 1
        Returns:
            partitioned_masks: Tensor (16, 1, 64, 64)
        """
        N = self.n_protos # 必须是平方数，如 16 (4x4)

        device = sup_msk.device
        C, H, W = sup_msk.shape
        mask_2d = sup_msk[0]

        # 1. 获取前景坐标并计算 BBox
        coords = torch.nonzero(mask_2d)
        if coords.shape[0] == 0:
            return torch.zeros((N, 1, H, W), device=device)

        ymin, xmin = coords.min(dim=0).values.float()
        ymax, xmax = coords.max(dim=0).values.float()

        bbox_h = ymax - ymin + 1
        bbox_w = xmax - xmin + 1

        # 2. 确定网格尺寸
        grid_size = int(math.sqrt(N))

        y_centers = torch.linspace(ymin, ymax, grid_size, device=device)
        x_centers = torch.linspace(xmin, xmax, grid_size, device=device)

        # 3. 计算正方形边长
        side_len = torch.max(bbox_h, bbox_w) / grid_size * 1.2
        half_side = side_len / 2.0

        # 4. 准备存储
        extra_masks = []
        grid_coords = []  # 记录 (i, j) 坐标用于计算距离
        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')

        for i in range(grid_size):
            for j in range(grid_size):
                cy, cx = y_centers[i], x_centers[j]

                # 生成正方形区域并与原掩码取交集
                square_mask = (y_grid >= cy - half_side) & (y_grid <= cy + half_side) & \
                              (x_grid >= cx - half_side) & (x_grid <= cx + half_side)

                final_part = square_mask.float() * mask_2d
                extra_masks.append(final_part.unsqueeze(0))
                grid_coords.append((i, j))

        # 5. 处理空块替代逻辑
        # 计算每个块的像素和
        sums = torch.tensor([m.sum() for m in extra_masks], device=device)
        valid_indices = (sums > 0).nonzero(as_tuple=True)[0]
        invalid_indices = (sums == 0).nonzero(as_tuple=True)[0]

        # 如果全为空（理论上不会，因为 BBox 是基于前景算的），直接返回
        if len(valid_indices) == 0:
            return torch.stack(extra_masks)

        # 对于每个空块，寻找最近的非空块
        for inv_idx in invalid_indices:
            curr_i, curr_j = grid_coords[inv_idx]

            best_dist = float('inf')
            best_valid_idx = -1

            for v_idx in valid_indices:
                v_i, v_j = grid_coords[v_idx]
                # 计算网格距离 (曼哈顿距离)
                dist = abs(curr_i - v_i) + abs(curr_j - v_j)

                if dist < best_dist:
                    best_dist = dist
                    best_valid_idx = v_idx

            # 替换空块
            extra_masks[inv_idx] = extra_masks[best_valid_idx].clone()

        return torch.stack(extra_masks).squeeze(1)