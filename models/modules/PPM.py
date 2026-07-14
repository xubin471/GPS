import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
class PPM(nn.Module):
    def __init__(self, num=10):
        """
        Args:
            num: number of local prototypes
        """
        super().__init__()
        self.num = num
    def get_c(self,msk):
        """
        msk: (1 H W)
        centriod (y, x)
        """
        H, W = msk.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(0, H, H, device=msk.device),
                              torch.linspace(0, W, W, device=msk.device), indexing='ij')

        msk = msk.view(H, W)

        c_y = (msk * y).sum() / (msk.sum()+1e-6)
        c_x = (msk * x).sum() / (msk.sum()+1e-6)
        return torch.tensor([[c_y.int(), c_x.int()]]).float().to(msk.device)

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

    def forward(self, feat_s, mask_s):
        """
        feat_s: support feature (1 C, H, W)
        mask_s: suppotr mask (1, H, W)
        local_protos: (N C)
        """

        if mask_s.ndim == 3:
            mask_s = mask_s.unsqueeze(0)

        # Obtain global prototype
        feat_s_trans = F.interpolate(feat_s,size=mask_s.shape[-2:], mode="bilinear", align_corners=False)
        glob_proto = torch.sum(feat_s_trans * mask_s,dim=(-2,-1))/(mask_s.sum()+1e-6)

        mask_s = F.interpolate(mask_s.float(),size=feat_s.shape[-2:], mode="nearest")
        if mask_s.sum() < 50:
            return glob_proto.repeat(self.num,1)

        # Extract all foreground pixel coordinates (p_coor)
        # coords: (N, 2), each row (h, w)
        coords = torch.nonzero(mask_s[0][0]).float() # (y, x)
        num_fg = coords.shape[0]

        if num_fg == 0:
            return glob_proto.repeat(self.num,1)

        k = self.num

        c_point = self.get_c(mask_s)
        centers_coords = self.get_fps_centers(coords, k, c_point)  # (k, 2)

        # region assign
        # dists : (N, k)
        dists = torch.cdist(coords, centers_coords)
        assignments = torch.argmin(dists, dim=1)  # (N,) 每个点所属的中心索引

        # Local prototypes
        local_prototypes = []
        for i in range(k):
            # 找到属于第 i 个区域的所有像素坐标
            region_indices = (assignments == i)
            region_coords = coords[region_indices].long()  # (num_region_pixels, 2)
            f_i = feat_s[:, :, region_coords[:, 0], region_coords[:, 1]]

            p_i = torch.mean(f_i, dim=-1)  # (C)
            local_prototypes.append(p_i)

        # P_local  (k, C)
        P_local = torch.cat(local_prototypes,dim=0)
        # protos = torch.cat([glob_proto,glob_bd_proto,P_local],dim=0)
        return P_local


    def get_fps_centers(self, coords, k, c_point):
        """
        coords: (N, 2)
        k: number of samples
        """
        N = coords.shape[0]
        if N <= k:
            return coords

        # initialize the central point
        centroids = torch.zeros(k, dtype=torch.long, device=coords.device)
        # Compute & store each point’s minimal distance to the selected center set
        min_dist = torch.ones(N, device=coords.device) * 1e10 #(1e10 denotes the farthest distance)

        # farthest_idx = torch.randint(0, N, (1,), device=coords.device)
        farthest_idx = torch.argmin(torch.sum((c_point - coords)**2,dim=1))
        for i in range(k):
            centroids[i] = farthest_idx
            curr_center = coords[farthest_idx, :].view(1, 2)
            dist = torch.sum((coords - curr_center) ** 2, dim=1)
            min_dist = torch.min(min_dist, dist)
            farthest_idx = torch.argmax(min_dist)

        return coords[centroids]

