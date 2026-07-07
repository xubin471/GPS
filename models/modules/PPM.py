import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
class PPM(nn.Module):
    def __init__(self, num=10):
        """
        Args:
            c_s: 每多少个像素分配一个局部原型 (控制区域密度)
            k_max: 允许生成的最大局部原型数量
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
        feat_s: 支撑特征 (1 C, H, W)
        mask_s: 支撑掩码 (1, H, W)

        local_protos: (N C)
        """
        # 确保输入是 2D 格式
        if mask_s.ndim == 3:
            mask_s = mask_s.unsqueeze(0)

        # 获取全局原型和边界原型
        feat_s_trans = F.interpolate(feat_s,size=mask_s.shape[-2:], mode="bilinear", align_corners=False)
        glob_proto = torch.sum(feat_s_trans * mask_s,dim=(-2,-1))/(mask_s.sum()+1e-6)
        #
        # bd_msk = self._get_ie_msk(mask_s.squeeze(0)).unsqueeze(0)
        # glob_bd_proto = torch.sum(feat_s_trans * bd_msk,dim=(-2,-1))/(bd_msk.sum()+1e-6)

        mask_s = F.interpolate(mask_s.float(),size=feat_s.shape[-2:], mode="nearest")
        if mask_s.sum() < 50:
            return glob_proto.repeat(self.num,1)
        # if mask_s.sum() < 200:
        #     global_proto = torch.sum(feat_s * mask_s,dim=(-2,-1)) / (mask_s.sum()+1e-6)
        #     return global_proto

        # 1. 提取所有前景像素的坐标 p_coor
        # coords 形状: (N, 2), 每一行是 (h, w)
        coords = torch.nonzero(mask_s[0][0]).float() # (y, x)
        num_fg = coords.shape[0]

        # m = torch.zeros(mask_s.shape[-2:])
        # for i in range(coords.shape[0]):
        #     m[coords.int()[i][0],coords.int()[i][1]] = 1

        if num_fg == 0:
            return glob_proto.repeat(self.num,1)  # 或者返回一个零向量原型

        # 2. 动态计算原型数量 k (实现公式 3)
        # k = int(min(max(num_fg // self.c_s, 1), self.k_max))
        k = self.num
        # k = self.k_max

        c_point = self.get_c(mask_s)
        # 3. 最远点采样 (FPS) 确定 k 个中心点
        centers_coords = self.get_fps_centers(coords, k, c_point)  # (k, 2)

        # m = torch.zeros(mask_s.shape[-2:])
        # for i in range(coords.shape[0]):
        #     m[coords.int()[i][0],coords.int()[i][1]] = 1
        #
        # m2 = torch.zeros(mask_s.shape[-2:])
        # for i in range(centers_coords.shape[0]):
        #     m2[centers_coords.int()[i][0],centers_coords.int()[i][1]] = 1
        # show_img([m, m2],row=1)

        # 4. 区域划分 (实现算法描述: 将所有点分配给最近的中心)
        # 计算每个前景点到 k 个中心点的欧式距离
        # dists 形状: (N, k)
        dists = torch.cdist(coords, centers_coords)
        assignments = torch.argmin(dists, dim=1)  # (N,) 每个点所属的中心索引

        # 5. 聚合特征得到局部原型 (实现公式 2)
        # m3 = torch.zeros(mask_s.shape[-2:])
        local_prototypes = []
        for i in range(k):
            # 找到属于第 i 个区域的所有像素坐标
            region_indices = (assignments == i)
            region_coords = coords[region_indices].long()  # (num_region_pixels, 2)
            # for i_ in range(len(region_coords)):
            #     m3[region_coords[i_][0],region_coords[i_][1]] = i+1
            # 从特征图中提取这些像素位置的特征
            # f_i 形状: (C, num_region_pixels)
            f_i = feat_s[:, :, region_coords[:, 0], region_coords[:, 1]]

            # 平均池化 (Avg) 得到原型
            p_i = torch.mean(f_i, dim=-1)  # (C)
            local_prototypes.append(p_i)

        # 返回结果形状: (k, C)
        P_local = torch.cat(local_prototypes,dim=0)
        # protos = torch.cat([glob_proto,glob_bd_proto,P_local],dim=0)
        return P_local


    def get_fps_centers(self, coords, k, c_point):
        """
        FPS 算法逻辑
        coords: (N, 2)
        k: 采样的中心点数量
        """
        N = coords.shape[0]
        if N <= k:
            return coords

        # 初始化中心点集合
        centroids = torch.zeros(k, dtype=torch.long, device=coords.device)
        # 记录每个点到当前已选中心点集的最小距离
        min_dist = torch.ones(N, device=coords.device) * 1e10 #(1e10表示最远距离)

        # 步骤: 随机选择第一个点作为初始中心 S1
        # farthest_idx = torch.randint(0, N, (1,), device=coords.device)
        farthest_idx = torch.argmin(torch.sum((c_point - coords)**2,dim=1))
        for i in range(k):
            centroids[i] = farthest_idx
            # 当前选中的中心坐标
            curr_center = coords[farthest_idx, :].view(1, 2)
            # 计算所有点到这个新中心的距离
            dist = torch.sum((coords - curr_center) ** 2, dim=1)
            # 更新最短距离
            min_dist = torch.min(min_dist, dist)
            # 选出下一个距离最远的点
            farthest_idx = torch.argmax(min_dist)

        return coords[centroids]



# --- 使用示例 ---
# lfg = LocalProto(c_s=150, k_max=4)
# p_s_local = lfg(feat_s, mask_s) # 得到 (k, C) 的张量

# from utils import *
#
# # msk = read_img("lb.png")
# # msk = torch.from_numpy(msk)[None, None, :, :]
# # sup_msk = msk.clone()
# # sup_msk = F.interpolate(sup_msk.float(), size=(256, 256), mode='bilinear', align_corners=False)
#
#
#
# msk2 = read_img("../cardiac.png")
# msk2 = torch.from_numpy(msk2)[None, None, :, :]
# sup_msk = msk2.clone()
# sup_msk = F.interpolate(sup_msk.float(), size=(256, 256), mode='bilinear', align_corners=False)
#
#
#
# sup_fts = torch.randn(1, 512,256,256).float()
# # qry_fts = torch.randn(1,512,64,64).float()
# # qry_init_proto = torch.randn(1,1,512).float()
#
#
# # fts = torch.randn(1,512*3,64,64).float()
# # model = LocalProto()
# # model(sup_fts,sup_msk)
#
#
# ot_model = OT_Modulation()
# p_s = torch.randn(10,512)
# p_q = torch.randn(20,512)
# ot_model(p_s, p_q)
#
