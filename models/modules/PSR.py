import torch
import torch.nn as nn
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import *

class Decoder(nn.Module):
    def __init__(self, in_dim):
        super(Decoder, self).__init__()
        self.in_dim = in_dim
        self.res1 = nn.Sequential(
            nn.Conv2d(self.in_dim+1, self.in_dim, kernel_size=1, padding=0, bias=False),
            # nn.BatchNorm2d(100),
            nn.ReLU(inplace=True))
        self.res2 = nn.Sequential(
            nn.Conv2d(self.in_dim, self.in_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.in_dim, self.in_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True))
        self.down = nn.Sequential(
            nn.Conv2d(self.in_dim, self.in_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.2),
            nn.Conv2d(self.in_dim, 1, kernel_size=1, padding=0, bias=False))

    def forward(self, x):
        x = self.res1(x)
        x = self.res2(x) + x
        out = self.down(x)
        return out

class PSR(nn.Module):
    def __init__(self, n_fg, n_bg,beta):
        super().__init__()
        self.decoder_fg = Decoder(n_fg)
        self.decoder_bg = Decoder(n_bg)

        hidden_channels = 32
        # 增加一个可学习的温度系数，用于调节 Softmax 的锐度
        self.logit_scale = nn.Parameter(torch.tensor(1.0) * beta,requires_grad=True)
        # 1. 初始特征融合
        self.merge_conv = nn.Sequential(
            nn.Conv2d(3, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=2, dilation=2),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 1, 1) # 输出一个修正量
        )
        #
        # self.merge_bg = nn.Sequential(
        #     nn.Conv2d(2, hidden_channels, 3, padding=1),
        #     nn.BatchNorm2d(hidden_channels),
        #     nn.ReLU(),
        #     nn.Conv2d(hidden_channels, hidden_channels, 3, padding=2, dilation=2),
        #     nn.BatchNorm2d(hidden_channels),
        #     nn.ReLU(),
        #     nn.Conv2d(hidden_channels, 1, 1)  # 输出一个修正量
        # )



    def _get_circle_info(self, mask_sup, mask_qry):
        """计算解剖圆先验"""
        B, _, H, W = mask_sup.shape
        device = mask_sup.device
        y, x = torch.meshgrid(torch.linspace(-1, 1, H, device=device),
                              torch.linspace(-1, 1, W, device=device), indexing='ij')

        def get_c(m):
            m_sum = m.sum(dim=(-2, -1)) + 1e-6
            c_y = (m[:, 0] * y).sum(dim=(1, 2)) / m_sum[:, 0]
            c_x = (m[:, 0] * x).sum(dim=(1, 2)) / m_sum[:, 0]
            return torch.stack([c_x, c_y], dim=-1)

        c_sup = get_c(mask_sup)
        c_qry = get_c(mask_qry)
        c_mid = (c_sup + c_qry) / 2.0  # 融合两者的中心

        # 半径以支持集为准，但增加一点 margin
        dist = torch.sqrt((x - c_mid[:, 0].view(B, 1, 1)) ** 2 + (y - c_mid[:, 1].view(B, 1, 1)) ** 2)
        covered_dist = dist * (mask_sup[:, 0] > 0.5).float()
        radius1, _ = covered_dist.view(B, -1).max(dim=-1)

        covered_dist = dist * (mask_qry[:, 0] > 0.5).float()
        dist_ = covered_dist.view(-1).sort()[0]
        percent = 0.75
        indx = (1-percent) * (covered_dist.view(-1)>0).sum()
        indx = indx.int()
        radius2 = dist_[-indx]

        radius = max(radius1, radius2)

        circle_mask = (dist <= (radius.view(B, 1, 1) + 0.1)).float()
        return circle_mask.unsqueeze(0) #(1 1 h w)

    def forward(self,sup_msk, qry_sim,fg_sims,bg_sims):
        qry_sim = qry_sim.detach()
        # return torch.cat([1-qry_sim,qry_sim],dim=1)
        bg_pred = self.decoder_bg(torch.cat([bg_sims.unsqueeze(0), (1-qry_sim)],dim=1))
        fg_pred = self.decoder_fg(torch.cat([fg_sims.unsqueeze(0), qry_sim],dim=1))

        # 利用 sup_msk 和当前已经很好的 qry_pred 确定一个“解剖安全区”
        with torch.no_grad():
            circle_mask = self._get_circle_info(
                sup_msk, qry_sim
            )

        inp = torch.cat([fg_pred,bg_pred, circle_mask], dim=1)
        delta = self.merge_conv(inp)

        # 3. 核心修正逻辑：在 qry_sim 的基础上微调
        # 只有在圆内的区域，delta 才有意义；圆外强制压低
        refined_logits = (qry_sim + delta) * circle_mask + (1 - circle_mask) * (-10.0)

        final_out = F.sigmoid(refined_logits*self.logit_scale)
        return torch.cat([1-final_out,final_out],dim=1)

        # out_logits = torch.cat([torch.zeros_like(refined_logits).to(sup_msk.device), refined_logits], dim=1)
        #
        # # 应用温度系数并 softmax
        # final_out = F.softmax(out_logits * self.logit_scale, dim=1)
        # return torch.cat([1-qry_sim,qry_sim],dim=1)
        # return final_out

