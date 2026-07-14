
from torch import nn
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import math
from utils import *
from models.config import _GET_VALUE

class ShapeConstructor(nn.Module):
    def __init__(self,):
        super().__init__()
        self.edge_nums = _GET_VALUE("edge_nums")#16
        self.channels = _GET_VALUE("channels")#512


        self.shape_encoder = nn.Sequential(
            nn.Linear(self.edge_nums*2,self.channels//2),
            nn.ReLU(),
            nn.Linear(self.channels//2,self.channels//2)
        )

        self.merge = nn.Sequential(
            nn.Linear(self.channels, self.channels),
            nn.ReLU(),
            nn.Linear(self.channels, self.channels)
        )


    def simple_shape(self, msk ):
        # msk : tensor ( 1 h w)
        msk = F.interpolate(msk.unsqueeze(0).float(), size=(256,256), mode='nearest').squeeze(0)
        if msk.sum() <  200:
            return torch.zeros(1,self.edge_nums*3)
        H,W = msk.shape[-2:]
        # ======================================================================================
        # get inner and outer points
        results = self.get_dual_boundary_signature(msk[0].detach().cpu().numpy())

        simple_fts = torch.tensor(results['inner_dist'] + results['outer_dist'] + list(results['thickness'])).to(msk.device)
        simple_fts = simple_fts / 128
        simple_fts = simple_fts.unsqueeze(0)
        return simple_fts


    def forward(self,msk):
        # msk : tensor ( 1 h w)
        msk = F.interpolate(msk.unsqueeze(0).float(), size=(256,256), mode='nearest').squeeze(0)
        H,W = msk.shape[-2:]
        # ======================================================================================
        # get inner points
        results = self.get_dual_boundary_signature(msk[0].detach().cpu().numpy())
        center_x, center_y = results['center']
        center_pts = torch.tensor([[center_x,center_y]]).to(msk.device)
        inner_pts = torch.tensor([ (x_idx, y_idx) for x_idx, y_idx in results["inner_pts"]]).to(msk.device)
        outer_pts = torch.tensor([(x_idx, y_idx) for x_idx, y_idx in results["outer_pts"]]).to(msk.device)

        #Node Centralization  | Translation Invariance
        inner_pts = inner_pts - center_pts
        outer_pts = outer_pts - center_pts

        # construct edge
        A_inner = inner_pts.unsqueeze(1) - inner_pts.unsqueeze(0)
        A_outer = outer_pts.unsqueeze(1) - outer_pts.unsqueeze(0)

        # Edge Normalization — | Scale Invariance |
        dist_mean_out = torch.norm(A_outer,p=2,dim=-1).mean() + 1e-6
        A_outer = A_outer / dist_mean_out
        A_inner = A_inner / dist_mean_out

        # feature mapping - | Rotation Invariance|
        shape_inner_fts = self.shape_encoder(A_inner.view(self.edge_nums,-1).float())
        shape_outer_fts = self.shape_encoder(A_outer.view(self.edge_nums,-1).float()) #(16 256)

        # shape mean
        shape_fts = self.merge(torch.cat([shape_inner_fts, shape_outer_fts], dim=1)) #(16 512)
        # Rotation Invariance constraint
        rotate_loss = 1 - torch.matmul(F.normalize(shape_fts, dim=-1),
                                       F.normalize(shape_fts, dim=-1).permute(1, 0)).mean()

        shape_fts = torch.mean(shape_fts, dim=0, keepdim=True) #(1 512)

        return shape_fts, rotate_loss

    def get_dual_boundary_signature(self, mask):
        """
        Unified Dual Boundary Signature Extraction of Solid & Hollow Organs
        Input: mask (H, W) - (0/1)
        Output: {
            "center": (x, y),
            "inner_pts": [(x,y), ...], # 16 inner points
            "outer_pts": [(x,y), ...], # 16 outer points
            "inner_dist": [d1, ...],   # inner distance
            "outer_dist": [d1, ...]    # outer distance
        }
        """
        direction_num = self.edge_nums
        h, w = mask.shape
        M = cv2.moments(mask.astype(np.float32))
        if M["m00"] == 0:
            return None
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        center = (cX, cY)

        inner_pts = []
        outer_pts = []
        inner_dist = []
        outer_dist = []

        angles = np.linspace(0, 2 * np.pi, direction_num, endpoint=False)
        max_radius = max(h, w)

        for angle in angles:
            dx = math.cos(angle)
            dy = math.sin(angle)

            d_in = -1.0
            d_out = -1.0

            if mask[cY, cX] > 0:
                d_in = 0.0

            for r in range(1, max_radius):
                curr_x = cX + r * dx
                curr_y = cY + r * dy

                if curr_x < 0 or curr_x >= w or curr_y < 0 or curr_y >= h:
                    if d_in != -1 and d_out == -1:
                        d_out = float(r)
                    break

                curr_val = mask[int(curr_y), int(curr_x)]

                # 情况 A: 寻找进入点 (d_in)
                if d_in == -1 and curr_val > 0:
                    d_in = float(r)

                if d_in != -1 and d_out == -1 and curr_val == 0:
                    d_out = float(r)
                    break

            # Ray passes through object with no background hit (object at border): force fill completion.
            if d_out == -1: d_out = d_in if d_in != -1 else 0.0
            if d_in == -1: d_in = 0.0

            inner_dist.append(d_in)
            outer_dist.append(d_out)
            in_x = np.clip(cX + d_in * dx,0,w-1)
            in_y = np.clip(cY + d_in * dy,0,h-1)
            out_x = np.clip(cX + d_out * dx,0,w-1)
            out_y = np.clip(cY + d_out * dy,0,h-1)

            inner_pts.append((in_x, in_y))
            outer_pts.append((out_x, out_y))

        return {
            "center": center,  # (x, y)
            "inner_pts": inner_pts,
            "outer_pts": outer_pts,
            "inner_dist": inner_dist,
            "outer_dist": outer_dist,
            "thickness": np.array(outer_dist) - np.array(inner_dist)
        }


class GAI(nn.Module):
    def __init__(self,):
        super().__init__()
        self.channels = _GET_VALUE("channels")
        self.shape_constructor = ShapeConstructor()
        self.film = nn.Sequential(
            nn.Linear(self.channels, self.channels*2),
            nn.ReLU(),
            nn.Linear(self.channels*2, self.channels*2),
        )

        self.fts_mapping = nn.Sequential(
            nn.Linear(256*256, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 512)
        )

        self.shape_mapping = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.InstanceNorm2d(512),
        )

    def forward(self, sup_fts, qry_fts, sup_msk):
        if sup_msk.sum() < 200:
            return sup_fts, qry_fts, torch.zeros(1).to(sup_fts.device)
        shape_fts, rotate_loss = self.shape_constructor(sup_msk) #[1 512]

        sup_fg = F.interpolate(sup_fts,size=(256,256),mode="bilinear") * F.interpolate(sup_msk.unsqueeze(0).float(), size=(256,256), mode='nearest')
        sup_fg = sup_fg.view(1,-1,256*256)
        sup_fg = self.fts_mapping(sup_fg) #(1 512 512)

        film_alpha = F.cosine_similarity(sup_fg,shape_fts.unsqueeze(1),dim=-1)
        film_alpha = film_alpha.view(1,-1,1,1) #(1 512 1 1)

        sup_fts_new = (1+film_alpha) * sup_fts
        qry_fts_new = (1+film_alpha) * qry_fts

        sup_fts_new = sup_fts_new + self.shape_mapping(sup_fts_new)
        qry_fts_new = qry_fts_new + self.shape_mapping(qry_fts_new)

        return sup_fts_new, qry_fts_new, rotate_loss