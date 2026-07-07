import einops
from torch import nn
from torch.nn import functional as F
import torch
from .modules._ModuleFactory import ModuleFactory
from .loss._LossFactory import LossFactory
from .data_process._DataProcessFactory import DataProcessFactory
from utils import *
import math
import cv2

from scipy.ndimage import distance_transform_edt
from .vis_utils import visualize_4_features


class FewShot(nn.Module):
    def __init__(self):
        super().__init__()
        self.module_factory = ModuleFactory()
        self.loss_factory = LossFactory()
        self.data_factory = DataProcessFactory()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = 20

    def to_train(self, sup_img, qry_img, sup_msk, qry_msk):
        # ================================================================================
        phase_proto_loss = torch.zeros(1).to(self.device)
        coarse_loss = torch.zeros(1).to(self.device)
        prim_loss = torch.zeros(1).to(self.device)
        rotate_loss = torch.zeros(1).to(self.device)
        bd_loss = torch.zeros(1).to(self.device)
        score_loss = torch.zeros(1).to(self.device)
        pos_loss = torch.zeros(1).to(self.device)
        # ================================================================================
        img_size = sup_msk.shape[-2:]
        img_concat = torch.cat([sup_img, qry_img], dim=0)
        fts, t = self.module_factory.encoder(img_concat)
        sup_fts, qry_fts, self.sup_t, self.qry_t = fts[:1], fts[1:], t[:1], t[1:]
        # ================================================================================
        # 为什么做这步? 训练模型提取特征的能力
        # 这是原型分支
        if sup_msk.sum() < 50:
            sup_proto = self._extract_prototypes(sup_fts, sup_msk)
            qry_pred_softmax = self.getPred(qry_fts, sup_proto, self.qry_t, img_size)
            coarse_loss += self.loss_factory.pred_loss(qry_pred_softmax, qry_msk)
            return qry_pred_softmax, prim_loss, coarse_loss, rotate_loss, bd_loss
        # ================================================================================
        # 这是形状分支 GAI
        sup_fts, qry_fts, rotate_loss_ = self.module_factory.GAI(sup_fts, qry_fts, sup_msk)
        rotate_loss += rotate_loss_
        sup_proto = self._extract_prototypes(sup_fts, sup_msk)
        qry_pred_softmax = self.getPred(qry_fts, sup_proto, self.qry_t, img_size)
        coarse_loss += self.loss_factory.pred_loss(qry_pred_softmax, qry_msk)
        # ========================================================================
        # 局部原型生成器 PPM
        with torch.no_grad():
            # foreground prototypes
            fg_protos = self.module_factory.PPM_fg(sup_fts, sup_msk)
            # background prototypes
            H , W = img_size
            bg_box = torch.zeros_like(sup_msk).to(self.device)
            fg_indices = torch.nonzero(sup_msk[0])
            y_max, y_min , x_max, x_min = fg_indices[:,0].max(),  fg_indices[:,0].min(),  fg_indices[:,1].max(),  fg_indices[:,1].min()
            # max_len = max(y_max - y_min,x_max - x_min )
            # y_max = max(H-1, y_min+max_len)
            # x_max = max(W-1, x_min+max_len)
            bg_box[:,y_min:y_max, x_min:x_max] = 1
            bg_protos = self.module_factory.PPM_bg(sup_fts, (1 - sup_msk)*bg_box)
        # ========================================================================
        # PSR
        qry_proto = self._extract_prototypes(qry_fts, torch.argmax(qry_pred_softmax,dim=1))
        qry_sim = self.getPred(qry_fts, qry_proto, self.qry_t, img_size)[:,1:,:,:]

        # qry_fts_trans = F.interpolate(qry_fts,size=img_size,mode="bilinear")
        # fg_sims = F.cosine_similarity(qry_fts_trans, fg_protos[:, :, None, None], dim=1)
        # bg_sims = F.cosine_similarity(qry_fts_trans, bg_protos[:, :, None, None], dim=1)

        fg_sims = F.cosine_similarity(qry_fts, fg_protos[:, :, None, None], dim=1)
        bg_sims = F.cosine_similarity(qry_fts, bg_protos[:, :, None, None], dim=1)
        fg_sims = F.interpolate(fg_sims.unsqueeze(0),img_size,mode="bilinear").squeeze(0)
        bg_sims = F.interpolate(bg_sims.unsqueeze(0),img_size,mode="bilinear").squeeze(0)
        qry_pred_softmax = self.module_factory.PSR(sup_msk.unsqueeze(0),qry_sim.detach(), fg_sims,bg_sims)
        # ========================================================================
        # beta = self.compute_dice(torch.argmax(qry_pred_softmax, dim=1), qry_msk)
        prim_loss += self.loss_factory.pred_loss(qry_pred_softmax, qry_msk)
        bd_loss += 0.1*self.loss_factory.bd_loss(qry_pred_softmax, qry_msk.detach())
        # phase_proto_loss += self.proto_loss(fg_protos, bg_protos)
        return qry_pred_softmax, prim_loss, coarse_loss, rotate_loss, bd_loss
        # ===========================================================================


    def to_test(self, sup_img, qry_img, sup_msk,qry_msk):
        # ================================================================================
        img_size = sup_msk.shape[-2:]
        img_concat = torch.cat([sup_img, qry_img], dim=0)
        fts, t = self.module_factory.encoder(img_concat)
        sup_fts, qry_fts, self.sup_t, self.qry_t = fts[:1], fts[1:], t[:1], t[1:]
        # ================================================================================
        # 为什么做这步? 训练模型提取特征的能力
        # 这是原型分支
        if sup_msk.sum() < 200:
            sup_proto = self._extract_prototypes(sup_fts, sup_msk)
            qry_pred_softmax = self.getPred(qry_fts, sup_proto, self.qry_t, img_size)
            return qry_pred_softmax
        # ================================================================================
        # 这是形状分支 GAI
        sup_fts, qry_fts, rotate_loss_ = self.module_factory.GAI(sup_fts, qry_fts, sup_msk)
        sup_proto = self._extract_prototypes(sup_fts, sup_msk)
        qry_pred_softmax = self.getPred(qry_fts, sup_proto, self.qry_t, img_size)
        # return qry_pred_softmax
        # ========================================================================
        # 局部原型生成器 LPG
        with torch.no_grad():
            # foreground prototypes
            fg_protos = self.module_factory.PPM_fg(sup_fts, sup_msk)
            # background prototypes
            H , W = img_size
            bg_box = torch.zeros_like(sup_msk).to(self.device)
            fg_indices = torch.nonzero(sup_msk[0])
            y_max, y_min , x_max, x_min = fg_indices[:,0].max(),  fg_indices[:,0].min(),  fg_indices[:,1].max(),  fg_indices[:,1].min()
            # max_len = max(y_max - y_min,x_max - x_min )
            # y_max = max(H-1, y_min+max_len)
            # x_max = max(W-1, x_min+max_len)
            bg_box[:,y_min:y_max, x_min:x_max] = 1
            bg_protos = self.module_factory.PPM_bg(sup_fts, (1 - sup_msk)*bg_box)
        # ========================================================================
        # 多原型增强
        qry_proto = self._extract_prototypes(qry_fts, torch.argmax(qry_pred_softmax,dim=1))
        # return self.getPred(qry_fts, qry_proto, self.qry_t, img_size)
        qry_sim = self.getPred(qry_fts, qry_proto, self.qry_t, img_size)[:,1:,:,:]


        # qry_fts_trans = F.interpolate(qry_fts,size=img_size,mode="bilinear")
        # fg_sims = F.cosine_similarity(qry_fts_trans, fg_protos[:, :, None, None], dim=1)
        # bg_sims = F.cosine_similarity(qry_fts_trans, bg_protos[:, :, None, None], dim=1)

        fg_sims = F.cosine_similarity(qry_fts, fg_protos[:, :, None, None], dim=1)
        bg_sims = F.cosine_similarity(qry_fts, bg_protos[:, :, None, None], dim=1)
        fg_sims = F.interpolate(fg_sims.unsqueeze(0),img_size,mode="bilinear").squeeze(0)
        bg_sims = F.interpolate(bg_sims.unsqueeze(0),img_size,mode="bilinear").squeeze(0)
        qry_pred_softmax2 = self.module_factory.PSR(sup_msk.unsqueeze(0),qry_sim.detach(), fg_sims,bg_sims)
        # ========================================================================

        return qry_pred_softmax2
    """
    bg_box = torch.zeros_like(qry_msk).to(self.device)
    fg_indices = torch.nonzero(qry_msk[0])
    y_max, y_min , x_max, x_min = fg_indices[:,0].max(),  fg_indices[:,0].min(),  fg_indices[:,1].max(),  fg_indices[:,1].min()
    bg_box[:,y_min:y_max, x_min:x_max] = 1
    
    qry_fts_trans = F.interpolate(qry_fts, img_size, mode="bilinear")
    sup_fts_trans = F.interpolate(sup_fts, img_size, mode="bilinear")
    qry_fts_ = qry_fts_trans[:,:,bg_box[0]==1].view(512,-1).permute(1,0)
    # num_ = len(qry_fts_)
    # idx = torch.tensor(random.sample(range(num_),num_//3)).to(qry_fts.device)
    # qry_fts_ = qry_fts_[idx,:]
    
    qry_fg = qry_fts_trans[:,:,qry_msk[0]==1].view(512,-1).permute(1,0)    
    visualize_4_features(qry_fts_,qry_fg, bg_protos,fg_protos)
    
    # ===============================
    
    # qry_msk_low = (F.interpolate(qry_msk.unsqueeze(0),qry_fts.shape[-2:],mode="bilinear")[0]>0.5).int()
    # surr_bg_msk = (1 - qry_msk)*bg_box
    # surr_bg_msk = (F.interpolate(surr_bg_msk.unsqueeze(0),qry_fts.shape[-2:],mode="bilinear")[0]>0.5).int()
    
    

    # qry_bg = qry_fts_trans[:,:,qry_msk[0]==0].view(512,-1).permute(1,0)
    
    qry_fts_ = qry_fts_trans.view(512,-1).permute(1,0)
    # sup_fts_ = sup_fts_trans.view(512,-1).permute(1,0)
    
    # qry_surr_bg = qry_fts_trans[:,:,surr_bg_msk[0]==1].view(512,-1).permute(1,0)
    
    
    visualize_4_features(qry_fts_,qry_fg, bg_protos,fg_protos)
    """

    def getPred(self, fts, prototype, thresh, img_size, low_sim=False):
        """
        Args:
            fts: (1 512 64 64)
            prototype: (1 512)
            thresh: (1)
            img_size: (H W)
        Return:
            qry_pred_softmax: (1 2 256 256)
        """
        sim = -F.cosine_similarity(fts, prototype[..., None, None], dim=1) * self.scaler
        pred = 1.0 - torch.sigmoid(0.5 * (sim - thresh))

        # pred = F.cosine_similarity(fts, prototype[..., None, None], dim=1)
        pred_ = pred[None, ...]  # [1 1 256 256]
        qry_pred = F.interpolate(pred_, size=img_size, mode='bilinear', align_corners=True)  # [1 1 256 256]
        qry_pred_softmax = torch.cat([1 - qry_pred, qry_pred], dim=1)  # [1 2 256 256]
        if low_sim:
            return qry_pred_softmax, pred_
        else:
            return qry_pred_softmax  # (1 2 256 256)

    def _extract_prototypes(self, sup_fts, sup_msk):
        """
        Args:
            sup_fts: (1 512 64 64)
            sup_msk: (1 256 256)
        """
        img_size = sup_msk.shape[-2:]
        # for support set
        sup_fts_trans = F.interpolate(sup_fts, size=img_size, mode='bilinear',
                                      align_corners=True)  # (1 feat_dim 256 256)
        glob_proto = torch.sum(sup_fts_trans * sup_msk[None, ...], dim=(-2, -1)) / (sup_msk.sum() + 1e-8)
        return glob_proto

    def compute_dice(self, preds, label):
        tp = torch.sum((label == 1) * (preds == 1))
        tn = torch.sum((label == 0) * (preds == 0))
        fp = torch.sum((label == 0) * (preds == 1))
        fn = torch.sum((label == 1) * (preds == 0))
        return (2 * tp / (2 * tp + fp + fn))