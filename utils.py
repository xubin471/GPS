"""
Utils for Dataset
Extended from ADNet code by Hansen et al.
"""
import random
import time

import torch
import numpy as np
import operator
import os
import logging
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import distance_transform_edt, binary_erosion

def set_seed(seed):
    """
    Set the random seed
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


CLASS_LABELS = {
    'CHAOST2': {
        'pa_all': set(range(1, 5)),
        0: set([1, 4]),  # upper_abdomen, leaving kidneies as testing classes
        1: set([2, 3]),  # lower_abdomen
    },
}


def get_bbox(fg_mask, inst_mask):
    """
    Get the ground truth bounding boxes
    """

    fg_bbox = torch.zeros_like(fg_mask, device=fg_mask.device)
    bg_bbox = torch.ones_like(fg_mask, device=fg_mask.device)

    inst_mask[fg_mask == 0] = 0
    area = torch.bincount(inst_mask.view(-1))
    cls_id = area[1:].argmax() + 1
    cls_ids = np.unique(inst_mask)[1:]

    mask_idx = np.where(inst_mask[0] == cls_id)
    y_min = mask_idx[0].min()
    y_max = mask_idx[0].max()
    x_min = mask_idx[1].min()
    x_max = mask_idx[1].max()
    fg_bbox[0, y_min:y_max + 1, x_min:x_max + 1] = 1

    for i in cls_ids:
        mask_idx = np.where(inst_mask[0] == i)
        y_min = max(mask_idx[0].min(), 0)
        y_max = min(mask_idx[0].max(), fg_mask.shape[1] - 1)
        x_min = max(mask_idx[1].min(), 0)
        x_max = min(mask_idx[1].max(), fg_mask.shape[2] - 1)
        bg_bbox[0, y_min:y_max + 1, x_min:x_max + 1] = 0
    return fg_bbox, bg_bbox


def t2n(img_t):
    """
    torch to numpy regardless of whether tensor is on gpu or memory
    """
    if img_t.is_cuda:
        return img_t.data.cpu().numpy()
    else:
        return img_t.data.numpy()


def to01(x_np):
    """
    normalize a numpy to 0-1 for visualize
    """
    return (x_np - x_np.min()) / (x_np.max() - x_np.min() + 1e-5)


class Scores():

    def __init__(self):
        self.TP = 0
        self.TN = 0
        self.FP = 0
        self.FN = 0

        self.patient_dice = []
        self.patient_iou = []

    def record(self, preds, label):
        assert len(torch.unique(preds)) < 3

        tp = torch.sum((label == 1) * (preds == 1))
        tn = torch.sum((label == 0) * (preds == 0))
        fp = torch.sum((label == 0) * (preds == 1))
        fn = torch.sum((label == 1) * (preds == 0))

        self.patient_dice.append(2 * tp / (2 * tp + fp + fn))
        self.patient_iou.append(tp / (tp + fp + fn))

        self.TP += tp
        self.TN += tn
        self.FP += fp
        self.FN += fn

    def compute_dice(self):
        return 2 * self.TP / (2 * self.TP + self.FP + self.FN)

    def compute_iou(self):
        return self.TP / (self.TP + self.FP + self.FN)
class Scores_new():
    def __init__(self):
        self.TP = 0
        self.TN = 0
        self.FP = 0
        self.FN = 0

        self.patient_dice = []
        self.patient_iou = []
        self.patient_hausdorff = []
        self.patient_asd = []  # 新增 ASD 列表

    def record(self, preds, label):
        label = label[0]
        # 确保 preds 是二值化的
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()

        # 转换为 bool 数组加快计算
        pred = preds.astype(bool)
        label = label.astype(bool)

        tp = np.sum((label == True) & (pred == True))
        tn = np.sum((label == False) & (pred == False))
        fp = np.sum((label == False) & (pred == True))
        fn = np.sum((label == True) & (pred == False))

        # 计算 Dice 和 IoU
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0

        self.patient_dice.append(dice)
        self.patient_iou.append(iou)

        # 计算 HD95 和 ASD
        # 如果你想计算物理距离(mm)，请将 spacing 设置为图像的 voxel spacing，如 [1.0, 1.0]
        # hd95 = []
        # asd = []
        # for i in range(len(pred)):
        #     hd95_, asd_ = self.compute_surface_metrics(pred[i], label[i],[1.25,1.25])
        #     hd95.append(hd95_)
        #     asd.append(asd_)
        #
        #
        # self.patient_hausdorff.append(np.array(hd95).mean())
        # self.patient_asd.append(np.array(asd).mean())

        self.TP += tp
        self.TN += tn
        self.FP += fp
        self.FN += fn

    def compute_surface_metrics(self, pred, label, spacing):
        """
        同时计算 HD95 和 ASD
        """
        pred = np.squeeze(pred)
        label = np.squeeze(label)

        if not np.any(pred) or not np.any(label):
            return 0, 0  # 如果预测或标签为空，返回0

        # 获取边界 (表面)
        def get_surface(mask):
            # 结构元素用于侵蚀，差值得到边界
            return mask ^ binary_erosion(mask)

        surface_pred = get_surface(pred)
        surface_label = get_surface(label)

        # 计算从预测边界到标签边界的距离变换
        dists_to_label = distance_transform_edt(~surface_label, sampling=spacing)
        # 获取预测边界上各点到标签边界的最短距离
        distances_pred_to_label = dists_to_label[surface_pred]

        # 计算从标签边界到预测边界的距离变换
        dists_to_pred = distance_transform_edt(~surface_pred, sampling=spacing)
        # 获取标签边界上各点到预测边界的最短距离
        distances_label_to_pred = dists_to_pred[surface_label]

        # 所有的表面距离
        combined_distances = np.concatenate([distances_pred_to_label, distances_label_to_pred])

        # 1. 计算 ASD (平均表面距离)
        asd = np.mean(combined_distances)

        # 2. 计算 HD95 (95% 豪斯多夫距离)
        hd95 = np.percentile(combined_distances, 95)

        return hd95, asd

    def compute_dice(self):
        return 2 * self.TP / (2 * self.TP + self.FP + self.FN)

    def compute_iou(self):
        return self.TP / (self.TP + self.FP + self.FN)

    def compute_avg_hausdorff(self):
        return np.mean(self.patient_hausdorff)

    def compute_avg_asd(self):
        # 新增 ASD 平均值计算
        return np.mean(self.patient_asd)

def set_logger(path):
    logger = logging.getLogger()
    logger.handlers = []
    formatter = logging.Formatter('[%(levelname)] - %(name)s - %(message)s')
    logger.setLevel("INFO")

    # log to .txt
    file_handler = logging.FileHandler(path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # log to console
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


import matplotlib.pyplot as plt
def show_img(imgs:list,row=None, save=False):
    if len(imgs) == 0:
        return

    if (row is not None and row==1) or len(imgs)==1:
        iterm_per_row = len(imgs)
    else:
        iterm_per_row = len(imgs)//row

    row = len(imgs)//iterm_per_row if len(imgs)%iterm_per_row == 0 else 1+len(imgs)//iterm_per_row


    for idx,img in enumerate(imgs):
        img = img.cpu().detach().numpy() if type(img) == torch.Tensor else img
        h,w = img.shape[-2:]
        img = img.reshape(-1,h,w)[0] #(h,w)
        plt.subplot(row,iterm_per_row,idx+1);plt.imshow(img,cmap='gray')
        plt.axis('off')

    if save :
        os.makedirs("./photos", exist_ok=True)
        plt.savefig(f'photos/{time.time()}.png')  # PNG 格式
    else:
        plt.gca().format_cursor = lambda x, y: f"x={x:.0f}, y={y:.0f}"  # 👈 就这一行
        plt.show()
    plt.close()

from PIL import Image
import numpy as np
def save_img(np_img,name):
    img = Image.fromarray((np_img*255).astype(np.uint8))
    # 保存为图片文件（支持png, jpg, bmp等格式）
    img.save(name)
def read_img(img_path):
    img = Image.open(img_path)
    img = np.array(img)
    img = (img - img.min()) / (img.max()-img.min()+1e-8)
    return img