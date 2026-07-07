from PIL import Image
import numpy as np
import torch
import SimpleITK as sitk
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

def visualize_4_features(f1, f2, f3,f4, method='pca'):

    f1 = f1.cpu().detach().numpy()
    f2 = f2.cpu().detach().numpy()
    f3 = f3.cpu().detach().numpy()
    f4 = f4.cpu().detach().numpy()



    # 合并所有特征用于统一降维
    combined = np.vstack([f1, f2, f3, f4])

    # 降维处理
    if method == 'pca':
        reducer = PCA(n_components=2)
    elif method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, perplexity=30, random_state=42)
    else:
        raise ValueError("Method must be 'pca' or 'tsne'")

    reduced_all = reducer.fit_transform(combined)
    # scaler = MinMaxScaler(feature_range=(0, 1))
    # reduced_all = scaler.fit_transform(reduced_all)

    # 分割降维后的结果
    f1_end = len(f1)
    f2_end = f1_end + len(f2)
    f3_end = f2_end + len(f3)

    reduced_f1 = reduced_all[:f1_end]
    reduced_f2 = reduced_all[f1_end:f2_end]
    reduced_f3 = reduced_all[f2_end:f3_end]
    reduced_f4 = reduced_all[f3_end:]


    # 创建画布
    plt.figure(figsize=(12, 9))

    # 绘制三组特征（不同颜色+标记+透明度）
    a = ['DodgerBlue','DarkTurquoise','SpringGreen','MediumSeaGreen']
    plt.scatter(
        reduced_f1[:, 0], reduced_f1[:, 1],
        c='SpringGreen', marker='o', alpha=1, s=50,
        label='sup_fg_fts'
    )

    plt.scatter(
        reduced_f2[:, 0], reduced_f2[:, 1],
        c='MediumSeaGreen', marker='^',alpha=1,s=50,
        # c='#2ca02c', marker='^', alpha=0.6, s=30,
        label='sup_bg_fts'
    )
    plt.scatter(
        reduced_f3[:, 0], reduced_f3[:, 1],
        c='DodgerBlue', marker='o',alpha=1, s=500,edgecolors='black',
        # c='#2ca02c', marker='^', alpha=0.6, s=30,
        label='qry_fg_fts'
    )

    plt.scatter(
        reduced_f4[:, 0], reduced_f4[:, 1],
        c='DarkTurquoise', marker='^',alpha=1, s=500,edgecolors='black',
        # c='#2ca02c', marker='^', alpha=0.6, s=30,
        label='qry_bg_fts'
    )


    # 添加图例和标题
    # plt.title(f'Feature Space Comparison ({method.upper()})', fontsize=14)
    # plt.xlabel('Dimension 1', fontsize=12)
    # plt.ylabel('Dimension 2', fontsize=12)
    plt.legend(fontsize=12, markerscale=1.5)
    # plt.grid(alpha=0.3)
    plt.xticks([])
    plt.yticks([])

    plt.tight_layout()
    plt.savefig("fg.pdf",bbox_inches='tight')
    plt.savefig("fg.png")

    plt.show()


import matplotlib.pyplot as plt
import numpy as np
from utils import *
import numpy as np
import cv2
import math
import torch
from utils import read_img
import matplotlib.pyplot as plt

def get_dual_boundary_signature(mask, direction_num=16):
    """
    统一提取实心和空心器官的双边界签名
    Input: mask (H, W) - 二进制掩码 (0/1)
    Output: {
        "center": (x, y),
        "inner_pts": [(x,y), ...], # 16个内边界点
        "outer_pts": [(x,y), ...], # 16个外边界点
        "inner_dist": [d1, ...],   # 内径距离
        "outer_dist": [d1, ...]    # 外径距离
    }
    """
    h, w = mask.shape
    # 1. 确定质心/中心点 (对于环形，质心通常落在空腔中心)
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

        # 初始检查：如果中心点就在物体内（实心器官）
        if mask[cY, cX] > 0:
            d_in = 0.0  # 起点就在物体上

        # 沿射线探测
        for r in range(1, max_radius):
            curr_x = cX + r * dx
            curr_y = cY + r * dy

            # 边界检查
            if curr_x < 0 or curr_x >= w or curr_y < 0 or curr_y >= h:
                # 如果出界前还没找到出口，就以边界为出口
                if d_in != -1 and d_out == -1:
                    d_out = float(r)
                break

            curr_val = mask[int(round(curr_y)), int(round(curr_x))]

            # 情况 A: 寻找进入点 (d_in)
            if d_in == -1 and curr_val > 0:
                d_in = float(r)

            # 情况 B: 寻找离开点 (d_out)
            # 只有在找到进入点后，再次遇到背景才算离开
            if d_in != -1 and d_out == -1 and curr_val == 0:
                d_out = float(r)
                break

        # 如果射线贯穿了物体但没遇到背景（比如物体贴着边缘），强制补齐
        if d_out == -1: d_out = d_in if d_in != -1 else 0.0
        if d_in == -1: d_in = 0.0

        inner_dist.append(d_in)
        outer_dist.append(d_out)
        inner_pts.append((cX + d_in * dx, cY + d_in * dy))
        outer_pts.append((cX + d_out * dx, cY + d_out * dy))

    return {
        "center": center, #(x, y)
        "inner_pts": inner_pts,
        "outer_pts": outer_pts,
        "inner_dist": inner_dist,
        "outer_dist": outer_dist,
        "thickness": np.array(outer_dist) - np.array(inner_dist)
    }

def show_complete_graph(lb,dir_num=16, save=False):
    """
    lb: numpy (256,256)
    """

    results = get_dual_boundary_signature(lb,dir_num)
    outer_pts = np.array(results['outer_pts']).astype(np.uint8)
    inner_pts = np.array(results['inner_pts']).astype(np.uint8)

    pts = np.array(results['outer_pts']).astype(np.uint8)

    # 设置绘图风格
    plt.figure(figsize=(10, 10),facecolor="none")
    ax = plt.subplot(111, aspect='equal')
    plt.scatter(outer_pts[:,0], outer_pts[:,1], color='red', s=100, zorder=5, label='Anatomical Sample Points')
    plt.scatter(inner_pts[:,0], inner_pts[:,1], color='blue', s=100, zorder=5, label='Anatomical Sample Points')




    # 2. 绘制全连接线 (Complete Graph K16)
    # 为了美观，我们使用较细且带透明度的线条
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            plt.plot([pts[i][0], pts[j][0]],
                            [pts[i][1], pts[j][1]],
                     color='teal',# [teal, royalblue]
                     linewidth=2.0,
                     alpha=0.9)

    pts = np.array(results['inner_pts']).astype(np.uint8)

    # 2. 绘制全连接线 (Complete Graph K16)
    # 为了美观，我们使用较细且带透明度的线条
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            plt.plot([pts[i][0], pts[j][0]],
                            [pts[i][1], pts[j][1]],
                     color='royalblue',# [teal, royalblue]
                     linewidth=1.5,
                     alpha=0.6)

    # 3. 绘制采样点
    # plt.scatter(pts[0], pts[1], color='red', s=50, zorder=5, label='Anatomical Sample Points')

    # 4. 绘制底色圆圈（可选，用于辅助视觉）
    # circle = plt.Circle((0, 0), radius, color='gray', fill=False, linestyle='--', alpha=0.3)
    # ax.add_artist(circle)

    # 5. 图形修饰
    # plt.title(f"Fully Connected Graph with {n_points} Points (Complete Graph K16)", fontsize=14)
    plt.axis('off') # 隐藏轴线
    # plt.savefig("graph.png")
    # 1. 隐藏四周的黑框 (Spines)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # 2. 隐藏刻度和坐标轴编号
    ax.set_xticks([])
    ax.set_yticks([])

    # 3. 强制比例相等（防止圆变成椭圆）
    ax.set_aspect('equal')

    # 4. 自动调整布局，去除多余白边
    plt.tight_layout()

    if save:
        plt.savefig("graph.png")
    else:
        plt.show()