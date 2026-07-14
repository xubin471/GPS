import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F
from utils import *
class Mean(nn.Module):
    def __init__(self):
        super().__init__()
        self.gaussian = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        gaussian_kernel = torch.tensor([[[[1/16, 2/16, 1/16],
                                          [2/16, 4/16, 2/16],
                                          [1/16, 2/16, 1/16]]]], dtype=torch.float32)
        self.gaussian.weight = nn.Parameter(gaussian_kernel, requires_grad=False)

    def forward(self, x):
        with torch.no_grad():
            x = self.gaussian(x)
        return x


    


class EdgeExtractor(nn.Module):
    def __init__(self, operator='prewitt', device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        self.device = device
        self.operator = operator.lower()
        self.mean = Mean()

        # 1. 定义边缘检测算子（卷积核）
        if self.operator == 'sobel':
            # Sobel算子：x方向（水平边缘）、y方向（垂直边缘）
            kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
            kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        elif self.operator == 'prewitt':
            # Prewitt算子：更简单的梯度计算，噪声鲁棒性稍差
            kernel_x = torch.tensor([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=torch.float32)
            kernel_y = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=torch.float32)
        else:
            raise ValueError("operator仅支持 'sobel' 或 'prewitt'")

        # 2. 调整卷积核维度：[out_channels, in_channels, h, w]
        # 单通道输入（灰度图），输出2个通道（x/y方向梯度）
        self.kernel = torch.stack([kernel_x, kernel_y], dim=0).unsqueeze(1)  # [2, 1, 3, 3]
        self.kernel = self.kernel.to(self.device)

        # 3. 定义卷积层（无偏置、不填充、步长1）
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=2,
            kernel_size=3,
            stride=1,
            padding=0,
            bias=False
        )
        # 固定卷积核参数（不训练）
        self.conv.weight = nn.Parameter(self.kernel, requires_grad=False)
        self.conv.to(self.device)



    def preprocess(self, img):
        """
        预处理：将PIL/张量图像转为灰度图、归一化、适配批量输入
        Args:
            img: PIL.Image 或 torch.Tensor (H,W) / (C,H,W) / (B,C,H,W)
        Returns:
            torch.Tensor: (B, 1, H, W) 归一化到[0,1]的灰度图
        """
        if isinstance(img, Image.Image):
            # PIL图像转张量+灰度化
            transform = transforms.Compose([
                transforms.Grayscale(),
                transforms.ToTensor(),  # [0,255] → [0,1]
            ])
            img_tensor = transform(img).unsqueeze(0)  # [1,1,H,W]
        elif isinstance(img, torch.Tensor):
            if len(img.shape) == 2:  # (H,W)
                img_tensor = img.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
            elif len(img.shape) == 3:  # (C,H,W)
                if img.shape[0] == 3:  # 彩色图转灰度
                    img_tensor = transforms.functional.rgb_to_grayscale(img).unsqueeze(0)
                else:  # 已灰度
                    img_tensor = img.unsqueeze(0)  # [1,1,H,W]
            elif len(img.shape) == 4:  # (B,C,H,W)
                if img.shape[1] == 3:  # 批量彩色图转灰度
                    img_tensor = transforms.functional.rgb_to_grayscale(img)
                else:
                    img_tensor = img
            else:
                raise ValueError("张量维度需为2/3/4维")
            # 归一化到[0,1]（防止输入值范围异常）
            img_tensor = img_tensor.clamp(0, 1) if img_tensor.max() > 1 else img_tensor
        else:
            raise TypeError("输入仅支持PIL.Image或torch.Tensor")

        return img_tensor.to(self.device)

    def forward(self, img):
        """
        提取边缘：返回合并x/y方向的边缘图
        Args:
            img: PIL.Image 或 torch.Tensor (B 1 H W)
        Returns:
            torch.Tensor: (B, 1, H, W) 边缘图（值越大边缘越明显）
        """
        # 预处理
        img_pre = self.preprocess(img)
        # 卷积计算x/y方向梯度
        grad = self.conv(self.mean(img_pre).float())  # [B,2,H-2,W-2]
        grad_x, grad_y = grad[:, 0:1, :, :], grad[:, 1:2, :, :]
        # 合并梯度（L2范数）→ 最终边缘图
        edge_map = torch.sqrt(grad_x ** 2 + grad_y ** 2)
        # 归一化到[0,1]（方便可视化）
        edge_map = (edge_map - edge_map.min()) / (edge_map.max() - edge_map.min() + 1e-6)
        H, W = edge_map.shape[-2:]
        edge_map = F.interpolate(edge_map, size=(H+2, W+2), mode='bilinear', align_corners=False)

        return edge_map+1e-6


# ---------------------- 测试代码 ----------------------
if __name__ == "__main__":
    # 1. 初始化边缘提取器
    extractor = EdgeExtractor(operator='sobel')  # 可选 'prewitt'

    # 2. 加载测试图像（替换为你的图像路径）
    img_path = "test.jpg"  # 建议用灰度/彩色图均可
    img = Image.open(img_path).convert('RGB')

    # 3. 提取边缘
    with torch.no_grad():  # 推理阶段禁用梯度
        edge_map = extractor(img)

    # 4. 可视化结果
    plt.figure(figsize=(12, 6))
    # 原图
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.axis('off')
    # 边缘图
    plt.subplot(1, 2, 2)
    plt.imshow(edge_map.squeeze().cpu().numpy(), cmap='gray')
    plt.title(f"{extractor.operator.upper()} Edge Map")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # 5. 批量张量输入示例（深度学习场景）
    # 模拟批量输入：[B=2, C=3, H=256, W=256]
    batch_imgs = torch.randn(2, 3, 256, 256).clamp(0, 1).to(extractor.device)
    batch_edges = extractor(batch_imgs)
    print(f"批量边缘图形状: {batch_edges.shape}")  # 输出: torch.Size([2, 1, 254, 254])
