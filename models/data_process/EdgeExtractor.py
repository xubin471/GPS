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

        if self.operator == 'sobel':
            kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
            kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        elif self.operator == 'prewitt':
            kernel_x = torch.tensor([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=torch.float32)
            kernel_y = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=torch.float32)
        else:
            raise ValueError("operator only support 'sobel' or 'prewitt'")

        self.kernel = torch.stack([kernel_x, kernel_y], dim=0).unsqueeze(1)  # [2, 1, 3, 3]
        self.kernel = self.kernel.to(self.device)

        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=2,
            kernel_size=3,
            stride=1,
            padding=0,
            bias=False
        )
        self.conv.weight = nn.Parameter(self.kernel, requires_grad=False)
        self.conv.to(self.device)



    def preprocess(self, img):
        """
        Args:
            img: PIL.Image or torch.Tensor (H,W) / (C,H,W) / (B,C,H,W)
        Returns:
            torch.Tensor: (B, 1, H, W)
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
                if img.shape[0] == 3:  #
                    img_tensor = transforms.functional.rgb_to_grayscale(img).unsqueeze(0)
                else:
                    img_tensor = img.unsqueeze(0)  # [1,1,H,W]
            elif len(img.shape) == 4:  # (B,C,H,W)
                if img.shape[1] == 3:
                    img_tensor = transforms.functional.rgb_to_grayscale(img)
                else:
                    img_tensor = img
            else:
                raise ValueError("")
            img_tensor = img_tensor.clamp(0, 1) if img_tensor.max() > 1 else img_tensor
        else:
            raise TypeError("only support PIL.Image or torch.Tensor")

        return img_tensor.to(self.device)

    def forward(self, img):
        """
        Args:
            img: PIL.Image or torch.Tensor (B 1 H W)
        Returns:
            torch.Tensor: (B, 1, H, W)
        """
        # pre-process
        img_pre = self.preprocess(img)
        grad = self.conv(self.mean(img_pre).float())  # [B,2,H-2,W-2]
        grad_x, grad_y = grad[:, 0:1, :, :], grad[:, 1:2, :, :]
        edge_map = torch.sqrt(grad_x ** 2 + grad_y ** 2)
        edge_map = (edge_map - edge_map.min()) / (edge_map.max() - edge_map.min() + 1e-6)
        H, W = edge_map.shape[-2:]
        edge_map = F.interpolate(edge_map, size=(H+2, W+2), mode='bilinear', align_corners=False)

        return edge_map+1e-6

