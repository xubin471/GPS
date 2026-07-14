import torch.nn as nn

from models.loss import AlignLoss
from .AlignLoss import AlignLoss
from .PredLoss import PredLoss
from .DiceLoss import SoftDiceLoss
from .BorderLoss import BorderLoss
class LossFactory(nn.Module):
    def __init__(self):
        super().__init__()
        self.align_loss = AlignLoss()
        self.pred_loss = PredLoss()
        self.dice_loss = SoftDiceLoss()
        self.bd_loss = BorderLoss()