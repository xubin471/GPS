import torch.nn as nn

from models.loss import AlignLoss
from .AlignLoss import AlignLoss
from .PredLoss import PredLoss
from .BorderLoss import BorderLoss
class LossFactory(nn.Module):
    def __init__(self):
        super().__init__()
        self.align_loss = AlignLoss()
        self.pred_loss = PredLoss()
        self.bd_loss = BorderLoss()
