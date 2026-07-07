import torch.nn as nn
from .encoder import Res50Encoder as Encoder

from .GAI import GAI

from .PPM import PPM

from .PSR import PSR
from models.config import _GET_VALUE
class ModuleFactory(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(replace_stride_with_dilation=[True, True, False])
        self.GAI = GAI()
        self.PPM_fg = PPM(num=_GET_VALUE("fg_protos")) #    def __init__(self, c_s=50, k_max=50):
        self.PPM_bg = PPM(num=_GET_VALUE("bg_protos"))
        self.PSR = PSR(_GET_VALUE("fg_protos"),_GET_VALUE("bg_protos"),_GET_VALUE("beta"))