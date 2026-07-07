from torch import nn
from .EdgeExtractor import EdgeExtractor
from .CenterCoordinate import  CenterCoordinate
from .MaskBorder import MaskBorder
from .RandomTranslate import RandomTranslate
class DataProcessFactory(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge_extractor = EdgeExtractor()
        self.center_coordinate = CenterCoordinate()
        self.msk_border = MaskBorder()
        self.random_translate = RandomTranslate()

