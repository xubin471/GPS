from torch import nn
from .EdgeExtractor import EdgeExtractor
class DataProcessFactory(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge_extractor = EdgeExtractor()


