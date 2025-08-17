import torch
# from torchvision.models import resnet50
# import archs
import torch.nn as nn

from fvcore.nn import FlopCountAnalysis, parameter_count_table
from thop import profile
from models.elan_gmlp81_network import ELAN_gmlp81
import argparse
class MeanShift(nn.Conv2d):
    def __init__(
        self, rgb_range,
        rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
        super(MeanShift, self).__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean) / std
        for p in self.parameters():
            p.requires_grad = False

upscale = 4
window_size = 8
height = 48 
width = 48
parser = argparse.ArgumentParser()
parser.add_argument('-scale', type=int, default=4)   
parser.add_argument('--colors', type=int, default=3)   
parser.add_argument('--window_sizes', type=int, default=[4, 8, 16])
parser.add_argument('--m_elan', type=int, default=24)  
parser.add_argument('--c_elan', type=int, default=60)   
parser.add_argument('--n_share', type=int, default=1)   
parser.add_argument('--r_expand', type=int, default=2)   
parser.add_argument('--rgb_range', type=int, default=255)   
parser.add_argument('--act_type', type=str, default='relu')  
opt = parser.parse_args()
model = ELAN_gmlp81(
    opt)

tensor = (torch.rand(1, 3, 180, 320),)
macs, params = profile(model, tensor)

flops = FlopCountAnalysis(model, tensor)
print("FLOPs: ", flops.total())
print("macs:",macs)
print("params:",params)
