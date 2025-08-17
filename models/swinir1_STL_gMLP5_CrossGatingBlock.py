from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import torch.nn as nn
import torch
import numpy as np
import einops
from functools import partial, reduce
import math



def block_images_einops(x, patch_size):
  """Image to patches."""
  batch, height, width, channels = x.shape
  grid_height = height // patch_size[0]
  grid_width = width // patch_size[1]
  x = einops.rearrange(
      x, "n (gh fh) (gw fw) c -> n (gh gw) (fh fw) c", # 现将基于 fh,fw 窗口 大小图片拉成一维，共有 ghxgw 个
      gh=grid_height, gw=grid_width, fh=patch_size[0], fw=patch_size[1]) # 将维度变为 n (gh gw) (fh fw) c
  return x

def unblock_images_einops(x, grid_size, patch_size):
  """patches to images."""
  x = einops.rearrange(
      x, "n (gh gw) (fh fw) c -> n (gh fh) (gw fw) c",
      gh=grid_size[0], gw=grid_size[1], fh=patch_size[0], fw=patch_size[1])
  return x

class GetSpatialGatingWeights_2D(nn.Module): 
    """Get gating weights for cross-gating MLP block."""
    def __init__(self,nIn:int,Nout:int,H_size:int=128,W_size:int=128,block_size:[int,int]=[2,2],grid_size:[int,int]=[2,2],input_proj_factor:int=2,dropout_rate:float=0.0,use_bias:bool=True):
        super(GetSpatialGatingWeights_2D,self).__init__()
        self.H = H_size
        self.W = W_size
        self.IN  = nIn
        self.OUT = Nout
        self.block_size = block_size
        self.grid_size = grid_size
        self.input_proj_factor = input_proj_factor
        self.dropout_rate = dropout_rate
        self.use_bias = use_bias
        self.dropout = nn.Dropout(self.dropout_rate)
        self.LayerNorm = nn.LayerNorm(self.IN)
        self.Linear_head = nn.Linear(self.IN,self.IN*input_proj_factor,bias=use_bias) 
        self.Linear_end  = nn.Linear(self.IN*self.input_proj_factor,self.OUT)
        self.Gelu = nn.GELU()
        self.Linear_grid_MLP = nn.Linear((self.grid_size[0]*self.grid_size[1]),(self.grid_size[0]*self.grid_size[1]),bias=use_bias)


    def forward(self, x): 
        n, h, w,num_channels = x.shape
        x = self.LayerNorm(x.float()) 
        x = self.Linear_head(x) 
        u = self.Gelu(x)
        gh, gw = self.grid_size
        fh, fw = h // gh, w // gw
        u = block_images_einops(u, patch_size=(fh, fw)) 
        u = u.permute(0,3,2,1)
        u = self.Linear_grid_MLP(u)
        u = u.permute(0,3,2,1)
        x = unblock_images_einops(u, grid_size=(gh, gw), patch_size=(fh, fw))
        x = self.Linear_end(x)
        x = self.dropout(x)
        return x 