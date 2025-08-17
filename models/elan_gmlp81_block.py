import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numbers
from torch.nn.utils import weight_norm
# from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from models.swinir1_STL_gMLP5_CrossGatingBlock import GetSpatialGatingWeights_2D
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

class ShiftConv2d0(nn.Module):
    def __init__(self, inp_channels, out_channels):
        super(ShiftConv2d0, self).__init__()    
        self.inp_channels = inp_channels
        self.out_channels = out_channels
        self.n_div = 5
        g = inp_channels // self.n_div

        conv3x3 = nn.Conv2d(inp_channels, out_channels, 3, 1, 1)
        mask = nn.Parameter(torch.zeros((self.out_channels, self.inp_channels, 3, 3)), requires_grad=False)
        mask[:, 0*g:1*g, 1, 2] = 1.0
        mask[:, 1*g:2*g, 1, 0] = 1.0
        mask[:, 2*g:3*g, 2, 1] = 1.0
        mask[:, 3*g:4*g, 0, 1] = 1.0
        mask[:, 4*g:, 1, 1] = 1.0
        self.w = conv3x3.weight
        self.b = conv3x3.bias
        self.m = mask

    def forward(self, x):
        y = F.conv2d(input=x, weight=self.w * self.m, bias=self.b, stride=1, padding=1) 
        return y


class ShiftConv2d1(nn.Module):
    def __init__(self, inp_channels, out_channels):
        super(ShiftConv2d1, self).__init__()    
        self.inp_channels = inp_channels
        self.out_channels = out_channels

        self.weight = nn.Parameter(torch.zeros(inp_channels, 1, 3, 3), requires_grad=False)
        self.n_div = 5
        g = inp_channels // self.n_div
        self.weight[0*g:1*g, 0, 1, 2] = 1.0 ## left
        self.weight[1*g:2*g, 0, 1, 0] = 1.0 ## right
        self.weight[2*g:3*g, 0, 2, 1] = 1.0 ## up
        self.weight[3*g:4*g, 0, 0, 1] = 1.0 ## down
        self.weight[4*g:, 0, 1, 1] = 1.0 ## identity     

        self.conv1x1 = nn.Conv2d(inp_channels, out_channels, 1)

    def forward(self, x):
        y = F.conv2d(input=x, weight=self.weight, bias=None, stride=1, padding=1, groups=self.inp_channels)
        y = self.conv1x1(y) 
        return y


class ShiftConv2d(nn.Module):
    def __init__(self, inp_channels, out_channels, conv_type='fast-training-speed'):
        super(ShiftConv2d, self).__init__()    
        self.inp_channels = inp_channels
        self.out_channels = out_channels
        self.conv_type = conv_type
        if conv_type == 'low-training-memory': 
            self.shift_conv = ShiftConv2d0(inp_channels, out_channels)
        elif conv_type == 'fast-training-speed':
            self.shift_conv = ShiftConv2d1(inp_channels, out_channels)
        else:
            raise ValueError('invalid type of shift-conv2d')

    def forward(self, x):
        y = self.shift_conv(x)
        return y

class LFE(nn.Module):
    def __init__(self, inp_channels, out_channels, exp_ratio=4, act_type='relu'):
        super(LFE, self).__init__()    
        self.exp_ratio = exp_ratio
        self.act_type  = act_type

        self.conv0 = ShiftConv2d(inp_channels, out_channels*exp_ratio)
        self.conv1 = ShiftConv2d(out_channels*exp_ratio, out_channels)

        if self.act_type == 'linear':
            self.act = None
        elif self.act_type == 'relu':
            self.act = nn.ReLU(inplace=True)
        elif self.act_type == 'gelu':
            self.act = nn.GELU()
        else:
            raise ValueError('unsupport type of activation')

    def forward(self, x):
        y = self.conv0(x)
        y = self.act(y)
        y = self.conv1(y) 
        return y
class Conv_1X1(nn.Module):
    def __init__(self,In_ch=1,Out_ch=1,use_bias=True):
        super(Conv_1X1, self).__init__()
        self.conv = nn.Conv2d(In_ch,Out_ch,kernel_size=(1,1),bias=use_bias)
    def forward(self,x):
        return self.conv(x)
    
class   CALayer(nn.Module):
    """Squeeze-and-excitation block for channel attention.

     ref: https://arxiv.org/abs/1709.01507
    """
    def __init__(self,features: int,reduction: int = 4,use_bias: bool = True):# B C H W
        super(CALayer, self).__init__()
        self.features = features
        self.reduction = reduction
        self.use_bias = use_bias
        self.conv_squeeze = Conv_1X1(self.features,self.features // self.reduction, use_bias=self.use_bias)
        self.conv_excitation = Conv_1X1(self.features // self.reduction,self.features, use_bias=self.use_bias)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    def forward(self,x):
        y = torch.mean(x,dim=[2,3],keepdim=True) # 变成了 B,C,1,1,
        y = self.conv_squeeze(y)
        y = self.relu(y)
        y = self.conv_excitation(y)
        y = self.sigmoid(y)
        return x * y
class Conv_3X3(nn.Module):
    def __init__(self,In_ch=1,Out_ch=1,use_bias=True):
        super(Conv_3X3, self).__init__()
        self.conv = nn.Conv2d(In_ch,Out_ch,kernel_size=(3,3),bias=use_bias,padding='same')
    def forward(self,x):
        return self.conv(x)
class RCAB(nn.Module):
    """Residual channel attention block. Contains LN,Conv,lRelu,Conv,SELayer."""
    def __init__(self,In_ch:int,features:int,patch_size:[int,int],reduction:int = 4,lrelu_slope:float = 0.2,use_bias:bool = True): # _,_c,_h,_w
        super(RCAB, self).__init__()
        self.In = In_ch
        self._h = 48
        self._w = 48
        self.features = features
        self.reduction = reduction
        self.lrelu_slope = lrelu_slope
        self.use_bias = use_bias
        #self.layernorm = nn.BatchNorm2d(In_ch) #nn.LayerNorm(In_ch)
        self.conv_1 = Conv_1X1(self.In, self.features*2, use_bias=self.use_bias)
        self.conv_2 = Conv_3X3(self.features*2, self.features, use_bias=self.use_bias)
        self.leakyrelu = nn.LeakyReLU(self.lrelu_slope)
        self.CA = CALayer(features=self.features, reduction=self.reduction,use_bias=self.use_bias)
    def forward(self,x):
        shortcut = x

        x = self.conv_1(x)
        x = self.leakyrelu(x)
        x = self.conv_2(x)
        x = self.CA(x)
        
        return x + shortcut
#======================================================RCAB==================================================
class GMSA(nn.Module):
    def __init__(self, channels, shifts=4, window_sizes=[4, 8, 12], calc_attn=True):
        super(GMSA, self).__init__()    
        self.channels = channels
        self.shifts   = shifts
        self.window_sizes = window_sizes
        self.calc_attn = calc_attn
        self.gmlp = GetSpatialGatingWeights_2D(nIn=channels*2//3,Nout=channels*2//3,H_size=0,W_size=0,
                                                block_size=[0,0],grid_size=[1,1],
                                                input_proj_factor=2,dropout_rate=0.0,use_bias=True)
        self.RCAB = RCAB(In_ch=channels//3, features=channels//3, patch_size=[8,8],reduction=4,
        use_bias=True)        
        if self.calc_attn:
            self.split_chns  = [channels*2//3, channels*2//3, channels*2//3]
            self.project_inp = nn.Sequential(
                nn.Conv2d(self.channels, self.channels*2, kernel_size=1), 
                nn.BatchNorm2d(self.channels*2)
            )
            self.project_out = nn.Conv2d(channels, channels, kernel_size=1)
        else:
            self.split_chns  = [channels//3, channels//3,channels//3]
            self.project_inp = nn.Sequential(
                nn.Conv2d(self.channels, self.channels, kernel_size=1), 
                nn.BatchNorm2d(self.channels)
            )
            self.project_out = nn.Conv2d(channels, channels, kernel_size=1)


    def forward(self, x, prev_atns = None):
        b,c,h,w = x.shape
        x = self.project_inp(x)
        xs = torch.split(x, self.split_chns, dim=1)
        ys = []
        atns = []
        if prev_atns is None:
            for idx, x_ in enumerate(xs): 
                wsize = self.window_sizes[idx] #三种窗口4，8，16
                if self.shifts > 0: 
                    x_ = torch.roll(x_, shifts=(-wsize//2, -wsize//2), dims=(2,3)) 
                x_ = x_.permute(0,2,3,1)   
                x_ = x_ + self.gmlp(x_) 
                x_ = x_.permute(0,3,1,2)    
                #=========================== 
                q, v = rearrange(
                    x_, 'b (qv c) (h dh) (w dw) -> qv (b h w) (dh dw) c', 
                    qv=2, dh=wsize, dw=wsize
                )
                atn = (q @ q.transpose(-2, -1)) 
                atn = atn.softmax(dim=-1)  
                y_ = (atn @ v)
                y_ = rearrange(
                    y_, '(b h w) (dh dw) c-> b (c) (h dh) (w dw)', 
                    h=h//wsize, w=w//wsize, dh=wsize, dw=wsize
                )
                if self.shifts > 0: 
                    y_ = torch.roll(y_, shifts=(wsize//2, wsize//2), dims=(2, 3)) #
                y_ = self.RCAB(y_) 
                ys.append(y_)
                atns.append(atn)
            y = torch.cat(ys, dim=1)   
            '''相同点：
            都是线性运算，可以看成矩阵相乘，感受野都为1(线性映射要做拉列处理)

            不同点：
            pytorch中初始化方案不同，nn.Conv有更好的初始化

            速度不同，Linear的速度要比nn.Conv快一个数量级，因为Linear是用高效的矩阵相乘实现的，而Conv是卷积核移动实现的

            输入尺寸不同，Conv是[batch, input_channel, H, W,…]，linear是[batch, …, input_channel]但这一点其实不重要

            linear速度快很多，如果tensor的尺寸方便调整的话还是建议用linear'''       
            y = self.project_out(y) 

            return y, atns
        else:#有atn了，是空就要先执行这个
            for idx, x_ in enumerate(xs):
                wsize = self.window_sizes[idx]
                if self.shifts > 0:
                    x_ = torch.roll(x_, shifts=(-wsize//2, -wsize//2), dims=(2,3))
                atn = prev_atns[idx] 
                v = rearrange(
                    x_, 'b (c) (h dh) (w dw) -> (b h w) (dh dw) c', 
                    dh=wsize, dw=wsize
                )
                y_ = (atn @ v)
                y_ = rearrange(
                    y_, '(b h w) (dh dw) c-> b (c) (h dh) (w dw)', 
                    h=h//wsize, w=w//wsize, dh=wsize, dw=wsize
                )
                if self.shifts > 0:
                    y_ = torch.roll(y_, shifts=(wsize//2, wsize//2), dims=(2, 3))
                y_ = self.RCAB(y_) #LRCAB    
                ys.append(y_)
                
            y = torch.cat(ys, dim=1)  
          
            y = self.project_out(y)
            
            
            return y, prev_atns

class ELAB_gmlp(nn.Module):
    def __init__(self, inp_channels, out_channels, exp_ratio=2, shifts=0, window_sizes=[4, 8, 12], shared_depth=1):
        super(ELAB_gmlp, self).__init__()
        self.exp_ratio = exp_ratio
        self.shifts = shifts
        self.window_sizes = window_sizes
        self.inp_channels = inp_channels
        self.out_channels = out_channels
        self.shared_depth = shared_depth
        
        modules_lfe = {}
        modules_gmsa = {}
        modules_lfe['lfe_0'] = LFE(inp_channels=inp_channels, out_channels=out_channels, exp_ratio=exp_ratio)
        modules_gmsa['gmsa_0'] = GMSA(channels=inp_channels, shifts=shifts, window_sizes=window_sizes, calc_attn=True)
        for i in range(shared_depth): 
            modules_lfe['lfe_{}'.format(i+1)] = LFE(inp_channels=inp_channels, out_channels=out_channels, exp_ratio=exp_ratio)
            modules_gmsa['gmsa_{}'.format(i+1)] = GMSA(channels=inp_channels, shifts=shifts, window_sizes=window_sizes, calc_attn=False)
        self.modules_lfe = nn.ModuleDict(modules_lfe)
        self.modules_gmsa = nn.ModuleDict(modules_gmsa)

    def forward(self, x):
        atn = None
        for i in range(1 + self.shared_depth): 
            if i == 0: 
                x = self.modules_lfe['lfe_{}'.format(i)](x) + x
                y, atn = self.modules_gmsa['gmsa_{}'.format(i)](x, None) 
                x = y + x
            else: # 共享attn，直接att@v
                x = self.modules_lfe['lfe_{}'.format(i)](x) + x
                y, atn = self.modules_gmsa['gmsa_{}'.format(i)](x, atn)
                x = y + x

        return x
