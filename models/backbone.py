'''
backbone就剩个CNN了
'''

from collections import OrderedDict

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List

from detr.util.misc import NestedTensor, is_main_process
# 这里用的是现有的,未手动实现

from .position_encoding import build_position_encoding

class FrozenBatchNorm(nn.Module) :

    def __init__(self , n):
        super(FrozenBatchNorm , self).__init__()
        # regist系列应该是从module里继承的
        # parameter / buffer / normal 是模块的数据分类方式
        # 有一个state_dict , 是有序字典 , state_dict是用来保存加载模型的
        # 其中 , buffer和parameter可以进字典,buffer不能训练(优化器不碰) , 但是结构必要的
        # 模块的属性路径构成字典的key
        self.register_buffer("weights" , torch.ones(n))
        self.register_buffer("bias" , torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, 
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_track_key = prefix + "num_batches_track"
        if num_batches_track_key in state_dict :
            del state_dict[num_batches_track_key]

        super(FrozenBatchNorm , self)._load_from_state_dict(state_dict, prefix, local_metadata, strict, 
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self , x) :
        # shape [B , C , W , H]
        w = self.weight.reshape(1 , -1 , 1 , 1)
        b = self.bias.reshape(1 , -1 , 1 , 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5

        scale = w * (rv + eps).rsqrt()
        bias = bias - rm * scale
        return x * scale + bias


# BackboneBase是包装基类 , 用于把传入的模型包装成DETR需要的样子

class BackboneBase(nn.Moudule) :

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_layers: bool) :
        super(BackboneBase , self).__init__()
        # 惰性迭代器 字符串的in是子串判断
        for name , parameter in backbone.named_parameters() :
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)
        
        if return_interm_layers :
            return_layers = {"layer1" : "0" , "layer2" : "1" , "layer3" : "2" , "layer4" : "3"}
        else :
            return_layers = {"layer4" : "0"}

        self.body = IntermediateLayerGetter(backbone , return_layers)
        self.num_channels = num_channels

    
    def forward(self , tensor_list : NestedTensor) :
        xs = self.body(tensor_list)
        out : Dict[str : NestedTensor] = {}
        for name , x in xs.items() :
            mask = x.mask
            assert mask is not None
            # mask [B , H , W]
            mask = F.interpolate(mask[None].float() , size = mask.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x , mask)
        
        return out
    

class Backbone(BackboneBase) :

    def __init__(self, name : str
                 , train_backbone : bool
                 , return_interm_layers : bool
                 , dilation : bool):
        backbone = getattr(torchvision.models , name)(
            replace_stride_with_dialation = [False , False , dilation] ,
            pretrained = is_main_process() , norm_layer = FrozenBatchNorm
        )
        # 只在主线程加载预训练权重
        num_channels = 512 if name in ("resnet18" , "resnet34") else 2048
        super().__init__(backbone, train_backbone, num_channels, return_interm_layers)


# 连接位置编码和backbone , 是resnet每一层的输出,在DETRtransformer之前要取-1
class Joiner(nn.Sequential) :

    def __init__(self , backbone , position_encoding) :
        super().__init__(backbone , position_encoding)

    def forward(self , tensor_list : NestedTensor):
        xs = self[0](tensor_list)
        out : List[NestedTensor] = []
        pos = []
        # _ 这里原来是name
        for _ , x in xs.items() :
            out.append(x)
            pos.append(self[1](x).to(x.tensors.dtype))
        # pos是位置编码
        return  pos , out

