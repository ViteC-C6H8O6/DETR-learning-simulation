import os
import subprocess
import time
from collections import defaultdict, deque
import datetime
import pickle
from packaging import version
from typing import Optional, List

import torch
import torch.distributed as dist
from torch import Tensor

# needed due to empty tensor bug in pytorch and torchvision 0.5
import torchvision

from detr.util.misc import _max_by_axis
if version.parse(torchvision.__version__) < version.parse('0.7'):
    from torchvision.ops import _new_empty_tensor
    from torchvision.ops.misc import _output_size

# 重要的类1: NestTensor

class NestTensor(object) :

    def __init__(self , tensors , mask : Tensor | None = None):
        # 推按尺寸不一样用mask补成一样的 , 这样就可以batch化了 , 不然batch成的不是矩阵
        self.tensors = tensors
        self.mask = mask

    def to(self , device) :
        cast_tensors = self.tensors.to(device)
        mask = self.mask

        if mask is not None :
            cast_mask = mask.to(device)
        else :
            cast_mask = None
        
        return NestTensor(cast_mask , cast_mask)

    def decompose(self):
        return self.tensors, self.mask

    def __repr__(self):
        return str(self.tensors)
    

def nested_tensor_from_tensor_list(tensor_list : List[Tensor]) :
    
    if tensor_list[0].ndim == 3 :
        # onnx暂时不做
        max_size = _max_by_axis([list(img.shape) for img in tensor_list])
        # min_size = tuple(min(s) for s in zip(*[img.shape for img in tensor_list]))
        batch_shape = [len(tensor_list)] + max_size
        b, c, h, w = batch_shape
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
        mask = torch.ones((b, h, w), dtype=torch.bool, device=device)

        for img , pad_img , m in zip(tensor_list , tensor , mask) :
            pad_img[: img.shape[0] , :img.shape[1] , img.shape[2]].copy_(img)
            m[:img.shape[1] , : img.shape[2]] = False

    else :
        raise ValueError("not support")
    
    return NestTensor(tensor , mask)