'''
这部分首先提供了一个用Sin实现的标准位置编码, 同时提供了一个可学习的位置编码
由于进度问题, 这里先只实现标准版的
'''

import math
import torch
from torch import nn

from detr.util.misc import NestedTensor # 这个似乎和架构无关，先用现有的


class PositionEmbeddingSine(nn.Module) :

    def __init__(self , pos_size = 64 ,tempreture=10000 , normalize = False , scale = None):
        # pos_size是摊平后的d * h * w
        super().__init__(PositionEmbeddingSine , self)
    
        self.pos_size = pos_size
        self.tempreture = tempreture
        self.normalize = normalize
        if not normalize and scale is not None :
            raise ValueError("规定好波长后应当采取归一化")
        if scale is None :
            scale = math.pi

        self.scale = scale

    def forward(self , tensor_list : NestedTensor) :
        # Nested_tensor是用来对其尺寸的，它还提供了掩码用来还原
        tensors = tensor_list.tensors
        masks = tensor_list.mask
        assert masks is not None
        # wi = idx / (tempreture ^ (idx / pos_size))
        # cumsum是前缀和 , 这里用cusum来标记非padding区域 , 一旦遇到padding , 值将固定不变
        not_mask = ~masks
        # shape : [B , H , W] , cumsum如果有多个维度，这些维度会一起计算,dim只规定方向
        y_embed = not_mask.cumsum(dim=1 , dtype=torch.float32)
        x_embed = not_mask.cumsum(dim=2 , dtype=torch.float32)

        if self.normalize :
            eps = 1e-6
            # 同类法则: 只要保证归一化的最大值取自要被归一化的维度
            y_embed = y_embed * self.scale / (y_embed[: , -1: , :] + eps)
            x_embed = x_embed * self.scale / (x_embed[: , : , -1:] + eps)

        dim_t = torch.arange(self.pos_size , dtype=torch.float32 , device=tensors.device)
        dim_t = self.tempreture ** (((dim_t // 2) * 2) / self.pos_size)
        
        # arrange : 原生的range(x) 的张量版 , arrange(5) = tensor(0,1,2,3,4)

        pos_x = x_embed[: , : , : , None] / dim_t 
        pos_y = y_embed[: , : , : , None] / dim_t

        pos_y = torch.stack(((pos_y[: , : , : , 0::2]).sin() , (pos_y[: , : , : , 1::2]).cos()) , dim=4).flatten(3)
        pos_x = torch.stack(((pos_x[: , : , : , 0::2]).sin() , (pos_x[: , : , : , 1::2]).cos()) , dim=4).flatten(3)

        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)

        return pos
    

def build_postion_encoding(args) :
    N_steps = args.hidden_dim // 2
    # TODO 仅仅判断能不能用sine进行位置编码，原作还判断了可学习位置编码
    if args.position_embedding in ("v2" , "sine") :
        position_embedding = PositionEmbeddingSine(N_steps , normalize=True)
    else :
        raise ValueError("没有支持的位置编码方式")
    
    return position_embedding
        

