import copy
from typing import Optional, List

import torch
import torch.nn.functional as F
from torch import nn, Tensor


# 原版这个模块里没有放1 * 1卷积，似乎是放在别的地方了

class Transformer(nn.Module) :

    # 经典输入格式是[len , batch , dim] && [batch , len , dim] 不要记错了
    def __init__(self, dim_model=512, num_head=8, dim_ff=2048, 
                 dropout=0.1, activation="relu", num_encoder_layers=6,
                 num_decoder_layers=6, normalize_before=False,
                 return_intermediate_dec=False):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(dim_model, num_head, dim_ff,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(dim_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = TransformerDecoderLayer(dim_model, num_head, dim_ff,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(dim_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        self._reset_parameters()

        self.d_model = dim_model
        self.nhead = num_head

    def _reset_parameters(self) :
        for p in self.parameters() :
            if p.dim() > 1:
                nn.init.xavier_uniform(p)
    
    def forawrd(self, src, mask, query_embed, pos_embed) :
        # src/pos_embed 是特征图 [B , C , H , W] , pos_embed是加给图片的
        # 要先变成经典的 [HW , B , C] == [len , B , d]
        b , c , h , w = src.shape
        src = src.flatten(2).permute(2 , 0 , 1)
        pos_embed = pos_embed.flatten(2).permute(2 , 0 , 1)
        # [N(个预测) , dim] -> [N , B , dim] == [len , B , d] , dim = C
        query_embed = query_embed.unsqueeze(1).repeat(1 , b , 1)

        mask = mask.flatten(1)

        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_key=mask, pos=pos_embed)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask, 
                          pos=pos_embed, query_pos=query_embed)
        
        return hs.tranpose(1 , 2) , memory.permute(1,2,0).view(b , c , h , w)



class TransformerEncoder(nn.Module) :

    def __init__(self , encoder_layer , num_layers , norm = None):
        super().__init__()
        self.num_layers = num_layers
        self.body = _get_clones(encoder_layer , num_layers)
        self.norm = norm

    def forward(self , src, 
                mask : Tensor | None = None, 
                src_key_padding_mask : Tensor | None = None, 
                pos : Tensor | None = None) :
        
        output = src
        for layer in self.body :
            output = layer(output, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos)
        
        if self.norm is not None :
            output = self.norm(output)

        return output
    

class TransformerDecoder(nn.Moudule) :

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False) :
        super().__init__()
        self.body = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate
    
    def forward(self, tgt, memory, 
                tgt_mask : Tensor | None = None, 
                tgt_key_padding_mask : Tensor | None = None, 
                memory_mask : Tensor | None = None, 
                memory_key_padding_mask : Tensor | None = None, 
                query_pos : Tensor | None = None, 
                pos : Tensor | None = None) :
        output = tgt

        intermediate = []

        for layer in self.body:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate :
            return torch.stack(intermediate , dim=0)
        
        return output



class TransformerEncoderLayer(nn.Module) :

    def __init__(self , dim_model , num_head , dim_ff = 2048
                 , activation = "relu" , dropout = 0.1 , normlize_before = False):
        super().__init__()

        self.self_att = nn.MultiheadAttention(dim_model , num_head , dropout)

        self.ff_1 = nn.Linear(dim_model , dim_ff)
        self.dropout = nn.Dropout(dropout)
        self.ff_2 = nn.Linear(dim_ff , dim_model)
        
        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # 这里先写死成relu
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normlize_before
        # 这个参数决定是在Att / FF前做归一化还是之后做归一化

    
    def with_pos_emb(self , pos_emb , tensor) :
        return tensor if pos_emb is None else tensor + pos_emb
        
    def forward_post(self , 
                     src , 
                     src_mask : Tensor | None = None,
                     src_key_padding_mask : Tensor | None = None ,
                     pos : Tensor | None = None) :
        q = k = self.with_pos_emb(src , pos)
        # shape[B , D , HW]
        src2 = self.self_att(q , k , value = src , attn_mask = src_mask ,
                             key_padding_mask = src_key_padding_mask 
                             , dropout=self.dropout)[0]

        src = src + self.dropout1(src2)
        src = self.norm1(src)

        src2 = self.ff_2(self.dropout(self.activation(self.ff_1(src))))

        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src
    

    def forward_pre(self , 
                     src , 
                     src_mask : Tensor | None = None,
                     src_key_padding_mask : Tensor | None = None ,
                     pos : Tensor | None = None) :
        src2 = self.norm1(src)
        q = k = self.with_pos_emb(src2 , pos)
        # shape[B , D , HW]
        src2 = self.self_att(q , k , value = src2 , attn_mask = src_mask ,
                             key_padding_mask = src_key_padding_mask 
                             , dropout=self.dropout)[0]
        src = src2 + self.dropout1(src)
        
        src2 = self.norm2(src)
        src2 = self.ff_2(self.dropout(self.activation(self.ff_1(src2))))

        src = src2 + self.dropout2(src2)
        src = self.norm2(src)

        return src
        

    def forward(self , src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None) :
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)
    

#   按照原文,decoder一次性吃进去N个框(input) , 整个图片是上下文语境 

class TransformerDecoderLayer(nn.Module) :

    def __init__(self, dim_model, num_head, dim_ff=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(embed_dim=dim_model, num_heads=num_head, dropout=dropout)
        self.self_attn = nn.MultiheadAttention(embed_dim=dim_model, num_heads=num_head, dropout=dropout)

        self.ff1 = nn.Linear(dim_model, dim_ff)
        self.dropout = nn.Dropout(dropout)
        self.ff2 = nn.Linear(dim_ff, dim_model)

        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)
        self.norm3 = nn.LayerNorm(dim_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        # 同样 , 这里先写死
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Tensor | None = None):
        return tensor if pos is None else tensor + pos
    
    def forward_post(self, tgt, memory_src, 
                     tgt_mask : Tensor | None = None,
                     memory_src_mask : Tensor | None = None,
                     tgt_key_padding_mask : Tensor | None = None, 
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None) :
        
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask, 
                              tgt_key_padding_mask=tgt_key_padding_mask)
        
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        tgt2 = self.cross_attn(self.with_pos_embed(memory_src, pos), 
                               self.with_pos_embed(tgt, query_pos), 
                               value=memory_src, 
                               attn_mask=memory_src_mask, 
                               key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        tgt2 = self.ff2(self.dropout(self.activation(self.ff1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt
        
    # 这两部分原理和enc相同,直接复制过来，没有做本环境适配
    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_transformer(args):
    return Transformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
    )


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

