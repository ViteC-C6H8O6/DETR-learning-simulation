
import torch
import torch.nn.functional as F
from torch import nn

from util import box_ops
from detr.util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized)

from .backbone import build_backbone
from .matcher import build_matcher
# 先不做语义分割
#from .segmentation import (DETRsegm, PostProcessPanoptic, PostProcessSegm,
#                          dice_loss, sigmoid_focal_loss)
from .transformer import build_transformer


class DETR(nn.Module) :

    def __init__(self, backbone, transformer, num_classes, num_queries, aux_loss=False):
        super().__init__()

        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.dim_model
        self.class_embed = nn.Linear(hidden_dim , num_classes + 1)
        self.bbox_embed = MLP(hidden_dim , hidden_dim , 4 , 3)
        # 这里还没有实现
        self.quires_embed = nn.Embedding(num_queries , hidden_dim)
        self.input_proj = nn.Conv2d(backbone.num_channels , hidden_dim , kernel_size=1)
        self.aux_loss = aux_loss
        self.backbone = backbone

    def forward(self, sample : NestedTensor) :
        
        if isinstance(sample , (list , torch.Tensor)) :
            samples = nested_tensor_from_tensor_list(sample)
        
        features , pos = self.backbone(samples)
        src , mask = features[-1].decompose()
        assert mask is not None
        hs = self.transformer(self.input_proj(src) , mask , self.quires_embed.weight , pos[-1])[0]

        output_classes = self.class_embed(hs)
        output_coord = self.bbox_embed(hs).sigmoid()

        out = {"pred_logits" : output_classes[-1] , "pred_boxes" : output_coord[-1]}
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(output_classes, output_coord)
        return out
    '''
    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]'''
    # 这部分unused的不做实现


class SetCriterion(nn.Module) :

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.empty_weight = torch.ones(self.num_classes + 1)
        self.empty_weight[-1] = 0.1
        self.register_buffer("empty_weight" , self.empty_weight)

    # 类的匹配交叉熵损失
    def label_loss(self , output , target , indice , num_box , log = True) :

        assert "pred_logits" in output
        src_logits = output["pred_logits"]
        # src_logits_shape: [B , num_box(100) , num_class + 1]
        # 这些事框的预测类, 接下来要获取这所有的框的真实类

        # shape : 2 ,[B * N]
        idx = self._get_src_permutation_idx(indice)

        # 这个求出来的是每个
        
        # shape : [B * N]
        target_class_o = torch.cat([t["labels"][J] for t , (_ , J) in zip(target , indice)])
        
        # 这个求出来的是每个batch上的框匹配的那个真实框
        target_class = torch.full(src_logits.shape[:2] , self.num_classes + 1 
                                       ,dtype=torch.int64, device=src_logits.device)
        target_class[idx] = target_class_o
        # target_logits_shape: [B , num_box(100)]

        losses = {}
        losses["loss_ce"] = F.cross_entropy(src_logits.tranpose(1 , 2) , target_class , self.empty_weight)
    
        if log :
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_class_o)[0]
        
        return losses
    

    def _get_src_permutation_idx(self , indice) :
        # indice_shape[B , 1 : (list[pred_idx] , list[tgt_idx])]   (预测类 , 真实类)
        batch_idx = torch.cat([torch.full_like(src , i) for i , (src , _) in enumerate(indice)])
        src_idx = torch.cat([src for (src , _) in indice])

        return batch_idx , src_idx
    
    # 框的损失(Giou + L1)
    def box_loss(self, outputs, targets, indices, num_boxes) :
        
        assert "pred_box" in outputs
        idx = self._get_src_permutation_idx(indices)
        #Giou 收的是xyxy型框
        src_box = outputs["pred_box"][idx]

        target_box = torch.cat([t["boxes"][i] for t , (_ , i) in zip(targets , indices)])
        
        # Giou 和 L1只要框就行, 不像cross_entropy 要batch隔离
        loss_bbox = F.l1_loss(src_box , target_box , reduction="none")
        loss = {}
        # 为什么要除以num_box ? 防止偏向匹配框较远和较多的方向
        loss["bbox_loss"] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.box_giou(
            box_ops.box_cxcywh_to_xyxy(src_box) ,
            box_ops.box_cxcywh_to_xyxy(target_box)
        ))

        loss["giou_loss"] = loss_giou.sum() / num_boxes

        return loss
    
    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
           targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # upsample predictions to the target size
        src_masks = interpolate(src_masks[:, None], size=target_masks.shape[-2:],
                                mode="bilinear", align_corners=False)
        src_masks = src_masks[:, 0].flatten(1)

        target_masks = target_masks.flatten(1)
        target_masks = target_masks.view(src_masks.shape)
        losses = {
            #"loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            #"loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx


    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        # 只用来监控, 不产生梯度
        
        pred_logits = outputs["pred_logits"]
        device = pred_logits.device
        tgt_real_num = torch.as_tensor([len(v["labels"]) for v in targets])
        pred_num = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)

        loss = F.l1_loss(pred_num.float() , tgt_real_num.float())
        losses = {'cardinality_error': loss}
        return losses
    
    def forward(self , output , target) :
        
        output_without_aux = {k : v for k , v in output.items() if k != "aux_output"}

        indices = self.matcher(output , target)

        # 在进入loss计算之前要进行一次num_boxes的全局归一化,这样才能防止不同batch的
        num_boxes = sum(len(t["labels"]) for t in target)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        losses = {}
        # update是字典合并的方法
        for loss in self.losses :
            losses.update(self.get_loss(output , target , indices , num_boxes))

        if 'aux_outputs' in output:
            for i, aux_outputs in enumerate(output['aux_outputs']):
                indices = self.matcher(aux_outputs, target)
                for loss in self.losses:
                    if loss == 'masks':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, target, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses




class MLP(nn.Module) :

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n , k) for n, k in zip([input_dim] + h , h+[output_dim]))

    def forward(self , x) :
        for i, layer in enumerate(self.layers) :
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        
        return x 
    