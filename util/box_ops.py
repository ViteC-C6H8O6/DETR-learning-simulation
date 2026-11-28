'''
自己模仿的框处理
'''

import torch as tch
from torchvision.ops.boxes import box_area

# 框格式互转

def box_cxcywh_to_xyxy(x) :
    # cx cy是center x/y coordinate , 这个函数是转换不同的框标记法
    # x是一组box的数据：[set_size , [cx , cy , w , h]]
    x_c, y_c, w, h = x.unbind(-1)  # 按照第二个维度划分
    b = [(x_c - 0.5 * w) , (y_c - 0.5 * h) 
       , (x_c + 0.5 * w) , (y_c + 0.5 * h)]
    
    return tch.stack(b , dim = -1)

def box_xyxy_to_cxcywh(x) :
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1 / 2) , (y0 + y1 / 2) 
        ,(x1 - x0) , (y1 - y0)]
    
    return tch.stack(b , dim = - 1)


def box_iou(boxes1 , boxes2) :
    # [set_size , [x1 , y1 , x2 , y2]]
    area1 = box_area(boxes1) # 求面积
    area2 = box_area(boxes2)
    # 预测集合 , 真值集合  形状不同[N , 4] / [M , 4]
    # 这样可以通过广播将张量扩张成N * M上的比较而不是一一对应
    lt = tch.max(boxes1[: , None , :2] , boxes2[: , :2]) # lt left-top
    rb = tch.min(boxes1[: , None , 2:] , boxes2[: , 2:]) # rb right-bottom

    wh = (rb - lt).clamp(min=0) # width-height clamp: 截断min max 之间的保留
    # 这里的截断是为了处理不相交的配对
    inter = wh[: , : , 0] * wh[: , : , 1] # 算交集面积
    union = area1[: , None] + area2 - inter # 并集面积

    iou = inter / union

    return iou , union


def box_giou(boxes1 , boxes2) :

    assert (boxes1[: , 2:] >= boxes1[: , :2]).all()
    assert (boxes2[: , 2:] >= boxes2[: , :2]).all()

    iou , union = box_iou(boxes1 , boxes2)
    # 求刚好能包住配对的框，和上面刚好反着
    lt = tch.min(boxes1[: , None , :2] , boxes2[: , :2])
    rb = tch.max(boxes1[: , None , 2:] , boxes2[: , 2:])

    wh = (rb - lt).clamp(min = 0)
    area = wh[: , : , 0] * wh[: , : , 1]

    giou = iou - (area - union) / area

    return giou



# def masks_to_boxes(masks) :
    # 分割掩码（用到了再做）




# ================================= 测试程序 ========================================
'''
if __name__ == "__main__" :
    boxes1 = tch.tensor([[10 , 20 , 30 , 30] , [70 , 85 , 90 , 100]])
    boxes2 = tch.tensor([[70 , 85 , 90 , 100] , [60 , 75 , 80 , 110]])

    iou , union = box_iou(boxes1 , boxes2)
    giou = box_giou(boxes1 , boxes2)

    print(iou , union , giou)
'''



     