import torch
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from util.box_ops import box_cxcywh_to_xyxy, box_giou

class HungarianMatcher(nn.Module) :

    def __init__(self , cost_class : float = 1 , cost_box : float = 1 , cost_giou : float = 1) :
        super(HungarianMatcher , self).__init__()
        self.cost_class = cost_class
        self.cost_box = cost_box
        self.cost_giou = cost_giou
        assert self.cost_giou != 0 and self.cost_box != 0 and self.cost_class != 0 , "损失值不可为0"


    def forward(self , outputs , targets) :
        # 解释一下源码的格式规定：
        # 我们需要计算Loss的维度有三个：框子的重合度，预测结果是Class的概率，排列和真值的对应情况
        # 第三个维度第三个维度同时影响前面两个维度，我们要找到最小的排列
        # 由于排列不同，每个框预测到的class也不同，所以，每个框都要准备对所有类的概率
        # 这就是[size , queries , num_class]的由来  --- pred_logits
        # Lbox用于算重合度所以有[size , queries , 4(坐标)] ---pred_boxes
        # 排列求最小不是这里的事，这里只是把处理好的拿过来求匈牙利,排序发生在外部,内部按顺序对应即可
        batch_size , num_queries = outputs["pred_logits"].shape[:2]

        # tensor高级索引 [: , tensor[a , b , c]] 在第二维只保留索引为a , b , c的值
        # 注意，高级索引自带排序功能 , 即高级索引也可以生成N * M矩阵，这和giou是一样的
        out_probility = outputs["pred_logits"].flatten(0 , 1).softmax(-1)
        out_bboxes = outputs["pred_boxes"].flatten(0 , 1)

        truth_classes = torch.cat([v["labels"] for v in targets])
        truth_bboxes = torch.cat([v["boxes"] for v in targets])

        # 高级索引的使用
        # cdist(x1 , x2) x1[S , M , D]  x2[S , N , D] , 输出[S , M , N] , 每个数据代表范数距离
        # 注意,长度为N和长度为M的序列输入进去会自动刚生成M * N个对应情况，和手动实现的giou是一样的
        class_costs = -out_probility[: , truth_classes]
        L1_costs = torch.cdist(out_bboxes , truth_bboxes , p=1)
        giou_cost = -box_giou(box_cxcywh_to_xyxy(out_bboxes) , box_cxcywh_to_xyxy(truth_bboxes))

        # 这三项全都是跨batch计算的 , 都是[BN * 总M]形状的

        C = self.cost_class * class_costs + self.cost_box * L1_costs + self.cost_giou * giou_cost
        # -1表示自动推断
        # 通过view , 每个集合C[i]都是[N , tot_M]
        C.view(batch_size , num_queries , -1).cpu()

        # linear_sum_assignment 是SciPy已经封装好的匈牙利算法 , 可以通过自动找到最佳排序
        # 匈牙利算法是寻找最优排序,不是计算损失
        # split : 按照传入集合的顺序分, 第i个位置只分到切分后的第i个
        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for c , i in enumerate(C.split(sizes , dim=-1))]

        # i , j分别是预测索引和真值索引 , 也就是对于每个batch的每个集合，几和几配
        return [(torch.as_tensor(i , dtype=torch.int64) , torch.as_tensor(j , dtype=torch.int64)) for i , j in indices]


def build_matcher(args):
    return HungarianMatcher(cost_class=args.set_cost_class, cost_box=args.set_cost_bbox, cost_giou=args.set_cost_giou)