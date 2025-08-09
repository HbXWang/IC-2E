import torch


def compute_nec(W):
    """
    计算解释性指标 NEC（Number of Explanation Components）

    参数:
        W (torch.Tensor): 大小为 [C, K] 的张量，表示每个类别对应的解释向量

    返回:
        nec (float): NEC 值
    """
    # 创建一个布尔张量，表示 W 中哪些元素不为0
    # non_zero_mask = W != 0
    # non_zero_mask = W > 0.005
    non_zero_mask = W > 1e-3

    # 对每一行统计非零元素个数，得到 [C] 的向量
    non_zero_per_class = non_zero_mask.sum(dim=1).float()

    # 对所有类别求平均
    nec = non_zero_per_class.mean().item()

    return nec


# # 示例
# # C, K = 5, 10
# W = torch.tensor([
#     [1, 0, 0, 0, 2, 0, 0, 0, 0, 0],
#     [0, 0, 0, 3, 0, 0, 0, 0, 0, 0],
#     [4, 5, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 0, 0, 0, 0, 6, 0, 0],
#     [7, 0, 0, 0, 0, 0, 8, 0, 0, 0],
# ], dtype=torch.float32)
#
# nec_value = compute_nec(W)
# print(f"NEC = {nec_value:.2f}")


def multilabel_metrics(y_pred, y_true, eps=1e-8):
    """
    输入:
        y_pred: [N, K] 二值预测矩阵 (0/1)
        y_true: [N, K] 二值标签矩阵 (0/1)
    输出:
        precision, recall, f1: 按样本 macro 平均后的指标
    """
    # 转为 float 以避免整数除法
    y_pred = y_pred.float()
    y_true = y_true.float()

    # 逐样本计算 TP, FP, FN
    TP = (y_pred * y_true).sum(dim=1)
    FP = (y_pred * (1 - y_true)).sum(dim=1)
    FN = ((1 - y_pred) * y_true).sum(dim=1)

    # 防止除零
    precision = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    # macro 平均（即每个样本算一次，然后平均）
    return precision.mean().item(), recall.mean().item(), f1.mean().item()
