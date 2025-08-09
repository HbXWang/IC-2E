import os
import copy
import torch
import random
import numpy as np
from munkres import Munkres
from sklearn import metrics
import torch.backends.cudnn as cudnn
from scipy.optimize import linear_sum_assignment


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True


def to_numpy(x):
    if x.is_cuda:
        return x.data.cpu().numpy()
    else:
        return x.data.numpy()


def cluster_acc(Y_pred, Y):
    assert Y_pred.size == Y.size
    D = max(Y_pred.max(), Y.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(Y_pred.size):
        w[Y_pred[i], Y[i]] += 1
    ind = linear_sum_assignment(np.max(w) - w)
    return sum([w[i, j] for i, j in zip(ind[0], ind[1])]) * 1.0 / Y_pred.size


def best_map(L1, L2, is_get_map=False):
    # L1 should be the labels and L2 should be the clustering number we got
    Label1 = np.unique(L1)
    nClass1 = len(Label1)
    Label2 = np.unique(L2)
    nClass2 = len(Label2)
    nClass = np.maximum(nClass1, nClass2)
    G = np.zeros((nClass, nClass))
    for i in range(nClass1):
        ind_cla1 = L1 == Label1[i]
        ind_cla1 = ind_cla1.astype(float)
        for j in range(nClass2):
            ind_cla2 = L2 == Label2[j]
            ind_cla2 = ind_cla2.astype(float)
            G[i, j] = np.sum(ind_cla2 * ind_cla1)
    m = Munkres()
    index = m.compute(-G.T)
    index = np.array(index)
    c = index[:, 1]
    newL2 = np.zeros(L2.shape)
    for i in range(nClass2):
        newL2[L2 == Label2[i]] = Label1[c[i]]
    if is_get_map:
        return newL2.astype(int), index
    else:
        return newL2.astype(int)


def get_super_class(Y):
    super_label = [
        [72, 4, 95, 30, 55],
        [73, 32, 67, 91, 1],
        [92, 70, 82, 54, 62],
        [16, 61, 9, 10, 28],
        [51, 0, 53, 57, 83],
        [40, 39, 22, 87, 86],
        [20, 25, 94, 84, 5],
        [14, 24, 6, 7, 18],
        [43, 97, 42, 3, 88],
        [37, 17, 76, 12, 68],
        [49, 33, 71, 23, 60],
        [15, 21, 19, 31, 38],
        [75, 63, 66, 64, 34],
        [77, 26, 45, 99, 79],
        [11, 2, 35, 46, 98],
        [29, 93, 27, 78, 44],
        [65, 50, 74, 36, 80],
        [56, 52, 47, 59, 96],
        [8, 58, 90, 13, 48],
        [81, 69, 41, 89, 85],
    ]
    Y_copy = copy.copy(Y)
    for i in range(20):
        for j in super_label[i]:
            Y[Y_copy == j] = i
    return Y


def my_concat(images, batch_size, device_num, image_size, device, input_channel):
    images = [m.to(device, non_blocking=True) for m in images]

    x_j = torch.stack(images[1:])
    x_j = x_j.split(int(batch_size / device_num), dim=1)

    x = []
    for i in range(device_num):
        x.append(x_j[i].reshape(-1, input_channel, image_size, image_size))
    x_j = torch.cat(x, dim=0)

    return images[0], x_j


def entropy(input_p):
    epsilon = 1e-5
    ent = -input_p * torch.log(input_p + epsilon)
    ent = torch.sum(ent, dim=0)
    return ent


def compute_balance(y_pred, yt, n_clusters):
    balances = []
    nbins = len(np.unique(yt))
    size_list = []
    # print(np.size(np.unique(y_pred)))
    for k in range(n_clusters):
        idx = np.where(y_pred == k)
        y_k = np.squeeze(yt[idx])
        cluster_size = np.size(idx)
        hist = np.zeros((nbins,))
        cur_size = 0
        for i in range(nbins):
            val = i
            hist[i] = np.size(np.where(y_k == val))
            cur_size += hist[i]
        size_list.append(cur_size)
        if cluster_size > 0:
            p_rule = np.min(hist) / np.max(hist)
            # print("min v:", np.min(hist), " max v:", np.max(hist))
            balances.append(p_rule)
    # print("balance list:", balance)
    # print("size list:", size_list)
    return np.amin(balances)


def entroph(v):
    """

    :param v: vector or matrix(trait to be vector)
    :return:element-wise entroph
    """
    # print(v)
    # print(torch.log(v))
    # print(torch.log(v) * v)
    # print(-torch.sum(torch.log(v) * v))
    # vv = v[v!=0]
    return -torch.sum(torch.log((v + 1e-10 * (v == 0))) * v)


# MNCE
def MNCE(o):
    """

    :param o: o_cg = p_cg
    :return: 1-NMI(c,g)
    """
    hg = entroph(torch.sum(o, dim=0))
    pc = torch.sum(o, dim=1, keepdim=True)
    pglc = o / (pc + 1e-10 * (pc == 0))
    pglc[torch.sum(pglc, dim=1, keepdim=False) == 0] = 1 / len(pglc[0])
    hglc_c = -torch.sum(torch.log(pglc + 1e-10 * (pglc == 0)) * pglc, dim=1)
    return torch.min(hglc_c) / hg


# F
class FMeasure:
    def __init__(self, beta=1):
        """

        :param beta: r/p = beta, s.t. dr = dp
        """
        self.beta = beta

    def __call__(self, p, r):
        return (self.beta ** 2 + 1) * (p * r) / (self.beta ** 2 * p + r)


def evaluate_matrix(groundtruth, predicted, sensitive, class_num):
    acc = cluster_acc(predicted, groundtruth.astype(np.int32))
    nmi = metrics.normalized_mutual_info_score(groundtruth, predicted, average_method='arithmetic')
    bal = compute_balance(predicted, sensitive, class_num)

    ts = np.unique(groundtruth)
    gs = np.unique(sensitive)
    group_num = len(gs)

    O = torch.zeros((class_num, group_num)).cuda()
    for b in gs:
        ind_g = b == sensitive
        pred_vec_g = predicted[ind_g]
        for t in ts:
            O[t, b] = np.sum(pred_vec_g == t)
    O += 1e-6
    O = (O / torch.sum(O))
    NmiFair = MNCE(O)
    Fmeasure = FMeasure(beta=1)(nmi, NmiFair)

    return [acc, nmi, bal, NmiFair, Fmeasure]


def evaluate_matrix_2(groundtruth, predicted):
    acc = cluster_acc(predicted, groundtruth.astype(np.int32))
    nmi = metrics.normalized_mutual_info_score(groundtruth, predicted, average_method='arithmetic')
    ari = metrics.adjusted_rand_score(groundtruth, predicted)

    return [acc, nmi, ari]


def fair_metric(pred, labels, sens):
    idx_s0 = sens == 0
    idx_s1 = sens == 1
    idx_s0_y1 = np.bitwise_and(idx_s0, labels == 1)
    idx_s1_y1 = np.bitwise_and(idx_s1, labels == 1)
    parity = abs(sum(pred[idx_s0]) / sum(idx_s0) -
                 sum(pred[idx_s1]) / sum(idx_s1))
    equality = abs(sum(pred[idx_s0_y1]) / sum(idx_s0_y1) -
                   sum(pred[idx_s1_y1]) / sum(idx_s1_y1))
    return parity.item(), equality.item()


def get_concept2class(class2concepts):
    # sort class name to make sure they are in the same order, to avoid potential problem
    class_names = sorted(list(class2concepts.keys()))
    num_concept = sum([len(concepts) for concepts in class2concepts.values()])
    concept2cls = np.zeros(num_concept)
    i = 0
    all_concepts = []
    for class_name, concepts in class2concepts.items():
        class_idx = class_names.index(class_name)
        for concept in concepts:
            all_concepts.append(concept)
            concept2cls[i] = class_idx
            i += 1
    return all_concepts, class_names, concept2cls


def get_concept2class_matrix(class_na, concepts_dict, concepts_list, device="cuda", EPS=1e-8):
    class_num = len(class_na)
    concept_num = len(concepts_list)

    # 初始化矩阵A为一个全零矩阵
    A = [[EPS] * concept_num for _ in range(class_num)]

    # 遍历列表L中的每个元素
    for col_index, element in enumerate(concepts_list):
        # 遍历字典D中的每个键
        for row_index, key in enumerate(class_na):
            # 检查元素是否在键对应的列表中
            if element in concepts_dict[key]:
                # 如果在，则设置矩阵的对应位置为1
                A[row_index][col_index] = 1
    A = torch.tensor(A, device=device)
    return A
