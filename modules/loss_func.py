import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F


def distill_loss(p, q):
    epsilon = 1e-9
    # 计算 -p * log q
    loss = - torch.sum(p * torch.log(q + epsilon), dim=1).mean()
    return loss


def entropy(logit):
    logit = logit.mean(dim=0)
    logit_ = torch.clamp(logit, min=1e-9) / logit.sum()
    b = logit_ * torch.log(logit_)
    return -b.sum()


def consistency_loss(anchors, neighbors):
    b, n = anchors.size()
    similarity = torch.bmm(anchors.view(b, 1, n), neighbors.view(b, n, 1)).squeeze()
    ones = torch.ones_like(similarity)
    consist_loss = F.binary_cross_entropy(similarity, ones)
    return consist_loss


def cos_similarity_cubed_single(clip_feats, target_feats):
    """
    Substract mean from each vector, then raises to third power and compares cos similarity
    Does not modify any tensors in place
    Only compares first neuron to first concept etc.
    """

    clip_feats = clip_feats.float()
    clip_feats = clip_feats - torch.mean(clip_feats, dim=0, keepdim=True)
    target_feats = target_feats - torch.mean(target_feats, dim=0, keepdim=True)

    clip_feats = clip_feats**3
    target_feats = target_feats**3

    clip_feats = clip_feats/torch.norm(clip_feats, p=2, dim=0, keepdim=True)
    target_feats = target_feats/torch.norm(target_feats, p=2, dim=0, keepdim=True)

    similarities = torch.sum(target_feats*clip_feats, dim=0)
    # return similarities
    return - torch.mean(similarities)


def cos_similarity_cubed_single_mask(clip_feats, target_feats):
    """
    Substract mean from each vector, then raises to third power and compares cos similarity
    Does not modify any tensors in place
    Only compares first neuron to first concept etc.
    """

    clip_feats = clip_feats.float()
    # clip_feats = clip_feats - torch.mean(clip_feats, dim=1, keepdim=True)
    # target_feats = target_feats - torch.mean(target_feats, dim=1, keepdim=True)

    # clip_feats = clip_feats**3
    # target_feats = target_feats**3

    clip_feats = clip_feats/torch.norm(clip_feats, p=2, dim=1, keepdim=True)
    target_feats = target_feats/torch.norm(target_feats, p=2, dim=1, keepdim=True)

    similarities = torch.sum(target_feats*clip_feats, dim=1)
    # return similarities
    return - torch.mean(similarities)


class Proto_Loss(nn.Module):
    def __init__(self, tau2=1.0):
        super().__init__()
        self.tau2 = tau2

    def forward(self, ff):

        norm_ff = F.normalize(ff, dim=1)
        coef_mat = torch.mm(norm_ff, norm_ff.t())
        coef_mat.div_(self.tau2)
        a = torch.arange(coef_mat.size(0), device=coef_mat.device)
        L_fd = F.cross_entropy(coef_mat, a)
        return L_fd
