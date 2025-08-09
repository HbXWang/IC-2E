import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

from .loss_func import cos_similarity_cubed_single_mask
from .mcr_loss import TotalCodingRate, MaximalCodingRateReduction


class NonNegLinear(nn.Module):
    """Applies a linear transformation to the incoming data with non-negative weights`
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super(NonNegLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter('bias', None)

    def forward(self, input_x: Tensor) -> Tensor:
        return F.linear(input_x, torch.relu(self.weight), self.bias)


class SSCBM(nn.Module):

    def __init__(self, base_encoder, hid_dim, class_num, concept_num, top_c, devices=None):
        super().__init__()
        self.top_c = int(top_c)
        self.devices = devices
        self.hid_dim = hid_dim
        self.class_num = class_num
        self.concept_num = concept_num

        # extract feature
        self.base_encoder = base_encoder

        # train concept layer
        self.concept_layer = nn.Sequential(
            nn.Linear(hid_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 768),
            nn.BatchNorm1d(768),
            nn.ReLU(),
            nn.Linear(768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, concept_num, bias=False),
            nn.Softplus()
        )

        # concept text embedding
        self.concept_embedding = nn.Parameter(torch.empty([concept_num, hid_dim], device=devices), requires_grad=False)

        # non-negative clustering layer
        self.cluster_layer = NonNegLinear(concept_num, class_num, bias=False)

        # loss function
        self.concept_loss = cos_similarity_cubed_single_mask
        self.clustering_loss = nn.CrossEntropyLoss()

        self.mcr_loss = MaximalCodingRateReduction(eps=0.05, num_class=class_num, gamma=1.0)
        self.tcl_loss = TotalCodingRate(eps=0.5)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, y):
        #############################
        with torch.no_grad():
            # get clip feature
            z = self.base_encoder.encode_image(x)
            z = F.normalize(z, dim=1)

            # get concept pre label
            concept_ground = torch.matmul(z, self.concept_embedding.t())

            # filter concepts
            topk_indices = torch.topk(concept_ground, self.top_c, dim=1, largest=True).indices
            # mask = torch.ones_like(concept_ground, device=x.device) * 1e-8
            mask = torch.zeros_like(concept_ground, device=x.device)
            mask[torch.arange(concept_ground.shape[0])[:, None], topk_indices] = 1
            concept_ground = concept_ground * mask
            #############################

        concept_z = self.concept_layer(z)
        cluster_z = self.cluster_layer(concept_z)

        # loss_concept = torch.tensor(0, device=x.device)
        # loss_concept = self.mcr_loss(F.normalize(concept_z, dim=1), y)
        # loss_concept = self.concept_loss(concept_ground, concept_z)
        loss_concept = (self.concept_loss(concept_ground, concept_z) +
                        self.mcr_loss(F.normalize(concept_z, dim=1), y))
        #############################

        # regularize for sparsity
        cluster_z = torch.log1p(cluster_z ** 2)
        #############################
        cluster_z = self.softmax(cluster_z)

        return cluster_z, loss_concept

    def predict(self, x):
        with torch.no_grad():
            z = self.base_encoder.encode_image(x)
            z = F.normalize(z, dim=1)

        c = self.concept_layer(z)
        # during inference, ignore all prototypes that have 0.1 similarity or lower
        c = torch.where(c < 0.1, 0., c)

        p = self.cluster_layer(c)
        return p

    def get_concepts(self, x):
        with torch.no_grad():
            z = self.base_encoder.encode_image(x)
            z = F.normalize(z, dim=1)

        c = self.concept_layer(z)
        # during inference, ignore all prototypes that have 0.1 similarity or lower
        c = torch.where(c < 0.1, 0., c)
        p = self.cluster_layer(c)

        return p, c

    def evaluate(self, x):
        #############################
        with torch.no_grad():
            # get clip feature
            z = self.base_encoder.encode_image(x)
            z = F.normalize(z, dim=1)

            # get concept pre label
            concept_ground = torch.matmul(z, self.concept_embedding.t())

            # filter concepts
            topk_indices = torch.topk(concept_ground, self.top_c, dim=1, largest=True).indices
            # mask = torch.ones_like(concept_ground, device=x.device) * 1e-8
            mask = torch.zeros_like(concept_ground, device=x.device)
            mask[torch.arange(concept_ground.shape[0])[:, None], topk_indices] = 1
            # concept_ground = concept_ground * mask
            #############################

        c = self.concept_layer(z)
        # during inference, ignore all prototypes that have 0.1 similarity or lower
        c = torch.where(c < 0.1, 0., c)

        # topk_indices = torch.topk(c, 10, dim=1, largest=True).indices
        # mask_c = torch.zeros_like(c, device=x.device)
        # mask_c[torch.arange(c.shape[0])[:, None], topk_indices] = 1

        # c = torch.where(c < 0.1, 0., 1)
        p = self.cluster_layer(c)

        return p, c, mask
