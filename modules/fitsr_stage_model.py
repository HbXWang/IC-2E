import torch
import torch.nn as nn
import torch.nn.functional as F


class SCP(nn.Module):

    def __init__(self, base_encoder, hid_dim, class_num):
        super().__init__()
        self.hid_dim = hid_dim
        self.class_num = class_num

        # extract feature
        self.base_encoder = base_encoder

        # train clustering layer
        self.clu_linear = nn.Sequential(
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
            nn.Linear(1024, class_num),
            nn.Softmax(dim=1),
        )

    def forward(self, x_aug1, x_aug2):
        #############################
        # get clip feature
        with torch.no_grad():
            z_aug1 = self.base_encoder.encode_image(x_aug1)
            z_aug2 = self.base_encoder.encode_image(x_aug2)

            z_aug1 = F.normalize(z_aug1, dim=1)
            z_aug2 = F.normalize(z_aug2, dim=1)
        #############################

        cluster_aug1 = self.clu_linear(z_aug1)
        cluster_aug2 = self.clu_linear(z_aug2)

        return cluster_aug1, cluster_aug2

    def predict(self, x):
        with torch.no_grad():
            z = self.base_encoder.encode_image(x)
            z = F.normalize(z, dim=1)
            p = self.clu_linear(z)
        return p

    def get_concepts(self, x):
        with torch.no_grad():
            z = self.base_encoder.encode_image(x)
            z = F.normalize(z, dim=1)
            c = self.clu_linear[:-2](z)
            p = self.clu_linear[-2:](c)

        return p, c

    def draw_pic(self, x):
        with torch.no_grad():
            z = self.base_encoder.encode_image(x)
            z = F.normalize(z, dim=1)
            p = self.clu_linear(z)
        return z, p
