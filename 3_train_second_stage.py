import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from utils import best_map, evaluate_matrix_2, get_config, to_numpy, setup_seed, save_model, load_pre_checkpoint
from utils import get_concept2class_matrix, get_concept2class, get_super_class
from datasets import load_datasets, Second_stage_Transforms
from modules import SCP, SSCBM, CLIPModel, distill_loss, consistency_loss, entropy

import torch.nn.functional as F
from torch.utils import data
from tqdm import tqdm
import argparse
import torch
import json
import sys


def train_second_stage(model_tr, model_one_stage, loader_tr, optimizer_tr, device_tr):
    model_tr.train()
    model_one_stage.eval()
    loss_p = loss_c = 0
    label_tru, label_pre = [], []
    for step, (x, y, _) in enumerate(tqdm(loader_tr)):
        
        with torch.no_grad():
            soft_label = model_one_stage.predict(x.to(device_tr))
            delta = torch.zeros((args.batch_size, class_num), requires_grad=False).to(device_tr)
            for i in range(args.batch_size):
                delta[i, torch.argmax(soft_label[i, :])] = 1.0
            soft_label = delta

        c, loss_concept = model_tr(x.to(device_tr), soft_label)

        loss_cluster = consistency_loss(c, soft_label)

        loss = loss_cluster * args.alpha + loss_concept

        optimizer_tr.zero_grad()
        loss.backward()
        optimizer_tr.step()

        loss_c += loss_concept.item()
        loss_p += loss_cluster.item()

        label_tru.append(y)
        label_pre.append(torch.argmax(c, dim=1))

        ########################################
        # regularize for sparsity
        with torch.no_grad():
            # set weights in classification layer < 1e-3 to zero
            model_tr.cluster_layer.weight.copy_(torch.clamp(model_tr.cluster_layer.weight.data - 1e-3, min=0.))
            if model_tr.cluster_layer.bias is not None:
                model_tr.cluster_layer.bias.copy_(torch.clamp(model_tr.cluster_layer.bias.data, min=0.))
        ########################################

    label_tru = to_numpy(torch.cat(label_tru))
    label_pre = to_numpy(torch.cat(label_pre))
    if args.dataset == 'cifar20':
        label_tru = get_super_class(label_tru)

    label_pre = best_map(label_tru, label_pre).astype(int)
    matrix = evaluate_matrix_2(label_tru, label_pre)
    print("| Pre ACC = {:6f} NMI = {:6f} ARI = {:6f}".format(matrix[0], matrix[1], matrix[2]))

    return loss_p, loss_c


def test(model_te, loader_te, device_te):
    model_te.eval()

    label_tru, label_pre = [], []
    with torch.no_grad():
        for step, (x, y, _) in enumerate(tqdm(loader_te)):

            c = model_te.predict(x.to(device_te))

            ##################
            label_tru.append(y)
            label_pre.append(torch.argmax(c, dim=1))
            ##################

        label_tru = to_numpy(torch.cat(label_tru))
        label_pre = to_numpy(torch.cat(label_pre))
        if args.dataset == 'cifar20':
            label_tru = get_super_class(label_tru)

        label_pre = best_map(label_tru, label_pre).astype(int)
        matrix = evaluate_matrix_2(label_tru, label_pre)
        print("| Test Pre ACC = {:6f} NMI = {:6f} ARI = {:6f}".format(matrix[0], matrix[1], matrix[2]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--alpha', type=float, default=0.1, help='id for recording multiple runs')
    args = get_config("config/config_dtd.yaml", parser)

    # setting
    setup_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ########################################################
    # dataset
    print('==> load dataset..')
    data_transform = Second_stage_Transforms(args.image_size, args.mean, args.std)
    train_dataset = load_datasets(args.dataset, args.dataset_dir, data_transform)
    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                   num_workers=args.workers, pin_memory=True)
    class_num = args.class_num
    print("| Completed.")
    ########################################################

    ########################################################
    # concepts
    top_k = 20  # [4, 8, 12, 16, 20, 24, 30, 40, 50]
    load_dir = "./concept_file/final_concepts/"
    per_class_concepts = json.load(open(load_dir + args.dataset + "_per_class.json", "r"))
    all_concept, class_na, _ = get_concept2class(per_class_concepts)
    concepts = sorted(list(set(all_concept)))
    args.concept_num = len(concepts)
    ########################################################

    # load first stage model
    print('==> load first stage model..')
    base_encoder = CLIPModel(model_name="ViT-B/32").to(device)
    pre_model = SCP(base_encoder, 512, class_num).to(device)
    checkpoint = load_pre_checkpoint(args, device)

    model_para = checkpoint['net']
    model_dict = pre_model.state_dict()
    state_dict = {k: v for k, v in model_para.items() if k in model_dict.keys()}
    model_dict.update(state_dict)
    pre_model.load_state_dict(model_dict)
    print("| Completed.")

    # set model
    print('==> Building second stage model..')
    base_encoder = CLIPModel(model_name="ViT-B/32").to(device)
    model = SSCBM(base_encoder, 512, class_num, args.concept_num, top_c=top_k/2, devices=device).to(device)
    for param in model.base_encoder.parameters():
        param.requires_grad = False

    print(model.concept_embedding.shape)
    ############################################
    # initialization
    model.concept_embedding.data = F.normalize(torch.load(args.concept_embedding, map_location=device), dim=1)
    torch.nn.init.normal_(model.cluster_layer.weight, mean=1.0, std=0.1)
    if model.cluster_layer.bias is not None:
        torch.nn.init.constant_(model.cluster_layer.bias, val=0.)
    ############################################
    print(model.concept_embedding.shape)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch_num)
    print("| Completed.")

    for epoch in range(args.epoch_num):

        import time
        start = time.time()

        loss_predict_epoch, loss_concept_epoch\
            = train_second_stage(model, pre_model, train_loader, optimizer, device)
        
        if epoch % 10 == 0:
            test(model, train_loader, device)
            save_model(args, model, optimizer, epoch)
    test(model, train_loader, device)
    save_model(args, model, optimizer, args.epoch_num)
