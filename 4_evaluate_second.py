from utils import best_map, evaluate_matrix_2, load_checkpoint, get_concept2class
from utils import get_config, to_numpy, setup_seed, get_super_class
from datasets import load_datasets, Second_stage_Transforms
from modules import SSCBM, CLIPModel

# from torch_clustering import PyTorchKMeans
from utils import compute_nec, multilabel_metrics
from torch.utils import data
from tqdm import tqdm
import argparse
import torch
import os

import matplotlib.pyplot as plt
import numpy as np
import json


from sklearn.manifold import TSNE
# import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def tsne_visual_mean(z_data, labels, pre_labels, epochs, K, draw_pre_label=False):

    labels = labels.tolist()
    pre_labels = pre_labels.tolist()

    classes = [i for i in range(K)]

    X_embedded = TSNE(n_components=2).fit_transform(z_data)

    sns.set_style("whitegrid", {'axes.grid': False})
    palette = sns.color_palette("Paired", K+1)
    palette[-1] = (0, 0, 0)
    data_plot = pd.DataFrame({"x1": X_embedded[:, 0], "x2": X_embedded[:, 1], "labels": labels})
    sns.relplot(x="x1", y="x2", hue="labels", style="labels", palette=palette, data=data_plot, hue_order=classes)
    plt.savefig('./results/pic/' + args.dataset + '_hidden_' + str(epochs) + '.png', dpi=600)
    plt.close()

    if draw_pre_label:
        data_plot = pd.DataFrame({"x1": X_embedded[:, 0], "x2": X_embedded[:, 1], "labels": pre_labels})
        sns.relplot(x="x1", y="x2", hue="labels", style="labels", palette=palette, data=data_plot, hue_order=classes)
        plt.savefig('./results/pic/' + args.dataset + '_hidden_' + str(epochs) + '_pre.png', dpi=600)
        plt.close()


def test(model_te, loader_te, device_te):
    avg_nec = 0
    model_te.eval()
    label_tru, label_pre = [], []

    concept_tru, concept_pre = [], []
    with torch.no_grad():
        loss_recons, loss_vq = 0., 0.
        for step, (x_, y, _) in enumerate(tqdm(loader_te)):

            ######################
            p, c, c_tru = model_te.evaluate(x_.to(device))

            # filter concepts
            topk_indices = torch.topk(c, 10, dim=1, largest=True).indices
            mask = torch.zeros_like(c, device=device_te)
            mask[torch.arange(c.shape[0])[:, None], topk_indices] = 1
            ######################

            ##################
            # concept_pre.append(c)
            concept_pre.append(mask)
            concept_tru.append(c_tru)

            label_tru.append(y)
            label_pre.append(torch.argmax(p, dim=1))
            ##################

        loss_recons /= len(loader_te)
        loss_vq /= len(loader_te)

        label_tru = to_numpy(torch.cat(label_tru))
        label_pre = to_numpy(torch.cat(label_pre))
        if args.dataset == 'cifar20':
            label_tru = get_super_class(label_tru)

        label_pre, label_map = best_map(label_tru, label_pre, is_get_map=True)
        matrix = evaluate_matrix_2(label_tru, label_pre)
        print("| Test Pre ACC = {:6f} NMI = {:6f} ARI = {:6f}".format(matrix[0], matrix[1], matrix[2]))

        concept_pre = torch.cat(concept_pre)
        concept_tru = torch.cat(concept_tru)
        precision, recall, f1 = multilabel_metrics(concept_pre, concept_tru)
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

        return label_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = get_config("config/config_resisc.yaml", parser)

    # setting
    setup_seed(args.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ########################################################
    # dataset
    print('==> load dataset..')
    data_transform = Second_stage_Transforms(args.image_size, args.mean, args.std)
    train_dataset = load_datasets(args.dataset, args.dataset_dir, data_transform)
    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
                                   num_workers=args.workers, pin_memory=True)
    class_num = args.class_num
    print("| Completed.")
    ########################################################

    ########################################################
    # concepts
    load_dir = "./concept_file/final_concepts/"
    per_class_concepts = json.load(open(load_dir + args.dataset + "_per_class.json", "r"))
    all_concept, class_na, _ = get_concept2class(per_class_concepts)
    concepts = sorted(list(set(all_concept)))
    args.concept_num = len(concepts)
    ########################################################

    # set model
    print('==> Building model..')
    base_encoder = CLIPModel(model_name="ViT-B/32").to(device)
    model = SSCBM(base_encoder, 512, class_num, args.concept_num, top_c=10, devices=device).to(device)
    print("| Completed.")

    # reload
    reload_epoch = 50
    print('==> Reload Model..')
    checkpoint = load_checkpoint(args, reload_epoch, device)

    model_para = checkpoint['net']
    model_dict = model.state_dict()
    state_dict = {k: v for k, v in model_para.items() if k in model_dict.keys()}
    model_dict.update(state_dict)
    model.load_state_dict(model_dict)

    map_label = test(model, train_loader, device)

    import random
    import torchvision
    from utils import bar
    
    model.eval()
    # random.seed(33)
    random.seed(42)
    to_display = random.sample([i for i in range(len(train_dataset))], k=8)
    with torch.no_grad():
        for i in to_display:
            image, label, _ = train_dataset[i]
            # print(label)
            if args.dataset == 'cifar20':
                label = get_super_class(torch.tensor([label]))
    
            #########################################
            # 反归一化生成器
            MEAN = [-mean / std for mean, std in zip(args.mean, args.std)]
            STD = [1 / std for std in args.std]
            denormalizer = torchvision.transforms.Normalize(mean=MEAN, std=STD)
            # 反归一化得到原图
            image = denormalizer(image)
            plt.imshow(np.transpose(image.numpy(), (1, 2, 0)))
            plt.show()
            #########################################
    
            x = image.unsqueeze(0).to(device)
            outputs, concept_act = model.get_concepts(x)
            top_logit_vals, top_classes = torch.topk(outputs[0], dim=0, k=2)
    
            ######################
            # map true label
            top_classes_new = map_label[:, 1][top_classes.cpu()]
            ######################
    
            conf = torch.nn.functional.softmax(outputs[0], dim=0)
            print("Image:{} Gt:{}, 1st Pred:{}, {:.3f}, 2nd Pred:{}, {:.3f}".format(i, class_na[int(label)],
                                                                                    class_na[top_classes_new[0]],
                                                                                    top_logit_vals[0],
                                                                                    class_na[top_classes_new[1]],
                                                                                    top_logit_vals[1]))
    
            contributions = concept_act[0] * model.cluster_layer.weight[top_classes[0], :]
            feature_names = [("NOT " if concept_act[0][i] < 0 else "") + concepts[i] for i in range(len(concepts))]
    
            values = contributions.cpu().numpy()
            max_display = min(int(sum(abs(values) > 0.005)) + 1, 8)
            # print(max_display)
            if model.cluster_layer.bias:
                title = "Pred:{} - Conf: {:.3f} - Logit:{:.2f} - Bias:{:.2f}".format(class_na[top_classes_new[0]],
                                                                                     conf[top_classes[0]],
                                                                                     top_logit_vals[0],
                                                                                     model.cluster_layer.bias[top_classes[0]])
            else:
                title = "Pred:{} - Conf: {:.3f} - Logit:{:.2f}".format(class_na[top_classes_new[0]], conf[top_classes[0]],
                                                                       top_logit_vals[0])
    
                bar(values, feature_names, max_display=max_display, title=title, fontsize=10)
