import os
import torch


def save_model(args, model, optimizer, current_epoch):
    if not os.path.isdir(args.model_save_dir):
        os.makedirs(args.model_save_dir)
    out = os.path.join(args.model_save_dir, "checkpoint_{}.tar".format(current_epoch))
    state = {'net': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': current_epoch}
    torch.save(state, out)


def load_checkpoint(args, load_epoch, device):
    model_fp = os.path.join(args.model_save_dir, "checkpoint_{}.tar".format(load_epoch))
    checkpoint = torch.load(model_fp, map_location=device)
    return checkpoint


def load_pre_checkpoint(args, device):
    model_fp = os.path.join(args.pre_save_dir, "checkpoint_pre.tar")
    checkpoint = torch.load(model_fp, map_location=device)
    return checkpoint
