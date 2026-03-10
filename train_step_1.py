from tqdm import tqdm
import numpy as np
import torch
from pathlib import Path
import torch.utils.data.distributed
import torch.utils.data
from dataset_1 import Mydataset
import os
from resunet import UnetResnet34
import matplotlib.pyplot as plt

def plot_loss(data, apath, epoch, train, filename):
    axis = np.linspace(1, epoch, epoch)
    label = 'Total Loss'
    fig = plt.figure()
    plt.title(label)
    plt.plot(axis, np.array(data), label=label)
    plt.legend()
    if train is False:
        plt.xlabel('Epochs')
    else:
        plt.xlabel('x100 = Iteration')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig(os.path.join(apath, filename))
    plt.close(fig)
    plt.close('all')


def train_plot(save_dir,tot_loss, rmse, loss_list, rmse_list, tot_loss_dir,rmse_dir,loss_pdf, rmse_pdf, count,istrain):
    open_type = 'a'
    loss_log_file = open(tot_loss_dir, open_type)
    rmse_log_file = open(rmse_dir,open_type)
    loss_list.append(tot_loss)
    rmse_list.append(rmse)
    plot_loss(loss_list, save_dir, count, istrain, loss_pdf)
    plot_loss(rmse_list, save_dir, count, istrain, rmse_pdf)
    loss_log_file.write(('%.5f'%tot_loss) + '\n')
    rmse_log_file.write(('%.5f'%rmse) + '\n')
    loss_log_file.close()
    rmse_log_file.close()

def scale_invariant_loss(valid_out, valid_gt):
    logdiff = torch.log(valid_out) - torch.log(valid_gt)
    scale_inv_loss = torch.sqrt((logdiff ** 2).mean() - 0.85*(logdiff.mean() ** 2))*10.0
    return scale_inv_loss

def make_mask(depths):
    # masking valied area
    valid_mask = depths > 0.001
    final_mask = valid_mask
    return valid_mask, final_mask

def train_netmodel( model,optimizer, dataset_loader):
    model_num = 0
    save_dir = './' + '_epoch_dense' + str(35)
    print("Training for %d epochs..." % (35))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)


    train_loss_dir = Path(r'./logger_dense')
    train_loss_dir_rmse = str(train_loss_dir / 'train_rmse_list.txt')
    train_loss_dir = str(train_loss_dir / 'train_loss_list.txt')
    loss_pdf = "train_loss.pdf"
    rmse_pdf = "train_rmse.pdf"

    train_loss_list = []
    train_rmse_list = []

    train_loss_cnt = 0
    n_iter = 0
    iter_per_epoch = len(dataset_loader)
    total_iter = 35 * iter_per_epoch

    ################ train mode ####################
    model.train()
    ################################################
    for epoch in tqdm(range(35)):
        # dataset_loader.sampler.set_epoch(epoch)
        for i, (rgb_data, gt_data) in enumerate(dataset_loader):
            if ((rgb_data is None) or (gt_data is None)):
                continue
            # get the inputs
            inputs = rgb_data
            depths = gt_data
            inputs = inputs.cuda(0)
            depths = depths.cuda(0)
            outputs = model(inputs)
            valid_mask, final_mask = make_mask(depths)
            valid_out = outputs[valid_mask]
            valid_gt_sparse = depths[valid_mask]
            ###################################### scale invariant loss #####################################
            scale_inv_loss = scale_invariant_loss(valid_out, valid_gt_sparse)

            ###################################### gradient loss ############################################

            gradient_loss = torch.tensor(0.).cuda(0)

            loss = scale_inv_loss + gradient_loss

            # zero the parameter gradients and backward & optimize
            optimizer.zero_grad()
            loss.backward()

            # if n_iter == total_iter:
            #     current_lr = end_lr
            # else:
            #     current_lr = (base_lr - end_lr) * (1 - n_iter / total_iter) ** 0.5 + end_lr
            #     n_iter += 1
            #
            # optimizer.param_groups[0]['lr'] = current_lr
            # optimizer.param_groups[1]['lr'] = current_lr

            optimizer.step()

            if ((i + 1) % (iter_per_epoch // 2) == 0):
                torch.save(model.state_dict(), save_dir + '/epoch_%02d_loss_%.4f_1.pkl' % (model_num + 1, loss))
            if ((i + 1) % 100 == 0):
                n_iter=n_iter+100
                print("epoch: %d,  %d/%d" % (epoch + 1, i + 1, 35))
                print("[%6d/%6d]  total: %.5f, gradient: %.5f, scale_inv: %.5f" % (
                n_iter, total_iter, loss.item(), gradient_loss.item(), scale_inv_loss.item()))
                total_loss = loss.item()
                rmse_loss = (torch.sqrt(torch.pow(valid_out.detach() - valid_gt_sparse, 2))).mean()
                rmse_loss = rmse_loss.item()
                train_loss_cnt = train_loss_cnt + 1
                train_plot('./logger_dense', total_loss, rmse_loss, train_loss_list, train_rmse_list, train_loss_dir,
                           train_loss_dir_rmse, loss_pdf, rmse_pdf, train_loss_cnt, True)


                    # if (args.rank == 0)\
        #         :
        #     print("=> learning decay... current lr: %.6f"%(current_lr))
        #     torch.save(model.state_dict(), save_dir+'/epoch_%02d_loss_%.4f_2.pkl' %(model_num+1,loss))
        model_num = model_num + 1


def collate_fn(batch):
    # 过滤掉 None 值
    batch = [item for item in batch if item is not None]
    if not batch:
        # 如果批次为空，返回 None 或其他默认值
        return None
    # 按常规方式处理批次
    return torch.utils.data.dataloader.default_collate(batch)


def main_worker():
    print("==> Single GPU Training")


    ##############################    Data loading part    ################################
    train_set = Mydataset(model_out_root=r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Ddepth_V2/sync_new_out_dense')

    print("=> Dataset: ", 'sync')
    print('=> train samples_num: {}  '.format(len(train_set)))
    train_sampler = None
    train_loader = torch.utils.data.DataLoader(train_set,batch_size=8,shuffle=False,collate_fn=collate_fn)
    print("=> creating model")
    Model= UnetResnet34()

    Model = Model.cuda(0)
    print("=> Model Initialized on GPU: {} - Single GPU training".format(0))
    optimizer = torch.optim.AdamW(Model.parameters(),lr=1e-4)
    print("training start!")
    train_netmodel(Model, optimizer, train_loader)
    print("training is finished")
if __name__ == '__main__':
    main_worker()




