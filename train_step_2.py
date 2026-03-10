import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import torch.utils.data
import argparse
import torch
import time
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import torchvision
import cgan3
import numpy
import os
import cv2
import torch.nn as nn
import torch.optim as optim
import os
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from  dataset_2 import Mydataset
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import Subset,DataLoader
CUDA_VISIBLE_DEVICES=0
def generate_mask(image_path, threshold=0, mask_path=None):
    image = cv2.imread(image_path)  # 返回的是 BGR 格式的三通道图像
    if image is None:
        raise ValueError("无法加载图像，请检查路径！")
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray_image > threshold).astype(np.uint8) * 255  # 值为 0 或 255
    if mask_path is not None:
        cv2.imwrite(mask_path, mask)
        print(f"掩码图已保存至：{mask_path}")
    return mask
def masked_metrics(image1_path, image2_path, mask=None, mask_path=None):
    img1 = cv2.imread(image1_path)
    img2 = cv2.imread(image2_path)
    im1=img1.copy().astype(np.int32)
    im2 = img2.copy().astype(np.int32)
    img1_valid = img1
    img2_valid = img2
    valid_pixels = img1_valid.size
    if valid_pixels == 0:
        raise ValueError("掩码中没有有效像素。")
    l=np.mean(np.abs(im1-im2))
    mse_value = np.mean((img1_valid - img2_valid) ** 2)
    psnr_value = psnr(img1_valid, img2_valid, data_range=img1_valid.max() - img1_valid.min())
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    ssim_value = ssim(img1_gray, img2_gray, data_range=img1_gray.max() - img1_gray.min())
    return l,mse_value, psnr_value, ssim_value
def collate_fn(batch):
    # 过滤掉 None 值
    batch = [item for item in batch if item is not None]
    if not batch:
        # 如果批次为空，返回 None 或其他默认值
        return None
    # 按常规方式处理批次
    return torch.utils.data.dataloader.default_collate(batch)
def visualize(input,con, target, model, name,loader):
    model.eval()
    with torch.no_grad():
        k=0
        z= model(input)
        visuals = torch.cat([input.cpu(),  z.cpu(),target.cpu()], dim=2)
        torchvision.utils.save_image(visuals, name, nrow=16, pad_value=1)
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
        plt.xlabel('x500 = Iteration')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.savefig(os.path.join(apath, filename))
    plt.close(fig)
    plt.close('all')

def train_plot(save_dir,lzl,lzl2,lza, lzl_list ,lzl2_list ,lza_list ,
               lzl_loss_dir ,lzl2_loss_dir ,
               lza_loss_dir,lzl_pdf,lzl2_pdf,lza_pdf , count,istrain):
    open_type = 'a' if os.path.exists(lzl_loss_dir) else 'w'

    lzl_log_file = open(lzl_loss_dir,open_type)
    lzl2_log_file = open(lzl2_loss_dir, open_type)
    lza_log_file = open(lza_loss_dir, open_type)


    lzl_list.append(lzl)
    lzl2_list.append(lzl2)
    lza_list.append(lza)



    plot_loss(lzl_list, save_dir, count, istrain, lzl_pdf)
    plot_loss(lzl2_list, save_dir, count, istrain, lzl2_pdf)
    plot_loss(lza_list, save_dir, count, istrain, lza_pdf)

    lzl_log_file.write(('%.5f'%lzl) + '\n')
    lzl_log_file.write(('%.5f'%lzl2) + '\n')
    lza_log_file.write(('%.5f' % lza) + '\n')


    lzl_log_file.close()
    lzl2_log_file.close()
    lza_log_file.close()



def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-cc-net', dest='freeze_cc_net', action='store_true', help='dont train the color corrector net')
    parser.add_argument('--freeze-warp-net', dest='freeze_warp_net', action='store_true', help='dont train the warp net')
    parser.add_argument('--test', dest='test', action='store_true', help='only test the network')
    parser.add_argument('--synth-data', dest='synth_data', action='store_true', help='use synthetic data instead of tank data for training')
    parser.add_argument('--epochs', default=10000, type=int, help='number of epochs to train for')
    parser.add_argument('--no-warp-net', dest='warp_net', action='store_false', help='do not include warp net in the model')
    parser.add_argument('--warp-net-downsample', default=3, type=int, help='number of downsampling layers in warp net')
    parser.add_argument('--no-color-net', dest='color_net', action='store_false', help='do not include color net in the model')
    parser.add_argument('--color-net-downsample', default=3, type=int, help='number of downsampling layers in color net')
    parser.add_argument('--no-color-net-skip', dest='color_net_skip', action='store_false', help='dont use u-net skip connections in the color net')
    parser.add_argument('--dim', default=32, type=int, help='initial feature dimension (doubled at each downsampling layer)')
    parser.add_argument('--n-res', default=8, type=int, help='number of residual blocks')
    parser.add_argument('--norm', default='bn', type=str, help='type of normalization layer')
    parser.add_argument('--denormalize', dest='denormalize', action='store_true', help='denormalize output image by input image mean/var')
    parser.add_argument('--weight-X-L1', default=1., type=float, help='weight of L1 reconstruction loss after color corrector net')
    parser.add_argument('--weight-Y-L1', default=0, type=float, help='weight of L1 reconstruction loss after warp net')
    parser.add_argument('--weight-Y-VGG', default=0, type=float, help='weight of perceptual loss after warp net')
    parser.add_argument('--weight-Z-L1', default=1., type=float, help='weight of L1 reconstruction loss after color net')
    parser.add_argument('--weight-Z-VGG', default=0, type=float, help='weight of perceptual loss after color net')
    parser.add_argument('--weight-Z-Adv', default=0.2, type=float, help='weight of adversarial loss after color net')
    parser.add_argument('--weight-Z-TARGET-FORWARD',default=1., type=float,help='forward loss')
    args = parser.parse_args()
    dataset = Mydataset(
        label_root=r'./sync_new_out_label',
        model_out_root=r'.2/sync_new_out_model_out_pro')

    dataloader=torch.utils.data.DataLoader(dataset,batch_size=2,shuffle=True, collate_fn=collate_fn)
    model=cgan3.Model(args)
    print(model)
    if torch.cuda.is_available():
        model.cuda()

    loss_dir=Path(r'./logger_end_to_end')
    lzl_loss_dir = str(loss_dir / 'lzl_loss_list.txt')
    lzl2_loss_dir = str(loss_dir / 'lzl2_loss_list.txt')
    lza_loss_dir = str(loss_dir / 'lza_loss_list.txt')

    lzl_pdf = "train_lzl.pdf"
    lzl2_pdf = "train_lzl2.pdf"
    lza_pdf = "train_lza.pdf"

    lzl_list = []
    lzl2_list = []
    lza_list = []
    train_loss_cnt = 0
    for epoch in tqdm(range(args.epochs)):
        model.train()
        end_time = time.time()
        for i,it in enumerate(dataloader):
            if it is None:
                continue
            (label_rgb, model_out_rgb) = it
            # if i>2:
            #     break
            if label_rgb is None or model_out_rgb is None :
                continue
            if torch.cuda.is_available():
                label_rgb=label_rgb.cuda()
                model_out_rgb=model_out_rgb.cuda()
            input=model_out_rgb
            data_time= time.time() - end_time
            losses = model.optimize_parameters(input, label_rgb)
            batch_time = time.time() - end_time
            print('Epoch: %02d/%02d %04d/%04d time: %.3f %.3f ' % ( epoch, args.epochs,
                                                                      i, len(dataloader), data_time,
                                                                      batch_time) + model.print_losses(losses))

            if i % 500 == 0:
                subset_index = list(range(10))
                subset_Dataset = Subset(dataloader, subset_index)
                testloader = DataLoader(subset_Dataset, batch_size=4, shuffle=True)
                lzl,lzl2,lza,  = losses['Z_L1'].item(), losses['Z_L2'].item(),  losses['Z_Adv'].item()
                train_loss_cnt = train_loss_cnt + 1
                train_plot('./logger2',  lzl,  lzl2, lza,  lzl_list,  lzl2_list,  lza_list,
                            lzl_loss_dir,  lzl2_loss_dir, lza_loss_dir,   lzl_pdf,
                            lzl2_pdf,lza_pdf,  train_loss_cnt, True)
                visualize(input, None, label_rgb, model,
                          os.path.join('./output_end_to_end', f'%{i}_train.jpg'), testloader)
                print("****************************************************************************************************")
                model.train()
        if epoch % 10 == 0:
            torch.save(model.state_dict(), os.path.join('./end_to_end_checkpoint', f'{epoch}_net.pth'))
    print("训练结束")
if __name__ == '__main__':
    train()

