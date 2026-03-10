
import torch.utils.data

import argparse

import torchvision

from PIL import Image

import collections.abc
import torch

import numpy as np
import cgan3

from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error as msee
import cv2

import torchvision.transforms as transforms
def _is_numpy_image(img):
    return isinstance(img, np.ndarray) and (img.ndim in {2, 3})
class EnhancedCompose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        for t in self.transforms:
            if isinstance(t, collections.abc.Sequence):
                assert isinstance(img, collections.abc.Sequence) and len(img) == len(t), "size of image group and transform group does not fit"
                tmp_ = []
                for i, im_ in enumerate(img):
                    if callable(t[i]):
                        tmp_.append(t[i](im_))
                    else:
                        tmp_.append(im_)
                img = tmp_
            elif callable(t):
                img = t(img)
            elif t is None:
                continue
            else:
                raise Exception('unexpected type')
        return img
class ArrayToTensorNumpy(object):
    """Converts a list of numpy.ndarray (H x W x C) to torch.FloatTensor of shape (C x H x W) """

    def __call__(self, images):
        tensors = []
        for im in images:
            # check non-existent file
            if _is_numpy_image(im) is False:
                tensors.append(im)
                continue
            # put it from HWC to CHW format
            im = im.transpose((2, 0, 1))
            # handle numpy array
            tensors.append(torch.from_numpy(im))
        return tensors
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
def _as_floats(image0, image1):
    """
    Promote im1, im2 to nearest appropriate floating point precision.
    """
    float_type = np.result_type(image0.dtype, image1.dtype, np.float32)
    image0 = np.asarray(image0, dtype=float_type)
    image1 = np.asarray(image1, dtype=float_type)
    return image0, image1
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
    # image0, image1 = _as_floats(img1, img2)
    # l=np.mean(np.absolute((image0 - image1)), dtype=np.float64)
    l=np.sqrt(msee(img1_valid,img2_valid))
    mse_value = msee(img1_valid,img2_valid)
    psnr_value = psnr(img1_valid, img2_valid, data_range=img1_valid.max() - img1_valid.min())
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    ssim_value = ssim(img1_gray, img2_gray, data_range=img1_gray.max() - img1_gray.min())
    return l,mse_value, psnr_value, ssim_value
class Transformer(object):
    def __init__(self):
        self.test_transform = EnhancedCompose([
            ArrayToTensorNumpy(),
            [transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), transforms.Normalize(mean=[0], std=[1])]
        ])
        self.label_transform=EnhancedCompose([
            ArrayToTensorNumpy()
        ])

    def __call__(self, images, train=True):
        if train:
            return self.test_transform(images)
        else:
            return self.label_transform(images)
parser = argparse.ArgumentParser()
parser.add_argument('--freeze-cc-net', dest='freeze_cc_net', action='store_true', help='dont train the color corrector net')
parser.add_argument('--freeze-warp-net', dest='freeze_warp_net', action='store_true', help='dont train the warp net')
parser.add_argument('--test', dest='test', action='store_true', help='only test the network')
parser.add_argument('--synth-data', dest='synth_data', action='store_true', help='use synthetic data instead of tank data for training')
parser.add_argument('--epochs', default=35, type=int, help='number of epochs to train for')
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
# dataset=Mydataset(label_root=r'../LapDepth-release-master (2)/datasets/NYU_Ddepth_V2/sync_output_output_label',
#                   model_out_root=r'../LapDepth-release-master (2)/datasets/NYU_Ddepth_V2/sync_output_modelout_pro')
# valdataset=Mydataset(label_root=r'../LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_output_output_label',
#                      model_out_root=r'../LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_output_model_output_output_pro')

#模型输出结果
# model=cgan3.Model(args)
# # model.cuda()
# model.load_state_dict(torch.load(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/CGAN/end_to_end_checkpoint/50_net_false.pth'))
# model.eval()
# # img_path = r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out_modelout_pro'
# base_folder = Path(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out')
# # 结果
# base_output_folder = Path(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_end_to_end_out')
# os.makedirs(base_output_folder,exist_ok=True)
# # 遍历文件夹中的所有RGB图像
# for input_folder in tqdm(os.listdir(base_folder)):
#     output_folder = os.path.join(base_output_folder,input_folder)
#     os.makedirs(output_folder,exist_ok=True)
#     input_folder = os.path.join(base_folder,input_folder)
#     input_folder = Path(input_folder)
#     for rgb_path in input_folder.glob("rgb_dense_*.png"):
#         # 提取编号
#         image_number = rgb_path.stem.split("_")[-1].split(".")[0]
#         img = Image.open(str(rgb_path))
#         img = np.asarray(img, dtype=np.float32) / 255.0
#         transformer = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#         ])
#         img = transformer(img)
#         # if torch.cuda.is_available():
#         #     img = img.cuda()
#         img = img.unsqueeze(0)
#         model.eval()
#         z = model(img)
#         out_img_path=os.path.join(output_folder,f"rgb_dense_{image_number}.png")
#         torchvision.utils.save_image(z.cpu(), out_img_path)

# for imgi in os.listdir(img_path):
#         if 'depth' in imgi:
#             continue
#         name=imgi[:-4]
#         imgi=os.path.join(img_path,imgi)
#         img = Image.open(imgi)
#         img = np.asarray(img, dtype=np.float32) / 255.0
#         transformer = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#         ])
#         img = transformer(img)
#         if torch.cuda.is_available():
#             img = img.cuda()
#         img = img.unsqueeze(0)
#         model.eval()
#         # for i, (label_rgb, model_out_rgb, model_out_depth) in enumerate(loader):
#         z = model(img)
#     # torchvision.utils.save_image(x.cpu(), './out.png')
#         torchvision.utils.save_image(z.cpu(), r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out_modelout_pro/office_final/'+name+'_final.png')




#已有结果进行比较
# total_l_loss = 0.0
# total_mse_loss = 0.0
# total_psnr_loss = 0.0
# toatal_ssim_loss = 0.0
#
# total_l_loss2 = 0.0
# total_mse_loss2 = 0.0
# total_psnr_loss2 = 0.0
# toatal_ssim_loss2 = 0.0
#
# total_l_loss3 = 0.0
# total_mse_loss3 = 0.0
# total_psnr_loss3 = 0.0
# toatal_ssim_loss3 = 0.0
# end_time = time.time()
# cnt=0
# model_final_path=r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_end_to_end_out'
# model_path=r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out_modelout_pro'
# with torch.no_grad():
#     # torchvision.utils.save_image(x.cpu(), './outputx.png', nrow=16, pad_value=1)
#     # torchvision.utils.save_image(z.cpu(), './outputz.png', nrow=16, pad_value=1)
#     base_folder = Path(
#         r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out_compare_result')
#     for path in os.listdir(base_folder):
#         input_folder = os.path.join(base_folder, path)
#         input_folder = Path(input_folder)
#         img1_folder = os.path.join(model_final_path,path)
#         img2_folder=os.path.join(model_path,path)
#         for rgb_path in input_folder.glob("rgb_dense_*.png"):
#             image_path = rgb_path.stem.split("_")[2].split(".")[0]
#             img_path = os.path.join(input_folder, rgb_path)
#             img1_path=os.path.join(img1_folder,f"rgb_dense_{image_path}.png")
#             img2_path=os.path.join(img2_folder,f"rgb_dense{image_path}.png")
#             label_path = os.path.join(
#                 r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out_label',
#                 path)
#             label_path = os.path.join(label_path, f"rgb_dense_{image_path}.png")
#             label = cv2.imread(label_path)
#             if label is None:
#                 continue
#
#             l1, mse, psnr_val, ssim_val = masked_metrics(label_path, img1_path )
#             # print(l1, mse, psnr_val, ssim_val)
#             l2, mse2, psnr_val2, ssim_val2 = masked_metrics(label_path, img_path )
#             # print(l2, mse2, psnr_val2, ssim_val2)
#             l3, mse3, psnr_val3, ssim_val3 = masked_metrics(label_path, img2_path)
#             total_l_loss2 += l1
#             total_mse_loss2 += mse
#             total_psnr_loss2 += psnr_val
#             toatal_ssim_loss2 += ssim_val
#             total_l_loss += l2
#             total_mse_loss += mse2
#             total_psnr_loss += psnr_val2
#             toatal_ssim_loss += ssim_val2
#             total_l_loss3 += l3
#             total_mse_loss3 += mse3
#             total_psnr_loss3 += psnr_val3
#             toatal_ssim_loss3 += ssim_val3
#             cnt += 1
#             print(img_path)
#     print(total_l_loss/cnt ,total_mse_loss/cnt ,total_psnr_loss/cnt ,toatal_ssim_loss/cnt)
#     print(total_l_loss2 / cnt, total_mse_loss2 / cnt, total_psnr_loss2 / cnt, toatal_ssim_loss2 / cnt)
#     print(total_l_loss3 / cnt, total_mse_loss3 / cnt, total_psnr_loss3 / cnt, toatal_ssim_loss3 / cnt)
#     print(cnt)

#模糊场景的不蒸馏训练的比较结果
# model=cgan3.Model(args)
# model.cuda()
# model.load_state_dict(torch.load(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/CGAN/model_state_dense2/best_test_0.6584407552083333.pth'))
# model.eval()
# model_dis=cgan3.Model(args)
# model_dis.cuda()
# model_dis.load_state_dict(torch.load(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/CGAN/dis_checkpoint/best_test_0.05851996527777778.pth'))
# model_dis.eval()
# total_l_loss = 0.0
# total_mse_loss = 0.0
# total_psnr_loss = 0.0
# toatal_ssim_loss = 0.0
#
# total_l_loss2 = 0.0
# total_mse_loss2 = 0.0
# total_psnr_loss2 = 0.0
# toatal_ssim_loss2 = 0.0
#
# total_l_loss3 = 0.0
# total_mse_loss3 = 0.0
# total_psnr_loss3 = 0.0
# toatal_ssim_loss3 = 0.0
# end_time = time.time()
# cnt=0
# #边预测边比较
# with torch.no_grad():
#     # torchvision.utils.save_image(x.cpu(), './outputx.png', nrow=16, pad_value=1)
#     # torchvision.utils.save_image(z.cpu(), './outputz.png', nrow=16, pad_value=1)
#     base_folder = Path(
#         r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master/datasets/NYU_Depth_V2/official_splits/test_noise_out_model_out_pro')
#     for path in os.listdir(base_folder):
#         input_folder = os.path.join(base_folder, path)
#         input_folder = Path(input_folder)
#         for rgb_path in input_folder.glob("rgb_dense*.png"):
#             image_path = rgb_path.stem.split("_")[-1].split(".")[0][5:]
#             img_path = os.path.join(input_folder, rgb_path)
#             label_path = os.path.join(
#                 r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master/datasets/NYU_Depth_V2/official_splits/test_noise_label',
#                 path)
#             label_path = os.path.join(label_path, f"rgb_{image_path}.png")
#             img = Image.open(img_path)
#             if img is None:
#                 continue
#             try:
#                 img = np.asarray(img, dtype=np.float32) / 255.0
#             except:
#                 continue
#             transformer = transforms.Compose([
#                 transforms.ToTensor(),
#                 transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#             ])
#
#             img = transformer(img)
#             if torch.cuda.is_available():
#                 img = img.cuda()
#             img = img.unsqueeze(0)
#             model.eval()
#             model_dis.eval()
#             # for i, (label_rgb, model_out_rgb, model_out_depth) in enumerate(loader):
#             z1 = model(img)
#             z2 = model_dis(img)
#             # torchvision.utils.save_image(x.cpu(), './out.png')
#             torchvision.utils.save_image(z1.cpu(), './out9.png')
#             torchvision.utils.save_image(z2.cpu(), './out8.png')
#             # torchvision.utils.save_image(y.cpu(), './out3.png')
#             image1_path = label_path  # 有黑边的彩色图像
#             label = cv2.imread(label_path)
#             if label is None:
#                 continue
#             # image2_path = r'./out.png'  # 另一幅彩色图像
#             image3_path = img_path
#             image4_path = r"./out9.png"
#             image5_path = r"./out8.png"
#             # image5_path = r"./out3.png"
#             l1, mse, psnr_val, ssim_val = masked_metrics(image1_path, image3_path)
#             # print(l1, mse, psnr_val, ssim_val)
#             l2, mse2, psnr_val2, ssim_val2 = masked_metrics(image1_path, image4_path)
#             # print(l2, mse2, psnr_val2, ssim_val2)
#             l3, mse3, psnr_val3, ssim_val3 = masked_metrics(image1_path, image5_path)
#             total_l_loss += l1
#             total_mse_loss += mse
#             total_psnr_loss += psnr_val
#             toatal_ssim_loss += ssim_val
#             total_l_loss2 += l2
#             total_mse_loss2 += mse2
#             total_psnr_loss2 += psnr_val2
#             toatal_ssim_loss2 += ssim_val2
#             total_l_loss3 += l3
#             total_mse_loss3 += mse3
#             total_psnr_loss3 += psnr_val3
#             toatal_ssim_loss3 += ssim_val3
#             cnt += 1
#             # print(l3, mse3, psnr_val3, ssim_val3)
#             # l4, mse4, psnr_val4, ssim_val4 = masked_metrics(image1_path, image5_path)
#             # print(l4, mse4, psnr_val4, ssim_val4)
#             # if  l3 < l2  or mse3 < mse2  or psnr_val3 > psnr_val2 or ssim_val3 > ssim_val2 :
#             #     if psnr_val3>psnr_val2 or l3<l2 or mse3<mse2 or ssim_val3>ssim_val2:
#             #         total_l_loss2 += l3
#             #         total_mse_loss2 += mse3
#             #         total_psnr_loss2 += psnr_val3
#             #         toatal_ssim_loss2 += ssim_val3
#             #         total_l_loss += l2
#             #         total_mse_loss += mse2
#             #         total_psnr_loss += psnr_val2
#             #         toatal_ssim_loss += ssim_val2
#             #         cnt += 1
#             print(img_path)
#     print(total_l_loss/cnt ,total_mse_loss/cnt ,total_psnr_loss/cnt ,toatal_ssim_loss/cnt)
#     print(total_l_loss2 / cnt, total_mse_loss2 / cnt, total_psnr_loss2 / cnt, toatal_ssim_loss2 / cnt)
#     print(total_l_loss3 / cnt, total_mse_loss3 / cnt, total_psnr_loss3 / cnt, toatal_ssim_loss3 / cnt)
#     print(cnt)

model=cgan3.Model(args)
model.cuda()
model.load_state_dict(torch.load(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/CGAN/model_state_dense2/best_test_0.6584407552083333.pth'))
model.eval()
img_path=r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master/datasets/NYU_Depth_V2/official_splits/test_noise_out_model_out_pro/bedroom/rgb_dense00171.png'
img = Image.open(img_path)
img = np.asarray(img, dtype=np.float32) / 255.0

transformer = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
img = transformer(img)
if torch.cuda.is_available():
    img = img.cuda()
img = img.unsqueeze(0)
model.eval()
z = model(img)
torchvision.utils.save_image(z.cpu(), './outputz2.png', nrow=16, pad_value=1)