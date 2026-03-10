import numpy as np
import cv2
from rectify.refraction import RDC
import torch
import numpy as np
import glob
from resunet import UnetResnet34
import torch.backends.cudnn as cudnn
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
import sys
# sys.path.remove('/opt/ros/kinetic/lib/python2.7/dist-packages')
from resunet import UnetResnet34
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import cv2
import argparse
import os
from pathlib import Path
import imageio
import cv2
import numpy as np
from rectify.refraction import RDC
from pathlib import Path
from tqdm import *
import os
from rectify.utils import Vector, project_points, icvGetRectangle, comp_project_map
import cv2
import numpy as np
from rectify.refraction import RDC
from pathlib import Path
from tqdm import *
from resunet import UnetResnet34
import os
def compute_new_camera_mat(camera_mat, dist_coeff, dist, depth,image_size, new_image_size=None, alpha=-1):
    A = camera_mat
    Dk = dist_coeff

    new_image_size = new_image_size if new_image_size[0] * new_image_size[1] > 0 else image_size
    height, width = image_size[1], image_size[0]
    new_height, new_width = new_image_size[1], new_image_size[0]
    nx, ny = width, height
    ratio_x = new_width / nx
    ratio_y = new_height / ny
    ratio = (ratio_y + ratio_x) / 2
    fc_new = (camera_mat[0, 0] + camera_mat[1, 1]) * 0.5 * ratio

    cc_new = np.zeros((2, 1))
    pts = np.zeros((2, 4))
    for i in range(4):
        j = 0 if i < 2 else 1
        pts[0, i] = nx * (i % 2)
        pts[1, i] = ny * j

    K_temp = np.diag([fc_new, fc_new, 1])
    pts = RDC.undistort_points(pts, A, Dk, np.eye(3), dist, depth)
    pts3 = Vector.convert2homo(pts)
    pts3 = project_points(pts3, np.eye(3), np.zeros(3), K_temp, 0)

    avg = np.mean(pts3, axis=1)
    cc_new[0, 0] = nx / 2 - avg[0]
    cc_new[1, 0] = ny / 2 - avg[1]

    K = np.diag([fc_new, fc_new, 1.0])
    K[0:2, 2] = cc_new[:, 0]

    cx1_0, cy1_0 = cc_new[0, 0], cc_new[1, 0]
    cx1, cy1 = new_width * cx1_0 / width, new_height * cy1_0 / height
    s = 1.

    alpha = min(1, alpha)
    if alpha >= 0:
        def comp_scale_factor(img_size, cc, roi, new_img_size, new_cc):
            height, width = img_size[1], img_size[0]
            new_height, new_width = new_img_size[1], new_img_size[0]
            roi_x, roi_y, roi_width, roi_height = roi[0], roi[1], roi[2], roi[3]
            cc_x, cc_y = cc[0], cc[1]
            new_cc_x, new_cc_y = new_cc[0], new_cc[1]
            scale_factor = max(new_cc_x / (cc_x - roi_x),
                               new_cc_y / (cc_y - roi_y),
                               (new_width - new_cc_x) / (roi_x + roi_width - cc_x),
                               (new_height - new_cc_y) / (roi_y + roi_height - cc_y))
            return scale_factor

        inner1, outer1 = icvGetRectangle(image_size, camera_mat, dist_coeff, K, dist, depth, np.eye(3))
        s0 = comp_scale_factor(image_size, [cx1_0, cy1_0], inner1, new_image_size, [cx1, cy1])
        s1 = comp_scale_factor(image_size, [cx1_0, cy1_0], outer1, new_image_size, [cx1, cy1])
        s = alpha * s1 + (1 - alpha) * s0


    fc_new = fc_new * s

    K_new = np.diag([fc_new, fc_new, 1.0])
    K_new[0:2, 2] = np.array([cx1, cy1])
    print(K_new)
    return K_new

def rectify_map(image, camera_mat, dist_coeff, dist, depth,image_size, new_image_size=None, alpha=-1):
    new_cameta_mat = compute_new_camera_mat(camera_mat, dist_coeff, dist, depth,image_size, new_image_size, alpha)

    height, width = new_image_size[1], new_image_size[0]
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    pts = np.zeros([height, width, 2])
    pts[:, :, 0], pts[:, :, 1] = x, y

    map_L = RDC.comp_backward_map(pts, np.eye(3), dist_coeff, new_cameta_mat, dist, depth)
    map1, map2 = comp_project_map(map_L[:, :, 0], map_L[:, :, 1], np.eye(3), camera_mat)
    map_L[:, :, 0], map_L[:, :, 1] = map1, map2

    img_LR = cv2.remap(image, map_L[:, :, 0], map_L[:, :, 1], cv2.INTER_LINEAR)
    return img_LR,new_cameta_mat
# K_L = np.array([
#     [848.5371, 0., 661.0419],
#     [0., 847.8166, 521.3317],
#     [0., 0., 1.]
# ])848.537120914115121 0.000000000000000 661.041897335291765 0.000000000000000 847.816631947912924 521.331738244489998 0.000000000000000 0.000000000000000 1.000000000000000
K_L = np.array([
    [827.963288871318809, 0.000000000000000, 684.577639555225915],
    [0.000000000000000, 828.380907165766303, 528.154185247030114],
    [0., 0., 1.]
])
# K_L = np.array([
#     [8.3179860996211232e+02, 0., 6.8277176161587442e+02],
#     [0., 8.3159053169390700e+02 ,4.9880425594393336e+02],
#     [0., 0., 1.]
# ])#右相机参数
# 左相机镜头畸变参数

D_L = np.array([
        [-0.005227087210561 ,0.027248387119920 ,0.000000000000000 ,0.000000000000000 ,0.000000000000000 ]
])
# D_L = np.array([
#     [-1.0588356656062999e-02, 3.2556644015395000e-02 ,-7.7137365972500000e-04 ,1.6766452035750000e-03 ,0.]
# ])
# 左相机光心到交界面的距离
dist_L =  3.6884000490397892
mu_a = 1.0
# 水折射率
mu_w = 1.333
# 矫正前的图像大小
image_size = [1280, 960]
# 矫正后的图像大小（可改变）
new_image_size = [448, 320]
# new_image_size = [1280, 960]
print('=> loading model..')
Model = UnetResnet34()
# if args.cuda and torch.cuda.is_available():
if torch.cuda.is_available():
    print('CUDA MODEL')
    Model = Model.cuda()
Model.load_state_dict(torch.load(r'/mnt/d8275130-7525-41d7-a7af-9286c7a0f830/GAN/_epoch_dense35/epoch_28_loss_0.1148_1.pkl',map_location='cuda:0'))
Model.eval()
# rgb_path=r'/mnt/d8275130-7525-41d7-a7af-9286c7a0f830/GAN/w_dataset_split'
# with open('w_right.txt','a') as f:
#     for img_path in os.listdir(rgb_path):
#         name=img_path[:-4]
#         if 'left' in name:
#             continue
#         f.write(name)
#         f.write('\n')
#         img_path=os.path.join(rgb_path,img_path)
#         img=Image.open(str(img_path))
#         img1=cv2.imread(str(img_path))
#         img = np.asarray(img, dtype=np.float32) / 255.0
#         if img.ndim == 2:
#             img = np.expand_dims(img, 2)
#             img = np.repeat(img, 3, 2)
#         img = img.transpose((2, 0, 1))
#         img = torch.from_numpy(img).float()
#         normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#         img = normalize(img)
#         if torch.cuda.is_available():
#             img = img.cuda()
#         _, org_h, org_w = img.shape
#         # new height and width setting which can be divided by 16
#         img = img.unsqueeze(0)
#         out = Model(img)
#         out = out[0, 0]
#         out = out * 500.0
#         out = out.cpu().detach().numpy().astype(np.uint16)
#         output_img_path = os.path.join(r'../w_dataset_out',name+".png")
#         result_filename = os.path.join(r'../w_dataset_out', name+"_depth.png")
#         cv2.imwrite(str(result_filename), out)
#         cv2.imwrite(str(output_img_path), img1)
#         img = cv2.imread(str(output_img_path))
#         depth = cv2.imread(str(result_filename), cv2.IMREAD_UNCHANGED)
#         depth_signal = cv2.imread(str(result_filename), cv2.IMREAD_UNCHANGED)
#         # 获取图像尺寸
#         h, w = img.shape[:2]
#         # 计算映射坐标
#         height, width = img.shape[0], img.shape[1]
#         x, y = np.meshgrid(np.arange(width), np.arange(height))
#         pts = np.zeros([height, width, 2])
#         pts[:, :, 0], pts[:, :, 1] = x, y
#         # 计算校正后的映射
#         dst,can = rectify_map(img,K_L, D_L, dist_L,depth, image_size,new_image_size, alpha=1)
#         f.write(str(can))
#         f.write('\n')
#         dst_depth,can = rectify_map(depth_signal,K_L, D_L, dist_L,depth, image_size,new_image_size, alpha=1)
#
#         output_img_path = os.path.join(r'../w_dataset_out',name+"_out.png")
#         output_depth_path = os.path.join(r'../w_dataset_out', name+"_depth_out.png")
#         cv2.imwrite(str(output_img_path), dst)
#         cv2.imwrite(str(output_depth_path), dst_depth)
# f.close()
# # 图像保存路径
# img_L_path = r'../test_images/imageL2.jpg'
#
# depth=cv2.imread('../sync_depth_00000.png',cv2.IMREAD_UNCHANGED)
# left_img = cv2.imread('../rgb_00000.png')
# # res = rectify_map(left_img,K_L, D_L, dist_L,depth, image_size,new_image_size, alpha=0)
# res1 = rectify_map(left_img,K_L, D_L, dist_L,depth, image_size,new_image_size, alpha=1)
# # imgs = np.hstack([res,res1])
# # cv2.imwrite
# # cv2.imshow("mat", cv2.resize(imgs, None, None, 0.5, 0.5))
# cv2.imshow("mat", res1)
# cv2.imwrite('mmm.png',res1)
# cv2.waitKey(0)
# 输入文件夹路径
base_folder = Path(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out')
# 输出文件夹路径
base_output_folder = Path(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out_modelout')
os.makedirs(base_output_folder,exist_ok=True)
pro_folder_dir=Path(r'/mnt/493c6cfb-a493-4e11-8a77-227e48492542/LapDepth-release-master (2)/datasets/NYU_Depth_V2/official_splits/test_new_out_modelout_pro')
os.makedirs(pro_folder_dir,exist_ok=True)
# 遍历文件夹中的所有RGB图像
for input_folder in tqdm(os.listdir(base_folder)):
    output_folder = os.path.join(base_output_folder,input_folder)
    pro_folder = os.path.join(pro_folder_dir,input_folder)
    os.makedirs(pro_folder,exist_ok=True)
    os.makedirs(output_folder,exist_ok=True)
    input_folder = os.path.join(base_folder,input_folder)
    input_folder = Path(input_folder)
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    for rgb_path in input_folder.glob("rgb_dense_*.png"):
        # 提取编号
        image_number = rgb_path.stem.split("_")[2].split(".")[0]
        img=Image.open(str(rgb_path))
        if img is None:
            continue
        img1=cv2.imread(str(rgb_path))
        try:
            img = np.asarray(img, dtype=np.float32) / 255.0
        except:
            print(f"{str(img_file)}报错")
            continue
        if img.ndim == 2:
            img = np.expand_dims(img, 2)
            img = np.repeat(img, 3, 2)
        img = img.transpose((2, 0, 1))
        img = torch.from_numpy(img).float()
        img = normalize(img)
        if torch.cuda.is_available():
            img = img.cuda()

        _, org_h, org_w = img.shape

        # new height and width setting which can be divided by 16
        img = img.unsqueeze(0)
        out = Model(img)
        out = out[0, 0]
        out = out * 500.0
        out = out.cpu().detach().numpy().astype(np.uint16)
        output_img_path = os.path.join(output_folder,f"rgb_dense_{image_number}.png")
        result_filename = os.path.join(output_folder, f"sync_depth_dense_{image_number}.png")
        cv2.imwrite(str(result_filename), out)
        cv2.imwrite(str(output_img_path), img1)
        print(f"Processed {rgb_path.name} and saved to {output_folder}")
        img = cv2.imread(str(output_img_path))
        depth = cv2.imread(str(result_filename), cv2.IMREAD_UNCHANGED)
        depth_signal = cv2.imread(str(result_filename), cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        # 获取图像尺寸
        h, w = img.shape[:2]
        # 计算映射坐标
        height, width = img.shape[0], img.shape[1]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pts = np.zeros([height, width, 2])
        pts[:, :, 0], pts[:, :, 1] = x, y
        # 计算校正后的映射
        dst = rectify_map(img,K_L, D_L, dist_L,depth, image_size,new_image_size, alpha=1)
        dst_depth = rectify_map(depth_signal,K_L, D_L, dist_L,depth, image_size,new_image_size, alpha=1)
        output_img_path = os.path.join(pro_folder,f"rgb_dense{image_number}.png")
        output_depth_path = os.path.join(pro_folder, f"sync_depth_dense_{image_number}.png")
        cv2.imwrite(str(output_img_path), dst)
        cv2.imwrite(str(output_depth_path), dst_depth)
        # print(f"Processed {rgb_path.name} and saved to {output_folder}")

print("Batch processing completed.")







