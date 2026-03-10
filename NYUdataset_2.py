from rectify.utils import Vector, project_points, icvGetRectangle, comp_project_map
import cv2
import numpy as np
from rectify.refraction import RDC
from pathlib import Path
from tqdm import *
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
    return img_LR
K_L = np.array([
    [518.8579, 0., 325.5824],
    [0., 519.4696, 253.7361],
    [0., 0., 1.]
])
# 左相机镜头畸变参数
D_L = np.array([
    [0.20766, -5.861382516e-1, 7.2231363e-4, 1.0479627e-3, 4.985698e-1]
])
# 左相机光心到交界面的距离
dist_L = 18.60
mu_a = 1.0
# 水折射率
mu_w = 1.333
# 矫正前的图像大小
image_size = [640, 480]
# 矫正后的图像大小（可改变）
new_image_size = [640, 480]
base_folder = Path(r'./sync_out')
# 输出文件夹路径
base_output_folder = Path(r'./sync_label')
os.makedirs(base_output_folder,exist_ok=True)
# 遍历文件夹中的所有RGB图像
for input_folder in tqdm(os.listdir(base_folder)):
    output_folder = os.path.join(base_output_folder,input_folder)
    os.makedirs(output_folder,exist_ok=True)
    input_folder = os.path.join(base_folder,input_folder)
    input_folder = Path(input_folder)
    for rgb_path in input_folder.glob("rgb_dense_*.png"):
        # 提取编号
        image_number = rgb_path.stem.split("_")[-1].split(".")[0]

        # 构建对应的深度图路径
        depth_path = input_folder / f"sync_depth_dense_{image_number}.png"

        # 检查深度图是否存在
        if not depth_path.exists():
            print(f"Depth image not found for {rgb_path.name}")
            continue

        # 读取RGB图像
        img = cv2.imread(str(rgb_path))
        if img is None:
            continue

        # 读取深度图
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        depth_signal =cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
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
        output_img_path = os.path.join(output_folder,f"rgb_{image_number}.png")
        output_depth_path = os.path.join(output_folder, f"sync_depth_{image_number}.png")
        cv2.imwrite(str(output_img_path), dst)
        cv2.imwrite(str(output_depth_path), dst_depth)
        print(f"Processed {rgb_path.name} and saved to {output_folder}")

print("Batch processing completed.")







