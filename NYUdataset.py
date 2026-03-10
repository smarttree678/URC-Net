import cv2
import numpy as np
from rectify.refraction import RDC
from pathlib import Path
from tqdm import tqdm
import os
# 相机内参 NYU_Depth
cam_intri = np.array([
    [518.8579, 0., 325.5824],
    [0., 519.4696, 253.7361],
    [0., 0., 1.]
])

# 镜头畸变参数
dist_coeffs = np.array([
    [0.20766, -5.861382516e-1, 7.2231363e-4, 1.0479627e-3, 4.985698e-1]
])

# 光心到交界面的距离
distance = 18.6

# 相对折射率
ita = RDC.mu_w / RDC.mu_a

# 输入文件夹路径
base_folder = Path(r"./sync")

# 输出文件夹路径
base_output_folder2 = Path(r"./sync_out")
os.makedirs(base_output_folder2,exist_ok=True)
depth_path_ori=r'./sync'
# 遍历文件夹中的所有RGB图像
for input_folder in tqdm(os.listdir(base_folder)):

    depth_path_2 = os.path.join(depth_path_ori, input_folder)
    output_folder2 = os.path.join(base_output_folder2, input_folder)
    os.makedirs(output_folder2, exist_ok=True)
    input_folder = os.path.join(base_folder,input_folder)

    input_folder = Path(input_folder)
    for rgb_path in input_folder.glob("rgb_*.jpg"):
        # 提取编号
        image_number = rgb_path.stem.split("_")[1].split(".")[0]

        # 构建对应的深度图路径
        # depth_path = input_folder / f"dense/sync_depth_dense_{image_number}.png"
        depth_path=Path(os.path.join(depth_path_2,f"dense/sync_depth_dense_{image_number}.png"))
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
        depth_scale=500.0/np.max(depth)
        depth=depth*depth_scale
        depth_signal=depth_signal*depth_scale
        # 获取图像尺寸
        h, w = img.shape[:2]

        # 计算映射坐标
        height, width = img.shape[0], img.shape[1]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pts = np.zeros([height, width, 2])
        pts[:, :, 0], pts[:, :, 1] = x, y

        # 计算校正后的映射
        map1 = RDC.comp_forward_map(pts, cam_intri, dist_coeffs, cam_intri, distance, depth)

        # 应用映射
        dst = cv2.remap(img, map1[:, :, 0], map1[:, :, 1], cv2.INTER_LINEAR)
        dst_depth = cv2.remap(depth_signal, map1[:, :, 0], map1[:, :, 1], cv2.INTER_LINEAR)
        # 保存结果
        # output_img_path = os.path.join(output_folder,f"rgb_dense_{image_number}.png")
        # output_depth_path = os.path.join(output_folder, f"sync_depth_dense_{image_number}.png")
        # cv2.imwrite(str(output_img_path), img)
        # cv2.imwrite(str(output_depth_path), depth)

        output_img_path = os.path.join(output_folder2,f"rgb_dense_{image_number}.png")
        output_depth_path = os.path.join(output_folder2, f"sync_depth_dense_{image_number}.png")
        cv2.imwrite(str(output_img_path), dst)
        cv2.imwrite(str(output_depth_path), dst_depth)
        print(f"Processed {rgb_path.name} and saved to {output_folder2}")

print("Batch processing completed.")