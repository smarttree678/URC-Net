import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from resunet import UnetResnet34
from rectify.utils import Vector, project_points, icvGetRectangle, comp_project_map
import cv2
import numpy as np
from rectify.refraction import RDC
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
import torchvision.transforms as transforms
import cv2
import os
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
# 相机内参
K_L = np.array([
    [518.8579, 0., 325.5824],
    [0., 519.4696, 253.7361],
    [0., 0., 1.]
])

# 镜头畸变参数
D_L = np.array([
    [0.20766, -5.861382516e-1, 7.2231363e-4, 1.0479627e-3, 4.985698e-1]
])
dist_L = 18.60
mu_a = 1.0
# 水折射率
mu_w = 1.333
# 矫正前的图像大小
image_size = [640, 480]
# 矫正后的图像大小（可改变）
new_image_size = [640, 480]
print('=> loading model..')
Model = UnetResnet34()
if torch.cuda.is_available():
    print('CUDA MODEL')
    Model = Model.cuda()
Model.load_state_dict(torch.load(r'./step_1.pkl',map_location=torch.device('cuda')))
Model.eval()
print("=> process..")
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
img_file=r'./rgb_dense_00000.png'
img1=cv2.imread(str(img_file))
img = Image.open(str(img_file))
img = np.asarray(img, dtype=np.float32) / 255.0
if img.ndim == 2:
    img = np.expand_dims(img, 2)
    img = np.repeat(img, 3, 2)
img = img.transpose((2, 0, 1))
img = torch.from_numpy(img).float()
img = normalize(img)
# if args.cuda and torch.cuda.is_available():
if torch.cuda.is_available():
    img = img.cuda()

_, org_h, org_w = img.shape

# new height and width setting which can be divided by 16
img = img.unsqueeze(0)
out = Model(img)
out = out[0, 0]
out = out * 500.0
out = out.cpu().detach().numpy().astype(np.uint16)
plt.imsave('./depth_color.png', np.log10(out), cmap='plasma_r')
cv2.imwrite('./depth.png',out)
cv2.imwrite('./rgb.png',img1)
img = cv2.imread(r'./rgb.png')
depth = cv2.imread(r'./depth.png', cv2.IMREAD_UNCHANGED)
depth_signal = cv2.imread(r'./depth.png', cv2.IMREAD_UNCHANGED)
h, w = img.shape[:2]
height, width = img.shape[0], img.shape[1]
x, y = np.meshgrid(np.arange(width), np.arange(height))
pts = np.zeros([height, width, 2])
pts[:, :, 0], pts[:, :, 1] = x, y
# 计算校正后的映射
dst = rectify_map(img, K_L, D_L, dist_L, depth, image_size, new_image_size, alpha=1)
dst_depth = rectify_map(depth_signal, K_L, D_L, dist_L, depth, image_size, new_image_size, alpha=1)

cv2.imwrite('./step_1_rgb.png', dst)
cv2.imwrite('./step_1_depth.png', dst_depth)


model=cgan3.Model(args)
model.cuda()
model.load_state_dict(torch.load(r'./step_2.pth'))
model.eval()
img_path=r'./step_1_rgb.png'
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
torchvision.utils.save_image(z.cpu(), './final.png', nrow=16, pad_value=1)
print("=> Done.")



