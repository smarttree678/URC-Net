import numpy as np
import cv2

from rectify.bouguet import Bouguet
from rectify.refraction import RDC
from rectify.utils import comp_project_map


class StereoRectifyTool:

    def __init__(self,
                 camera_mat_L, dist_coeff_L, dist_L,
                 camera_mat_R, dist_coeff_R, dist_R,
                 rmat, tvec, image_size):
        self.camera_mat_L = camera_mat_L
        self.dist_coeff_L = dist_coeff_L
        self.dist_L = dist_L

        self.camera_mat_R = camera_mat_R
        self.dist_coeff_R = dist_coeff_R
        self.dist_R = dist_R

        self.rmat = rmat
        self.tvec = tvec
        self.image_size = image_size

    def comp_rectify_map(self, new_image_size, depth_L, depth_R,
                         is_zero_disparity=True, alpha=-1):
        K_L, Dk_L, dist_L = self.camera_mat_L, self.dist_coeff_L, self.dist_L
        K_R, Dk_R, dist_R = self.camera_mat_R, self.dist_coeff_R, self.dist_R
        image_size = self.image_size
        R, T = self.rmat, self.tvec

        R_l, R_r, P_l, P_r, Q = Bouguet.rectify(K_L, Dk_L, dist_L, depth_L,
                                                K_R, Dk_R, dist_R, depth_R,
                                                R, T, image_size, new_image_size,
                                                is_zero_disparity=is_zero_disparity,
                                                alpha=alpha)
        self.Q = Q

        height, width = new_image_size[1], new_image_size[0]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pts = np.zeros([height, width, 2])
        pts[:, :, 0], pts[:, :, 1] = x, y

        map_L = RDC.comp_backward_map(pts, np.eye(3), Dk_L, P_l[0:3, 0:3], dist_L, depth_L)
        map1, map2 = comp_project_map(map_L[:, :, 0], map_L[:, :, 1], R_l.T, K_L)
        map_L[:, :, 0], map_L[:, :, 1] = map1, map2
        self.map_L = map_L

        map_R = RDC.comp_backward_map(pts, np.eye(3), Dk_R, P_r[0:3, 0:3], dist_R, depth_R)
        map1, map2 = comp_project_map(map_R[:, :, 0], map_R[:, :, 1], R_r.T, K_R)
        map_R[:, :, 0], map_R[:, :, 1] = map1, map2
        self.map_R = map_R

        return R_l, R_r, P_l, P_r, Q

    def rectify_stereo_pairs(self, img_L, img_R):
        img_LR = cv2.remap(img_L, self.map_L[:, :, 0], self.map_L[:, :, 1], cv2.INTER_LINEAR)
        img_RR = cv2.remap(img_R, self.map_R[:, :, 0], self.map_R[:, :, 1], cv2.INTER_LINEAR)
        return img_LR, img_RR
