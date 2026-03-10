import numpy as np
from rectify.utils import Vector
from rectify.refraction import RDC
from rectify.utils import project_points, icvGetRectangle


class Bouguet:

    @staticmethod
    def rectify(camera_mat_L, dist_coeff_L, dist_L, depth_L,
                camera_mat_R, dist_coeff_R, dist_R, depth_R,
                rmat, tvec, image_size, new_image_size=None,
                is_zero_disparity=True, alpha=-1):
        """
        利用Bouguet法进行立体矫正
        :param camera_mat_L: 左相机内参矩阵
        :param dist_coeff_L: 左相机镜头畸变参数
        :param dist_L: 左相机光心到交界面的距离
        :param depth_L: 物点到左视图像点的估计深度
        :param camera_mat_R: 右相机机内参矩阵
        :param dist_coeff_R: 右相机镜头畸变参数
        :param dist_R: 右相机光心到交界面的距离
        :param depth_R: 物点到右视图像点的估计深度
        :param rmat: 旋转矩阵
        :param tvec: 平移矩阵
        :param image_size: 矫正前的图像大小(width, height)
        :param new_image_size: 矫正后的期望的图像大小
        :param is_zero_disparity: 是否进行中心点对齐
        :param alpha: 是否对图像进行放缩，进而去除黑色无效区域
        :return:
        """
        if new_image_size is None:
            new_image_size = [0, 0]
        om = Vector.logarithm(rmat)

        r_r = Vector.rodrigues(-om / 2)
        r_l = r_r.T
        t = r_r @ tvec

        if abs(t.item(0)) >= abs(t.item(1)):
            idx = 0
            uu = np.array([1, 0, 0]).reshape(t.shape)
        else:
            idx = 1
            uu = np.array([0, 1, 0]).reshape(t.shape)

        cos_t_uu = np.inner(t.squeeze(), uu.squeeze()) / (np.linalg.norm(t) * np.linalg.norm(uu))
        if cos_t_uu < 0:
            uu = -uu
            cos_t_uu = -cos_t_uu

        ww = np.cross(t.squeeze(), uu.squeeze()).reshape(3, 1)
        theta = np.arccos(cos_t_uu)
        ww = ww / np.linalg.norm(ww) * theta
        Rw = Vector.rodrigues(ww)

        Rr = Rw @ r_r
        Rl = Rw @ r_l
        T_new = Rr @ tvec

        new_image_size = new_image_size if new_image_size[0] * new_image_size[1] > 0 else image_size
        height, width = image_size[1], image_size[0]
        new_height, new_width = new_image_size[1], new_image_size[0]
        nx, ny = width, height
        ratio_x = new_width / nx / 2
        ratio_y = new_height / ny / 2
        ratio = ratio_x if idx == 1 else ratio_y
        fc_new = (camera_mat_L[idx ^ 1, idx ^ 1] + camera_mat_R[idx ^ 1, idx ^ 1]) * ratio

        cc_new = np.zeros((2, 2))
        for k in range(2):
            if k == 0:
                A = camera_mat_L
                Dk = dist_coeff_L
                dist = dist_L
                depth = depth_L
                rot = Rl
            else:
                A = camera_mat_R
                Dk = dist_coeff_R
                dist = dist_R
                depth = depth_R
                rot = Rr

            pts = np.zeros((2, 4))
            for i in range(4):
                j = 0 if i < 2 else 1
                pts[0, i] = nx * (i % 2)
                pts[1, i] = ny * j

            K_temp = np.diag([fc_new, fc_new, 1])

            pts = RDC.undistort_points(pts, A, Dk, np.eye(3), dist, depth)
            pts3 = Vector.convert2homo(pts)
            pts3 = project_points(pts3, rot, np.zeros(3), K_temp, 0)

            avg = np.mean(pts3, axis=1)
            cc_new[0, k] = nx / 2 - avg[0]
            cc_new[1, k] = ny / 2 - avg[1]

        if is_zero_disparity:
            cc_new_y = (cc_new[1, 0] + cc_new[1, 1]) * 0.5
            cc_new[1, 0], cc_new[1, 1] = cc_new_y, cc_new_y
            cc_new_x = (cc_new[0, 0] + cc_new[0, 1]) * 0.5
            cc_new[0, 0], cc_new[0, 1] = cc_new_x, cc_new_x
        elif idx == 0:
            cc_new_y = (cc_new[1, 0] + cc_new[1, 1]) * 0.5
            cc_new[1, 0], cc_new[1, 1] = cc_new_y, cc_new_y
        else:
            cc_new_x = (cc_new[0, 0] + cc_new[0, 1]) * 0.5
            cc_new[0, 0], cc_new[0, 1] = cc_new_x, cc_new_x

        # height, width = image_size[1], image_size[1]
        # new_height, new_width = new_image_size[0], new_image_size[1]
        cx1_0, cy1_0 = cc_new[0, 0], cc_new[1, 0]
        cx2_0, cy2_0 = cc_new[0, 1], cc_new[1, 1]
        cx1, cy1 = new_width * cx1_0 / width, new_height * cy1_0 / height
        cx2, cy2 = new_width * cx2_0 / width, new_height * cy2_0 / height
        s = 1.

        K1 = np.diag([fc_new, fc_new, 1.0])
        K1[0:2, 2] = cc_new[:, 0]
        K2 = np.diag([fc_new, fc_new, 1.0])
        K2[0:2, 2] = cc_new[:, 1]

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

            inner1, outer1 = icvGetRectangle(image_size, camera_mat_L, dist_coeff_L, K1, dist_L, depth_L, Rl)
            inner2, outer2 = icvGetRectangle(image_size, camera_mat_R, dist_coeff_R, K2, dist_R, depth_R, Rr)
            s0 = max(comp_scale_factor(image_size, [cx1_0, cy1_0], inner1, new_image_size, [cx1, cy1]),
                     comp_scale_factor(image_size, [cx2_0, cy2_0], inner2, new_image_size, [cx2, cy2]))
            s1 = max(comp_scale_factor(image_size, [cx1_0, cy1_0], outer1, new_image_size, [cx1, cy1]),
                     comp_scale_factor(image_size, [cx2_0, cy2_0], outer2, new_image_size, [cx2, cy2]))
            s = alpha * s1 + (1 - alpha) * s0

        fc_new = fc_new * s

        P1, P2 = np.zeros((3, 4)), np.zeros((3, 4))
        K_new = np.diag([fc_new, fc_new, 1.0])
        K_new[0:2, 2] = np.array([cx1, cy1])
        P1[0:3, 0:3] = K_new
        K_new = np.diag([fc_new, fc_new, 1.0])
        K_new[0:2, 2] = np.array([cx2, cy2])
        P2[0:3, 0:3] = K_new
        P2[idx, 3] = T_new[idx] * fc_new

        Q = np.array([
            [1, 0, 0, -cx1],
            [0, 1, 0, -cy1],
            [0, 0, 0, fc_new],
            [0, 0, -1. / T_new.item(idx),
             (cx1 - cx2 if idx == 0 else cy1 - cy2) / T_new.item(idx)]
        ])

        return Rl, Rr, P1, P2, Q


if __name__ == "__main__":
    pass
