import cv2
import numpy as np


class LDC_OPENCV:

    @staticmethod
    def undistortPoints(pixel_points, cam_intri, dist_coeffs):
        """
        利用opencv函数, 消除镜头畸变
        :param pixel_points: 像素坐标点, 2xn, 其中, n为像素点数
        :param cam_intri: 相机内参矩阵, 3x3
        :param dist_coeffs: 镜头畸变系数, 1x5
        :return: corrected_points
        """
        pixel_points = np.expand_dims(pixel_points.T, axis=0)
        corrected_points = cv2.undistortPoints(pixel_points, cam_intri, dist_coeffs, P=cam_intri)
        corrected_points = np.squeeze(corrected_points).T
        return corrected_points

    @staticmethod
    def undistort(img, cam_intri, dist_coeffs):
        return cv2.undistort(img, cam_intri, dist_coeffs)


class LDC:

    @staticmethod
    def undistort_points(src, camera_matrix, dist_coeffs, iters=None, epsilon=None):
        """
        利用不动点迭代法, 对像素点进行镜头的畸变矫正
        :param src: 像素坐标点, 2xn, 其中, n为像素点数
        :param camera_matrix: 相机内参矩阵, 3x3
        :param dist_coeffs: 镜头畸变系数, 1x5
        :param iters: 当不动点迭代的次数到达iters, 停止迭代
        :param epsilon: 当畸变矫正后的像素点通过畸变公式计算得到的坐标与原像素坐标之间的误差小于epsilon时, 停止迭代
        :return: 畸变矫正后的像素坐标dst, 2xn, 其中, n为像素点数
        """
        is_required_eps = not (epsilon is None) and (epsilon > 0)
        is_required_iter = (not (iters is None)) and (iters > 0)
        assert is_required_iter or is_required_eps, "wrong parameter"

        dst = np.zeros(src.shape)
        dist_coeffs = np.array(dist_coeffs).reshape(-1, 1)

        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
        ifx, ify = 1 / fx, 1 / fy

        k = np.zeros(13)
        for i in range(dist_coeffs.size):
            k[i] = dist_coeffs.item(i)

        for j in range(src.shape[1]):
            x, y = src[0, j], src[1, j]
            u, v = x, y
            x = (x - cx) * ifx
            y = (y - cy) * ify
            x0, y0 = x, y

            num_iters = 0
            while True:

                x_2, y_2, _2_x_y = x ** 2, y ** 2, 2 * x * y
                r_2 = x_2 + y_2

                icdist = (1 + ((k[7] * r_2 + k[6]) * r_2 + k[5]) * r_2) / (1 + ((k[4] * r_2 + k[1]) * r_2 + k[0]) * r_2)
                if icdist < 0:
                    x = (u - cx) * ifx
                    y = (v - cy) * ify
                    break

                delta_x = 2 * k[2] * x * y + k[3] * (r_2 + 2 * x * x) + k[8] * r_2 + k[9] * r_2 * r_2
                delta_y = k[2] * (r_2 + 2 * y * y) + 2 * k[3] * x * y + k[10] * r_2 + k[11] * r_2 * r_2

                x = (x0 - delta_x) * icdist
                y = (y0 - delta_y) * icdist

                if is_required_iter and num_iters > iters:
                    break
                if is_required_eps:
                    r_2 = x * x + y * y
                    r_4 = r_2 * r_2
                    r_6 = r_4 * r_2
                    a1 = 2 * x * y
                    a2 = r_2 + 2 * x * x
                    a3 = r_2 + 2 * y * y

                    cdist = 1 + k[0] * r_2 + k[1] * r_4 + k[4] * r_6
                    icdist2 = 1. / (1 + k[5] * r_2 + k[6] * r_4 + k[7] * r_6)

                    xd = x * cdist * icdist2 + k[2] * a1 + k[3] * a2
                    yd = y * cdist * icdist2 + k[2] * a3 + k[3] * a1

                    x_proj = fx * xd + cx
                    y_proj = fy * yd + cy

                    err = np.sqrt((x_proj - u) ** 2 + (y_proj - v) ** 2)
                    if err < epsilon:
                        break

                num_iters = num_iters + 1

            xx = fx * x + cx
            yy = fy * y + cy
            dst[0, j], dst[1, j] = xx, yy
        return dst

    @staticmethod
    def undistort(img, camera_matrix, dist_coeffs, new_camera_matrix):
        """
        利用后向映射对图像进行矫正
        :param src: 待矫正图像, 维度NxMxC
        :param camera_matrix: 相机内参矩阵, 3x3
        :param dist_coeffs: 镜头畸变系数, 1x5
        :param new_camera_matrix: 新图像所对应的相机矩阵, 3x3
        :return: 矫正图像dst, 维度NxMxC
        """
        height, width = img.shape[0], img.shape[1]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pts = np.zeros([height, width, 2])
        pts[:, :, 0], pts[:, :, 1] = x, y

        map1 = LDC.comp_backward_map(pts, camera_matrix, dist_coeffs, new_camera_matrix)
        dst = cv2.remap(img, map1[:, :, 0], map1[:, :, 1], cv2.INTER_LINEAR)
        return dst

    @staticmethod
    def comp_backward_map(src, camera_matrix, dist_coeffs, new_camera_matrix):
        """
        后向映射, 即计算新图像的像素坐标所对应的在原图像上的像素坐标, 其中新图像的列数和行数与原图像相同
        :param shape_of_img: 原图像的形状(列数和行数)
        :param camera_matrix: 相机内参矩阵, 3x3
        :param dist_coeffs: 镜头畸变系数, 1x5
        :param new_camera_matrix: 新图像所对应的相机矩阵, 3x3
        :return: map_x: map_x(u, v)为新图像像素(u, v)所对应的在原图像上的像素x坐标
        :return: map_y: map_y(u, v)为新图像像素(u, v)所对应的在原图像上的像素y坐标
        """

        fx, fy, cx, cy = new_camera_matrix[0, 0], new_camera_matrix[1, 1], \
            new_camera_matrix[0, 2], new_camera_matrix[1, 2]
        ifx, ify = 1 / fx, 1 / fy

        # 新图像的像素坐标
        u, v = src[:, :, 0], src[:, :, 1]
        x = (u - cx) * ifx
        y = (v - cy) * ify
        xd, yd = LDC.comp_lens_dist_map(x, y, dist_coeffs)

        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
        map_x = (fx * xd + cx).astype(np.float32)
        map_y = (fy * yd + cy).astype(np.float32)

        dst = np.zeros_like(src, dtype=np.float32)
        dst[:, :, 0] = map_x
        dst[:, :, 1] = map_y

        return dst

    @staticmethod
    def comp_lens_dist_map(x, y, dist_coeffs):
        """
        前向映射, 利用镜头畸变公式，计算像点在受到镜头畸变后所对应的坐标
        :param x: 像点的归一化坐标的x轴坐标
        :param y: 像点的归一化坐标的x轴坐标
        :param dist_coeffs: 畸变参数, 1x5
        :return: 畸变坐标xd, yd
        """
        x_2, y_2, _2_x_y = x ** 2, y ** 2, 2 * x * y
        r_2 = x_2 + y_2

        # 图像去畸变
        Dk = np.zeros(5)
        for i in range(dist_coeffs.size):
            Dk[i] = dist_coeffs.item(i)

        k1, k2 = Dk.item(0), Dk.item(1)
        p1, p2 = Dk.item(2), Dk.item(3)
        k3 = Dk.item(4)

        kr = 1 + (((k3 * r_2 + k2) * r_2) + k1) * r_2
        delta_x = p1 * _2_x_y + p2 * (r_2 + 2 * x_2)
        delta_y = p1 * (r_2 + 2 * y_2) + p2 * _2_x_y

        xd = x * kr + delta_x
        yd = y * kr + delta_y
        return xd, yd
