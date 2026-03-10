import cv2
import numpy as np
from numba import jit
from rectify.lens import LDC


class RDC:
    mu_a = 1.0
    mu_w = 1.33

    @staticmethod
    def undistort(img, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth):
        """
        利用后向投影, 对图像进行矫正
        :param img: 图像
        :param depth: 视深, 即物点到光心的距离
        :param new_camera_matrix: 矫正图像所对应的新相机矩阵, 3x3
        :return: 矫正图像dst
        """
        height, width = img.shape[0], img.shape[1]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pts = np.zeros([height, width, 2])
        pts[:, :, 0], pts[:, :, 1] = x, y

        map1 = RDC.comp_backward_map(pts, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth)
        dst = cv2.remap(img, map1[:, :, 0], map1[:, :, 1], cv2.INTER_LINEAR)
        return dst

    @staticmethod
    def undistort_points(src, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth):
        """

        :param src: 2xn
        :param camera_matrix:
        :param dist_coeffs:
        :param new_camera_matrix:
        :param dist:
        :param depth:
        :return:
        """
        n = src.shape[1]
        pts = np.zeros([n, 1, 2])
        pts[:, 0, 0], pts[:, 0, 1] = src[0, :], src[1, :]
        map1 = RDC.comp_forward_map(pts, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth)
        dst = np.zeros_like(src, dtype=np.float32)
        dst[0, :], dst[1, :] = map1[:, 0, 0], map1[:, 0, 1]
        return dst

    @staticmethod
    def comp_backward_map(src, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth):
        """
        后向映射, 即计算新图像的像素坐标所对应的在原图像上的像素坐标, 其中新图像的列数和行数与原图像相同
        :param shape_of_img: 原图像的形状(列数和行数)
        :param new_camera_matrix: 新图像所对应的相机矩阵, 3x3
        :param convert2pixel: 是否需要转换成像素坐标，若否，则得到归一化坐标
        :return: map_1: map_1(u, v)为新图像像素(u, v)所对应的在原图像上的像素x坐标
        :return: map_2: map_2(u, v)为新图像像素(u, v)所对应的在原图像上的像素y坐标
        """
        # 新图像的相机参数
        fx, fy, cx, cy = new_camera_matrix[0, 0], new_camera_matrix[1, 1], \
            new_camera_matrix[0, 2], new_camera_matrix[1, 2]
        ifx, ify = 1 / fx, 1 / fy
        # 新图像的像素坐标
        u, v = src[:, :, 0], src[:, :, 1]
        # 新图像像素的归一化坐标
        x = (u - cx) * ifx
        y = (v - cy) * ify
        ita = RDC.mu_w / RDC.mu_a  # 相对折射率

        # 原图像的归一化坐标
        # x, y = RDC.comp_refra_dist_map(x, y, depth, dist, ita)
        x, y = RDC.comp_refra_dist_map_depth(x, y, depth, dist, ita)
        # 加上畸变
        # x, y = LDC.comp_lens_dist_map(x, y, dist_coeffs)

        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
        map_x = (fx * x + cx).astype(np.float32)
        map_y = (fy * y + cy).astype(np.float32)

        dst = np.zeros_like(src, dtype=np.float32)
        dst[:, :, 0] = map_x
        dst[:, :, 1] = map_y

        return dst

    @staticmethod
    def comp_refra_dist_map_depth(x, y, depth, distance, ita):
        r_a,theta=RDC.cartesian2polar(x,y)
        h,w=r_a.shape
        depth_map=depth
        r_inf=np.zeros_like(r_a)
        for i in range(h):
            for j in range(w):
                current_depth=depth_map[i,j]
                if np.isfinite(current_depth):
                    r_inf_value,is_valid=RDC._fixed_pointed_iteration_depth(r_a[i,j],current_depth,distance,ita=ita)
                else:
                    r_inf_value=r_a[i,j]
                r_inf[i][j]=r_inf_value
        alp_inf=np.arcsin(ita*np.sin(np.arctan(r_inf)))
        r_w=np.tan(alp_inf)
        xd,yd=RDC.polar2cartesian(r_w,theta)
        return xd,yd


        return
    @staticmethod
    def comp_forward_map(src, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth):
        # Dk = np.zeros(5)
        # for i in range(dist_coeffs.size):
        #     Dk[i] = dist_coeffs.item(i)
        # src = cv2.undistortPoints(src, camera_matrix, Dk, P=camera_matrix)
        # 原图像的相机参数
        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], \
            camera_matrix[0, 2], camera_matrix[1, 2]
        ifx, ify = 1 / fx, 1 / fy
        # 原图像的像素坐标
        u, v = src[:, :, 0], src[:, :, 1]
        # 原图像像素的归一化坐标
        x = (u - cx) * ifx
        y = (v - cy) * ify
        # 相对折射率
        ita = RDC.mu_w / RDC.mu_a
        # 新图像的归一化坐标
        # x, y = RDC.comp_refra_undist_map(x, y, depth, dist, ita)
        x, y = RDC.comp_refra_undist_map_depth_img(x, y, depth, dist, ita)
        # 新图像的像素坐标
        fx, fy, cx, cy = new_camera_matrix[0, 0], new_camera_matrix[1, 1], \
            new_camera_matrix[0, 2], new_camera_matrix[1, 2]

        map_x = x * fx + cx
        map_y = y * fy + cy
        dst = np.zeros_like(src, dtype=np.float32)
        dst[:, :, 0] = map_x
        dst[:, :, 1] = map_y

        return dst


    @staticmethod
    def comp_refra_dist_map(x, y, d0, distance, ita):
        """
        计算归一化坐标在折射作用下所对应的畸变坐标
        :param x: 归一化x坐标
        :param y: 归一化y坐标
        :param d0: 视深
        :param distance: 光心到交界面的距离
        :param ita: 水相对于空气的折射率
        :return: 畸变坐标xd, yd
        """
        assert d0 > 0, 'wrong range'
        r_a, theta = RDC.cartesian2polar(x, y)
        # ita = mu_w / mu_a
        if np.isfinite(d0):
            r_inf, is_valid = RDC._fixed_pointed_iteration(r_a, d0, distance, ita=ita)
        else:
            r_inf = r_a

        alp_inf = np.arcsin(ita * np.sin(np.arctan(r_inf)))
        r_w = np.tan(alp_inf)

        xd, yd = RDC.polar2cartesian(r_w, theta)
        return xd, yd

    @staticmethod
    def comp_refra_undist_map_depth_img(xd, yd, depth, distance, ita):
        # 将笛卡尔坐标转换为极坐标系
        r_i, theta = RDC.cartesian2polar(xd, yd)
        # 计算角度 alp_a 和 alp_w
        alp_a = np.arctan(r_i)
        alp_w = np.arcsin(np.sin(alp_a) / ita)
        # 计算无穷大深度时的视角
        r_inf = np.tan(alp_w)
        # 获取深度图
        depth_map = depth
        # 初始化折射后的 r_a
        r_a = np.zeros_like(r_inf)
        # 处理每个像素点
        h, w = r_i.shape
        for i in range(h):
            for j in range(w):
                current_depth = depth_map[i, j]
                if np.isfinite(current_depth):
                    tan_alp_w_val = r_inf[i, j]
                    tan_alp_a_val = r_i[i, j]
                    # 计算分子和分母
                    num = (current_depth - distance) * tan_alp_w_val + distance * tan_alp_a_val
                    denom = current_depth * tan_alp_w_val
                    # 处理特殊情况（alp_w 小于 0.1 度）
                    if alp_w[i, j] < (np.pi / 180 * 0.1):
                        denom = np.nan
                    # 避免除以零或无效值
                    if denom != 0 and not np.isnan(denom):
                        r_a_val = r_inf[i, j] * num / denom
                    else:
                        r_a_val = r_inf[i, j]
                else:
                    # 深度无效，直接使用无穷大深度的值
                    r_a_val = r_inf[i, j]
                # 更新 r_a
                r_a[i, j] = r_a_val
        # 将极坐标转换回笛卡尔坐标系
        x, y = RDC.polar2cartesian(r_a, theta)
        # 处理无效值（NaN 或 Inf）
        x = np.nan_to_num(x)
        y = np.nan_to_num(y)

        return x, y

    @staticmethod
    def comp_refra_undist_map(xd, yd, depth, distance, ita):
        r_i, theta = RDC.cartesian2polar(xd, yd)
        alp_a = np.arctan(r_i)
        alp_w = np.arcsin(np.sin(alp_a) / ita)
        r_inf = np.tan(alp_w)
        if np.isfinite(depth):
            tan_alp_w = r_inf
            tan_alp_a = r_i

            num = (depth - distance) * tan_alp_w + distance * tan_alp_a
            denom = depth * tan_alp_w

            mask = alp_w < (np.pi / 180 * 0.1)
            denom[mask] = np.nan
            r_a = r_inf * num / denom
            r_a[mask] = r_inf[mask]
        else:
            r_a = r_inf

        x, y = RDC.polar2cartesian(r_a, theta)
        return x, y
    @staticmethod
    def my_comp_refra_undist_map_using_depthimg(xd,yd,depth,distance,ita):
        r_i,theta=RDC.cartesian2polar(xd,yd)
        alp_a = np.arctan(r_i)
        alp_w = np.arcsin(np.sin(alp_a) / ita)
        r_inf = np.tan(alp_w)
        r_a = np.zeros_like(r_inf)
        h, w = r_i.shape
        for i in range(h):
            for j in range(w):
                depth_value=depth[i,j]
                if np.isfinite(depth_value):
                    tan_alp_w_val = r_inf[i, j]
                    tan_alp_a_val = r_i[i, j]
                    num=(depth_value-distance)*tan_alp_w_val+distance*tan_alp_a_val
                    denom=depth_value*tan_alp_w_val
                    if alp_w[i,j]<(np.pi/180*0.1):
                        denom=np.nan
                        r_a[i,j]=r_inf[i,j]
                    r_a[i,j]=r_inf[i,j]*num/denom
                else:
                    r_a[i,j]=r_inf[i,j]
        x,y=RDC.polar2cartesian(r_a,theta)
        x = np.nan_to_num(x)
        y = np.nan_to_num(y)
        return x,y

    @staticmethod
    @jit(nopython=True)
    def _fixed_pointed_iteration_depth(r_a, d0, dist, ita=1.33, iters=10, eplison=1e-5):
        """
        利用不动点迭代求解方程, 从而计算无穷远点在无折射影响下的归一化坐标所对应的模r_inf
        :param r_a: 物点在无折射影响下的归一化坐标所对应的模
        :param d0: 视深
        :param dist: 光心到交界面的距离
        :param ita: 水相对于空气的折射率
        :param iters: 迭代次数
        :param eplison: 当方程左右两侧的误差小于epsilon时, 该矫正点有效
        :return:
        """
        assert iters > 0, "wrong parameters"

        r_inf = r_a
        for i in range(iters):
            tan_alp_w = r_inf
            alp_w = np.arctan(tan_alp_w)
            # alp_a = np.arcsin(ita * np.sin(alp_w))
            tan_alp_a = np.tan(np.arcsin(ita * np.sin(alp_w)))
            mask1 = alp_w < (np.pi / 180 * 0.1)
            if alp_w < (np.pi / 180 * 0.1):
                denom=np.nan
                r_inf=r_a
            else:
                denom=(d0 - dist) * tan_alp_w + dist * tan_alp_a
                num = d0 * tan_alp_w
                r_inf = r_a * num / denom
            # denom = (d0 - dist) * tan_alp_w + dist * tan_alp_a
            # denom[mask1] = np.nan
            # num = d0 * tan_alp_w
            # r_inf = r_a * num / denom
            # r_inf[mask1] = r_a[mask1]

        # check
        tan_alp_w = r_inf
        alp_w = np.arctan(tan_alp_w)
        # alp_a = np.arcsin(ita * np.sin(alp_w))
        tan_alp_a = np.tan(np.arcsin(ita * np.sin(alp_w)))
        denom = (d0 - dist) * tan_alp_w + dist * tan_alp_a
        num = d0 * tan_alp_w
        error = r_a * num - r_inf * denom
        is_valid = error < eplison
        return r_inf, is_valid

    @staticmethod
    def _fixed_pointed_iteration(r_a, d0, dist, ita=1.33, iters=10, eplison=1e-5):
        """
        利用不动点迭代求解方程, 从而计算无穷远点在无折射影响下的归一化坐标所对应的模r_inf
        :param r_a: 物点在无折射影响下的归一化坐标所对应的模
        :param d0: 视深
        :param dist: 光心到交界面的距离
        :param ita: 水相对于空气的折射率
        :param iters: 迭代次数
        :param eplison: 当方程左右两侧的误差小于epsilon时, 该矫正点有效
        :return:
        """
        assert iters > 0, "wrong parameters"

        r_inf = r_a
        for i in range(iters):
            tan_alp_w = r_inf
            alp_w = np.arctan(tan_alp_w)
            # alp_a = np.arcsin(ita * np.sin(alp_w))
            tan_alp_a = np.tan(np.arcsin(ita * np.sin(alp_w)))
            mask1 = alp_w < (np.pi / 180 * 0.1)
            denom = (d0 - dist) * tan_alp_w + dist * tan_alp_a
            denom[mask1] = np.nan
            num = d0 * tan_alp_w
            r_inf = r_a * num / denom
            r_inf[mask1] = r_a[mask1]

        # check
        tan_alp_w = r_inf
        alp_w = np.arctan(tan_alp_w)
        # alp_a = np.arcsin(ita * np.sin(alp_w))
        tan_alp_a = np.tan(np.arcsin(ita * np.sin(alp_w)))
        denom = (d0 - dist) * tan_alp_w + dist * tan_alp_a
        num = d0 * tan_alp_w
        error = r_a * num - r_inf * denom
        is_valid = error < eplison
        return r_inf, is_valid

    @staticmethod
    def cartesian2polar(x, y):
        """直角坐标转为极坐标"""
        r = np.sqrt(x ** 2 + y ** 2)
        theta = np.arctan2(y, x)
        return r, theta

    @staticmethod
    def polar2cartesian(r, theta):
        """极坐标转为直角坐标"""
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return x, y


class RDC_RANGE:
    mu_a = 1.0
    mu_w = 1.33

    @staticmethod
    def undistort(img, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth_min, depth_max):
        """
        利用后向投影, 对图像进行矫正
        :param img: 图像
        :param depth: 视深, 即物点到光心的距离
        :param new_camera_matrix: 矫正图像所对应的新相机矩阵, 3x3
        :return: 矫正图像dst
        """
        height, width = img.shape[0], img.shape[1]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pts = np.zeros([height, width, 2])
        pts[:, :, 0], pts[:, :, 1] = x, y

        map1 = RDC_RANGE.comp_backward_map(pts, camera_matrix, dist_coeffs, new_camera_matrix,
                                           dist, depth_min, depth_max)
        dst = cv2.remap(img, map1[:, :, 0], map1[:, :, 1], cv2.INTER_LINEAR)
        return dst

    @staticmethod
    def undistort_points(src, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth_min, depth_max):
        """

        :param src: 2xn
        :param camera_matrix:
        :param dist_coeffs:
        :param new_camera_matrix:
        :param dist:
        :param depth:
        :return:
        """
        n = src.shape[1]
        pts = np.zeros([n, 1, 2])
        pts[:, 0, 0], pts[:, 0, 1] = src[0, :], src[1, :]
        map1 = RDC_RANGE.comp_forward_map(pts, camera_matrix, dist_coeffs, new_camera_matrix,
                                          dist, depth_min, depth_max)
        dst = np.zeros_like(src, dtype=np.float32)
        dst[0, :], dst[1, :] = map1[:, 0, 0], map1[:, 0, 1]
        return dst

    @staticmethod
    def comp_backward_map(src, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth_min, depth_max):
        """
        后向映射, 即计算新图像的像素坐标所对应的在原图像上的像素坐标, 其中新图像的列数和行数与原图像相同
        :param shape_of_img: 原图像的形状(列数和行数)
        :param new_camera_matrix: 新图像所对应的相机矩阵, 3x3
        :param convert2pixel: 是否需要转换成像素坐标，若否，则得到归一化坐标
        :return: map_1: map_1(u, v)为新图像像素(u, v)所对应的在原图像上的像素x坐标
        :return: map_2: map_2(u, v)为新图像像素(u, v)所对应的在原图像上的像素y坐标
        """
        # 新图像的相机参数
        fx, fy, cx, cy = new_camera_matrix[0, 0], new_camera_matrix[1, 1], \
            new_camera_matrix[0, 2], new_camera_matrix[1, 2]
        ifx, ify = 1 / fx, 1 / fy
        # 新图像的像素坐标
        u, v = src[:, :, 0], src[:, :, 1]
        # 新图像像素的归一化坐标
        x = (u - cx) * ifx
        y = (v - cy) * ify
        ita = RDC_RANGE.mu_w / RDC_RANGE.mu_a  # 相对折射率
        # 原图像的归一化坐标
        x, y = RDC_RANGE.comp_refra_dist_map(x, y, depth_min, depth_max, dist, ita)
        # 加上畸变
        x, y = LDC.comp_lens_dist_map(x, y, dist_coeffs)

        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
        map_x = (fx * x + cx).astype(np.float32)
        map_y = (fy * y + cy).astype(np.float32)

        dst = np.zeros_like(src, dtype=np.float32)
        dst[:, :, 0] = map_x
        dst[:, :, 1] = map_y

        return dst

    @staticmethod
    def comp_forward_map(src, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth_min, depth_max):

        # 图像去畸变
        Dk = np.zeros(5)
        for i in range(dist_coeffs.size):
            Dk[i] = dist_coeffs.item(i)
        src = cv2.undistortPoints(src, camera_matrix, Dk, P=camera_matrix)
        # 原图像的相机参数
        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], \
            camera_matrix[0, 2], camera_matrix[1, 2]
        ifx, ify = 1 / fx, 1 / fy
        # 原图像的像素坐标
        u, v = src[:, :, 0], src[:, :, 1]
        # 原图像像素的归一化坐标
        x = (u - cx) * ifx
        y = (v - cy) * ify
        # 相对折射率
        ita = RDC_RANGE.mu_w / RDC_RANGE.mu_a
        # 新图像的归一化坐标
        x, y = RDC_RANGE.comp_refra_undist_map(x, y, depth_min, depth_max, dist, ita)
        # 新图像的像素坐标
        fx, fy, cx, cy = new_camera_matrix[0, 0], new_camera_matrix[1, 1], \
            new_camera_matrix[0, 2], new_camera_matrix[1, 2]

        map_x = x * fx + cx
        map_y = y * fy + cy
        dst = np.zeros_like(src, dtype=np.float32)
        dst[:, :, 0] = map_x
        dst[:, :, 1] = map_y

        return dst

    @staticmethod
    def comp_refra_undist_map(xd, yd, depth_min, depth_max, distance, ita):
        z1, z2 = depth_min, depth_max
        assert 0 < z1 < z2, 'wrong depth range'

        r_i, theta = RDC_RANGE.cartesian2polar(xd, yd)

        alp_a = np.arctan(r_i)
        alp_w = np.arcsin(np.sin(alp_a) / ita)
        # 计算r_inf
        r_inf = np.tan(alp_w)
        tan_alp_w = r_inf
        tan_alp_a = r_i

        # 计算最优近似视深depth
        num = 2 * z1 * z2 / distance * tan_alp_w + (tan_alp_a - tan_alp_w) * (z1 + z2)
        denom = (z1 + z2) / distance * tan_alp_w + 2 * (tan_alp_a - tan_alp_w)
        depth = num / denom

        num = (depth - distance) * tan_alp_w + distance * tan_alp_a
        denom = depth * tan_alp_w

        mask = alp_w < (np.pi / 180 * 0.1)
        denom[mask] = np.nan
        r_a = r_inf * num / denom
        r_a[mask] = r_inf[mask]

        x, y = RDC_RANGE.polar2cartesian(r_a, theta)
        return x, y

    @staticmethod
    def comp_refra_dist_map(x, y, z1, z2, distance, ita):
        """
        计算归一化坐标在折射作用下所对应的畸变坐标
        :param x: 归一化x坐标
        :param y: 归一化y坐标
        :param d0: 视深
        :param distance: 光心到交界面的距离
        :param ita: 水相对于空气的折射率
        :return: 畸变坐标xd, yd
        """
        assert 0 < z1 < z2, 'wrong depth range'

        r_a, theta = RDC_RANGE.cartesian2polar(x, y)
        # ita = mu_w / mu_a
        if np.isfinite(z2):
            r_inf, is_valid = RDC_RANGE._fixed_pointed_iteration_2(r_a, z1, z2, distance, ita=ita)
        else:
            r_inf = r_a

        alp_inf = np.arcsin(ita * np.sin(np.arctan(r_inf)))
        r_w = np.tan(alp_inf)

        xd, yd = RDC_RANGE.polar2cartesian(r_w, theta)
        return xd, yd

    @staticmethod
    def _fixed_pointed_iteration_2(r_a, z1, z2, dist, ita=1.33, iters=10, eplison=1e-5):
        assert iters > 0, "wrong parameters"

        r_inf = r_a
        for i in range(iters):
            tan_alp_w = r_inf
            alp_w = np.arctan(tan_alp_w)
            # alp_a = np.arcsin(ita * np.sin(alp_w))
            tan_alp_a = np.tan(np.arcsin(ita * np.sin(alp_w)))

            # 计算最优视深z0
            num = 2 * z1 * z2 / dist * tan_alp_w + (tan_alp_a - tan_alp_w) * (z1 + z2)
            denom = (z1 + z2) / dist * tan_alp_w + 2 * (tan_alp_a - tan_alp_w)
            z0 = num / denom
            # 剔除tan_alp_a和tan_alp_w过小的点
            mask1 = alp_w < (np.pi / 180 * 0.1)
            denom = (z0 - dist) * tan_alp_w + dist * tan_alp_a
            denom[mask1] = np.nan
            num = z0 * tan_alp_w
            # 不动点迭代法求解r_inf
            r_inf = r_a * num / denom
            r_inf[mask1] = r_a[mask1]

        # check
        tan_alp_w = r_inf
        alp_w = np.arctan(tan_alp_w)
        # alp_a = np.arcsin(ita * np.sin(alp_w))
        tan_alp_a = np.tan(np.arcsin(ita * np.sin(alp_w)))
        denom = (z0 - dist) * tan_alp_w + dist * tan_alp_a
        num = z0 * tan_alp_w
        error = r_a * num - r_inf * denom
        is_valid = error < eplison
        return r_inf, is_valid

    @staticmethod
    def cartesian2polar(x, y):
        """直角坐标转为极坐标"""
        r = np.sqrt(x ** 2 + y ** 2)
        theta = np.arctan2(y, x)
        return r, theta

    @staticmethod
    def polar2cartesian(r, theta):
        """极坐标转为直角坐标"""
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return x, y


if __name__ == "__main__":
    from calib.underwater.camera import RefraCamera
    from calib.underwater.utils import getIntrinsicMat, Vector, compute_xoy_plane, lines_intersect_plane

    np.random.seed(127)

    normal = np.array([0, 0, 1]).reshape(3, 1)
    normal = normal / np.linalg.norm(normal)
    dist = 20
    print("normal vector of interface is: \n", normal)
    print("distance from camera center to interface is:\n", dist)

    mu_a, mu_w = 1.0, 1.33
    K = getIntrinsicMat(fx=830.0, fy=830.0, ax=0.0, ay=0.0)


    def generate_data(cam_extrinsic, noise_scale=0.5):
        data = []
        for img_id, (R, tv) in enumerate(cam_extrinsic):
            print("rotate matrix of image {} is: \n".format(img_id), R)
            print("transform vector of image {} is: \n".format(img_id), tv)
            camera_model = RefraCamera(dist=dist, normal_v=normal, mu_w=mu_w, mu_a=mu_a,
                                       cam_intri=K, cam_rot=R, cam_trans=tv)

            x_pixel = [[i, j] for i in range(-200, 200, 60) for j in range(-200, 200, 60)]
            x_pixel = np.array(x_pixel).T
            Q, vw = camera_model.back_proj(x_pixel)

            z_zero_plane = compute_xoy_plane(camera_model.R, camera_model.tv)
            x_cam = lines_intersect_plane(Q, vw, z_zero_plane)
            x_world = RefraCamera.camera2world(x_cam=x_cam, rot=camera_model.R, trans=camera_model.tv)

            noise = np.random.normal(0, noise_scale, x_pixel.shape)
            x_pixel_n = x_pixel + noise
            data.append([x_world, x_pixel_n])

        return data


    omega = np.array([0, 0, 0]).reshape(3, 1)
    R1 = Vector.rodrigues(omega)
    tv1 = np.array([-60, 80, 150]).reshape(3, 1)

    data = generate_data([[R1, tv1]])
    for xw, xp in data:
        xa = K @ (R1 @ xw + tv1)
        xa = xa[0:2, :] / xa[2, :]
        for j in range(xw.shape[1]):
            pw = xw[:, j].reshape(1, 1, 3)
            pp = xp[:, j].reshape(1, 1, 2)
            pa = xa[:, j].reshape(1, 1, 2)

            pp_est = RDC.comp_backward_map(pa, K, np.zeros(1), K, dist, 150)
            pa_est = RDC.comp_forward_map(pp, K, np.zeros(1), K, dist, 150)
