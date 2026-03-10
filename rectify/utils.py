import numpy as np
import cv2
from rectify.refraction import RDC


class Vector:
    @staticmethod
    def cross3d(a, b):
        """
        计算向量叉乘
        :param a: 向量组, 3xn, 当n=1时,广播数组
        :param b: 向量组, 3xn
        :return: 向量c, 3xn
        """
        na, nb = a.shape[1], b.shape[1]
        n = max(na, nb)
        if n == 1:
            a = np.squeeze(a)
            b = np.squeeze(b)
            return np.cross(a, b).reshape([3, 1])
        elif na == 1:
            a = np.repeat(a, n, axis=1)
        elif nb == 1:
            b = np.repeat(b, n, axis=1)
        return np.cross(a, b, axisa=0, axisb=0).T

    @staticmethod
    def cross2d(a, b):
        """
        计算向量叉乘
        :param a: 向量组, 2xn, 当n=1时,广播数组
        :param b: 向量组, 2xn
        :return: 向量c, 1xn
        """
        na, nb = a.shape[1], b.shape[1]
        n = max(na, nb)
        if n == 1:
            a = np.squeeze(a)
            b = np.squeeze(b)
            return np.cross(a, b)
        elif na == 1:
            a = np.repeat(a, n, axis=1)
        elif nb == 1:
            b = np.repeat(b, n, axis=1)
        return np.cross(a, b, axisa=0, axisb=0).T

    @staticmethod
    def inner(a, b):
        """
        计算向量内积
        :param a: 向量组, 3xm
        :param b: 向量组, 3xn
        :return: 矩阵c, mxn, 其中, c[i, j] = inner(a[:,i], b[:,j])
        """
        c = np.inner(a.T, b.T)
        na, nb = a.shape[1], b.shape[1]
        if na == 1 and nb == 1:
            c = np.squeeze(c)
        return c

    @staticmethod
    def convert2homo(x):
        """
        转换为齐次坐标
        :param x: 一组欧式坐标, 维度3xn, 其中n为需要转换的坐标数
        :return: 齐次坐标
        """
        n = x.shape[1]
        x_homo = np.concatenate([x, np.ones([1, n])], axis=0)
        return x_homo

    @staticmethod
    def hat_operator(v):
        """
        将向量通过帽运算转换为反对称矩阵
        :param v: 向量, 3x1
        :return:  反对称矩阵
        """
        v = np.squeeze(v)
        v1, v2, v3 = v[0], v[1], v[2]
        v_hat = np.array([[0, -v3, v2],
                          [v3, 0, -v1],
                          [-v2, v1, 0]])
        return v_hat

    @staticmethod
    def vee_operator(m):
        """
        将反对称矩阵通过Vee运算转换向量
        :param m: 反对称矩阵, 3x3
        :return: 向量, 3x1
        """
        v1, v2, v3 = -m[1, 2], m[0, 2], -m[0, 1]
        v = np.array([v1, v2, v3]).reshape(3, 1)
        return v

    @staticmethod
    def rodrigues(omg, epsilon=1e-6):
        """
        利用rodrigues公式, 将向量转换为旋转矩阵
        :param omg: 向量, 3x1
        :param epsilon: 当一个数小于epsilon时, 则认为该数为零
        :return: 旋转矩阵R, 3x3
        """
        theta = np.linalg.norm(omg)
        if theta < epsilon:
            return np.eye(3, 3)
        else:
            omega = omg / theta
            alpha = np.cos(theta)
            beta = np.sin(theta)
            gamma = 1 - alpha
            A = omega @ omega.T
            omegav = Vector.hat_operator(omega)
            R = alpha * np.eye(3, 3) + beta * omegav + gamma * A
            return R

    @staticmethod
    def logarithm(R):
        """
        用指数坐标表示一个旋转矩阵
        :param R: 旋转矩阵, 3x3
        :return: 指数坐标om, 3x1
        """
        theta = np.arccos((np.trace(R) - 1) / 2)
        if theta < 1e-6:
            return np.zeros((3, 1))

        w1 = R[2, 1] - R[1, 2]
        w2 = R[0, 2] - R[2, 0]
        w3 = R[1, 0] - R[0, 1]
        om = np.array([w1, w2, w3]).reshape(3, 1)
        om = om * theta / np.sin(theta) / 2
        return om

    @staticmethod
    def is_colinear(v1, v2):
        """
        判断两向量是否线性相关
        :param v1: 向量, 维度nx1
        :param v2: 向量, 维度nx1
        :return: 若两向量线性相关, 返回True
        """
        v1 = np.array(v1).reshape(-1)
        v2 = np.array(v2).reshape(-1)
        if Vector.all_zeros(v1) or Vector.all_zeros(v2):
            return True
        v1_norm_sq = np.inner(v1, v1)
        v2_norm_sq = np.inner(v2, v2)
        v12_cross = np.inner(v1, v2)
        cos_theta = v12_cross ** 2 / (v1_norm_sq * v2_norm_sq)
        if np.isclose(cos_theta, 1):
            return True
        else:
            return False

    @staticmethod
    def all_zeros(m):
        """
        判断向量或矩阵中的所有元素是否全为零
        :param m: 向量或矩阵
        :return: 若向量或矩阵中的所有元素全为零, 返回True
        """
        mt = np.array(m)
        flag = np.allclose(mt, np.zeros(mt.shape))
        return flag


def comp_project_map(map1, map2, rmat, new_camera_matrix):
    x = map1 * rmat[0, 0] + map2 * rmat[0, 1] + rmat[0, 2]
    y = map1 * rmat[1, 0] + map2 * rmat[1, 1] + rmat[1, 2]
    z = map1 * rmat[2, 0] + map2 * rmat[2, 1] + rmat[2, 2]

    x = x / z
    y = y / z

    fx, fy, cx, cy = new_camera_matrix[0, 0], new_camera_matrix[1, 1], \
        new_camera_matrix[0, 2], new_camera_matrix[1, 2]

    new_map1 = (x * fx + cx).astype(np.float32)
    new_map2 = (y * fy + cy).astype(np.float32)
    return new_map1, new_map2


def project_points(object_points, rmat, tvec, camera_matrix, dist_coeffs):
    """
    将像点投影到新的图像平面上
    :param object_points: 像点坐标, 3xn, 其中n为像点数
    :param camera_matrix: 相机内参矩阵, 3x3
    :param dist_coeffs: 相机畸变系数, 1x5或5x1
    :param new_camera_matrix: 新相机的内参矩阵, 3x3
    :param rmat: 旋转矩阵, 3x3
    :param tvec: 平移矢量, 3x1
    :return:
    """
    k = np.zeros(13)
    dist_coeffs = np.array(dist_coeffs).reshape(-1, 1)
    for i in range(dist_coeffs.size):
        k[i] = dist_coeffs.item(i)
    fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]

    image_points = np.zeros((2, object_points.shape[1]))
    for i in range(object_points.shape[1]):
        X, Y, Z = object_points[0, i], object_points[1, i], object_points[2, i]

        x = X * rmat[0, 0] + Y * rmat[0, 1] + Z * rmat[0, 2] + tvec.item(0)
        y = X * rmat[1, 0] + Y * rmat[1, 1] + Z * rmat[1, 2] + tvec.item(1)
        z = X * rmat[2, 0] + Y * rmat[2, 1] + Z * rmat[2, 2] + tvec.item(2)

        x = x / z
        y = y / z

        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        a1 = 2 * x * y
        a2 = r2 + 2 * x * x
        a3 = r2 + 2 * y * y
        cdist = 1 + k[0] * r2 + k[1] * r4 + k[4] * r6
        icdist2 = 1. / (1 + k[5] * r2 + k[6] * r4 + k[7] * r6)
        xd0 = x * cdist * icdist2 + k[2] * a1 + k[3] * a2 + k[8] * r2 + k[9] * r4
        yd0 = y * cdist * icdist2 + k[2] * a3 + k[3] * a1 + k[10] * r2 + k[11] * r4
        # 转换为像素坐标系

        u = xd0 * fx + cx
        v = yd0 * fy + cy
        image_points[0, i], image_points[1, i] = u, v
    return image_points


def icvGetRectangle(img_size, camera_matrix, dist_coeffs, new_camera_matrix, dist, depth, R):
    """

    :param img_size: (width, height)
    :param camera_matrix:
    :param dist_coeffs:
    :param new_camera_matrix:
    :param dist:
    :param depth:
    :param R:
    :return:
    """
    N = 9
    height, width = img_size[1], img_size[0]

    pts = np.zeros([2, N * N])
    k = 0
    for j in range(N):
        for i in range(N):
            pts[0, k], pts[1, k] = width / (N - 1) * i, height / (N - 1) * j
            k = k + 1

    pts = RDC.undistort_points(pts, camera_matrix, dist_coeffs, np.eye(3), dist, depth)
    pts = Vector.convert2homo(pts)
    pts = project_points(pts, R, np.zeros(3), new_camera_matrix, 0)

    ix0, ix1, iy0, iy1 = -np.inf, np.inf, -np.inf, np.inf
    ox0, ox1, oy0, oy1 = np.inf, -np.inf, np.inf, -np.inf

    k = 0
    for j in range(N):
        for i in range(N):
            x, y = pts[0, k], pts[1, k]
            ox0 = min(ox0, x)
            ox1 = max(ox1, x)
            oy0 = min(oy0, y)
            oy1 = max(oy1, y)

            if i == 0:
                ix0 = max(ix0, x)
            elif i == N - 1:
                ix1 = min(ix1, x)
            if j == 0:
                iy0 = max(iy0, y)
            elif j == N - 1:
                iy1 = min(iy1, y)
            k = k + 1
    inner = [ix0, iy0, ix1 - ix0, iy1 - iy0]
    outer = [ox0, oy0, ox1 - ox0, oy1 - oy0]

    return inner, outer


def draw_image_pair(image_L, image_R, is_vertical=False):
    canvas_shape = [1280, 960]
    hi, wi = image_L.shape[0], image_L.shape[1]
    if not is_vertical:
        scale = min(canvas_shape[0] / 2 / wi, canvas_shape[1] / hi)
        wc = round(wi * scale) * 2
        hc = round(hi * scale)
        canvas = np.concatenate([image_L, image_R], axis=1)

    else:
        scale = min(canvas_shape[0] / wi, canvas_shape[1] / 2 / hi)
        wc = round(wi * scale)
        hc = round(hi * scale) * 2
        canvas = np.concatenate([image_L, image_R], axis=0)

    canvas = cv2.resize(canvas, [wc, hc], interpolation=cv2.INTER_AREA)
    # draw lines
    if not is_vertical:
        step = round(hc / 16)
        for i in range(0, hc, step):
            cv2.line(canvas, (0, i), (wc, i), (0, 255, 0))
    else:
        step = round(wc / 16)
        for i in range(0, hc, step):
            cv2.line(canvas, (0, i), (hc, i), (0, 255, 0))
    return canvas
    # cv2.imshow("stereo", canvas)
    # cv2.waitKey(0)
    # if not is_vertical:
    #     w = canvas.shape[1] // 2
    #     return canvas[:, :w], canvas[:, w:]
    # else:
    #     h = canvas.shape[0] // 2
    #     return canvas[:h, :], canvas[h:, :]
