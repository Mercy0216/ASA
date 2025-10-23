import cv2
import numpy as np

def calculate_l0_norm(image1_path, image2_path):
    # 读取图像
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)

    # 计算L0范数
    l0_norm = np.count_nonzero(image1 != image2)

    return l0_norm

def calculate_l2_norm(image1_path, image2_path):
    # 读取图像
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)

    # 将图像转换为灰度图
    # gray_image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    # gray_image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    # print(type(gray_image1))
    # print(gray_image1.shape)
    # 计算L2范数
    l2_norm = np.linalg.norm(image1 - image2)

    return l2_norm

def calculate_linf_norm(image1_path, image2_path):
    # 读取图像
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)

    # 将图像转换为灰度图
    gray_image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray_image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    # 计算L∞范数
    linf_norm = np.max(np.abs(image1 - image2))

    return linf_norm

# 图片路径
image1_path = 'demo/2.png'
image2_path = 'demo/3.png'

# 计算L0范数
l0_norm = calculate_l0_norm(image1_path, image2_path)

# 计算L2范数
l2_norm = calculate_l2_norm(image1_path, image2_path)

# 计算L∞范数
linf_norm = calculate_linf_norm(image1_path, image2_path)

# 输出范数结果
print(f"L0 norm: {l0_norm}")
print(f"L2 norm: {l2_norm}")
print(f"L∞ norm: {linf_norm}")