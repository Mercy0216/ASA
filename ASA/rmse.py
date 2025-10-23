import os

import cv2
import numpy as np

def calculate_mse(image1, image2):
    # 计算均方误差 (MSE)
    mse = np.mean((image1 - image2) ** 2)
    return mse

def calculate_psnr(image1, image2):
    # 计算峰值信噪比 (PSNR)
    mse = calculate_mse(image1, image2)
    psnr = 10 * np.log10((255**2) / mse)
    return psnr

def calculate_histogram_similarity(image1, image2):
    # 计算直方图相似性
    hist1 = cv2.calcHist([image1], [0], None, [256], [0, 256])
    hist2 = cv2.calcHist([image2], [0], None, [256], [0, 256])
    similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    return similarity

def calculate_image_similarity(image1_path, image2_path):
    # 读取图像
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)

    # 将图像转换为灰度图
    gray_image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray_image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    # 计算均方误差 (MSE)
    mse = calculate_mse(gray_image1, gray_image2)

    # 计算峰值信噪比 (PSNR)
    psnr = calculate_psnr(gray_image1, gray_image2)

    # 计算直方图相似性
    hist_similarity = calculate_histogram_similarity(image1, image2)

    return mse, psnr, hist_similarity

# 图片路径
image1_path = 'demo/2.png'
image2_path = 'demo/3.png'


if __name__ == "__main__":
    org_path = 'D:/desktop/grad-attack-Inception/dataset/images/'
    ASA = 'D:/desktop/exp_img/tran/ASA/'
    ASA_MI_DI_TI = 'D:/desktop/exp_img/tran/ASA_MI_DI_TI/'
    MI_DI_TI_FDA = 'D:/desktop/exp_img/tran/MI_DI_TI_FDA/'
    MI_DI_TI_FIA = 'D:/desktop/exp_img/tran/MI_DI_TI_FIA/'
    MI_DI_TI_NI = 'D:/desktop/exp_img/tran/MI_DI_TI_NI/'
    MI_DI_TI_SI = 'D:/desktop/exp_img/tran/MI_DI_TI_SI/'
    MI_DI_TI_PI = 'D:/desktop/exp_img/tran/MI_DI_TI_PI/'
    MI_DI_TI_VT = 'D:/desktop/exp_img/tran/MI_DI_TI_VT/'
    MI_DI_TI_NRDM = 'D:/desktop/exp_img/tran/MI_DI_TI_NRDM/'
    # MI_DI_TI_NI = 'D:/desktop/exp_img/tran/ASA_MI_DI_TI/'

    file_lists = sorted(os.listdir(org_path))
    print(file_lists)
    mse=0.0
    psnr=0.0
    hist_similarity=0.0
    for em,file in enumerate(file_lists):

        # print(vgg_ap_path+file)
        image1_path = org_path+file
        image2_path = org_path+file
        print(image1_path,image2_path)
        mse_score, psnr_score, hist_similarity_score = calculate_image_similarity(image1_path, image2_path)
        mse = mse + mse_score
        psnr = psnr + psnr_score
        hist_similarity = hist_similarity +hist_similarity_score
#

    print(f"MSE: {mse_score/1000}")
    print(f"PSNR: {psnr_score/1000}")
    print(f"Histogram Similarity: {hist_similarity_score/1000}")
# # 计算图片相似性
# mse_score, psnr_score, hist_similarity_score = calculate_image_similarity(image1_path, image2_path)
#
# # 输出相似性得分
