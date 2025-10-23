import os

import numpy as np
from PIL import Image
from scipy.signal import convolve2d


def matlab_style_gauss2D(shape=(3, 3), sigma=0.5):
    # 高斯加窗
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2. * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    sumh = h.sum()
    if sumh != 0:
        h /= sumh
    return h


def filter2(x, kernel, mode='same'):
    # 窗口内进行高斯卷积，类似加权平均
    return convolve2d(x, np.rot90(kernel, 2), mode=mode)


def compute_ssim(im1, im2, k1=0.01, k2=0.03, win_size=11, L=255):
    M, N = im1.shape
    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2
    window = matlab_style_gauss2D(shape=(win_size, win_size), sigma=1.5)
    window = window / np.sum(np.sum(window))

    if im1.dtype == np.uint8:
        im1 = np.double(im1)
    if im2.dtype == np.uint8:
        im2 = np.double(im2)

    mu1 = filter2(im1, window, 'valid')
    mu2 = filter2(im2, window, 'valid')
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = filter2(im1 * im1, window, 'valid') - mu1_sq
    sigma2_sq = filter2(im2 * im2, window, 'valid') - mu2_sq
    sigmal2 = filter2(im1 * im2, window, 'valid') - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigmal2 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return np.mean(np.mean(ssim_map))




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
    ssim = 0
    for em,file in enumerate(file_lists):
        print(org_path+file)
        # print(vgg_ap_path+file)
        image1 = Image.open(org_path+file)
        image2 = Image.open(MI_DI_TI_PI+file)
        ssim = ssim + compute_ssim(np.array(image1.resize((440, 440), Image.ANTIALIAS).convert('L'), 'f'),
                           np.array(image2.resize((440, 440), Image.ANTIALIAS).convert('L'), 'f'))
    print(ssim/1000)

