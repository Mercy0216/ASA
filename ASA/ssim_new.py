import os

from skimage.metrics import structural_similarity as ssim
from skimage import io

def calculate_ssim(image1_path, image2_path):
    # 读取图像
    image1 = io.imread(image1_path, as_gray=True)
    image2 = io.imread(image2_path, as_gray=True)

    # 计算结构化相似性指数 (SSIM)
    similarity = ssim(image1, image2)

    return similarity

# 图片路径
image1_path = 'demo/3.png'
image2_path = 'demo/3.png'

# 计算图片相似性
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
    all_ssim = 0.0

    for em,file in enumerate(file_lists):

        # print(vgg_ap_path+file)
        image1_path = org_path+file
        image2_path = MI_DI_TI_NRDM+file
        # print(image1_path,image2_path)
        similarity_score = calculate_ssim(image1_path, image2_path)
        print(image1_path,similarity_score)
        all_ssim = all_ssim + similarity_score
        # print(all_ssim)


    print(f"The similarity score is: {all_ssim/1000}")



# 输出相似性得分
