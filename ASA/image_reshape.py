import tensorflow as tf
import matplotlib.pyplot as plt
import os
# 读取图像的原始数据
# image_raw_data = tf.gfile.FastGFile("./images/000b7d55b6184b08.png", 'rb').read()
file = 'TI_VGG19/'
with tf.Session() as sess:
    file_name_list = os.listdir(r'D:\desktop\fsdownload\first-second_1')
    print(file_name_list)
    for image_name in file_name_list:
        print(image_name)
        image_raw_data = tf.gfile.FastGFile('D:/desktop/fsdownload/first-random/'+image_name, 'rb').read()

        #将图像使用jpeg的格式解码从而得到图像对应的三维矩阵，解码之后的结果为一个张量
        img_data = tf.image.decode_png(image_raw_data)
        #输出解码之后的三维矩阵
        #print (img_data.eval())
        #使用pyplot工具可视化得到的图像

        #调整图像大小
        resized = tf.image.resize_images(img_data,[299, 299], method=0)
        #print (resized.eval())
        #image.encode_png函数接受的数据类型为uint8，因此需要转换数据类型
        retype = tf.cast(resized, tf.uint8)

        #重新编码图像
        encoder_image = tf.image.encode_png(retype)
        with tf.gfile.GFile('D:/desktop/exp_img/resnet101/first-random/'+image_name, 'wb') as f:
            f.write(encoder_image.eval())


