import os
from copy import deepcopy
import numpy as np
import argparse
import innvestigate.utils as iutils
from keras.models import Model
from keras.preprocessing import image
from keras.utils import to_categorical
import keras
import tensorflow as tf
from numpy import average, dot, linalg
from utils import *
from lrp import *
from transfers import *


def input_diversity(input_tensor):
    rnd = tf.random_uniform((), 299, 330, dtype=tf.int32)
    rescaled = tf.image.resize_images(input_tensor, [rnd, rnd], method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
    h_rem = 330 - rnd
    w_rem = 330 - rnd
    pad_top = tf.random_uniform((), 0, h_rem, dtype=tf.int32)
    pad_bottom = h_rem - pad_top
    pad_left = tf.random_uniform((), 0, w_rem, dtype=tf.int32)
    pad_right = w_rem - pad_left
    padded = tf.pad(rescaled, [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]], constant_values=0.)
    padded.set_shape((input_tensor.shape[0], 330, 330, 3))
    return tf.cond(tf.random_uniform(shape=[1])[0] < tf.constant(0.7), lambda: padded, lambda: input_tensor)

def gkern(kernlen=21, nsig=3):
  """Returns a 2D Gaussian kernel array."""
  import scipy.stats as st

  x = np.linspace(-nsig, nsig, kernlen)
  kern1d = st.norm.pdf(x)
  kernel_raw = np.outer(kern1d, kern1d)
  kernel = kernel_raw / kernel_raw.sum()
  return kernel

def main():
    sess = tf.InteractiveSession()
    # acquire basic information
    labels = {}
    net_name_1 = "VGG19"
    net_name_2 = "ResNet50"
    net_name_3 = "ResNet101"
    net_name_4 = "DenseNet121"
    net_name_main = "InceptionV3"

    start_id = 0
    end_id = 1000
    result_dir = 'many1'
    os.makedirs(result_dir, exist_ok=True)
    print('\n' + result_dir, '\n')
    file_lists = sorted(os.listdir(paths['Data']))

    # load label
    with open(paths['Label'], 'r') as f:
        label_list = f.read().split('\n')
    for item in label_list:
        if item == '': continue
        item = item.split(' ')
        labels[item[0]] = int(item[1])

    size, pre_pro1 = load_net(net_name_1, return_net=False)
    size, pre_pro2 = load_net(net_name_2, return_net=False)
    size, pre_pro3 = load_net(net_name_3, return_net=False)
    size, pre_pro4 = load_net(net_name_4, return_net=False)
    size, pre_pro_main = load_net(net_name_main, return_net=False)

    batch_shape_224 = [1, 224, 224, 3]
    batch_shape_299 = [1, 299, 299, 3]
    # x_input_224 = tf.placeholder(tf.float32, shape=batch_shape_224)
    x_input_299 = tf.placeholder(tf.float32, shape=batch_shape_299)
    x_input_299 = input_diversity(x_input_299)
    x_input_224 = tf.image.resize_images(x_input_299, [224, 224], method=tf.image.ResizeMethod.BILINEAR,
                                         align_corners=False)

    eps = 2.0 * 1.6
    bound = 25.5
    momentum = 1.0
    kernel = gkern(15, 3).astype(np.float32)
    stack_kernel = np.stack([kernel, kernel, kernel]).swapaxes(2, 0)
    stack_kernel = np.expand_dims(stack_kernel, 3)

    net1, _ = load_net(net_name_1,
                       inp=pre_pro1(x_input_224, backend=keras.backend, layers=keras.layers, models=keras.models,
                                    utils=keras.utils))
    net2, _ = load_net(net_name_2,
                       inp=pre_pro2(x_input_224, backend=keras.backend, layers=keras.layers, models=keras.models,
                                    utils=keras.utils))
    net3, _ = load_net(net_name_3,
                       inp=pre_pro3(x_input_224, backend=keras.backend, layers=keras.layers, models=keras.models,
                                    utils=keras.utils))
    net4, _ = load_net(net_name_4,
                       inp=pre_pro4(x_input_224, backend=keras.backend, layers=keras.layers, models=keras.models,
                                    utils=keras.utils))
    net_main, _ = load_net(net_name_main,
                           inp=pre_pro_main(x_input_299, backend=keras.backend, layers=keras.layers,
                                            models=keras.models,
                                            utils=keras.utils))

    prob_tensor_main = net_main.output

    f_label = tf.placeholder(tf.int64)

    s_label = tf.placeholder(tf.int64)

    partial_model1 = Model(inputs=net1.inputs, outputs=iutils.keras.graph.pre_softmax_tensors(net1.outputs))
    analysis_org1 = label_sglrp(partial_model1, f_label)
    analysis_adv1 = label_sglrp(partial_model1, s_label)

    analysis_org1 = tf.image.resize_images(analysis_org1, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)
    analysis_adv1 = tf.image.resize_images(analysis_org1, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)

    partial_model2 = Model(inputs=net2.inputs, outputs=iutils.keras.graph.pre_softmax_tensors(net2.outputs))
    analysis_org2 = label_sglrp(partial_model2, f_label)
    analysis_adv2 = label_sglrp(partial_model2, s_label)
    analysis_org2 = tf.image.resize_images(analysis_org2, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)
    analysis_adv2 = tf.image.resize_images(analysis_adv2, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)

    partial_model3 = Model(inputs=net3.inputs, outputs=iutils.keras.graph.pre_softmax_tensors(net3.outputs))
    analysis_org3 = label_sglrp(partial_model3, f_label)
    analysis_adv3 = label_sglrp(partial_model3, s_label)
    analysis_org3 = tf.image.resize_images(analysis_org3, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)
    analysis_adv3 = tf.image.resize_images(analysis_adv3, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)

    partial_model4 = Model(inputs=net4.inputs, outputs=iutils.keras.graph.pre_softmax_tensors(net4.outputs))
    analysis_org4 = label_sglrp(partial_model4, f_label)
    analysis_adv4 = label_sglrp(partial_model4, s_label)
    analysis_org4 = tf.image.resize_images(analysis_org4, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)
    analysis_adv4 = tf.image.resize_images(analysis_adv4, [299, 299], method=tf.image.ResizeMethod.BILINEAR,
                                           align_corners=False)

    partial_model5 = Model(inputs=net_main.inputs, outputs=iutils.keras.graph.pre_softmax_tensors(net_main.outputs))
    analysis_org5 = label_sglrp(partial_model5, f_label)
    analysis_adv5 = label_sglrp(partial_model5, s_label)

    analysis_org = (
                               5 * analysis_org5 + 1.25 * analysis_org4 + 1.25 * analysis_org3 + 1.25 * analysis_org2 + 1.25 * analysis_org1) / 10
    analysis_adv = (
                               5 * analysis_adv5 + 1.25 * analysis_adv4 + 1.25 * analysis_adv3 + 1.25 * analysis_adv2 + 1.25 * analysis_adv1) / 10

    rmsd = tf.log(tf.reduce_mean(analysis_org) / tf.reduce_mean(analysis_adv))
    # rmsd = tf.reduce_mean(analysis_first)
    # rmsd = tf.reduce_mean(tf.square(analysis_first - analysis_second))
    #
    # # rmsd = cos(analysis_org, analysis_adv)
    grad = tf.gradients(rmsd, x_input_299)[0]
    grad = tf.nn.depthwise_conv2d(grad, stack_kernel, strides=[1, 1, 1, 1], padding='SAME')

    initialize_uninitialized(sess)

    for sam_id, file in enumerate(file_lists):
        print(sam_id)
        # print(file)
        if sam_id < start_id - 1: continue
        if sam_id >= end_id: break
        class_id = labels[file]

        iter_done = 0
        # sample_224 = process_sample(paths['Data'] + '/' + file, 224)
        sample_299 = process_sample(paths['Data'] + '/' + file, 299)
        # x = sess.run(x_input_224,feed_dict={x_input_299: [sample_299]})
        # print(x.shape)
        sample_adv = sample_299
        # print(sample_adv.shape)

        pred = sess.run(prob_tensor_main, feed_dict={x_input_299: [sample_299]})

        # print(pred1)
        # print(np.argsort(pred5)[0][-1],np.argsort(pred4)[0][-1],np.argsort(pred3)[0][-1],np.argsort(pred2)[0][-1],np.argsort(pred1)[0][-1])
        #
        sorted_indices = np.argsort(pred)  # 排序
        # # print(sorted_indices)
        # second_index = sorted_indices[0][-88]  # 第二大的下标
        first_index = sorted_indices[0][-1]  # 原始标签
        #        print(first_index)
        #
        random_index = np.random.randint(2, 999)
        #
        x_min = np.clip(sample_299 - bound, 0, 255)
        x_max = np.clip(sample_299 + bound, 0, 255)
        g = sess.run(grad, feed_dict={x_input_299: [sample_299], f_label: first_index, s_label: random_index})

        noise1 = g[0] / np.mean(np.abs(g[0]))
        noise1 = momentum * g[0] + noise1
        if np.isnan(noise1[0][0][0]):
            break
        else:
            sample_adv = sample_adv - eps * (noise1)

        sample_adv = np.clip(sample_adv, x_min, x_max)

        while iter_done < 9:
            pred_adv = sess.run(prob_tensor_main, feed_dict={x_input_299: [sample_adv]})

            adv_indices = np.argsort(pred_adv)  # 排序
            # print(sorted_indices)
            adv_index = adv_indices[0][-1]  # 对抗标签

            x_min = np.clip(sample_adv - bound, 0, 255)
            x_max = np.clip(sample_adv + bound, 0, 255)

            g = sess.run(grad, feed_dict={x_input_299: [sample_adv], f_label: first_index, s_label: adv_index})

            noise1 = g[0] / np.mean(np.abs(g[0]))
            noise1 = momentum * g[0] + noise1
            if np.isnan(noise1[0][0][0]):
                break
            else:
                sample_adv = sample_adv - eps * (noise1)

            sample_adv = np.clip(sample_adv, x_min, x_max)
            iter_done = iter_done + 1

        def save_imgs(img, path):
            PIL.Image.fromarray(img.astype(np.uint8)).save(path)

        save_imgs(sample_adv, result_dir + '/' + os.path.splitext(file)[0] + '.png')


if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    main()