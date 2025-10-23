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
tf.flags.DEFINE_integer('image_size', 299, 'size of each input images.')

tf.flags.DEFINE_integer('image_resize', 330, 'size of each diverse images.')

tf.flags.DEFINE_float('prob', 0.7, 'Probability of using diverse inputs.')
FLAGS = tf.flags.FLAGS
def random_padding(adv_image):
    original_size = (adv_image.shape[1], adv_image.shape[2])
    resized_factor = np.random.uniform(0.9, 1)
    new_size = (int(adv_image.shape[1]*resized_factor), int(adv_image.shape[2]*resized_factor))
    resized_image = cv2.resize(adv_image[0], (new_size[1], new_size[0]))[np.newaxis, ...]
    new_corner = (int(np.random.uniform(0, original_size[0] - new_size[0])), int(np.random.uniform(0, original_size[1] - new_size[1])))
    new_image = np.zeros(adv_image.shape)
    new_image[0, new_corner[0]:new_corner[0]+new_size[0], new_corner[1]:new_corner[1]+new_size[1], :] = resized_image[0]
    return new_image.astype(adv_image.dtype)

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
    net_name = "InceptionV3"
    start_id = 0
    end_id= 1
    result_dir = 'DI-TI'
    os.makedirs(result_dir, exist_ok=True)
    print('\n' + result_dir, '\n')
    file_lists = sorted(os.listdir(paths['Data']))

    size, pre_pro = load_net(net_name, return_net=False)
    batch_shape = [1, size, size, 3]
    x_input = tf.placeholder(tf.float32, shape=batch_shape)
    x_input_div = input_diversity(x_input)
    eps = 2.0 * 1.6
    bound = 25.5

    kernel = gkern(15, 3).astype(np.float32)
    stack_kernel = np.stack([kernel, kernel, kernel]).swapaxes(2, 0)
    stack_kernel = np.expand_dims(stack_kernel, 3)

    net, _ = load_net(net_name,
                      inp=pre_pro(x_input_div, backend=keras.backend, layers=keras.layers, models=keras.models,
                                  utils=keras.utils))

    prob_tensor = net.output

    f_label = tf.placeholder(tf.int64)
    s_label = tf.placeholder(tf.int64)
    partial_model = Model(inputs=net.inputs, outputs=iutils.keras.graph.pre_softmax_tensors(net.outputs))
    analysis_org = label_sglrp(partial_model, f_label)
    analysis_adv = label_sglrp(partial_model, s_label)
    rmsd = tf.log(tf.reduce_mean(analysis_org) / tf.reduce_mean(analysis_adv))
    # rmsd = tf.reduce_mean(analysis_first)
    # rmsd = tf.reduce_mean(tf.square(analysis_first - analysis_second))

    # rmsd = cos(analysis_org, analysis_adv)
    grad = tf.gradients(rmsd, x_input)[0]
    grad_t = tf.nn.depthwise_conv2d(grad, stack_kernel, strides=[1, 1, 1, 1], padding='SAME')
    initialize_uninitialized(sess)

    for sam_id, file in enumerate(file_lists):
        print(sam_id)
        print(file)
        if sam_id < start_id - 1: continue
        if sam_id >= end_id: break
        iter_done = 0
        sample = process_sample(paths['Data'] + '/' + file, size)
        sample_adv = sample

        pred = sess.run(prob_tensor, feed_dict={x_input: [sample_adv]})

        sorted_indices = np.argsort(pred)  # 排序
        # print(sorted_indices)
        second_index = sorted_indices[0][-88]  # 第二大的下标
        first_index = sorted_indices[0][-1]  # 原始标签

        random_index = np.random.randint(2, 999)

        x_min = np.clip(sample - bound, 0, 255)
        x_max = np.clip(sample + bound, 0, 255)
        g = sess.run(grad_t, feed_dict={x_input: [sample_adv], f_label: first_index, s_label: random_index})

        noise1 = g[0] / np.mean(np.abs(g[0]))
        if np.isnan(noise1[0][0][0]):
            break
        else:
            sample_adv = sample - eps * (noise1)

        sample_adv = np.clip(sample_adv, x_min, x_max)

        while iter_done < 9:

            pred_adv = sess.run(prob_tensor, feed_dict={x_input: [sample_adv]})

            adv_indices = np.argsort(pred_adv)  # 排序
            # print(sorted_indices)
            adv_index = adv_indices[0][-1]  # 对抗标签

            x_min = np.clip(sample_adv - bound, 0, 255)
            x_max = np.clip(sample_adv + bound, 0, 255)

            g = sess.run(grad_t, feed_dict={x_input: [sample_adv], f_label: first_index, s_label: adv_index})

            noise1 = g[0] / np.mean(np.abs(g[0]))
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
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    main()