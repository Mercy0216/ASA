from keras.models import Model
import numpy as np
import innvestigate.utils as iutils
import os
from keras.preprocessing.image import img_to_array, load_img
import tensorflow as tf
import PIL.Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import cv2

from interpreters import SGLRP, CLRP, LRP, GBP
from utils import *


def visualize_lrp(analysis, size=440, get_signature=False):
    if get_signature: return cv2.resize(analysis / np.max(np.abs(analysis)) * 255, (size, size))
    heatmap(analysis.sum(axis=2))
    buffer_path = str(time.time() + np.random.choice(range(1000))).replace('.', '') + '.png'
    plt.savefig(buffer_path)
    img = PIL.Image.open(buffer_path).convert('RGB')
    os.remove(buffer_path)
    plt.clf()
    return cv2.resize(np.array(img)[18:458, 100:540, ...], (size, size))


def build_lrp(partial_model, out=None, out_ori=None):
    indics_ori = tf.constant(0)
    out_modified  = tf.constant(0)
    inp = partial_model.input
    if out is None:
        assert out_ori is None
        out = partial_model.output
    if out_ori is not None:
        indics_ori = tf.argmax(out_ori[0])
        out_modified = tf.where(tf.equal(tf.range(1000), tf.cast(indics_ori, tf.int32)), tf.zeros(1000), out[0])
        target_id = tf.argmax(out_modified)
    else:
        target_id = tf.argmax(out[0])

    analyzer = SGLRP(partial_model, target_id=target_id, relu=True, low=tf.reduce_min(inp), high=tf.reduce_max(inp))
    analysis = analyzer.analyze(inp)
    # return analysis[0], target_id
    # return indics_ori, out_modified, target_id
    return analysis[0]

def label_sglrp(partial_model, pred_label=None):
    inp = partial_model.input
    target_id = pred_label

    analyzer = SGLRP(partial_model, target_id=target_id, relu=True, low=tf.reduce_min(inp), high=tf.reduce_max(inp))
    # analyzer = CLRP(partial_model, target_id=target_id, relu=True, low=tf.reduce_min(inp), high=tf.reduce_max(inp))
    analysis = analyzer.analyze(inp)
    # return analysis[0], target_id
    # return indics_ori, out_modified, target_id
    return analysis[0]

def label_clrp(partial_model, pred_label=None):
    inp = partial_model.input
    target_id = pred_label

    # analyzer = SGLRP(partial_model, target_id=target_id, relu=True, low=tf.reduce_min(inp), high=tf.reduce_max(inp))
    analyzer = CLRP(partial_model, target_id=target_id, relu=True, low=tf.reduce_min(inp), high=tf.reduce_max(inp))
    analysis = analyzer.analyze(inp)
    # return analysis[0], target_id
    # return indics_ori, out_modified, target_id
    return analysis[0]

def label_lrp(partial_model, pred_label=None):
    inp = partial_model.input
    target_id = pred_label

    analyzer = LRP(partial_model, target_id=target_id)
    # analyzer = CLRP(partial_model, target_id=target_id, relu=True, low=tf.reduce_min(inp), high=tf.reduce_max(inp))
    analysis = analyzer.analyze(inp)
    # return analysis[0], target_id
    # return indics_ori, out_modified, target_id
    return analysis[0]

def label_gbp(partial_model, pred_label=None):
    inp = partial_model.input
    target_id = pred_label

    analyzer = GBP(partial_model, target_id=target_id, relu=True)
    # analyzer = CLRP(partial_model, target_id=target_id, relu=True, low=tf.reduce_min(inp), high=tf.reduce_max(inp))
    analysis = analyzer.analyze(inp)
    # return analysis[0], target_id
    # return indics_ori, out_modified, target_id
    return analysis[0]

def test_lrp():
    file_path = 'D:/desktop/DAmageNet-master/ILSVRC2012_img_val'
    file_lists = sorted(os.listdir(file_path))

    for net_name in ['VGG19', 'ResNet50', 'DenseNet169','InceptionV3']:

        for i in range(0,40):
            start_id = 25 * i
            end_id = 25 * i + 25
            print(start_id)
            sess = tf.InteractiveSession()
            model, preprocess_input = load_net(net_name)

            for sam_id, image in enumerate(file_lists):
                # stop condition
                if sam_id < start_id - 1: continue
                if sam_id >= end_id: break

                analysis = build_lrp(Model(inputs=model.inputs, outputs=iutils.keras.graph.pre_softmax_tensors(model.outputs), name=model.name + '_partial'))

                image_size = int(model.input.shape[1])
                image_imagenet = preprocess_input(process_sample(file_path+'/'+image, image_size))
                # image_damagenet = preprocess_input(process_sample('demo/2.png', image_size))

                plot = Plot('.', n_img_x=1, img_w=440, img_h=440, img_c=3)
                plot.add_image(visualize_lrp(sess.run(analysis, {model.input: [image_imagenet]})))
                # plot.add_image(visualize_lrp(sess.run(analysis, {model.input: [image_damagenet]})))
                img_path = 'demo/'+net_name + '/' + image
                plot.save_images(img_path)

                print('\n', img_path, '\n')
            sess.close()



if __name__ == '__main__':
    test_lrp()







