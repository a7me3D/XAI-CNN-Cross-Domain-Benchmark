import os

import numpy as np
import pandas as pd
import tensorflow as tf

CLASSES = ["NORMAL", "PNEUMONIA"]


def read_split(manifest="splits/pneumonia_split.csv"):
    df = pd.read_csv(manifest)
    return tuple(df[df.split == s].drop(columns="split").reset_index(drop=True) for s in ["train", "val", "test"])


def load_image(path, image_size=(244, 244)):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, image_size)
    return tf.image.rgb_to_grayscale(img)


def make_dataset(data_dir, df, image_size=(244, 244), batch_size=32, shuffle=False, seed=42):
    paths = [os.path.join(data_dir, f) for f in df.file]
    ds = tf.data.Dataset.from_tensor_slices((paths, df.label.astype("float32").to_numpy()[:, None]))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_image(p, image_size), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_images(data_dir, files, image_size=(244, 244)):
    return np.stack([load_image(os.path.join(data_dir, f), image_size).numpy() for f in files])


CLASS_WEIGHTS = {0: 2.0, 1: 0.667}
