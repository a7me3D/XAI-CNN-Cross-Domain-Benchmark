import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

try:
    import rasterio
except ImportError:
    rasterio = None


def read_tif(path):
    with rasterio.open(path) as src:
        return src.read().astype(np.float64)


def train_stats(data_dir, cache="splits/eurosat_train_stats.json"):
    if os.path.exists(cache):
        with open(cache) as f:
            stats = json.load(f)
        return np.array(stats["means"], np.float32), np.array(stats["stds"], np.float32)
    df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    total, total_sq, count = 0.0, 0.0, 0
    for fname in tqdm(df.Filename, desc="EuroSAT train statistics"):
        arr = read_tif(os.path.join(data_dir, fname)).reshape(13, -1)
        total = total + arr.sum(axis=1)
        total_sq = total_sq + (arr ** 2).sum(axis=1)
        count += arr.shape[1]
    means = total / count
    stds = np.sqrt(total_sq / count - means ** 2)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w") as f:
        json.dump({"source": "train.csv", "files": len(df), "pixels": count,
                   "means": means.tolist(), "stds": stds.tolist()}, f, indent=1)
    return means.astype(np.float32), stds.astype(np.float32)


class EuroSATMultiTFLoader:
    def __init__(self, csv_file, data_dir, means, stds, batch_size=64, img_size=(64, 64), num_bands=13,
                 class_map=None, augment=False, tfrecord_dir="data/tfrecords/eurosat_trainstats"):
        self.df = pd.read_csv(csv_file)
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.img_size = img_size
        self.num_bands = num_bands
        self.augment = augment
        self.num_classes = len(self.df["ClassName"].unique())
        self.csv_file = csv_file
        self.tfrecord_dir = tfrecord_dir
        self.global_means, self.global_stds = means, stds

        if class_map is None:
            self.class_map = {name: idx for idx, name in enumerate(sorted(self.df["ClassName"].unique()))}
        else:
            self.class_map = class_map

        self.filepaths = [os.path.join(data_dir, fname) for fname in self.df["Filename"]]
        self.labels = [self.class_map[class_name] for class_name in self.df["ClassName"]]
        self._create_tfrecords()

    def get_image_path(self, index):
        return self.filepaths[index]

    def _create_tfrecords(self):
        split_name = os.path.basename(self.csv_file).split(".")[0]
        os.makedirs(self.tfrecord_dir, exist_ok=True)
        self.tfrecord_path = os.path.join(self.tfrecord_dir, f"{split_name}.tfrecord")
        if os.path.exists(self.tfrecord_path):
            return

        with tf.io.TFRecordWriter(self.tfrecord_path) as writer:
            for _, row in tqdm(self.df.iterrows(), total=len(self.df), desc=f"TFRecord {split_name}"):
                img = read_tif(os.path.join(self.data_dir, row["Filename"])).astype(np.float32)
                img = (img - self.global_means[:, None, None]) / (self.global_stds[:, None, None] + 1e-6)
                feature = {
                    "image": tf.train.Feature(bytes_list=tf.train.BytesList(value=[img.tobytes()])),
                    "shape": tf.train.Feature(int64_list=tf.train.Int64List(value=img.shape)),
                    "label": tf.train.Feature(int64_list=tf.train.Int64List(value=[self.class_map[row["ClassName"]]])),
                }
                writer.write(tf.train.Example(features=tf.train.Features(feature=feature)).SerializeToString())

    def _parse_tfrecord(self, example):
        feature_description = {
            "image": tf.io.FixedLenFeature([], tf.string),
            "shape": tf.io.FixedLenFeature([3], tf.int64),
            "label": tf.io.FixedLenFeature([], tf.int64),
        }
        example = tf.io.parse_single_example(example, feature_description)
        img = tf.io.decode_raw(example["image"], tf.float32)
        img = tf.reshape(img, example["shape"])
        img = tf.transpose(img, [1, 2, 0])
        img = tf.image.resize(img, self.img_size)
        if self.augment:
            img = self._augment_image(img)
        label = tf.one_hot(example["label"], depth=self.num_classes)
        return img, label

    def _augment_image(self, img):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.rot90(img, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
        img = tf.image.random_brightness(img, max_delta=0.1)
        img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
        noise = tf.random.normal(shape=tf.shape(img), mean=0.0, stddev=0.01)
        return img + noise

    def get_dataset(self, shuffle=True):
        dataset = tf.data.TFRecordDataset(self.tfrecord_path)
        dataset = dataset.map(self._parse_tfrecord, num_parallel_calls=tf.data.AUTOTUNE)
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(self.filepaths), reshuffle_each_iteration=True)
        dataset = dataset.batch(self.batch_size)
        return dataset.prefetch(tf.data.AUTOTUNE)

    def print_dataset_info(self, dataset):
        print(f"Samples: {len(self.filepaths)} | Classes: {self.num_classes} | Batch size: {self.batch_size}")
        for images, labels in dataset.take(1):
            print(f"Image batch: {images.shape} | Label batch: {labels.shape}")


def preprocess_input(img_path, global_means, global_stds):
    img = np.transpose(read_tif(img_path).astype(np.float32), (1, 2, 0))
    img = (img - global_means[None, None, :]) / (global_stds[None, None, :] + 1e-6)
    return np.expand_dims(img, axis=0)


def load_images(data_dir, files, means, stds):
    return np.concatenate([preprocess_input(os.path.join(data_dir, f), means, stds) for f in files])
