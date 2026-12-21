import os

import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def read_split(manifest="splits/leaf_split.csv"):
    df = pd.read_csv(manifest)
    return tuple(df[df.split == s].drop(columns="split").reset_index(drop=True) for s in ["train", "val", "test"])


def create_image_data_generator(is_training):
    if is_training:
        return ImageDataGenerator(
            rescale=1. / 255,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            brightness_range=(0.8, 1.2),
            fill_mode="nearest",
        )
    return ImageDataGenerator(rescale=1. / 255)


def create_data_generators(data_dir, train_df, val_df, test_df, image_size=64, batch_size=64):
    classes = sorted(train_df["Disease Type"].unique())

    def flow(df, is_training):
        return create_image_data_generator(is_training).flow_from_dataframe(
            directory=data_dir, dataframe=df, x_col="File", y_col="Disease Type",
            target_size=(image_size, image_size), batch_size=batch_size,
            classes=classes, class_mode="categorical", shuffle=is_training)

    return flow(train_df, True), flow(val_df, False), flow(test_df, False)


def preprocess_input(img_path, target_size=(64, 64)):
    img = keras_image.load_img(img_path, target_size=target_size, interpolation="nearest")
    return np.expand_dims(keras_image.img_to_array(img) / 255.0, axis=0)


def load_images(data_dir, files, image_size=64):
    return np.concatenate([preprocess_input(os.path.join(data_dir, f), (image_size, image_size)) for f in files])
