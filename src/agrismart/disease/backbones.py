"""Pretrained image networks (ImageNet weights) the disease model can be built on.

Each takes images with pixel values 0..255; `preprocess` does the network's own scaling
(EfficientNet, MobileNetV3 and ConvNeXt scale inside the network, so theirs is a no-op).
"""
from __future__ import annotations

from dataclasses import dataclass

from agrismart.config import IMAGE_SIZE


@dataclass(frozen=True)
class Backbone:
    name: str
    description: str

    def build(self, weights: str = "imagenet"):
        import tensorflow as tf

        A = tf.keras.applications
        shape = IMAGE_SIZE + (3,)
        builders = {
            "MobileNetV2": lambda: A.MobileNetV2(input_shape=shape, include_top=False, weights=weights),
            "MobileNetV3Large": lambda: A.MobileNetV3Large(input_shape=shape, include_top=False, weights=weights),
            "EfficientNetB0": lambda: A.EfficientNetB0(input_shape=shape, include_top=False, weights=weights),
            "EfficientNetV2B0": lambda: A.EfficientNetV2B0(input_shape=shape, include_top=False, weights=weights),
            "ConvNeXtTiny": lambda: A.ConvNeXtTiny(input_shape=shape, include_top=False, weights=weights),
        }
        return builders[self.name]()

    def preprocess(self, x):
        import tensorflow as tf

        if self.name == "MobileNetV2":
            return tf.keras.applications.mobilenet_v2.preprocess_input(x)
        return x


BACKBONES = {b.name: b for b in [
    Backbone("MobileNetV2", "the original model's network: small and fast (2018)"),
    Backbone("MobileNetV3Large", "newer phone-sized network (2019)"),
    Backbone("EfficientNetB0", "accurate for its size (2019)"),
    Backbone("EfficientNetV2B0", "faster-training EfficientNet (2021)"),
    Backbone("ConvNeXtTiny", "large modern network, about 10x the computation (2022)"),
]}
