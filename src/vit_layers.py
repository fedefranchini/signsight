"""Layer custom del Mini-ViT (notebook 03), registrati come serializzabili
per poter ricaricare il modello in qualsiasi notebook senza passare custom_objects."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="signsight")
class PatchEmbedding(layers.Layer):
    def __init__(self, patch_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.projection = layers.Conv2D(embed_dim, patch_size, strides=patch_size, padding="valid")
        self.flatten = layers.Reshape(target_shape=(-1, embed_dim))

    def call(self, x):
        return self.flatten(self.projection(x))

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size, "embed_dim": self.embed_dim})
        return config


@keras.utils.register_keras_serializable(package="signsight")
class PatchPositionalEmbedding(layers.Layer):
    def __init__(self, num_patches, patch_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.patch_embed = PatchEmbedding(patch_size, embed_dim)
        self.cls_token = self.add_weight(name="cls_token", shape=(1, 1, embed_dim),
                                         initializer="random_normal", trainable=True)
        self.pos_embed = self.add_weight(name="pos_embed", shape=(1, num_patches + 1, embed_dim),
                                         initializer="random_normal", trainable=True)

    def call(self, x):
        batch_size = tf.shape(x)[0]
        x = self.patch_embed(x)
        cls_tokens = tf.broadcast_to(self.cls_token, [batch_size, 1, self.cls_token.shape[-1]])
        x = tf.concat([cls_tokens, x], axis=1)
        return x + self.pos_embed

    def get_config(self):
        config = super().get_config()
        config.update({"num_patches": self.num_patches,
                       "patch_size": self.patch_embed.patch_size,
                       "embed_dim": self.patch_embed.embed_dim})
        return config


@keras.utils.register_keras_serializable(package="signsight")
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, mlp_dim, dropout_rate, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout_rate
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.mhsa = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout_rate)
        self.drop1 = layers.Dropout(dropout_rate)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.mlp = keras.Sequential([
            layers.Dense(mlp_dim, activation="gelu"),
            layers.Dropout(dropout_rate),
            layers.Dense(embed_dim),
            layers.Dropout(dropout_rate),
        ])

    def call(self, x, training=False):
        x_norm = self.norm1(x)
        attn = self.drop1(self.mhsa(x_norm, x_norm, training=training), training=training)
        x = x + attn
        return x + self.mlp(self.norm2(x), training=training)

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads,
                       "mlp_dim": self.mlp_dim, "dropout_rate": self.dropout_rate})
        return config