import numpy as np
import tensorflow as tf

L = tf.keras.layers
PASS_THROUGH = (L.BatchNormalization, L.Dropout, L.Flatten, L.InputLayer)


def _linear(layer, a, W, b):
    if isinstance(layer, L.Conv2D):
        return tf.nn.conv2d(a, W, strides=layer.strides, padding=layer.padding.upper()) + b
    return tf.matmul(a, W) + b


def _stabilize(z, epsilon):
    sign = tf.where(z >= 0, 1.0, -1.0)
    return z + sign * (epsilon * tf.math.reduce_std(z) + 1e-9)


def _redistribute(f, inputs, relevance, epsilon=0.0):
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        z = f(*inputs)
    s = tf.stop_gradient(relevance / _stabilize(z, epsilon))
    grads = tape.gradient(z, inputs, output_gradients=s)
    return tf.add_n([x * g for x, g in zip(inputs, grads)])


def _weights(layer, flip):
    W = tf.cast(layer.kernel, tf.float32)
    b = tf.cast(layer.bias, tf.float32) if layer.use_bias else tf.zeros(W.shape[-1])
    return (-W, -b) if flip else (W, b)


def _backward_linear(layer, a, R, rule, epsilon, gamma, alpha, beta, flip):
    W, b = _weights(layer, flip)
    if rule == "epsilon":
        return _redistribute(lambda x: _linear(layer, x, W, b), [a], R, epsilon)
    if rule == "gamma":
        Wg, bg = W + gamma * tf.maximum(W, 0.0), b + gamma * tf.maximum(b, 0.0)
        return _redistribute(lambda x: _linear(layer, x, Wg, bg), [a], R)
    ap, an = tf.maximum(a, 0.0), tf.minimum(a, 0.0)
    Wp, Wn = tf.maximum(W, 0.0), tf.minimum(W, 0.0)
    zero = tf.zeros_like(b)

    def positive(xp, xn):
        return _linear(layer, xp, Wp, tf.maximum(b, 0.0)) + _linear(layer, xn, Wn, zero)

    def negative(xp, xn):
        return _linear(layer, xp, Wn, tf.minimum(b, 0.0)) + _linear(layer, xn, Wp, zero)

    Rp = _redistribute(positive, [ap, an], R)
    if beta == 0:
        return alpha * Rp
    return alpha * Rp - beta * _redistribute(negative, [ap, an], R)


def compute_relevance(model, x, target, rule="epsilon", epsilon=1e-9, gamma=0.25, alpha=1.0, beta=0.0):
    if rule == "alphabeta" and abs(alpha - beta - 1.0) > 1e-9:
        raise ValueError("alpha - beta must equal 1")
    layers = [l for l in model.layers if not isinstance(l, L.InputLayer)]
    acts = [tf.cast(tf.convert_to_tensor(x), tf.float32)]
    for layer in layers:
        acts.append(tf.cast(layer(acts[-1], training=False), tf.float32))

    last = layers[-1]
    binary = last.units == 1
    flip = binary and target == 0
    logits = _linear(last, acts[-2], *_weights(last, flip))
    R = logits if binary else logits * tf.one_hot([target], last.units)

    for i in reversed(range(len(layers))):
        layer, a = layers[i], acts[i]
        if isinstance(layer, (L.Conv2D, L.Dense)):
            R = _backward_linear(layer, a, R, rule, epsilon, gamma, alpha, beta, flip and i == len(layers) - 1)
        elif isinstance(layer, (L.MaxPooling2D, L.GlobalAveragePooling2D)):
            R = _redistribute(lambda v, f=layer: f(v), [a], R)
        elif isinstance(layer, PASS_THROUGH):
            R = tf.reshape(R, tf.shape(a))
        else:
            raise TypeError(f"No LRP rule for layer {layer.name} ({type(layer).__name__})")
    R = R.numpy()[0]
    return np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
