import numpy as np
import tensorflow as tf

from .config import EXPLAINER
from .lrp import compute_relevance


def target_score(probs, target, binary):
    if binary:
        return probs[:, 0] if target == 1 else 1.0 - probs[:, 0]
    return probs[:, target]


def predict(model, x, batch_size=64):
    return np.concatenate([model(x[i:i + batch_size], training=False).numpy()
                           for i in range(0, len(x), batch_size)])


def integrated_gradients(model, x, target, binary, steps, batch_size=32):
    baseline = np.zeros_like(x)
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None, None, None]
    path = baseline + alphas * (x - baseline)
    grads = []
    for i in range(0, len(path), batch_size):
        chunk = tf.convert_to_tensor(path[i:i + batch_size])
        with tf.GradientTape() as tape:
            tape.watch(chunk)
            score = target_score(model(chunk, training=False), target, binary)
        grads.append(tape.gradient(score, chunk).numpy())
    grads = np.concatenate(grads)
    return ((x - baseline) * ((grads[:-1] + grads[1:]) / 2).mean(axis=0))[0]


def occlusion(model, x, target, binary, patch, stride):
    _, H, W, _ = x.shape
    p0 = target_score(predict(model, x), target, binary)[0]
    rows = list(range(0, H - patch + 1, stride))
    cols = list(range(0, W - patch + 1, stride))
    rows += [H - patch] if rows[-1] != H - patch else []
    cols += [W - patch] if cols[-1] != W - patch else []
    windows = [(i, j) for i in rows for j in cols]
    batch = np.repeat(x, len(windows), axis=0)
    for k, (i, j) in enumerate(windows):
        batch[k, i:i + patch, j:j + patch, :] = 0.0
    drops = p0 - target_score(predict(model, batch), target, binary)
    heat, cover = np.zeros((H, W)), np.zeros((H, W))
    for (i, j), d in zip(windows, drops):
        heat[i:i + patch, j:j + patch] += d
        cover[i:i + patch, j:j + patch] += 1
    return heat / np.maximum(cover, 1)


def to_linear(model):
    model.layers[-1].activation = tf.keras.activations.linear


def build_explainers(model, cfg, background, to_rgb, methods=None, params=EXPLAINER):
    import shap
    from lime import lime_image
    from skimage.segmentation import slic
    from tf_keras_vis.gradcam import Gradcam
    from tf_keras_vis.gradcam_plus_plus import GradcamPlusPlus
    from tf_keras_vis.saliency import Saliency
    from tf_keras_vis.scorecam import Scorecam
    from tf_keras_vis.utils.scores import BinaryScore, CategoricalScore

    binary = model.output_shape[-1] == 1
    score = (lambda t: BinaryScore([t == 1])) if binary else (lambda t: CategoricalScore([t]))
    linear = to_linear
    ex = {}

    saliency = Saliency(model, model_modifier=linear, clone=True)
    ex["Saliency"] = lambda x, t, s: saliency(score(t), x)[0]

    def smoothgrad(x, t, s):
        tf.random.set_seed(s)
        np.random.seed(s % 2 ** 32)
        return saliency(score(t), x, smooth_samples=params["smoothgrad_samples"],
                        smooth_noise=params["smoothgrad_noise"])[0]
    ex["SmoothGrad"] = smoothgrad

    layer = cfg["cam_layer"]
    gradcam = Gradcam(model, model_modifier=linear, clone=True)
    gradcam_pp = GradcamPlusPlus(model, model_modifier=linear, clone=True)
    scorecam = Scorecam(model, clone=True)
    ex["GradCAM"] = lambda x, t, s: gradcam(score(t), x, penultimate_layer=layer)[0]
    ex["GradCAM++"] = lambda x, t, s: gradcam_pp(score(t), x, penultimate_layer=layer)[0]
    ex["ScoreCAM"] = lambda x, t, s: scorecam(score(t), x, penultimate_layer=layer)[0]

    ex["IntegratedGradients"] = lambda x, t, s: integrated_gradients(model, x, t, binary, params["ig_steps"])

    shap_explainer = shap.GradientExplainer(model, background)

    def shap_fn(x, t, s):
        values = shap_explainer.shap_values(x, rseed=s)
        out = 0 if binary else t
        arr = np.asarray(values[out] if isinstance(values, list) else values[..., out])[0]
        return -arr if binary and t == 0 else arr
    ex["SHAP"] = shap_fn

    def lime_fn(x, t, s):
        segments = slic(to_rgb(x[0]), start_label=0, **cfg["slic"])

        def classify(batch):
            p = predict(model, batch.astype(np.float32), 256)
            return np.hstack([1 - p, p]) if binary else p
        explanation = lime_image.LimeImageExplainer(random_state=s).explain_instance(
            x[0].astype(np.float64), classify, labels=(t,), top_labels=None, hide_color=0,
            num_samples=params["lime_samples"], batch_size=256,
            segmentation_fn=lambda _: segments, random_seed=s)
        weights = np.zeros(segments.max() + 1)
        for seg, w in explanation.local_exp[t]:
            weights[seg] = w
        return weights[segments]
    ex["LIME"] = lime_fn

    patch, stride = cfg["occlusion"]
    ex["Occlusion"] = lambda x, t, s: occlusion(model, x, t, binary, patch, stride)

    for name, rule in params["lrp"].items():
        ex[f"LRP-{name}"] = lambda x, t, s, p=rule: compute_relevance(model, x, t, **p)

    ex["Random"] = lambda x, t, s: np.random.default_rng(s).random(x.shape[1:3])
    return {k: v for k, v in ex.items() if methods is None or k in methods}
