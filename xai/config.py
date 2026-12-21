METHODS = ["Saliency", "SmoothGrad", "GradCAM", "GradCAM++", "ScoreCAM", "IntegratedGradients", "SHAP",
           "LIME", "Occlusion", "LRP-Basic", "LRP-Epsilon", "LRP-Gamma", "LRP-AlphaBeta", "Random"]
METRICS = ["faithfulness", "selectivity", "robustness", "sensitivity"]

EXPLAINER = {
    "smoothgrad_samples": 100,
    "smoothgrad_noise": 0.2,
    "ig_steps": 200,
    "shap_background": 100,
    "lime_samples": 1000,
    "lrp": {
        "Basic": {"rule": "epsilon", "epsilon": 1e-9},
        "Epsilon": {"rule": "epsilon", "epsilon": 0.25},
        "Gamma": {"rule": "gamma", "gamma": 0.25},
        "AlphaBeta": {"rule": "alphabeta", "alpha": 1.0, "beta": 0.0},
    },
}

EVALUATION = {
    "signed_maps": False,
    "insertion_steps": 10,
    "robustness_n": 10,
    "robustness_sigma": 0.1,
    "sensitivity_n": 5,
    "sensitivity_sigma": 0.05,
    "informative_baseline_ratio": 0.5, "pooled_grid": 16,
}

DOMAINS = {
    "leaf": {"cam_layer": 11, "occlusion": (8, 4), "selectivity_patch": 8, "per_class": 8,
             "slic": {"n_segments": 100, "compactness": 20, "sigma": 1}},
    "eurosat": {"cam_layer": 11, "occlusion": (8, 4), "selectivity_patch": 8, "per_class": 12,
                "slic": {"n_segments": 75, "compactness": 15, "sigma": 1.5}},
    "pneumonia": {"cam_layer": 11, "occlusion": (30, 15), "selectivity_patch": 16, "per_class": 60,
                  "slic": {"n_segments": 50, "compactness": 10, "sigma": 1}},
}
