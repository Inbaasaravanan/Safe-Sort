import numpy as np
import torch
import torch.nn as nn


def extract_backbone_embedding(model: nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """Extract L2-raw penultimate embedding vector from EfficientNet-B0 or ResNet-50."""
    model.eval()
    with torch.no_grad():
        if hasattr(model, "features") and hasattr(model, "avgpool"):
            feat = torch.flatten(model.avgpool(model.features(input_tensor)), 1)
            return feat[0].cpu().numpy().astype(np.float32)
        if hasattr(model, "conv1") and hasattr(model, "fc"):
            x = model.conv1(input_tensor)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            feat = torch.flatten(model.avgpool(x), 1)
            return feat[0].cpu().numpy().astype(np.float32)
    raise ValueError("Unsupported backbone model for penultimate embedding extraction.")


def compute_feature_space_similarity(
    embedding: np.ndarray,
    feature_bank: dict | None,
) -> dict:
    """
    Compare an uploaded image embedding against the training-only reference
    gallery using cosine k-NN similarity and optional Mahalanobis distance.
    """
    if not feature_bank or "gallery_embeddings_f16" not in feature_bank:
        return {
            "feature_similarity": None,
            "feature_top1_similarity": None,
            "feature_distance": None,
            "mahalanobis_distance": None,
            "nn_class_agreement": None,
        }

    gallery = np.asarray(feature_bank["gallery_embeddings_f16"], dtype=np.float32)
    k = min(int(feature_bank.get("k_neighbors", 5)), len(gallery))
    norm = float(np.linalg.norm(embedding))
    q_norm = embedding / max(norm, 1e-8)

    sims = gallery @ q_norm  # [N_train]
    if k <= 1:
        top_idx = np.array([int(np.argmax(sims))])
    else:
        top_idx = np.argpartition(sims, -k)[-k:]
    topk_vals = np.sort(sims[top_idx])
    knn_sim = float(np.mean(topk_vals))
    top1_sim = float(topk_vals[-1])

    labels = feature_bank.get("gallery_labels")
    nn_agree = None
    if labels is not None:
        labels_np = np.asarray(labels)
        best_idx = top_idx[int(np.argmax(sims[top_idx]))]
        nn_agree = float(np.mean(labels_np[top_idx] == labels_np[best_idx]))

    maha_dist = None
    maha_cfg = feature_bank.get("mahalanobis") or {}
    if maha_cfg.get("enabled") and "class_means" in maha_cfg and "precision_matrix" in maha_cfg:
        means = np.asarray(maha_cfg["class_means"], dtype=np.float32)
        prec = np.asarray(maha_cfg["precision_matrix"], dtype=np.float32)
        diff = embedding[None, :] - means  # [C, D]
        sq = np.sum((diff @ prec) * diff, axis=1)
        maha_dist = float(np.sqrt(max(float(np.min(sq)), 0.0)))

    return {
        "feature_similarity": knn_sim,
        "feature_top1_similarity": top1_sim,
        "feature_distance": float(1.0 - knn_sim),
        "mahalanobis_distance": maha_dist,
        "nn_class_agreement": nn_agree,
    }
