"""Secondary 37-class V2 verifier for SAFE-SORT V3 (41-class) primary inference.

Preserves V3 as the primary 41-class classifier without merging weights or logits.
Applies cross-model disagreement checks strictly on the 37 shared MedBin classes
and never auto-approves an image based on V2/V3 agreement alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0


def _build_v2_model(num_classes: int, dropout_p: float = 0.35) -> nn.Module:
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=False),
        nn.Linear(in_features, num_classes),
    )
    return model


class SecondaryV2Verifier:
    """Read-only secondary V2 classifier bundle for cross-checking shared classes."""

    def __init__(
        self,
        model: nn.Module,
        class_names: list[str],
        temperature: float,
        model_version: str,
        device: torch.device,
    ):
        self.model = model
        self.class_names = list(class_names)
        self.class_set = set(self.class_names)
        self.temperature = max(float(temperature), 0.05)
        self.model_version = model_version
        self.device = device

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str | Path, device: torch.device
    ) -> "SecondaryV2Verifier":
        bundle = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        class_names = list(bundle["class_names"])
        model = _build_v2_model(
            num_classes=len(class_names),
            dropout_p=float(bundle.get("dropout_p", 0.35)),
        )
        model.load_state_dict(bundle["state_dict"])
        model.to(device)
        model.eval()
        temp = float((bundle.get("calibration") or {}).get("temperature", 1.0))
        version = str(bundle.get("model_version", Path(checkpoint_path).stem))
        return cls(
            model=model,
            class_names=class_names,
            temperature=temp,
            model_version=version,
            device=device,
        )

    def verify_prediction(
        self,
        tensor_in: torch.Tensor,
        v3_pred_class: str | None,
        v3_confidence: float,
        decision_info: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Cross-check V3 prediction with V2 strictly for shared classes.
        Never promotes REJECT/REVIEW/LOW QUALITY to ACCEPT.
        """
        updated = dict(decision_info)
        if not v3_pred_class or v3_pred_class not in self.class_set:
            telemetry = {
                "enabled": True,
                "checked": False,
                "shared_class": False,
                "status": "SKIPPED_V3_EXCLUSIVE_CLASS",
                "v2_model_version": self.model_version,
                "v2_top1_class": None,
                "v2_confidence": None,
                "agrees_with_v3": None,
                "escalated_for_disagreement": False,
            }
            return updated, telemetry

        self.model.eval()
        with torch.inference_mode():
            x = tensor_in.to(self.device, non_blocking=True)
            logits = self.model(x)
            probs = F.softmax(logits / self.temperature, dim=1)[0].cpu()

        top_idx = int(torch.argmax(probs).item())
        v2_top1_class = self.class_names[top_idx]
        v2_conf = float(probs[top_idx].item())
        agrees = v2_top1_class == v3_pred_class

        escalated = False
        if (
            updated.get("final_decision") == "ACCEPT"
            and not agrees
            and ((float(v3_confidence) < 0.92 and v2_conf >= 0.70) or float(v3_confidence) < 0.80)
        ):
            escalated = True
            updated["final_decision"] = "HUMAN REVIEW"
            updated["decision_category"] = "MANUAL REVIEW"
            updated["case_type"] = "CASE_V2_V3_DISAGREEMENT"
            updated["signal_disagreement"] = True
            updated["withhold_prediction"] = False
            base_reason = str(updated.get("reason", "")).strip()
            disagreement_msg = (
                f"Secondary 37-class V2 cross-check disagreed ({v2_top1_class} at {v2_conf:.1%} "
                f"vs primary V3 {v3_pred_class} at {float(v3_confidence):.1%}); escalated for manual supervisor review."
            )
            updated["reason"] = f"{base_reason} {disagreement_msg}".strip()
            updated["recommended_action"] = (
                "Primary V3 and secondary V2 verifiers disagreed; confirm specimen identity visually before disposal."
            )

        status = (
            "DISAGREE_ESCALATED"
            if escalated
            else ("AGREE_OBSERVED" if agrees else "DISAGREE_ADVISORY")
        )
        telemetry = {
            "enabled": True,
            "checked": True,
            "shared_class": True,
            "status": status,
            "v2_model_version": self.model_version,
            "v2_top1_class": v2_top1_class,
            "v2_confidence": round(v2_conf, 4),
            "agrees_with_v3": agrees,
            "escalated_for_disagreement": escalated,
        }
        return updated, telemetry
