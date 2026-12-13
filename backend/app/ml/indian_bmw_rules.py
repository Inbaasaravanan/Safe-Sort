"""Indian Bio-Medical Waste Management Rules (2016) & Context-Dependent Guards.

Additive module preserving existing WHO 5-category cost matrix compatibility
while enriching SAFE-SORT outputs with Indian BMW Schedule I segregation
color bins (Yellow, Red, White, Blue) and visual ambiguity safeguards.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IndianBMWRule:
    waste_class: str
    who_waste_group: str
    bmw_bin: str
    recommended_bin: str
    bmw_category: str
    recommended_action: str
    context_dependent: bool = False
    context_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


INDIAN_BMW_RULES_MAP: dict[str, IndianBMWRule] = {
    # ------------------------------------------------------------------
    # YELLOW CATEGORY: Infectious soiled waste, anatomical, & expired drugs
    # ------------------------------------------------------------------
    "Bloody_objects": IndianBMWRule(
        waste_class="Bloody_objects",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Infectious Soiled Waste)",
        bmw_category="Yellow - Human Anatomical / Blood-Soiled Waste",
        recommended_action=(
            "Dispose immediately into Yellow non-chlorinated plastic bag for "
            "incineration, plasma pyrolysis, or deep burial per BMW Rules 2016."
        ),
    ),
    "Mask": IndianBMWRule(
        waste_class="Mask",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Infectious & Soiled PPE)",
        bmw_category="Yellow - Soiled PPE / Respiratory Mask",
        recommended_action=(
            "Place contaminated disposable mask into Yellow non-chlorinated bag. "
            "If completely unused/uncontaminated, verify institutional general-waste SOP."
        ),
        context_dependent=False,
        context_warning="Used clinical masks go to Yellow; verify if item is unused stock.",
    ),
    "N95": IndianBMWRule(
        waste_class="N95",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Infectious & Soiled PPE)",
        bmw_category="Yellow - Soiled Respirator / High-Risk Mask",
        recommended_action=(
            "Dispose used N95 respirator into Yellow non-chlorinated infectious waste bag."
        ),
        context_dependent=False,
        context_warning="Used N95 respirators go to Yellow; verify if item is unused stock.",
    ),
    "bandage": IndianBMWRule(
        waste_class="bandage",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Soiled Dressings)",
        bmw_category="Yellow - Soiled Dressing / Bandage",
        recommended_action=(
            "Discard soiled bandage directly into Yellow non-chlorinated infectious bag."
        ),
    ),
    "cotton_swab": IndianBMWRule(
        waste_class="cotton_swab",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Soiled Cotton & Swabs)",
        bmw_category="Yellow - Soiled Clinical Swab",
        recommended_action=(
            "Discard blood- or secretion-exposed cotton swab into Yellow non-chlorinated bag."
        ),
    ),
    "gauze": IndianBMWRule(
        waste_class="gauze",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Soiled Gauze & Dressings)",
        bmw_category="Yellow - Soiled Surgical Gauze",
        recommended_action=(
            "Place soiled surgical gauze into Yellow non-chlorinated infectious waste bag."
        ),
    ),
    "iodine_swab": IndianBMWRule(
        waste_class="iodine_swab",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Soiled & Antiseptic Swabs)",
        bmw_category="Yellow - Chemical / Soiled Swab",
        recommended_action=(
            "Discard antiseptic- and fluid-exposed iodine swab into Yellow bag."
        ),
    ),
    "capsule": IndianBMWRule(
        waste_class="capsule",
        who_waste_group="Pharmaceutical",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag (If Expired / Discarded Medicines)",
        bmw_category="Yellow - Discarded / Expired Pharmaceutical",
        recommended_action=(
            "Confirm medication is expired, damaged, or discarded before placing in Yellow "
            "pharmaceutical waste bag (cytotoxic drugs require dedicated labeled Yellow bag)."
        ),
        context_dependent=True,
        context_warning=(
            "Context check required: place in Yellow only if expired or discarded; "
            "do not discard active, unexpired clinical inventory."
        ),
    ),
    "pill": IndianBMWRule(
        waste_class="pill",
        who_waste_group="Pharmaceutical",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag (If Expired / Discarded Medicines)",
        bmw_category="Yellow - Discarded / Expired Pharmaceutical",
        recommended_action=(
            "Verify expiry/disposal status first. Expired or loose discarded tablets belong in "
            "Yellow pharmaceutical waste bag."
        ),
        context_dependent=True,
        context_warning=(
            "Context check required: loose tablet visuals cannot distinguish expired waste "
            "from active/ordinary medication."
        ),
    ),
    "unguent": IndianBMWRule(
        waste_class="unguent",
        who_waste_group="Pharmaceutical",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag (Discarded Topical Medicines)",
        bmw_category="Yellow - Discarded / Expired Pharmaceutical",
        recommended_action=(
            "Confirm tube is expired or contaminated pharmaceutical residue; discard in Yellow "
            "bag (or follow institutional cytotoxic chemical protocol if applicable)."
        ),
        context_dependent=True,
        context_warning=(
            "Context check required: verify whether ointment/medicine tube is expired/discarded."
        ),
    ),
    "drug_packaging": IndianBMWRule(
        waste_class="drug_packaging",
        who_waste_group="Pharmaceutical",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag (If Containing Expired Drugs) / General (Clean Outer Box)",
        bmw_category="Yellow (Pharmaceutical) or General (Clean Outer Packaging)",
        recommended_action=(
            "Inspect contents and expiry: expired blister strips or drug-contaminated packs go to "
            "Yellow; completely clean uncontaminated outer paper cartons go to dry general recycling."
        ),
        context_dependent=True,
        context_warning=(
            "Manual verification required: camera image cannot determine if medicine pack is "
            "active/unexpired stock, empty clean carton, or expired pharmaceutical waste."
        ),
    ),
    # ------------------------------------------------------------------
    # RED CATEGORY: Contaminated recyclable plastics, tubing, gloves, bags
    # ------------------------------------------------------------------
    "medical_gloves": IndianBMWRule(
        waste_class="medical_gloves",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Recyclable Plastics)",
        bmw_category="Red - Contaminated Recyclable Rubber / Latex / Nitrile",
        recommended_action=(
            "Place used examination or surgical gloves into Red non-chlorinated bag for "
            "autoclaving/microwaving and shredding prior to authorized recycling."
        ),
    ),
    "medical_infusion_bag": IndianBMWRule(
        waste_class="medical_infusion_bag",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (IV Bottles & Infusion Tubing)",
        bmw_category="Red - Contaminated Recyclable Plastic (IV Bag)",
        recommended_action=(
            "Drain residual non-cytotoxic fluid per SOP and place IV/infusion bag in Red bag. "
            "If containing cytotoxic chemotherapy drugs, treat as Yellow cytotoxic waste."
        ),
        context_dependent=False,
        context_warning="Standard IV bags go to Red; cytotoxic/chemotherapy bags require Yellow.",
    ),
    "plastic_medical_bag": IndianBMWRule(
        waste_class="plastic_medical_bag",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Recyclable Plastics)",
        bmw_category="Red - Contaminated Recyclable Plastic Bag",
        recommended_action=(
            "Dispose contaminated disposable medical plastic bag into Red category bin."
        ),
    ),
    "plastic_medical_bottle": IndianBMWRule(
        waste_class="plastic_medical_bottle",
        who_waste_group="Pharmaceutical",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Empty Plastic Bottles) / Yellow (If Chemical Residue)",
        bmw_category="Red (Recyclable Plastic Bottle) / Yellow (Residual Chemical)",
        recommended_action=(
            "Empty unhazardous saline/wash bottles go to Red recyclable plastic bin; bottles with "
            "residual chemical, cytotoxic, or liquid drug contents go to Yellow."
        ),
        context_dependent=True,
        context_warning=(
            "Verify bottle contents: empty/saline plastic goes to Red, residual chemical/drug goes to Yellow."
        ),
    ),
    "syringe": IndianBMWRule(
        waste_class="syringe",
        who_waste_group="Sharps",
        bmw_bin="Red / White (Needle Check)",
        recommended_bin="Red Bin (Syringe Without Needle) / White Container (If Needle Attached)",
        bmw_category="Red (Plastic Barrel) or White (Fixed-Needle Sharp)",
        recommended_action=(
            "Inspect tip immediately: if needle is attached/fixed, place entire unit into White "
            "puncture-proof sharps container. If needle is removed/absent, dispose barrel in Red bag."
        ),
        context_dependent=True,
        context_warning=(
            "Needle-presence check required: White Puncture-Proof Container if needle is attached; "
            "Red Bag only for needle-free plastic syringe barrel."
        ),
    ),
    "single_channel_pipette": IndianBMWRule(
        waste_class="single_channel_pipette",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Lab Plastics)",
        bmw_category="Red - Contaminated Recyclable Lab Plastic",
        recommended_action=(
            "Place disposable plastic pipette/tip (non-microbiology-culture) into Red bag."
        ),
    ),
    "transferpettor_plastic": IndianBMWRule(
        waste_class="transferpettor_plastic",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Lab Plastics)",
        bmw_category="Red - Contaminated Plastic Transfer Pipette",
        recommended_action=(
            "Dispose contaminated plastic transfer pipette into Red recyclable plastic bag."
        ),
    ),
    "tweezer_plastic": IndianBMWRule(
        waste_class="tweezer_plastic",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Plastic Forceps)",
        bmw_category="Red - Contaminated Recyclable Plastic Instrument",
        recommended_action=(
            "Place single-use contaminated plastic tweezers/forceps into Red category bag."
        ),
    ),
    "reagent_tube_cap": IndianBMWRule(
        waste_class="reagent_tube_cap",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Plastic Caps & Tubes)",
        bmw_category="Red - Contaminated Plastic Closure",
        recommended_action=(
            "Discard plastic tube closure/cap into Red recyclable plastic bin."
        ),
    ),
    "harris_uni_core": IndianBMWRule(
        waste_class="harris_uni_core",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Plastic Lab Device)",
        bmw_category="Red - Contaminated Plastic Punch / Tubing Assembly",
        recommended_action=(
            "Place plastic sampling device body in Red bag (detach any sharp metal core to White)."
        ),
    ),
    "harris_uni_core_cap": IndianBMWRule(
        waste_class="harris_uni_core_cap",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Plastic Cap)",
        bmw_category="Red - Contaminated Plastic Protective Cap",
        recommended_action="Dispose plastic sampling cap into Red category bag.",
    ),
    "covid_buffer": IndianBMWRule(
        waste_class="covid_buffer",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Diagnostic Plastic Vial)",
        bmw_category="Red - Contaminated Plastic Assay Buffer Vial",
        recommended_action=(
            "Dispose diagnostic plastic extraction buffer tube/vial in Red bag "
            "(or pre-treat in Yellow if microbiology culture protocol applies)."
        ),
    ),
    "covid_test_case": IndianBMWRule(
        waste_class="covid_test_case",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Diagnostic Cassette)",
        bmw_category="Red - Contaminated Rapid Diagnostic Plastic Cassette",
        recommended_action=(
            "Place used plastic rapid test cassette in Red bag (soiled swab separately in Yellow)."
        ),
    ),
    # ------------------------------------------------------------------
    # WHITE CATEGORY: Waste Sharps (Needles, Scalpels, Blades)
    # ------------------------------------------------------------------
    "needle": IndianBMWRule(
        waste_class="needle",
        who_waste_group="Sharps",
        bmw_bin="White",
        recommended_bin="White Container (Translucent, Puncture-Proof Sharps)",
        bmw_category="White - Waste Sharps (Hypodermic / Suture Needle)",
        recommended_action=(
            "Drop needle immediately without recapping into White translucent puncture-proof, "
            "leak-proof, tamper-proof container."
        ),
    ),
    "blade": IndianBMWRule(
        waste_class="blade",
        who_waste_group="Sharps",
        bmw_bin="White",
        recommended_bin="White Container (Translucent, Puncture-Proof Sharps)",
        bmw_category="White - Metallic Cutting Sharp (Surgical Blade)",
        recommended_action=(
            "Deposit surgical blade using forceps into White puncture-proof sharps container."
        ),
    ),
    "scalpel": IndianBMWRule(
        waste_class="scalpel",
        who_waste_group="Sharps",
        bmw_bin="White",
        recommended_bin="White Container (Translucent, Puncture-Proof Sharps)",
        bmw_category="White - Metallic Cutting Sharp (Scalpel)",
        recommended_action=(
            "Deposit disposable scalpel directly into White puncture-proof sharps container."
        ),
    ),
    # ------------------------------------------------------------------
    # BLUE CATEGORY: Broken or Discarded Glassware & Metallic Items
    # ------------------------------------------------------------------
    "glass_bottle": IndianBMWRule(
        waste_class="glass_bottle",
        who_waste_group="Sharps",
        bmw_bin="Blue",
        recommended_bin="Blue Puncture-Proof Box / Marked Container (Glassware)",
        bmw_category="Blue - Medicine Glass Vials / Glassware",
        recommended_action=(
            "Confirm glass vial is not contaminated with cytotoxic drugs, then place in "
            "cardboard box with Blue marking (or puncture-proof Blue container)."
        ),
        context_dependent=True,
        context_warning=(
            "Cytotoxic drug glass vials belong in Yellow; non-cytotoxic broken/intact medical "
            "glass belongs in Blue."
        ),
    ),
    "reagent_tube": IndianBMWRule(
        waste_class="reagent_tube",
        who_waste_group="Infectious",
        bmw_bin="Blue / Yellow (Culture Check)",
        recommended_bin="Blue Container (Glass Tube) / Yellow (Microbiology Culture / Plastic Pre-treated)",
        bmw_category="Blue (Glass Labware) / Yellow (Infectious Culture Tube)",
        recommended_action=(
            "Inspect material and sample status: empty/disinfected glassware goes to Blue; "
            "blood/microbiology culture tubes require Yellow autoclave/pre-treatment."
        ),
        context_dependent=True,
        context_warning=(
            "Confirm glass vs plastic material and whether biological/blood sample remains inside."
        ),
    ),
    "transferpettor_glass": IndianBMWRule(
        waste_class="transferpettor_glass",
        who_waste_group="Sharps",
        bmw_bin="Blue",
        recommended_bin="Blue Puncture-Proof Box / Container (Glass Pipette)",
        bmw_category="Blue - Laboratory Glassware",
        recommended_action=(
            "Place discarded glass transfer pipette into puncture-proof Blue glassware container."
        ),
    ),
    "tweezer_metal": IndianBMWRule(
        waste_class="tweezer_metal",
        who_waste_group="Infectious",
        bmw_bin="Blue",
        recommended_bin="Blue Container / Central CSSD Autoclave Tray (Metallic)",
        bmw_category="Blue - Metallic Medical Item (Or CSSD Reprocessing)",
        recommended_action=(
            "If single-use/discarded metallic item without sharp blade, route to Blue metallic "
            "stream after disinfection; if reusable instrument, send to CSSD sterilization."
        ),
    ),
    # ------------------------------------------------------------------
    # SPECIALIZED & NON-BMW STREAMS
    # ------------------------------------------------------------------
    "Radioactive_objects": IndianBMWRule(
        waste_class="Radioactive_objects",
        who_waste_group="Radioactive",
        bmw_bin="Radioactive Shielded (AERB)",
        recommended_bin="AERB-Compliant Lead-Shielded Radioactive Container",
        bmw_category="Special - Radioactive Healthcare Waste (Out of Standard BMW Bins)",
        recommended_action=(
            "DO NOT place in Yellow/Red/White/Blue bins. Isolate immediately and notify "
            "Radiation Safety Officer (RSO) under Atomic Energy (Safe Disposal of Radioactive Wastes) Rules."
        ),
    ),
    "mercury_thermometer": IndianBMWRule(
        waste_class="mercury_thermometer",
        who_waste_group="Sharps",
        bmw_bin="Hazardous Mercury Spill Protocol",
        recommended_bin="Dedicated Sealed Mercury Hazardous Waste Container (Non-BMW)",
        bmw_category="Special - Heavy Metal / Mercury Hazardous Waste",
        recommended_action=(
            "Do NOT mix into Yellow, Red, White, or Blue bags or autoclave/incinerate. Seal intact "
            "or broken thermometer using mercury spill kit and transfer to hazardous TSDF."
        ),
    ),
    "Electronic_thermometer": IndianBMWRule(
        waste_class="Electronic_thermometer",
        who_waste_group="General",
        bmw_bin="E-Waste / General",
        recommended_bin="Healthcare E-Waste Collection Stream (Surface Disinfect First)",
        bmw_category="Non-BMW - Electronic Equipment / E-Waste",
        recommended_action=(
            "Surface-disinfect if clinically handled; route faulty unit under E-Waste Management "
            "Rules after battery separation."
        ),
    ),
    "Oxygen_cylinder": IndianBMWRule(
        waste_class="Oxygen_cylinder",
        who_waste_group="General",
        bmw_bin="Pressurized Gas Return / Non-BMW",
        recommended_bin="Return to Medical Gas Vendor (Never Discard in BMW Bins)",
        bmw_category="Non-BMW - Pressurized Medical Gas Cylinder",
        recommended_action=(
            "DO NOT place in any disposal bag or incinerator. Cap valve safely and return to "
            "biomedical engineering / licensed medical gas supplier."
        ),
    ),
    "covid_buffer_box": IndianBMWRule(
        waste_class="covid_buffer_box",
        who_waste_group="General",
        bmw_bin="General / Non-BMW",
        recommended_bin="General Dry / Recyclable Waste (Only If Uncontaminated)",
        bmw_category="General - Clean Secondary Paperboard Box",
        recommended_action=(
            "Place clean uncontaminated kit carton in dry municipal/recycling bin; if visibly "
            "soiled with biological fluid, redirect to Yellow."
        ),
    ),
    "paperbox": IndianBMWRule(
        waste_class="paperbox",
        who_waste_group="General",
        bmw_bin="General / Non-BMW",
        recommended_bin="General Dry / Recyclable Waste (If Uncontaminated)",
        bmw_category="General - Uncontaminated Paperboard Packaging",
        recommended_action=(
            "Dispose clean outer carton in General Dry bin. If contaminated with fluids or expired "
            "medicine residue, place in Yellow bin."
        ),
    ),
    # ------------------------------------------------------------------
    # VERIFIED EXPANDED RESEARCH DATASET CLASSES (Medical Waste 4.0)
    # ------------------------------------------------------------------
    "medical_cap": IndianBMWRule(
        waste_class="medical_cap",
        who_waste_group="Infectious",
        bmw_bin="Yellow",
        recommended_bin="Yellow Bag / Container (Infectious & Soiled PPE)",
        bmw_category="Yellow - Disposable Surgical Cap",
        recommended_action=(
            "Place used disposable surgical/bouffant cap into Yellow non-chlorinated bag."
        ),
    ),
    "medical_glasses": IndianBMWRule(
        waste_class="medical_glasses",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Plastic Protective Goggles / Face Shield)",
        bmw_category="Red - Contaminated Recyclable Plastic Eye Protection",
        recommended_action=(
            "Discard disposable plastic goggles/shield into Red recyclable plastics bag (or disinfect if reusable)."
        ),
    ),
    "shoe_cover": IndianBMWRule(
        waste_class="shoe_cover",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Plastic Shoe Covers) / Yellow (If Heavily Blood-Soiled)",
        bmw_category="Red - Contaminated Disposable Plastic PPE / Shoe Cover",
        recommended_action=(
            "Place plastic shoe covers into Red bag under BMW Rules 2016; use Yellow if visibly blood-soaked."
        ),
    ),
    "urine_bag": IndianBMWRule(
        waste_class="urine_bag",
        who_waste_group="Infectious",
        bmw_bin="Red",
        recommended_bin="Red Bag / Bin (Contaminated Catheters & Urine Bags)",
        bmw_category="Red - Contaminated Recyclable Plastic (Urine Collection Bag)",
        recommended_action=(
            "Empty liquid safely per ward sluice SOP and dispose empty plastic urine bag + tubing into Red bag."
        ),
    ),
}

_NORMALIZED_RULES = {k.lower(): v for k, v in INDIAN_BMW_RULES_MAP.items()}


def get_indian_bmw_rule(
    predicted_class: str | None,
    fallback_who_group: str = "General",
) -> dict[str, Any]:
    """Return deterministic Indian BMW Rules 2016 metadata for a predicted class."""
    if not predicted_class:
        return {
            "waste_class": None,
            "who_waste_group": fallback_who_group,
            "bmw_bin": "Undetermined",
            "recommended_bin": "Hold / Manual Triage Required",
            "bmw_category": "Undetermined / Requires Inspection",
            "recommended_action": "Do not bin blindly; verify object before sorting.",
            "context_dependent": False,
            "context_warning": None,
        }

    rule = _NORMALIZED_RULES.get(predicted_class.strip().lower())
    if rule is not None:
        return rule.to_dict()

    who_to_bin = {
        "Infectious": ("Yellow", "Yellow Bag / Container (Infectious Waste)"),
        "Sharps": ("White", "White Puncture-Proof Container (Sharps)"),
        "Pharmaceutical": ("Yellow", "Yellow Bag (Discarded Pharmaceutical)"),
        "Radioactive": ("Radioactive Shielded (AERB)", "AERB Lead-Shielded Container"),
        "General": ("General / Non-BMW", "General Dry Waste Bin"),
    }
    bmw_bin, rec_bin = who_to_bin.get(fallback_who_group, ("General / Non-BMW", "General Waste Bin"))
    return {
        "waste_class": predicted_class,
        "who_waste_group": fallback_who_group,
        "bmw_bin": bmw_bin,
        "recommended_bin": rec_bin,
        "bmw_category": f"{bmw_bin} - {fallback_who_group}",
        "recommended_action": f"Segregate under {bmw_bin} institutional biomedical waste SOP.",
        "context_dependent": False,
        "context_warning": None,
    }


def evaluate_context_dependent_bmw_review(
    predicted_class: str | None,
    calibrated_probs: np.ndarray | None,
    class_names: list[str] | None,
    calibrated_confidence: float,
    top2_margin: float,
) -> dict[str, Any]:
    """
    Determine whether visual evidence alone is insufficient to fix a safe
    Indian BMW disposal bin (e.g., syringe needle status or medicine expiry).
    """
    rule = get_indian_bmw_rule(predicted_class)
    if not predicted_class or not rule.get("context_dependent"):
        return {
            "requires_manual_review": False,
            "context_dependent": bool(rule.get("context_dependent")),
            "context_warning": rule.get("context_warning"),
            "review_reason": None,
            "rule": rule,
        }

    key = predicted_class.strip().lower()
    prob_by_name = {}
    if calibrated_probs is not None and class_names and len(calibrated_probs) == len(class_names):
        prob_by_name = {
            c.strip().lower(): float(calibrated_probs[idx]) for idx, c in enumerate(class_names)
        }

    if key == "syringe":
        needle_prob = prob_by_name.get("needle", 0.0)
        if needle_prob >= 0.03 or float(calibrated_confidence) < 0.90 or float(top2_margin) < 0.55:
            return {
                "requires_manual_review": True,
                "context_dependent": True,
                "context_warning": rule.get("context_warning"),
                "review_reason": (
                    "Context-dependent Indian BMW Rule check: visual prediction cannot confirm "
                    "whether a needle is attached (White Sharps Container) or detached/absent "
                    "(Red Recyclable Plastic Bin); manual inspection required before binning."
                ),
                "rule": rule,
            }

    if key == "drug_packaging":
        return {
            "requires_manual_review": True,
            "context_dependent": True,
            "context_warning": rule.get("context_warning"),
            "review_reason": (
                "Context-dependent Indian BMW Rule check: medicine packaging requires expiry "
                "and contamination check (Yellow if expired/discarded, return active stock, or "
                "General only for clean uncontaminated outer cartons)."
            ),
            "rule": rule,
        }

    if key in {"capsule", "pill", "unguent"}:
        if float(calibrated_confidence) < 0.88 or float(top2_margin) < 0.50:
            return {
                "requires_manual_review": True,
                "context_dependent": True,
                "context_warning": rule.get("context_warning"),
                "review_reason": (
                    "Context-dependent pharmaceutical check: verify expiry/discarded waste status "
                    "before routing to Yellow pharmaceutical disposal bag."
                ),
                "rule": rule,
            }

    if key in {"plastic_medical_bottle", "glass_bottle", "reagent_tube"}:
        if float(calibrated_confidence) < 0.85 or float(top2_margin) < 0.45:
            return {
                "requires_manual_review": True,
                "context_dependent": True,
                "context_warning": rule.get("context_warning"),
                "review_reason": (
                    "Context-dependent container check: verify liquid/cytotoxic/culture residue "
                    "before choosing Blue/Red recyclable vs Yellow chemical/infectious stream."
                ),
                "rule": rule,
            }

    return {
        "requires_manual_review": False,
        "context_dependent": True,
        "context_warning": rule.get("context_warning"),
        "review_reason": None,
        "rule": rule,
    }


def apply_indian_bmw_and_context_policy(
    decision_info: dict[str, Any],
    calibrated_probs: np.ndarray | None,
    class_names: list[str] | None,
    predicted_class: str | None,
    waste_group: str = "General",
    enable_indian_bmw_rules: bool = True,
    enable_context_review: bool = True,
    calibrated_confidence: float | None = None,
) -> dict[str, Any]:
    """
    Enrich a 4-way SAFE-SORT decision with Indian BMW Management Rules 2016
    segregation bins and context-dependent MANUAL REVIEW escalation when visual
    cues alone cannot fix the correct disposal stream.
    """
    updated = dict(decision_info)
    final_dec = updated.get("final_decision", "HUMAN REVIEW")
    raw_margin = updated.get("top2_margin")
    top2_margin = float(raw_margin) if raw_margin is not None else 0.0
    raw_conf = (
        calibrated_confidence
        if calibrated_confidence is not None
        else (
            updated["max_softmax_prob"]
            if updated.get("max_softmax_prob") is not None
            else updated.get("calibrated_confidence")
        )
    )
    cal_conf = float(raw_conf) if raw_conf is not None else 0.0

    if final_dec == "LOW QUALITY":
        if enable_indian_bmw_rules:
            updated.update(
                {
                    "bmw_bin": "Hold — Low Quality",
                    "recommended_bin": "Do Not Bin — Retake Specimen Photo",
                    "bmw_category": "Image Quality Unsuitable for Safe Segregation",
                    "recommended_action": (
                        "Recapture the object with brighter lighting, steady camera focus, "
                        "and clear centering before placing in a biomedical waste bin."
                    ),
                    "context_dependent": False,
                    "context_warning": None,
                    "context_review_triggered": False,
                }
            )
        return updated

    if final_dec == "REJECT-UNKNOWN" or updated.get("withhold_prediction"):
        if enable_indian_bmw_rules:
            updated.update(
                {
                    "bmw_bin": "Reject — Unverified Item",
                    "recommended_bin": "Do Not Place Automatically in Yellow/Red/White/Blue Bin",
                    "bmw_category": "Out-of-Distribution / Unrecognized Object",
                    "recommended_action": (
                        "Item is unknown or non-biomedical waste. Inspect physically and route "
                        "to institutional general waste or authorized biomedical bin."
                    ),
                    "context_dependent": False,
                    "context_warning": None,
                    "context_review_triggered": False,
                }
            )
        return updated

    rule = get_indian_bmw_rule(predicted_class, fallback_who_group=waste_group or "General")
    if enable_indian_bmw_rules:
        updated.update(
            {
                "bmw_bin": rule["bmw_bin"],
                "recommended_bin": rule["recommended_bin"],
                "bmw_category": rule["bmw_category"],
                "recommended_action": rule["recommended_action"],
                "context_dependent": bool(rule["context_dependent"]),
                "context_warning": rule.get("context_warning"),
                "context_review_triggered": False,
            }
        )

    if enable_context_review and final_dec == "ACCEPT":
        ctx = evaluate_context_dependent_bmw_review(
            predicted_class=predicted_class,
            calibrated_probs=calibrated_probs,
            class_names=class_names,
            calibrated_confidence=cal_conf,
            top2_margin=top2_margin,
        )
        if ctx["requires_manual_review"]:
            updated["final_decision"] = "HUMAN REVIEW"
            updated["decision_category"] = "MANUAL REVIEW"
            updated["case_type"] = "CASE_CONTEXT_BMW_AMBIGUITY"
            updated["context_review_triggered"] = True
            updated["withhold_prediction"] = False
            base_reason = updated.get("reason", "").strip()
            updated["reason"] = f"{base_reason} {ctx['review_reason']}".strip()

    return updated
