import json
import os
import traceback
import importlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


# ============================================================
# Configuration
# ============================================================

DEFAULT_MODEL_ID = os.environ.get("RAG_LLM_MODEL_ID", "Qwen/Qwen2.5-14B-Instruct")
DEFAULT_EMBEDDING_MODEL = os.environ.get(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

GUIDELINE_SEARCH_K = int(os.environ.get("RAG_GUIDELINE_TOP_K", "4"))
GUIDELINE_DIR = os.environ.get(
    "RAG_GUIDELINE_DIR",
    "/home/qiudihe/rad/RAG_project/guidelines",
)

RAG_DEBUG = os.environ.get("RAG_DEBUG", "0") == "1"


# Optional exact file map.
# Update filenames here if your PDFs have different names.
GUIDELINE_FILE_MAP = {
    "RANO": [
        "/home/qiudihe/rad/RAG_project/guidelines/2010RANO.pdf",
        "/home/qiudihe/rad/RAG_project/guidelines/RANO2.0.pdf",
    ],
    "RANO 2.0": [
        "/home/qiudihe/rad/RAG_project/guidelines/RANO2.0.pdf",
    ],
    "RANO-BM": [
        "/home/qiudihe/rad/RAG_project/guidelines/RANO-BM.pdf",
    ],
    "RANO-LM": [
        "/home/qiudihe/rad/RAG_project/guidelines/RANO-LM.pdf",
    ],
    "iRANO": [
        "/home/qiudihe/rad/RAG_project/guidelines/iRANO.pdf",
    ],
    "Macdonald": [
        "/home/qiudihe/rad/RAG_project/guidelines/Macdonald.pdf",
    ],
    "RAPNO": [
        "/home/qiudihe/rad/RAG_project/guidelines/RAPNO.pdf",
    ],
    "IPCG": [
        "/home/qiudihe/rad/RAG_project/guidelines/IPCG.pdf",
    ],
    "RECIST 1.1": [
        "/home/qiudihe/rad/RAG_project/guidelines/RECIST_1_1.pdf",
    ],
}


# Global retrievers populated by preload_guidelines()
PREBUILT_RETRIEVERS: Dict[str, Any] = {}
PREBUILT_GUIDELINES: List[Dict[str, Any]] = []


SYNTHESIS_PROMPT = """
You are a clinical research assistant producing a structured response-assessment summary for research use.

Use only the supplied assessment JSON and retrieved guideline context.
Do not use outside knowledge.
Return exactly one valid JSON object only.
Do not wrap it in markdown.
Do not repeat the JSON.
After the final closing brace, stop immediately.

Required JSON keys:
- selected_guideline
- retrieved_evidence_summary
- response_assessment
- assessment_basis
- critical_missing_information
- supportive_missing_information
- missing_information
- confidence
- evidence
- user_hint
- caution

Response assessment must be one of:
- CR
- PR
- SD
- PD
- insufficient_information

Definitions:
- assessment_basis must be one of: MRI-driven, MRI-driven_with_clinical_support, guideline-complete, insufficient_MRI.
- critical_missing_information means information required to make any MRI-driven assessment.
- supportive_missing_information means clinical or treatment information that would improve guideline completeness but should not block MRI-driven assessment.

Important MRI-first behavior:
- Do not output insufficient_information only because clinical_context is missing.
- Do not expect users to provide clinical_context.
- If longitudinal MRI measurements are available, make the best MRI-driven response assessment using enhancing tumor change, non-enhancing/T2/FLAIR abnormality change, new lesion status, current timepoint vs reference timepoint, and current timepoint vs nadir.
- Missing clinical status, steroid status, treatment type, treatment date, or radiotherapy timing should lower confidence and appear in supportive_missing_information, not force insufficient_information.
- Only output insufficient_information when MRI measurements are insufficient to compare tumor burden or determine new lesion status.
- If the supplied mri_driven_preassessment suggests CR/PR/SD/PD and critical_missing_information is empty, strongly prefer that category unless the retrieved guideline context clearly contradicts it.

Longitudinal reasoning:
- When multiple timepoints are provided, reason over the current timepoint against all previous usable timepoints.
- Use the explicitly provided reference_timepoint when available.
- If no reference_timepoint is provided, use the closest previous usable timepoint as the primary reference.
- Also consider nadir, defined as the smallest previous tumor burden for the same component.

Evidence requirements:
- evidence must be a JSON array of short strings, not one long paragraph.
- Include MRI-derived evidence first.
- Include retrieved guideline evidence second.
- Do not invent measurements, treatment dates, steroid status, or clinical status.
- Use retrieved guideline evidence to justify the response category.

Guideline context:
{guideline_context}

Assessment JSON:
{assessment_json}
"""


# ============================================================
# General utilities
# ============================================================

def debug_print(*args):
    if RAG_DEBUG:
        print(*args)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _is_unknown(value: Any) -> bool:
    text = _normalize_text(value).lower()
    return text in {"", "unknown", "unk", "na", "n/a", "none", "null"}


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _safe_percent_change(old: Optional[float], new: Optional[float]) -> Optional[float]:
    if old is None or new is None or old == 0:
        return None
    return ((new - old) / old) * 100.0


def _first_float(block: Dict[str, Any], keys: List[str]) -> Optional[float]:
    for key in keys:
        value = _safe_float(block.get(key))
        if value is not None:
            return value
    return None


# def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
#     """Extract the first JSON object from an LLM output that may contain extra text."""
#     if not isinstance(text, str):
#         return None

#     try:
#         data = json.loads(text)
#         return data if isinstance(data, dict) else None
#     except Exception:
#         pass

#     match = re.search(r"\{.*\}", text, flags=re.DOTALL)
#     if match:
#         try:
#             data = json.loads(match.group(0))
#             return data if isinstance(data, dict) else None
#         except Exception:
#             return None

#     return None

def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first complete JSON object from LLM output."""
    if not isinstance(text, str):
        return None

    text = text.strip()
    text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    # Try direct parse first
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except Exception:
        pass

    # Extract first balanced JSON object only
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if escape:
            escape = False
            continue

        if ch == "\\":
            escape = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    data = json.loads(candidate)
                    return data if isinstance(data, dict) else None
                except Exception:
                    return None

    return None


def parse_payload(user_input: str) -> Dict[str, Any]:
    if not user_input or not user_input.strip():
        raise ValueError("Input JSON is empty.")
    data = json.loads(user_input)
    if not isinstance(data, dict):
        raise ValueError("Top-level input must be a JSON object.")
    return data



# ============================================================
# Multi-timepoint / longitudinal helpers
# ============================================================

def get_case_timepoint(payload: Dict[str, Any]) -> Optional[str]:
    """Return current assessment timepoint from either single- or multi-timepoint schema."""
    return (
        payload.get("timepoint")
        or payload.get("current_timepoint")
        or payload.get("scan_timepoint")
    )


def _timepoint_sort_key(tp: Any):
    """Best-effort ordering for labels like week-047, week-040-2, week_032."""
    if tp is None:
        return (10**9, 10**9, "")
    text = str(tp)
    nums = re.findall(r"\d+", text)
    if not nums:
        return (10**9, 10**9, text)
    primary = int(nums[0])
    secondary = int(nums[1]) if len(nums) > 1 else 0
    return (primary, secondary, text)


def _get_timepoint_label(tp_entry: Dict[str, Any]) -> Optional[str]:
    return (
        tp_entry.get("timepoint")
        or tp_entry.get("week")
        or tp_entry.get("label")
        or tp_entry.get("id")
    )


def _is_usable_timepoint(tp_entry: Dict[str, Any]) -> bool:
    """A timepoint is usable unless explicitly marked false or missing measurements."""
    if not isinstance(tp_entry, dict):
        return False
    if tp_entry.get("usable_for_response_assessment") is False:
        return False
    if tp_entry.get("segmentation_available") is False and not tp_entry.get("measurements"):
        return False
    return isinstance(tp_entry.get("measurements"), dict)


def _get_nested_measurement(tp_entry: Dict[str, Any], component: str) -> Dict[str, Any]:
    measurements = tp_entry.get("measurements", {})
    if not isinstance(measurements, dict):
        return {}
    block = measurements.get(component, {})
    return block if isinstance(block, dict) else {}


def _get_volume_ml_from_block(block: Dict[str, Any]) -> Optional[float]:
    """Read volume in mL. If only mm3 is provided, convert mm3 to mL."""
    if not isinstance(block, dict):
        return None

    ml = _first_float(block, ["volume_ml", "current_volume_ml", "current_volume", "volume"])
    if ml is not None:
        return ml

    mm3 = _first_float(block, ["volume_mm3", "current_volume_mm3"])
    if mm3 is not None:
        return mm3 / 1000.0

    return None


def _status_from_change(pct: Optional[float], tol: float = 5.0) -> str:
    if pct is None:
        return "unknown"
    if pct > tol:
        return "increased"
    if pct < -tol:
        return "decreased"
    return "stable"


def _component_series(timepoints: List[Dict[str, Any]], component: str) -> List[Dict[str, Any]]:
    """Return ordered volume/status series for one component across usable timepoints."""
    rows = []
    for tp in timepoints:
        if not _is_usable_timepoint(tp):
            continue
        label = _get_timepoint_label(tp)
        block = _get_nested_measurement(tp, component)
        volume_ml = _get_volume_ml_from_block(block)
        status = _normalize_text(block.get("status")) or "unknown"
        rows.append({
            "timepoint": label,
            "volume_ml": volume_ml,
            "status": status,
        })
    return sorted(rows, key=lambda r: _timepoint_sort_key(r.get("timepoint")))


def _find_timepoint_entry(timepoints: List[Dict[str, Any]], label: Optional[str]) -> Optional[Dict[str, Any]]:
    if label is None:
        return None
    for tp in timepoints:
        if _get_timepoint_label(tp) == label:
            return tp
    return None


def _choose_current_and_reference_timepoints(payload: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Choose current and reference timepoints. Reference defaults to closest previous usable timepoint."""
    timepoints = payload.get("timepoints", [])
    if not isinstance(timepoints, list) or not timepoints:
        return get_case_timepoint(payload), payload.get("reference_timepoint"), []

    usable_labels = [
        _get_timepoint_label(tp)
        for tp in sorted(timepoints, key=lambda t: _timepoint_sort_key(_get_timepoint_label(t)))
        if _is_usable_timepoint(tp)
    ]
    usable_labels = [x for x in usable_labels if x is not None]

    current = get_case_timepoint(payload)
    if current is None and usable_labels:
        current = usable_labels[-1]

    reference = payload.get("reference_timepoint")
    if reference is None and current in usable_labels:
        idx = usable_labels.index(current)
        if idx > 0:
            reference = usable_labels[idx - 1]

    return current, reference, usable_labels


def build_longitudinal_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build compact longitudinal context so the LLM can reason over all previous usable timepoints.
    This includes current/reference comparison and nadir comparison for each component.
    """
    timepoints = payload.get("timepoints", [])
    if not isinstance(timepoints, list) or not timepoints:
        return {
            "mode": "single_timepoint_or_precomputed_measurements",
            "current_timepoint": get_case_timepoint(payload),
            "reference_timepoint": payload.get("reference_timepoint"),
            "usable_timepoints": [],
            "excluded_timepoints": [],
            "component_trends": {},
        }

    current_label, reference_label, usable_labels = _choose_current_and_reference_timepoints(payload)
    current_tp = _find_timepoint_entry(timepoints, current_label)

    excluded = []
    for tp in timepoints:
        if not _is_usable_timepoint(tp):
            excluded.append({
                "timepoint": _get_timepoint_label(tp),
                "reason": tp.get("reason", "Not usable for response assessment or missing measurements."),
            })

    components = ["enhancing_tumor", "flair", "t2", "non_enhancing_abnormality"]
    trends: Dict[str, Any] = {}

    for comp in components:
        series = _component_series(timepoints, comp)

        current_vol = None
        reference_vol = None
        pct_from_reference = None
        nadir_vol = None
        nadir_timepoint = None
        pct_from_nadir = None

        for row in series:
            if row.get("timepoint") == current_label:
                current_vol = row.get("volume_ml")
            if row.get("timepoint") == reference_label:
                reference_vol = row.get("volume_ml")

        if current_vol is not None and reference_vol is not None:
            pct_from_reference = _safe_percent_change(reference_vol, current_vol)

        previous_rows = [
            r for r in series
            if r.get("timepoint") != current_label
            and _timepoint_sort_key(r.get("timepoint")) < _timepoint_sort_key(current_label)
            and r.get("volume_ml") is not None
        ]
        if previous_rows:
            nadir_row = min(previous_rows, key=lambda r: r["volume_ml"])
            nadir_vol = nadir_row["volume_ml"]
            nadir_timepoint = nadir_row["timepoint"]
            if current_vol is not None:
                pct_from_nadir = _safe_percent_change(nadir_vol, current_vol)

        trends[comp] = {
            "series": series,
            "current_timepoint": current_label,
            "reference_timepoint": reference_label,
            "current_volume_ml": current_vol,
            "reference_volume_ml": reference_vol,
            "percent_change_from_reference": pct_from_reference,
            "nadir_timepoint": nadir_timepoint,
            "nadir_volume_ml": nadir_vol,
            "percent_change_from_nadir": pct_from_nadir,
            "status_from_reference": _status_from_change(pct_from_reference),
        }

    new_lesion = None
    if isinstance(current_tp, dict):
        measurements = current_tp.get("measurements", {})
        if isinstance(measurements, dict):
            new_lesion = measurements.get("new_lesion")

    return {
        "mode": "multi_timepoint",
        "current_timepoint": current_label,
        "reference_timepoint": reference_label,
        "baseline_timepoint": payload.get("baseline_timepoint") or (usable_labels[0] if usable_labels else None),
        "usable_timepoints": usable_labels,
        "excluded_timepoints": excluded,
        "new_lesion_at_current_timepoint": new_lesion,
        "component_trends": trends,
    }


def _measurement_block_from_longitudinal_context(
    longitudinal_context: Dict[str, Any],
    component: str,
) -> Dict[str, Any]:
    trends = longitudinal_context.get("component_trends", {})
    comp = trends.get(component, {}) if isinstance(trends, dict) else {}

    return {
        "current_2d_product": None,
        "previous_2d_product": None,
        "current_volume_ml": comp.get("current_volume_ml"),
        "previous_volume_ml": comp.get("reference_volume_ml"),
        "percent_change_from_prior": comp.get("percent_change_from_reference"),
        "percent_change_from_nadir": comp.get("percent_change_from_nadir"),
        "status": comp.get("status_from_reference") or "unknown",
    }

# ============================================================
# Measurement parsing
# ============================================================

def _extract_measurement_block(measurements: Dict[str, Any], name: str) -> Dict[str, Any]:
    """
    Supports both old schema:
      current_2d_macdonald / previous_2d_macdonald
    and cleaner schema:
      current_2d_product / previous_2d_product / current_volume_ml / previous_volume_ml
    """
    block = measurements.get(name, {}) if isinstance(measurements, dict) else {}
    if not isinstance(block, dict):
        block = {}

    current_2d = _first_float(block, ["current_2d_product", "current_2d_macdonald"])
    previous_2d = _first_float(block, ["previous_2d_product", "previous_2d_macdonald"])

    current_volume = _first_float(block, ["current_volume_ml", "current_volume", "volume"])
    previous_volume = _first_float(block, ["previous_volume_ml", "previous_volume"])

    percent_from_prior = _safe_float(block.get("percent_change_from_prior"))
    percent_from_nadir = _safe_float(block.get("percent_change_from_nadir"))
    status = _normalize_text(block.get("status")) or "unknown"

    if percent_from_prior is None:
        if current_2d is not None and previous_2d is not None:
            percent_from_prior = _safe_percent_change(previous_2d, current_2d)
        elif current_volume is not None and previous_volume is not None:
            percent_from_prior = _safe_percent_change(previous_volume, current_volume)

    return {
        "current_2d_product": current_2d,
        "previous_2d_product": previous_2d,
        "current_volume_ml": current_volume,
        "previous_volume_ml": previous_volume,
        "percent_change_from_prior": percent_from_prior,
        "percent_change_from_nadir": percent_from_nadir,
        "status": status,
    }


def _derive_non_enhancing_abnormality(
    measurements: Dict[str, Any],
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Keep raw T2 and FLAIR separately, but create a combined field for RANO-style reasoning.
    """
    existing = measurements.get("non_enhancing_abnormality") if isinstance(measurements, dict) else None

    if isinstance(existing, dict):
        derived = _extract_measurement_block(measurements, "non_enhancing_abnormality")
        basis = existing.get("basis", ["FLAIR", "T2"])
        if not isinstance(basis, list):
            basis = [str(basis)]
        derived["basis"] = basis
        return derived

    flair = summary.get("flair", {})
    t2 = summary.get("t2", {})

    statuses: List[str] = []
    basis: List[str] = []

    for name, block in [("FLAIR", flair), ("T2", t2)]:
        if isinstance(block, dict):
            st = _normalize_text(block.get("status")).lower()
            if st and st != "unknown":
                statuses.append(st)
                basis.append(name)

    status = "unknown"
    if any(st in {"increased", "increase"} for st in statuses):
        status = "increased"
    elif any(st in {"decreased", "decrease"} for st in statuses):
        status = "decreased"
    elif "stable" in statuses:
        status = "stable"

    pct_values = [
        block.get("percent_change_from_prior")
        for block in [flair, t2]
        if isinstance(block, dict) and block.get("percent_change_from_prior") is not None
    ]
    pct_prior = max(pct_values) if pct_values else None

    return {
        "current_2d_product": None,
        "previous_2d_product": None,
        "current_volume_ml": None,
        "previous_volume_ml": None,
        "percent_change_from_prior": pct_prior,
        "percent_change_from_nadir": None,
        "status": status,
        "basis": basis or ["FLAIR", "T2"],
    }


def summarize_measurements(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Supports two input styles:
    1. Single/precomputed comparison in payload["measurements"].
    2. Multi-timepoint longitudinal input in payload["timepoints"].

    For multi-timepoint input, this computes current/reference/nadir features using all previous usable timepoints.
    """
    measurements = payload.get("measurements", {}) if isinstance(payload, dict) else {}
    timepoints = payload.get("timepoints", []) if isinstance(payload, dict) else []

    # Multi-timepoint path.
    if isinstance(timepoints, list) and timepoints:
        lc = build_longitudinal_context(payload)
        summary: Dict[str, Any] = {}

        summary["enhancing_tumor"] = _measurement_block_from_longitudinal_context(lc, "enhancing_tumor")
        summary["flair"] = _measurement_block_from_longitudinal_context(lc, "flair")
        summary["t2"] = _measurement_block_from_longitudinal_context(lc, "t2")

        non_enh = _measurement_block_from_longitudinal_context(lc, "non_enhancing_abnormality")
        if non_enh.get("current_volume_ml") is None and (
            summary["flair"].get("current_volume_ml") is not None
            or summary["t2"].get("current_volume_ml") is not None
        ):
            best_current = summary["flair"].get("current_volume_ml") or summary["t2"].get("current_volume_ml")
            best_previous = summary["flair"].get("previous_volume_ml") or summary["t2"].get("previous_volume_ml")
            pct_prior = summary["flair"].get("percent_change_from_prior")
            if pct_prior is None:
                pct_prior = summary["t2"].get("percent_change_from_prior")
            non_enh.update({
                "current_volume_ml": best_current,
                "previous_volume_ml": best_previous,
                "percent_change_from_prior": pct_prior,
                "status": _status_from_change(pct_prior),
                "basis": ["FLAIR", "T2"],
            })
        else:
            non_enh["basis"] = ["FLAIR", "T2"]

        summary["non_enhancing_abnormality"] = non_enh
        summary["new_lesion"] = lc.get("new_lesion_at_current_timepoint")

        # Optional top-level measurements can override or complement auto-derived values.
        if isinstance(measurements, dict) and measurements:
            for comp in ["enhancing_tumor", "flair", "t2", "non_enhancing_abnormality"]:
                if isinstance(measurements.get(comp), dict):
                    explicit = _extract_measurement_block(measurements, comp)
                    for k, v in explicit.items():
                        if v is not None and v != "unknown":
                            summary[comp][k] = v
                    if comp == "non_enhancing_abnormality" and "basis" in measurements[comp]:
                        summary[comp]["basis"] = measurements[comp]["basis"]
            if measurements.get("new_lesion") is not None:
                summary["new_lesion"] = measurements.get("new_lesion")

        return summary

    # Original single-timepoint / precomputed comparison path.
    summary: Dict[str, Any] = {}
    summary["enhancing_tumor"] = _extract_measurement_block(measurements, "enhancing_tumor")
    summary["flair"] = _extract_measurement_block(measurements, "flair")
    summary["t2"] = _extract_measurement_block(measurements, "t2")
    summary["non_enhancing_abnormality"] = _derive_non_enhancing_abnormality(measurements, summary)
    summary["new_lesion"] = measurements.get("new_lesion", None) if isinstance(measurements, dict) else None

    if isinstance(measurements, dict) and "t1" in measurements:
        summary["t1"] = _extract_measurement_block(measurements, "t1")

    return summary


def _measurement_narrative(measurement_summary: Dict[str, Any]) -> Dict[str, Any]:
    narrative: Dict[str, Any] = {}

    for modality, block in measurement_summary.items():
        if modality == "new_lesion":
            narrative[modality] = block
            continue

        if not isinstance(block, dict):
            narrative[modality] = {"status": "unknown"}
            continue

        narrative[modality] = {
            "current_2d_product": block.get("current_2d_product"),
            "previous_2d_product": block.get("previous_2d_product"),
            "current_volume_ml": block.get("current_volume_ml"),
            "previous_volume_ml": block.get("previous_volume_ml"),
            "percent_change_from_prior": block.get("percent_change_from_prior"),
            "percent_change_from_nadir": block.get("percent_change_from_nadir"),
            "status": block.get("status", "unknown"),
        }

        if "basis" in block:
            narrative[modality]["basis"] = block.get("basis")

    return narrative


def build_router_input(payload: Dict[str, Any]) -> str:
    measurement_summary = summarize_measurements(payload)
    longitudinal_context = build_longitudinal_context(payload)

    router_input = {
        "patient_id": payload.get("patient_id"),
        "timepoint": get_case_timepoint(payload),
        "current_timepoint": longitudinal_context.get("current_timepoint"),
        "reference_timepoint": longitudinal_context.get("reference_timepoint"),
        "tumor_type": payload.get("tumor_type"),
        "disease_site": payload.get("disease_site"),
        "treatment_setting": payload.get("treatment_setting"),
        "candidate_guideline": payload.get("candidate_guideline"),
        "clinical_context": payload.get("clinical_context", {}),
        "available_information": payload.get("available_information", {}),
        "measurements": measurement_summary,
        "longitudinal_context": longitudinal_context,
    }

    return json.dumps(router_input, indent=2, ensure_ascii=True)


# ============================================================
# Guideline selection + missing information
# ============================================================

def select_guideline(payload: Dict[str, Any]) -> Tuple[str, str]:
    candidate_raw = _normalize_text(payload.get("candidate_guideline"))
    candidate = candidate_raw.upper().replace("_", "-")

    tumor_type = _normalize_text(payload.get("tumor_type")).lower()
    disease_site = _normalize_text(payload.get("disease_site")).lower()

    clinical_context = payload.get("clinical_context", {}) if isinstance(payload, dict) else {}
    treatment_type = _normalize_text(clinical_context.get("treatment_type", "")).lower()

    candidate_aliases = {
        "RANO": "RANO",
        "RANO 2.0": "RANO 2.0",
        "RANO2.0": "RANO 2.0",
        "RANO-2.0": "RANO 2.0",
        "RANO-BM": "RANO-BM",
        "RANOBM": "RANO-BM",
        "RANO-LM": "RANO-LM",
        "RANOLM": "RANO-LM",
        "IRANO": "iRANO",
        "I-RANO": "iRANO",
        "RAPNO": "RAPNO",
        "IPCG": "IPCG",
        "LYRIC": "LYRIC",
        "RECIST": "RECIST",
        "RECIST 1.1": "RECIST 1.1",
        "MACDONALD": "Macdonald",
    }

    if candidate and candidate not in {"AUTO", "UNKNOWN", "NONE"}:
        normalized = candidate_aliases.get(candidate)
        if normalized:
            return normalized, "Using the candidate guideline provided in the input."

    if any(token in tumor_type or token in disease_site for token in ["leptomeningeal", "lm"]):
        return "RANO-LM", "Leptomeningeal metastasis context detected."

    if any(token in tumor_type for token in ["metastasis", "metastases", "brain metastasis", "brain metastases", "bm"]):
        if any(token in treatment_type for token in ["immunotherapy", "checkpoint", "pd-1", "pd-l1", "ctla-4"]):
            return "RANO-BM + iRANO", "Brain metastasis with immunotherapy context detected."
        return "RANO-BM", "Brain metastasis context detected."

    if any(token in tumor_type for token in ["pediatric", "medulloblastoma", "ependymoma", "diplastic", "dipg"]):
        return "RAPNO", "Pediatric or pediatric-like tumor context detected."

    if any(token in tumor_type for token in ["lymphoma", "pcnsl"]) or "lymphoma" in treatment_type:
        return "IPCG", "Primary CNS lymphoma context detected."

    if any(token in treatment_type for token in ["immunotherapy", "checkpoint", "pd-1", "pd-l1", "ctla-4"]):
        return "iRANO", "Immunotherapy context detected."

    if "glioblastoma" in tumor_type or "glioma" in tumor_type or "gbm" in tumor_type:
        return "RANO", "Glioma context is most consistent with RANO-style assessment."

    return "RANO", "Defaulting to RANO because no more specific neuro-oncology response framework was detected."


def _block_has_any_measurement(block: Dict[str, Any]) -> bool:
    if not isinstance(block, dict):
        return False

    keys = [
        "current_2d_product",   # delete
        "current_2d_macdonald", # delete
        "current_volume_ml",
        "current_volume",
        "percent_change_from_prior",
        "percent_change_from_nadir",  # percent change compared with the smallest previous tumor measurement
        "status",
    ]

    for key in keys:
        value = block.get(key)
        if key == "status":
            if not _is_unknown(value):
                return True
        elif value is not None:
            return True

    return False


def _dedupe_strings(items: List[str]) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for item in items:
        if item not in seen:
            deduped.append(item)
            seen.add(item)
    return deduped


def detect_information_gaps(payload: Dict[str, Any], selected_guideline: str) -> Dict[str, List[str]]:
    """
    Split missing information into two levels:

    1. critical_missing_information:
       Missing MRI/timepoint information that prevents even a provisional MRI-driven assessment.

    2. supportive_missing_information:
       Clinical/treatment information that improves formal guideline completeness but should not
       force `insufficient_information` when longitudinal MRI data are usable.
    """
    critical: List[str] = []
    supportive: List[str] = []

    clinical_context = payload.get("clinical_context", {}) if isinstance(payload, dict) else {}
    available_information = payload.get("available_information", {}) if isinstance(payload, dict) else {}
    measurements = payload.get("measurements", {}) if isinstance(payload, dict) else {}

    # Basic metadata is useful but should not block an imaging-driven assessment.
    for key in ["patient_id", "tumor_type", "treatment_setting"]:
        if _is_unknown(payload.get(key)):
            supportive.append(key)

    has_longitudinal_timepoints = isinstance(payload.get("timepoints"), list) and len(payload.get("timepoints")) > 0

    if _is_unknown(get_case_timepoint(payload)) and not has_longitudinal_timepoints:
        critical.append("timepoint/current_timepoint")

    if isinstance(available_information, dict):
        if available_information.get("mri_available") is not True:
            critical.append("available_information.mri_available")

    if (not isinstance(measurements, dict) or not measurements) and not has_longitudinal_timepoints:
        critical.append("measurements")
    elif has_longitudinal_timepoints:
        lc = build_longitudinal_context(payload)
        current_label = lc.get("current_timepoint")
        reference_label = lc.get("reference_timepoint")
        usable_timepoints = lc.get("usable_timepoints", [])

        if not current_label:
            critical.append("current_timepoint")
        if not reference_label and len(usable_timepoints) >= 2:
            supportive.append("reference_timepoint_auto_selected_or_missing")
        if len(usable_timepoints) < 2:
            critical.append("at_least_two_usable_mri_timepoints")

        trends = lc.get("component_trends", {}) if isinstance(lc, dict) else {}
        enh = trends.get("enhancing_tumor", {}) if isinstance(trends, dict) else {}
        flair = trends.get("flair", {}) if isinstance(trends, dict) else {}
        t2 = trends.get("t2", {}) if isinstance(trends, dict) else {}
        non_enh = trends.get("non_enhancing_abnormality", {}) if isinstance(trends, dict) else {}

        has_enhancing_comparison = (
            enh.get("current_volume_ml") is not None
            and (
                enh.get("reference_volume_ml") is not None
                or enh.get("nadir_volume_ml") is not None
                or enh.get("percent_change_from_reference") is not None
                or enh.get("percent_change_from_nadir") is not None
            )
        )
        has_non_enhancing_comparison = any(
            block.get("current_volume_ml") is not None
            and (
                block.get("reference_volume_ml") is not None
                or block.get("nadir_volume_ml") is not None
                or block.get("percent_change_from_reference") is not None
                or block.get("percent_change_from_nadir") is not None
            )
            for block in [flair, t2, non_enh]
            if isinstance(block, dict)
        )

        if not has_enhancing_comparison and not has_non_enhancing_comparison:
            critical.append("longitudinal_tumor_measurement_comparison")

        if lc.get("new_lesion_at_current_timepoint") is None:
            supportive.append("measurements.new_lesion")

    else:
        if not isinstance(measurements, dict):
            measurements = {}
        enhancing = measurements.get("enhancing_tumor", {})
        if not _block_has_any_measurement(enhancing):
            critical.append("measurements.enhancing_tumor.measurement_or_status")

        non_enh = measurements.get("non_enhancing_abnormality", {})
        flair = measurements.get("flair", {})
        t2 = measurements.get("t2", {})

        if not (
            _block_has_any_measurement(non_enh)
            or _block_has_any_measurement(flair)
            or _block_has_any_measurement(t2)
        ):
            critical.append("measurements.non_enhancing_abnormality_or_t2_flair_status")

        if measurements.get("new_lesion", None) is None:
            supportive.append("measurements.new_lesion")

    guideline_base = selected_guideline.split("+")[0].strip()

    # Clinical/treatment fields are supportive by default.
    if guideline_base in {"RANO", "RANO 2.0", "RANO-BM", "RANO-LM", "iRANO"}:
        if not isinstance(clinical_context, dict) or _is_unknown(clinical_context.get("clinical_status")):
            supportive.append("clinical_context.clinical_status")
        if not isinstance(clinical_context, dict) or _is_unknown(clinical_context.get("steroid_status")):
            supportive.append("clinical_context.steroid_status")
        if not isinstance(clinical_context, dict) or _is_unknown(clinical_context.get("treatment_type")):
            supportive.append("clinical_context.treatment_type")
        if not isinstance(clinical_context, dict) or _is_unknown(clinical_context.get("treatment_start_date")):
            supportive.append("clinical_context.treatment_start_date")
        if isinstance(available_information, dict) and available_information.get("steroid_info_available") is False:
            supportive.append("available_information.steroid_info_available")

    if guideline_base in {"RANO", "RANO 2.0"}:
        if _is_unknown(payload.get("scan_timing_relative_to_radiotherapy")):
            supportive.append("scan_timing_relative_to_radiotherapy")

    if "iRANO" in selected_guideline:
        if not isinstance(clinical_context, dict) or _is_unknown(clinical_context.get("immunotherapy_start_date")):
            supportive.append("clinical_context.immunotherapy_start_date")
        if _is_unknown(payload.get("scan_timing_relative_to_immunotherapy")):
            supportive.append("scan_timing_relative_to_immunotherapy")

    if guideline_base == "RANO-BM":
        if _is_unknown(payload.get("extracranial_disease_status")):
            supportive.append("extracranial_disease_status")

    if guideline_base == "RANO-LM":
        if _is_unknown(payload.get("csf_cytology_status")):
            supportive.append("csf_cytology_status")
        if _is_unknown(payload.get("neurologic_exam_status")):
            supportive.append("neurologic_exam_status")

    critical = _dedupe_strings(critical)
    supportive = _dedupe_strings([x for x in supportive if x not in set(critical)])

    return {
        "critical_missing_information": critical,
        "supportive_missing_information": supportive,
        "missing_information": critical + supportive,
    }


def detect_missing_information(payload: Dict[str, Any], selected_guideline: str) -> List[str]:
    """Backward-compatible wrapper for older code paths."""
    return detect_information_gaps(payload, selected_guideline)["missing_information"]


def _has_clinical_context(payload: Dict[str, Any]) -> bool:
    clinical_context = payload.get("clinical_context", {}) if isinstance(payload, dict) else {}
    if not isinstance(clinical_context, dict) or not clinical_context:
        return False
    return any(not _is_unknown(v) for v in clinical_context.values())


def _pct_any(*values: Optional[float]) -> Optional[float]:
    for value in values:
        if value is not None:
            return value
    return None


def build_mri_driven_preassessment(
    payload: Dict[str, Any],
    measurement_summary: Dict[str, Any],
    longitudinal_context: Dict[str, Any],
    information_gaps: Dict[str, List[str]],
) -> Dict[str, Any]:
    """
    Conservative MRI-first preassessment.

    This is not meant to replace guideline retrieval. It gives the LLM a strong structured prior
    so it does not collapse to `insufficient_information` merely because clinical_context is absent.
    """
    critical_missing = information_gaps.get("critical_missing_information", [])
    supportive_missing = information_gaps.get("supportive_missing_information", [])

    evidence: List[str] = []
    suggested = "insufficient_information"
    basis = "insufficient_MRI"
    confidence = "none"

    if critical_missing:
        return {
            "suggested_response_assessment": suggested,
            "assessment_basis": basis,
            "confidence": confidence,
            "clinical_context_available": _has_clinical_context(payload),
            "reason": "Critical MRI/timepoint information is missing.",
            "evidence": evidence,
            "critical_missing_information": critical_missing,
            "supportive_missing_information": supportive_missing,
        }

    new_lesion = measurement_summary.get("new_lesion")
    enh = measurement_summary.get("enhancing_tumor", {}) if isinstance(measurement_summary.get("enhancing_tumor"), dict) else {}
    non_enh = measurement_summary.get("non_enhancing_abnormality", {}) if isinstance(measurement_summary.get("non_enhancing_abnormality"), dict) else {}
    flair = measurement_summary.get("flair", {}) if isinstance(measurement_summary.get("flair"), dict) else {}
    t2 = measurement_summary.get("t2", {}) if isinstance(measurement_summary.get("t2"), dict) else {}

    enh_pct_ref = enh.get("percent_change_from_prior")
    enh_pct_nadir = enh.get("percent_change_from_nadir")
    non_enh_pct_ref = _pct_any(
        non_enh.get("percent_change_from_prior"),
        flair.get("percent_change_from_prior"),
        t2.get("percent_change_from_prior"),
    )
    non_enh_pct_nadir = _pct_any(
        non_enh.get("percent_change_from_nadir"),
        flair.get("percent_change_from_nadir"),
        t2.get("percent_change_from_nadir"),
    )

    max_growth = max([v for v in [enh_pct_ref, enh_pct_nadir, non_enh_pct_ref, non_enh_pct_nadir] if v is not None], default=None)
    max_shrink = min([v for v in [enh_pct_ref, enh_pct_nadir, non_enh_pct_ref, non_enh_pct_nadir] if v is not None], default=None)

    if new_lesion is True:
        suggested = "PD"
        evidence.append("New lesion is reported at the current timepoint.")
    elif max_growth is not None and max_growth >= 40.0:
        suggested = "PD"
        evidence.append(f"Largest MRI tumor-burden increase is {max_growth:.1f}% compared with reference or nadir.")
    elif max_shrink is not None and max_shrink <= -65.0:
        suggested = "PR"
        evidence.append(f"Largest MRI tumor-burden decrease is {abs(max_shrink):.1f}% compared with reference or nadir.")
    elif max_growth is not None or max_shrink is not None:
        suggested = "SD"
        if max_growth is not None:
            evidence.append(f"Largest MRI tumor-burden increase is {max_growth:.1f}%, below the provisional progression threshold used by this preassessment.")
        if max_shrink is not None:
            evidence.append(f"Largest MRI tumor-burden decrease is {abs(max_shrink):.1f}%, below the provisional response threshold used by this preassessment.")
    else:
        # Fall back to qualitative status when percentages are unavailable.
        statuses = [
            _normalize_text(enh.get("status")).lower(),
            _normalize_text(non_enh.get("status")).lower(),
            _normalize_text(flair.get("status")).lower(),
            _normalize_text(t2.get("status")).lower(),
        ]
        if any(st in {"increased", "increase", "worse", "worsened"} for st in statuses):
            suggested = "PD"
            evidence.append("Qualitative MRI status indicates increased tumor abnormality.")
        elif any(st in {"decreased", "decrease", "improved"} for st in statuses):
            suggested = "PR"
            evidence.append("Qualitative MRI status indicates decreased tumor abnormality.")
        elif any(st == "stable" for st in statuses):
            suggested = "SD"
            evidence.append("Qualitative MRI status indicates stable tumor abnormality.")

    if suggested != "insufficient_information":
        basis = "MRI-driven_with_clinical_support" if _has_clinical_context(payload) else "MRI-driven"
        confidence = "moderate" if not supportive_missing else "low-to-moderate"

    # Add component-level evidence for readability.
    for name, block in [
        ("enhancing tumor", enh),
        ("non-enhancing/T2/FLAIR abnormality", non_enh),
    ]:
        if not isinstance(block, dict):
            continue
        pct_prior = block.get("percent_change_from_prior")
        pct_nadir = block.get("percent_change_from_nadir")
        status = block.get("status")
        if pct_prior is not None:
            evidence.append(f"{name} changed {pct_prior:.1f}% from the selected reference timepoint.")
        if pct_nadir is not None:
            evidence.append(f"{name} changed {pct_nadir:.1f}% from nadir.")
        if pct_prior is None and pct_nadir is None and not _is_unknown(status):
            evidence.append(f"{name} status is {status}.")

    return {
        "suggested_response_assessment": suggested,
        "assessment_basis": basis,
        "confidence": confidence,
        "clinical_context_available": _has_clinical_context(payload),
        "reason": "MRI-first preassessment based on longitudinal tumor measurements and new lesion status.",
        "evidence": _dedupe_strings(evidence),
        "critical_missing_information": critical_missing,
        "supportive_missing_information": supportive_missing,
    }


def repair_overconservative_llm_output(
    parsed: Dict[str, Any],
    mri_driven_preassessment: Dict[str, Any],
    information_gaps: Dict[str, List[str]],
) -> Dict[str, Any]:
    """
    If the LLM returns insufficient_information only despite usable MRI evidence,
    replace it with the MRI-driven preassessment and make the caveat explicit.
    """
    if not isinstance(parsed, dict):
        return parsed

    suggested = mri_driven_preassessment.get("suggested_response_assessment")
    critical_missing = information_gaps.get("critical_missing_information", [])

    parsed.setdefault("critical_missing_information", critical_missing)
    parsed.setdefault("supportive_missing_information", information_gaps.get("supportive_missing_information", []))
    parsed.setdefault("missing_information", information_gaps.get("missing_information", []))
    parsed.setdefault("assessment_basis", mri_driven_preassessment.get("assessment_basis", "MRI-driven"))

    if (
        parsed.get("response_assessment") == "insufficient_information"
        and suggested in {"CR", "PR", "SD", "PD"}
        and not critical_missing
    ):
        evidence = parsed.get("evidence", [])
        if not isinstance(evidence, list):
            evidence = [str(evidence)]
        evidence.extend(mri_driven_preassessment.get("evidence", []))

        parsed["response_assessment"] = suggested
        parsed["assessment_basis"] = mri_driven_preassessment.get("assessment_basis", "MRI-driven")
        parsed["confidence"] = mri_driven_preassessment.get("confidence", "low-to-moderate")
        parsed["evidence"] = _dedupe_strings([str(x) for x in evidence])
        parsed["caution"] = (
            _normalize_text(parsed.get("caution"))
            + " MRI data were sufficient for a provisional MRI-driven assessment; missing clinical context was treated as a confidence-limiting caveat rather than a hard blocker."
        ).strip()
        parsed["user_hint"] = (
            "MRI findings are sufficient for a provisional assessment. Clinical status, steroid status, and treatment timing can improve formal guideline completeness, but they are not required for this MRI-driven output."
        )

    return parsed


# ============================================================
# LLM + embeddings
# ============================================================

@lru_cache(maxsize=1)
def get_llm():
    transformers = importlib.import_module("transformers")
    hf_module = importlib.import_module("langchain_huggingface")

    tokenizer = transformers.AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID)

    quantization_config = None
    device_map = None
    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32
    }

    if torch.cuda.is_available():
        try:
            quantization_config = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            device_map = "auto"
        except Exception as e:
            debug_print("4-bit quantization unavailable:", e)
            quantization_config = None
            device_map = None

    model = transformers.AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_ID,
        device_map=device_map,
        quantization_config=quantization_config,
        **model_kwargs,
    )

    text_generation_pipeline = transformers.pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=4096,
        do_sample=False,
        return_full_text=False,
        temperature=0.0,
        repetition_penalty=1.08,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    return hf_module.HuggingFacePipeline(pipeline=text_generation_pipeline)


@lru_cache(maxsize=1)
def get_embedding_model():
    hf_module = importlib.import_module("langchain_huggingface")
    return hf_module.HuggingFaceEmbeddings(model_name=DEFAULT_EMBEDDING_MODEL)


# ============================================================
# PDF loading + in-memory retrieval
# No Chroma. No sqlite. No chromadb.
# ============================================================

class SimpleInMemoryRetriever:
    """
    Small in-memory cosine similarity retriever.

    This avoids Chroma/chromadb/sqlite issues.
    Good enough for a small guideline knowledge base.
    """

    def __init__(self, documents, embedding_model, k: int = 4):
        self.documents = documents
        self.embedding_model = embedding_model
        self.k = k

        self.doc_texts = [doc.page_content for doc in documents]
        debug_print(f"Embedding {len(self.doc_texts)} chunks...")

        self.doc_embeddings = embedding_model.embed_documents(self.doc_texts)

    def invoke(self, query: str):
        import numpy as np

        if not self.documents:
            return []

        query_embedding = self.embedding_model.embed_query(query)

        doc_emb = np.array(self.doc_embeddings, dtype=np.float32)
        q_emb = np.array(query_embedding, dtype=np.float32)

        doc_norm = np.linalg.norm(doc_emb, axis=1) + 1e-8
        q_norm = np.linalg.norm(q_emb) + 1e-8

        scores = (doc_emb @ q_emb) / (doc_norm * q_norm)
        top_indices = np.argsort(scores)[::-1][: self.k]

        return [self.documents[i] for i in top_indices]


def load_guideline_documents(guideline_pdf: str):
    loader_module = importlib.import_module("langchain_community.document_loaders")
    loader = loader_module.PyPDFLoader(guideline_pdf)
    return loader.load()


def split_documents(docs):
    splitter_module = importlib.import_module("langchain_text_splitters")
    splitter = splitter_module.RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        length_function=len,
    )
    return splitter.split_documents(docs)


def build_retriever(guideline_pdf: str):
    pdf_path = Path(guideline_pdf)

    if not pdf_path.exists():
        raise FileNotFoundError(f"Guideline PDF not found: {guideline_pdf}")

    docs = load_guideline_documents(str(pdf_path))
    debug_print(f"Loaded {len(docs)} pages from {pdf_path}")

    chunks = split_documents(docs)
    debug_print(f"Split {pdf_path.name} into {len(chunks)} chunks")

    if not chunks:
        raise ValueError(f"No text chunks extracted from guideline PDF: {guideline_pdf}")

    return SimpleInMemoryRetriever(
        documents=chunks,
        embedding_model=get_embedding_model(),
        k=GUIDELINE_SEARCH_K,
    )


def preload_guidelines(guideline_dir: str = GUIDELINE_DIR):
    """
    Load all PDF files under guideline_dir and build per-PDF in-memory retrievers.
    """
    global PREBUILT_RETRIEVERS, PREBUILT_GUIDELINES

    path = Path(guideline_dir)
    debug_print("GUIDELINE_DIR:", path)

    if not path.exists() or not path.is_dir():
        debug_print("Guideline directory does not exist or is not a directory.")
        return None

    pdf_paths = sorted(path.glob("**/*.pdf"))
    debug_print("PDFs found:", [str(p) for p in pdf_paths])

    if not pdf_paths:
        debug_print("No PDF files found in guideline directory.")
        return None

    for p in pdf_paths:
        pdf_path = str(p)

        try:
            retriever = build_retriever(pdf_path)
            PREBUILT_RETRIEVERS[pdf_path] = retriever

            name = p.stem
            tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
            PREBUILT_GUIDELINES.append(
                {
                    "path": pdf_path,
                    "name": name,
                    "tokens": tokens,
                }
            )

            debug_print(f"Preloaded guideline: {name} -> {pdf_path}")

        except Exception as e:
            debug_print(f"Failed to load guideline PDF {pdf_path}: {e}")
            continue

    debug_print("PREBUILT_GUIDELINES:", PREBUILT_GUIDELINES)
    debug_print("PREBUILT_RETRIEVERS:", list(PREBUILT_RETRIEVERS.keys()))

    return PREBUILT_RETRIEVERS


def _get_docs_from_retriever(retriever, query: str):
    if retriever is None:
        return []

    if hasattr(retriever, "invoke"):
        try:
            docs = retriever.invoke(query)
            return docs or []
        except Exception as e:
            debug_print(f"retriever.invoke failed: {e}")

    return []


def _normalize_uploaded_file_path(guideline_pdf: Optional[Any]) -> Optional[str]:
    """
    Gradio type='filepath' usually returns a string path, but this handles other cases.
    """
    if guideline_pdf is None:
        return None

    if isinstance(guideline_pdf, str):
        return guideline_pdf

    if isinstance(guideline_pdf, dict):
        for key in ["path", "name"]:
            if guideline_pdf.get(key):
                return str(guideline_pdf[key])

    return str(guideline_pdf)


def _guideline_base_names(selected_guideline: str) -> List[str]:
    parts = [p.strip() for p in selected_guideline.split("+") if p.strip()]
    return parts or [selected_guideline]


def _find_matching_prebuilt_paths(selected_guideline: str) -> List[str]:
    selected_parts = _guideline_base_names(selected_guideline)

    # 1. Exact file map first.
    mapped_paths: List[str] = []

    for part in selected_parts:
        for p in GUIDELINE_FILE_MAP.get(part, []):
            if Path(p).exists():
                mapped_paths.append(p)

    if mapped_paths:
        deduped = []
        seen = set()
        for p in mapped_paths:
            if p not in seen:
                deduped.append(p)
                seen.add(p)

        debug_print("Using GUIDELINE_FILE_MAP paths:", deduped)
        return deduped

    # 2. Fuzzy match against preloaded guideline names.
    matches: List[str] = []

    for part in selected_parts:
        s = part.lower()
        tokens = [t for t in re.split(r"[^a-z0-9]+", s) if t]

        for meta in PREBUILT_GUIDELINES:
            name_lower = meta["name"].lower()
            meta_tokens = meta["tokens"]

            # Special cases.
            if part == "RANO-BM" and (
                "bm" in meta_tokens
                or ("brain" in meta_tokens and "metast" in name_lower)
                or "rano-bm" in name_lower
            ):
                matches.append(meta["path"])
                continue

            if part == "RANO-LM" and (
                "lm" in meta_tokens
                or "leptomeningeal" in name_lower
                or "rano-lm" in name_lower
            ):
                matches.append(meta["path"])
                continue

            if part == "iRANO" and ("irano" in meta_tokens or "irano" in name_lower or "i-rano" in name_lower):
                matches.append(meta["path"])
                continue

            if part == "RANO 2.0" and (
                ("rano" in name_lower and "2" in meta_tokens)
                or "rano2" in name_lower
                or "rano2.0" in name_lower
                or "rano_2_0" in name_lower
            ):
                matches.append(meta["path"])
                continue

            if part == "RANO" and "rano" in name_lower:
                matches.append(meta["path"])
                continue

            # General fuzzy match.
            if s and s in name_lower:
                matches.append(meta["path"])
                continue

            if tokens and all(tok in meta_tokens or tok in name_lower for tok in tokens):
                matches.append(meta["path"])
                continue

    deduped = []
    seen = set()

    for p in matches:
        if p not in seen:
            deduped.append(p)
            seen.add(p)

    if deduped:
        debug_print("Fuzzy matched guideline paths:", deduped)
        return deduped

    # 3. Final fallback: retrieve from all available PDFs.
    all_paths = [m["path"] for m in PREBUILT_GUIDELINES]
    debug_print("No guideline match found; using all preloaded guideline paths:", all_paths)

    return all_paths


def retrieve_guideline_context(
    query: str,
    selected_guideline: str,
    guideline_pdf: Optional[Any] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Retrieve guideline context. No rule-based fallback is performed.
    """
    debug: Dict[str, Any] = {
        "selected_guideline": selected_guideline,
        "guideline_pdf_uploaded": bool(guideline_pdf),
        "uploaded_pdf_path": None,
        "candidate_paths": [],
        "retrieved_doc_count": 0,
        "guideline_dir": GUIDELINE_DIR,
        "prebuilt_guidelines": PREBUILT_GUIDELINES,
        "prebuilt_retrievers": list(PREBUILT_RETRIEVERS.keys()),
    }

    uploaded_path = _normalize_uploaded_file_path(guideline_pdf)

    if uploaded_path:
        debug["uploaded_pdf_path"] = uploaded_path
        retriever = build_retriever(uploaded_path)
        docs = _get_docs_from_retriever(retriever, query)
        debug["retrieved_doc_count"] = len(docs)
        context = "\n\n".join(doc.page_content for doc in docs[:GUIDELINE_SEARCH_K])
        return context, debug

    if not PREBUILT_RETRIEVERS:
        debug_print("No prebuilt retrievers found. Trying preload_guidelines() now.")
        preload_guidelines()

    candidate_paths = _find_matching_prebuilt_paths(selected_guideline)
    debug["candidate_paths"] = candidate_paths

    aggregated_docs = []
    per_path_counts: Dict[str, int] = {}

    for p in candidate_paths:
        retriever = PREBUILT_RETRIEVERS.get(p)

        if retriever is None and Path(p).exists():
            try:
                retriever = build_retriever(p)
                PREBUILT_RETRIEVERS[p] = retriever
            except Exception as e:
                debug_print(f"Could not build retriever for {p}: {e}")
                continue

        docs = _get_docs_from_retriever(retriever, query)
        per_path_counts[p] = len(docs)
        aggregated_docs.extend(docs)

    debug["per_path_retrieved_counts"] = per_path_counts
    debug["retrieved_doc_count"] = len(aggregated_docs)
    debug["prebuilt_guidelines"] = PREBUILT_GUIDELINES
    debug["prebuilt_retrievers"] = list(PREBUILT_RETRIEVERS.keys())

    context = "\n\n".join(doc.page_content for doc in aggregated_docs[:GUIDELINE_SEARCH_K])
    return context, debug


# ============================================================
# Output helpers
# ============================================================

def _no_retrieval_output(
    payload: Dict[str, Any],
    selected_guideline: str,
    guideline_rationale: str,
    measurement_summary: Dict[str, Any],
    missing_information: List[str],
    retrieval_debug: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "selected_guideline": selected_guideline,
        "guideline_rationale": guideline_rationale,
        "measurement_summary": measurement_summary,
        "missing_information": missing_information,
        "retrieved_evidence_summary": "",
        "response_assessment": "insufficient_information",
        "confidence": "none",
        "evidence": [],
        "user_hint": (
            "No guideline evidence was retrieved, so the system did not generate a response assessment. "
            "Check guideline PDF paths, PDF text extraction, selected guideline matching, or retriever configuration."
        ),
        "caution": "No RAG evidence was retrieved. Output intentionally stopped instead of using rule-based fallback.",
        "patient_id": payload.get("patient_id"),
        "timepoint": get_case_timepoint(payload),
        "retrieval_debug": retrieval_debug,
    }


def _llm_parse_failure_output(
    payload: Dict[str, Any],
    selected_guideline: str,
    guideline_rationale: str,
    measurement_summary: Dict[str, Any],
    missing_information: List[str],
    retrieved_context: str,
    output_text: str,
    retrieval_debug: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "selected_guideline": selected_guideline,
        "guideline_rationale": guideline_rationale,
        "measurement_summary": measurement_summary,
        "missing_information": missing_information,
        "retrieved_evidence_summary": retrieved_context[:1200],
        "response_assessment": "insufficient_information",
        "confidence": "none",
        "evidence": [],
        "user_hint": (
            "Guideline evidence was retrieved, but the LLM did not return valid JSON. "
            "Check the raw LLM output and prompt formatting."
        ),
        "caution": "No rule-based fallback was used.",
        "patient_id": payload.get("patient_id"),
        "timepoint": get_case_timepoint(payload),
        "llm_raw_output": output_text,
        "retrieval_debug": retrieval_debug,
    }


# ============================================================
# Main route
# ============================================================

def route_and_assess(
    payload_text: str,
    guideline_pdf: Optional[Any] = None,
    extra_question: str = "",
) -> Dict[str, Any]:
    payload = parse_payload(payload_text)

    measurement_summary = summarize_measurements(payload)
    selected_guideline, guideline_rationale = select_guideline(payload)
    information_gaps = detect_information_gaps(payload, selected_guideline)
    missing_information = information_gaps["missing_information"]

    longitudinal_context = build_longitudinal_context(payload)
    mri_driven_preassessment = build_mri_driven_preassessment(
        payload=payload,
        measurement_summary=measurement_summary,
        longitudinal_context=longitudinal_context,
        information_gaps=information_gaps,
    )

    assessment_seed = {
        "patient_id": payload.get("patient_id"),
        "timepoint": get_case_timepoint(payload),
        "current_timepoint": longitudinal_context.get("current_timepoint"),
        "reference_timepoint": longitudinal_context.get("reference_timepoint"),
        "selected_guideline": selected_guideline,
        "guideline_rationale": guideline_rationale,
        "critical_missing_information": information_gaps["critical_missing_information"],
        "supportive_missing_information": information_gaps["supportive_missing_information"],
        "missing_information": missing_information,
        "mri_driven_preassessment": mri_driven_preassessment,
        "retrieval_query": build_router_input(payload),
        "measurement_summary": _measurement_narrative(measurement_summary),
        "longitudinal_context": longitudinal_context,
        "clinical_context": payload.get("clinical_context", {}),
        "clinical_context_available": _has_clinical_context(payload),
        "question": extra_question,
    }

    query = json.dumps(
        {
            "selected_guideline": selected_guideline,
            "tumor_type": payload.get("tumor_type"),
            "disease_site": payload.get("disease_site"),
            "treatment_setting": payload.get("treatment_setting"),
            "measurement_summary": assessment_seed["measurement_summary"],
            "longitudinal_context": longitudinal_context,
            "mri_driven_preassessment": mri_driven_preassessment,
            "critical_missing_information": information_gaps["critical_missing_information"],
            "supportive_missing_information": information_gaps["supportive_missing_information"],
            "question": extra_question,
        },
        indent=2,
        ensure_ascii=True,
    )

    retrieved_context, retrieval_debug = retrieve_guideline_context(
        query=query,
        selected_guideline=selected_guideline,
        guideline_pdf=guideline_pdf,
    )

    if not retrieved_context.strip():
        return _no_retrieval_output(
            payload=payload,
            selected_guideline=selected_guideline,
            guideline_rationale=guideline_rationale,
            measurement_summary=measurement_summary,
            missing_information=missing_information,
            retrieval_debug=retrieval_debug,
        )

    llm = get_llm()
    router_json = json.dumps(assessment_seed, indent=2, ensure_ascii=True)

    synthesis_prompt = SYNTHESIS_PROMPT.format(
        guideline_context=retrieved_context,
        assessment_json=router_json,
    )

    raw_output = llm.invoke(synthesis_prompt)
    output_text = raw_output if isinstance(raw_output, str) else getattr(raw_output, "content", str(raw_output))
    print("\n========== RAW LLM OUTPUT ==========")
    print(output_text)
    print("========== END RAW LLM OUTPUT ==========\n")

    parsed = extract_json_object(output_text)

    if isinstance(parsed, dict):
        parsed.setdefault("retrieved_evidence_summary", retrieved_context[:1200])
        parsed.setdefault("critical_missing_information", information_gaps["critical_missing_information"])
        parsed.setdefault("supportive_missing_information", information_gaps["supportive_missing_information"])
        parsed.setdefault("missing_information", missing_information)
        parsed = repair_overconservative_llm_output(
            parsed=parsed,
            mri_driven_preassessment=mri_driven_preassessment,
            information_gaps=information_gaps,
        )
        parsed["retrieval_debug"] = retrieval_debug
        return parsed

    return _llm_parse_failure_output(
        payload=payload,
        selected_guideline=selected_guideline,
        guideline_rationale=guideline_rationale,
        measurement_summary=measurement_summary,
        missing_information=missing_information,
        retrieved_context=retrieved_context,
        output_text=output_text,
        retrieval_debug=retrieval_debug,
    )


# ============================================================
# Demo payload + Gradio app
# ============================================================

EXAMPLE_PAYLOAD = {
    "patient_id": "Patient-002",
    "dataset": "Lumiere",
    "tumor_type": "glioblastoma",
    "disease_site": "brain parenchyma",
    "treatment_setting": "post-treatment longitudinal follow-up",
    "candidate_guideline": "RANO",

    "current_timepoint": "week-047",
    "reference_timepoint": "week-040-2",
    "baseline_timepoint": "week-003",

    "timepoints": [
        {
            "timepoint": "week-000",
            "modalities_available": ["FLAIR", "CT1", "T2", "T1"],
            "segmentation_available": True,
            "measurements": {
                "enhancing_tumor": {"volume_ml": 20.5, "status": "present"},
                "flair": {"volume_ml": 38.2, "status": "present"},
                "t2": {"volume_ml": 36.9, "status": "present"},
                "non_enhancing_abnormality": {"volume_ml": 38.2, "basis": ["FLAIR", "T2"], "status": "present"},
                "new_lesion": False,
            },
        },
        {
            "timepoint": "week-003",
            "modalities_available": ["FLAIR", "CT1", "T2", "T1"],
            "segmentation_available": True,
            "measurements": {
                "enhancing_tumor": {"volume_ml": 0.0, "status": "decreased"},
                "flair": {"volume_ml": 18.4, "status": "decreased"},
                "t2": {"volume_ml": 19.0, "status": "decreased"},
                "non_enhancing_abnormality": {"volume_ml": 18.4, "basis": ["FLAIR", "T2"], "status": "decreased"},
                "new_lesion": False,
            },
        },
        {
            "timepoint": "week-021",
            "modalities_available": ["FLAIR", "CT1", "T2", "T1"],
            "segmentation_available": True,
            "measurements": {
                "enhancing_tumor": {"volume_ml": 8.2, "status": "increased"},
                "flair": {"volume_ml": 24.6, "status": "increased"},
                "t2": {"volume_ml": 25.1, "status": "increased"},
                "non_enhancing_abnormality": {"volume_ml": 24.6, "basis": ["FLAIR", "T2"], "status": "increased"},
                "new_lesion": False,
            },
        },
        {
            "timepoint": "week-037",
            "modalities_available": ["FLAIR", "CT1", "T2", "T1"],
            "segmentation_available": True,
            "measurements": {
                "enhancing_tumor": {"volume_ml": 15.6, "status": "increased"},
                "flair": {"volume_ml": 28.5, "status": "increased"},
                "t2": {"volume_ml": 29.0, "status": "increased"},
                "non_enhancing_abnormality": {"volume_ml": 28.5, "basis": ["FLAIR", "T2"], "status": "increased"},
                "new_lesion": False,
            },
        },
        {
            "timepoint": "week-040-1",
            "modalities_available": ["CT1"],
            "segmentation_available": False,
            "usable_for_response_assessment": False,
            "reason": "Only one modality and no segmentation available.",
        },
        {
            "timepoint": "week-040-2",
            "modalities_available": ["FLAIR", "CT1", "T2", "T1"],
            "segmentation_available": True,
            "measurements": {
                "enhancing_tumor": {"volume_ml": 15.6, "status": "stable"},
                "flair": {"volume_ml": 28.5, "status": "stable"},
                "t2": {"volume_ml": 29.0, "status": "stable"},
                "non_enhancing_abnormality": {"volume_ml": 28.5, "basis": ["FLAIR", "T2"], "status": "stable"},
                "new_lesion": False,
            },
        },
        {
            "timepoint": "week-047",
            "modalities_available": ["FLAIR", "CT1", "T2", "T1"],
            "segmentation_available": True,
            "measurements": {
                "enhancing_tumor": {"volume_ml": 28.08, "status": "increased"},
                "flair": {"volume_ml": 44.2, "status": "increased"},
                "t2": {"volume_ml": 43.8, "status": "increased"},
                "non_enhancing_abnormality": {"volume_ml": 44.2, "basis": ["FLAIR", "T2"], "status": "increased"},
                "new_lesion": True,
            },
        },
    ],

    "clinical_context": {
        "clinical_status": "worsened",
        "neurologic_status": "new mild left-sided weakness and worsening headaches",
        "steroid_status": "increased",
        "current_steroid_dose": "dexamethasone 4 mg twice daily",
        "previous_steroid_dose": "dexamethasone 2 mg once daily",
        "treatment_type": "surgical resection followed by radiotherapy with concurrent and adjuvant temozolomide",
        "treatment_start_date": "week-004",
        "radiotherapy_completed_at": "week-010",
    },

    "scan_timing_relative_to_radiotherapy": "37 weeks after completion of radiotherapy",

    "available_information": {
        "mri_available": True,
        "longitudinal_mri_available": True,
        "segmentation_available": True,
        "clinical_info_available": True,
        "steroid_info_available": True,
    },
}


def build_demo():
    gr = importlib.import_module("gradio")

    try:
        preload_guidelines()
    except Exception as e:
        debug_print(f"Guideline preload failed: {e}")

    debug_print("GUIDELINE_DIR:", GUIDELINE_DIR)
    debug_print("PREBUILT_GUIDELINES:", PREBUILT_GUIDELINES)
    debug_print("PREBUILT_RETRIEVERS:", list(PREBUILT_RETRIEVERS.keys()))

    with gr.Blocks() as demo:
        gr.Markdown("# Brain Tumor RAG Assessment Pipeline")
        gr.Markdown(
            """
This prototype accepts structured MRI/CV output JSON, selects a response-assessment guideline,
retrieves guideline evidence using an in-memory retriever, and uses an LLM to produce a fixed-format response.

This version does **not** use Chroma and does **not** use rule-based fallback.
If retrieval fails, it returns `insufficient_information` with `retrieval_debug`.
"""
        )

        with gr.Row():
            guideline_pdf = gr.File(
                label="Optional guideline PDF",
                file_types=[".pdf"],
                type="filepath",
            )

        payload_input = gr.Textbox(
            label="Structured input JSON",
            lines=24,
            value=json.dumps(EXAMPLE_PAYLOAD, indent=2, ensure_ascii=True),
        )

        extra_question = gr.Textbox(
            label="Optional user question",
            lines=3,
            value=(
                "Use the retrieved guideline criteria to assess response category, "
                "explain evidence, and list missing information."
            ),
        )

        structured_output = gr.Textbox(label="Structured RAG output", lines=28)
        hint_output = gr.Textbox(label="User hint", lines=4)

        def _submit(payload_text: str, pdf_path: Optional[str], question: str):
            try:
                result = route_and_assess(payload_text, pdf_path, question)
                hint = result.get("user_hint", "") if isinstance(result, dict) else ""
                return json.dumps(result, indent=2, ensure_ascii=True), hint
            except Exception:
                return traceback.format_exc(), ""

        submit_btn = gr.Button("Run RAG pipeline")
        submit_btn.click(
            fn=_submit,
            inputs=[payload_input, guideline_pdf, extra_question],
            outputs=[structured_output, hint_output],
        )

    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860)
