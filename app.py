import re
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import onnxruntime as ort

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ============================================================
# FastAPI App Setup
# ============================================================

app = FastAPI(title="Location Risk Prediction API", version="1.3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For PoC only. In production, restrict to the frontend domain.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Model Loading
# ============================================================

MODEL_PATH = "location_risk_model.onnx"
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


# ============================================================
# Geographic Validation Constants
# ============================================================

KSA_LAT_MIN = 16.0
KSA_LAT_MAX = 33.5
KSA_LNG_MIN = 34.0
KSA_LNG_MAX = 56.5


# ============================================================
# Allowed Values Based on Training / Project Scope
# ============================================================

ALLOWED_FIELD_ACTIVITY_SOURCES = {
    "CCB",
    "HAYAT",
}

ALLOWED_BUSINESS_AREAS = {
    "DEW-BAKIK",
    "DEW-DAMMAM",
    "DEW-HAFARD",
    "DEW-JUBEIL",
    "DEW-KARIAT",
    "DEW-KHAFJI",
    "DEW-KHOBAR",
    "DEW-KORAHA",
    "DEW-MLIJA",
    "DEW-NAIRA",
    "DEW-QATIF",
    "DEW-RASTAN",
}

ALLOWED_TASK_AREAS = {
    "الأحساء",
    "الجبيل",
    "الخبر",
    "الخفجي",
    "الدمام",
    "القطيف",
    "النعيرية",
    "بقيق",
    "حفر الباطن",
    "رأس تنورة",
    "قرية العليا",
    "مليجة",
}

ALLOWED_REGION_CODES = {
    "3201",
    "3202",
    "3203",
    "3204",
    "3205",
    "3206",
    "3207",
    "3208",
    "3209",
    "3210",
    "3211",
    "3212",
}

ALLOWED_METER_CUT_TYPES = {
    "طبة",
    "بوقاتي",
    "قفل عداد عادي",
}


# ============================================================
# Approximate Task Area Coordinate Bounds
# ============================================================
# Important scientific note:
# These are approximate validation bounds for PoC testing.
# They are not a replacement for official GIS boundaries.

TASK_AREA_COORDINATE_BOUNDS = {
    "الدمام": {
        "lat_min": 25.8,
        "lat_max": 27.0,
        "lng_min": 49.5,
        "lng_max": 50.7,
    },
    "الخبر": {
        "lat_min": 25.9,
        "lat_max": 26.5,
        "lng_min": 49.8,
        "lng_max": 50.4,
    },
    "الجبيل": {
        "lat_min": 26.7,
        "lat_max": 27.4,
        "lng_min": 49.9,
        "lng_max": 50.6,
    },
    "القطيف": {
        "lat_min": 26.3,
        "lat_max": 27.0,
        "lng_min": 49.7,
        "lng_max": 50.3,
    },
    "الأحساء": {
        "lat_min": 24.8,
        "lat_max": 26.2,
        "lng_min": 48.5,
        "lng_max": 50.2,
    },
    "الخفجي": {
        "lat_min": 28.0,
        "lat_max": 29.0,
        "lng_min": 48.0,
        "lng_max": 49.5,
    },
    "حفر الباطن": {
        "lat_min": 27.5,
        "lat_max": 29.0,
        "lng_min": 45.3,
        "lng_max": 47.2,
    },
    "بقيق": {
        "lat_min": 25.5,
        "lat_max": 26.2,
        "lng_min": 49.5,
        "lng_max": 50.3,
    },
    "رأس تنورة": {
        "lat_min": 26.5,
        "lat_max": 27.0,
        "lng_min": 49.9,
        "lng_max": 50.3,
    },
    "النعيرية": {
        "lat_min": 27.0,
        "lat_max": 28.0,
        "lng_min": 47.5,
        "lng_max": 49.0,
    },
    "قرية العليا": {
        "lat_min": 27.0,
        "lat_max": 28.5,
        "lng_min": 46.5,
        "lng_max": 48.5,
    },
    "مليجة": {
        "lat_min": 27.0,
        "lat_max": 28.5,
        "lng_min": 47.0,
        "lng_max": 49.0,
    },
}


# ============================================================
# Request Schema
# ============================================================

class TaskInput(BaseModel):
    field_activity_source: Optional[str] = None
    business_area: Optional[str] = None
    region_code: Optional[str] = None
    task_area: Optional[str] = None
    meter_cut_type: Optional[str] = None

    # Old format support: "lat lng" or "lat, lng"
    coordinates: Optional[str] = None

    # New frontend format.
    # Any is used to safely handle null, numbers, or empty strings from the frontend.
    latitude: Optional[Any] = None
    longitude: Optional[Any] = None


# ============================================================
# Utility Functions
# ============================================================

def clean_text(value: Optional[Any]) -> str:
    if value is None:
        return ""
    return str(value).strip()


def clean_region_code(value: Optional[Any]) -> str:
    """
    Converts region code to a clean numeric string.
    If invalid, returns empty string so validation can catch it.
    """
    if value is None or str(value).strip() == "":
        return ""

    s = pd.to_numeric(pd.Series([value]), errors="coerce").astype("Int64").astype(str).iloc[0]

    if s == "<NA>":
        return ""

    return s


def to_float_or_nan(value: Any) -> float:
    """
    Converts frontend input to float.
    Empty strings, nulls, and invalid numeric values are treated as missing.
    """
    if value is None:
        return np.nan

    if isinstance(value, str) and value.strip() == "":
        return np.nan

    try:
        return float(value)
    except Exception:
        return np.nan


def split_space_coordinates(coord_text: Optional[str]) -> Tuple[float, float]:
    """
    Supports old coordinates format:
    "lat lng" or "lat, lng"
    """
    if coord_text is None or str(coord_text).strip() == "":
        return np.nan, np.nan

    coord_text = str(coord_text).strip()
    coord_text = coord_text.replace(",", " ")
    coord_text = re.sub(r"\s+", " ", coord_text)

    parts = coord_text.split()

    if len(parts) != 2:
        return np.nan, np.nan

    lat = to_float_or_nan(parts[0])
    lng = to_float_or_nan(parts[1])

    return lat, lng


def parse_coordinates(payload: TaskInput) -> Tuple[float, float]:
    """
    Priority:
    1. Use latitude / longitude if provided by the frontend.
    2. Otherwise, use old coordinates field.
    3. Empty values are treated as missing coordinates.
    """
    if payload.latitude is not None or payload.longitude is not None:
        lat = to_float_or_nan(payload.latitude)
        lng = to_float_or_nan(payload.longitude)
        return lat, lng

    return split_space_coordinates(payload.coordinates)


# ============================================================
# Coordinate Flags
# ============================================================

def is_missing_coord(lat: float, lng: float) -> int:
    return int(pd.isna(lat) or pd.isna(lng))


def is_zero_coord(lat: float, lng: float) -> int:
    return int(pd.notna(lat) and pd.notna(lng) and lat == 0 and lng == 0)


def is_invalid_lat(lat: float) -> int:
    return int(pd.notna(lat) and (lat < -90 or lat > 90))


def is_invalid_lng(lng: float) -> int:
    return int(pd.notna(lng) and (lng < -180 or lng > 180))


def is_outside_ksa_bounds(lat: float, lng: float) -> int:
    """
    Checks whether coordinates are outside approximate KSA bounds.
    Missing coordinates are handled separately.
    """
    if pd.isna(lat) or pd.isna(lng):
        return 0

    return int(not (KSA_LAT_MIN <= lat <= KSA_LAT_MAX and KSA_LNG_MIN <= lng <= KSA_LNG_MAX))


def is_coordinate_inconsistent_with_task_area(task_area: str, lat: float, lng: float) -> bool:
    """
    Checks if entered coordinates are inconsistent with the selected task area.
    This is a rule-based validation layer before the ML model.
    """
    task_area = str(task_area).strip()

    if task_area not in TASK_AREA_COORDINATE_BOUNDS:
        return False

    bounds = TASK_AREA_COORDINATE_BOUNDS[task_area]

    return not (
        bounds["lat_min"] <= lat <= bounds["lat_max"]
        and bounds["lng_min"] <= lng <= bounds["lng_max"]
    )


# ============================================================
# Automation Logic
# ============================================================

def build_automation_alert(
    final_status: str,
    risk_probability: Optional[float],
    recommendation: str,
) -> Dict[str, Any]:
    """
    Builds a proof-of-concept automation alert object.

    Scientific logic:
    - Ready to Dispatch: no alert required.
    - Needs Location Verification:
        * If risk is high, simulate escalation to management.
        * If risk is moderate/low, flag for dispatcher review.
    - Invalid Input: automation must not be triggered because input should be corrected first.

    This function does not send real emails or real notifications.
    It only returns an automation status for the frontend PoC.
    """

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if final_status == "Invalid Input":
        return {
            "automation_triggered": False,
            "automation_level": "Not Triggered",
            "alert_status": "Automation not triggered",
            "alert_status_ar": "لم يتم تفعيل الأتمتة",
            "alert_reason": "Input must be corrected before automation can be triggered.",
            "alert_reason_ar": "يجب تصحيح المدخلات قبل تفعيل الأتمتة.",
            "alert_channel": "Not Applicable",
            "alert_timestamp": timestamp,
        }

    if final_status == "Ready to Dispatch":
        return {
            "automation_triggered": False,
            "automation_level": "No Alert",
            "alert_status": "No management alert required",
            "alert_status_ar": "لا يتطلب إرسال تنبيه للإدارة",
            "alert_reason": "The task is ready for dispatch.",
            "alert_reason_ar": "المهمة جاهزة للإرسال الميداني.",
            "alert_channel": "Not Applicable",
            "alert_timestamp": timestamp,
        }

    if final_status == "Needs Location Verification":
        high_risk_threshold = 0.80

        if risk_probability is not None and risk_probability >= high_risk_threshold:
            return {
                "automation_triggered": True,
                "automation_level": "Management Escalation",
                "alert_status": "Escalated to Management",
                "alert_status_ar": "تم تصعيد الحالة للإدارة",
                "alert_reason": "High location risk detected before dispatch.",
                "alert_reason_ar": "تم اكتشاف مخاطر عالية في بيانات الموقع قبل الإرسال الميداني.",
                "alert_channel": "Simulated PoC Alert",
                "alert_timestamp": timestamp,
            }

        return {
            "automation_triggered": True,
            "automation_level": "Dispatcher Review",
            "alert_status": "Flagged for Dispatcher Review",
            "alert_status_ar": "تم وضع الحالة للمراجعة من قبل الموظف",
            "alert_reason": "Location verification is required before dispatch.",
            "alert_reason_ar": "تحتاج المهمة إلى تحقق من بيانات الموقع قبل الإرسال.",
            "alert_channel": "Simulated PoC Alert",
            "alert_timestamp": timestamp,
        }

    return {
        "automation_triggered": False,
        "automation_level": "Unknown",
        "alert_status": "Automation not triggered",
        "alert_status_ar": "لم يتم تفعيل الأتمتة",
        "alert_reason": recommendation,
        "alert_reason_ar": "لم يتم تحديد حالة الأتمتة.",
        "alert_channel": "Not Applicable",
        "alert_timestamp": timestamp,
    }


# ============================================================
# Response Helpers
# ============================================================

def raise_invalid_input(errors: List[str]) -> None:
    """
    Used when inputs are invalid and the model should not run.
    Automation is not triggered for invalid inputs.
    """

    recommendation = "Correct the input fields before prediction."

    automation = build_automation_alert(
        final_status="Invalid Input",
        risk_probability=None,
        recommendation=recommendation,
    )

    raise HTTPException(
        status_code=422,
        detail={
            "final_status": "Invalid Input",
            "prediction": None,
            "prediction_label": "Invalid Input",
            "risk_probability": None,
            "recommendation": recommendation,
            "errors": errors,
            "automation": automation,
        },
    )


def needs_location_verification(reason: str) -> Dict[str, Any]:
    """
    Used when the input is not technically invalid,
    but the task is unsafe to dispatch without location verification.
    """

    final_status = "Needs Location Verification"
    risk_probability = 1.0

    automation = build_automation_alert(
        final_status=final_status,
        risk_probability=risk_probability,
        recommendation=reason,
    )

    return {
        "final_status": final_status,
        "prediction": 1,
        "prediction_label": final_status,
        "risk_probability": risk_probability,
        "recommendation": reason,
        "automation": automation,
    }


# ============================================================
# Validation Functions
# ============================================================

def validate_required_fields(payload: TaskInput) -> Tuple[List[str], Dict[str, str]]:
    """
    Validates required categorical/text fields before prediction.
    """
    field_activity_source = clean_text(payload.field_activity_source)
    business_area = clean_text(payload.business_area)
    region_code = clean_region_code(payload.region_code)
    task_area = clean_text(payload.task_area)
    meter_cut_type = clean_text(payload.meter_cut_type)

    errors = []

    if field_activity_source == "":
        errors.append("field_activity_source is required")

    if business_area == "":
        errors.append("business_area is required")

    if region_code == "":
        errors.append("region_code is required or invalid")

    if task_area == "":
        errors.append("task_area is required")

    if meter_cut_type == "":
        errors.append("meter_cut_type is required")

    cleaned = {
        "field_activity_source": field_activity_source,
        "business_area": business_area,
        "region_code": region_code,
        "task_area": task_area,
        "meter_cut_type": meter_cut_type,
    }

    return errors, cleaned


def validate_allowed_values(cleaned_fields: Dict[str, str]) -> List[str]:
    """
    Prevents out-of-domain categorical values from reaching the model.
    """
    errors = []

    if cleaned_fields["field_activity_source"] not in ALLOWED_FIELD_ACTIVITY_SOURCES:
        errors.append("field_activity_source is not in allowed values")

    if cleaned_fields["business_area"] not in ALLOWED_BUSINESS_AREAS:
        errors.append("business_area is not in allowed values")

    if cleaned_fields["region_code"] not in ALLOWED_REGION_CODES:
        errors.append("region_code is not in allowed values")

    if cleaned_fields["task_area"] not in ALLOWED_TASK_AREAS:
        errors.append("task_area is not in allowed values")

    if cleaned_fields["meter_cut_type"] not in ALLOWED_METER_CUT_TYPES:
        errors.append("meter_cut_type is not in allowed values")

    return errors


def validate_coordinates(lat: float, lng: float) -> List[str]:
    """
    Validates coordinates globally and inside Saudi Arabia.
    Missing coordinates are handled separately in predict().
    """
    errors = []

    if pd.isna(lat) or pd.isna(lng):
        return errors

    if is_invalid_lat(lat):
        errors.append("latitude is outside valid global range")

    if is_invalid_lng(lng):
        errors.append("longitude is outside valid global range")

    if is_zero_coord(lat, lng):
        errors.append("coordinates cannot be 0 0")

    if not errors and is_outside_ksa_bounds(lat, lng):
        errors.append("coordinates are outside KSA bounds")

    return errors


# ============================================================
# Model Input Builder
# ============================================================

def make_onnx_inputs(
    cleaned_fields: Dict[str, str],
    task_lat: float,
    task_lng: float,
) -> Dict[str, np.ndarray]:
    """
    Builds ONNX inputs only after passing validation.
    Names must match the model training/export feature names.
    """
    inputs = {
        "مصدر_النشاط_الميداني": np.array(
            [[cleaned_fields["field_activity_source"]]], dtype=object
        ),
        "منطقة_الأعمال": np.array(
            [[cleaned_fields["business_area"]]], dtype=object
        ),
        "رمز_المنطقة": np.array(
            [[cleaned_fields["region_code"]]], dtype=object
        ),
        "المنطقة_للمهمة": np.array(
            [[cleaned_fields["task_area"]]], dtype=object
        ),
        "نوع_فصل_العداد": np.array(
            [[cleaned_fields["meter_cut_type"]]], dtype=object
        ),

        "task_lat": np.array([[float(task_lat)]], dtype=np.float32),
        "task_lng": np.array([[float(task_lng)]], dtype=np.float32),

        "task_missing_coord_flag": np.array(
            [[is_missing_coord(task_lat, task_lng)]], dtype=np.int64
        ),
        "task_zero_coord_flag": np.array(
            [[is_zero_coord(task_lat, task_lng)]], dtype=np.int64
        ),
        "task_invalid_lat_flag": np.array(
            [[is_invalid_lat(task_lat)]], dtype=np.int64
        ),
        "task_invalid_lng_flag": np.array(
            [[is_invalid_lng(task_lng)]], dtype=np.int64
        ),
        "task_outside_ksa_flag": np.array(
            [[is_outside_ksa_bounds(task_lat, task_lng)]], dtype=np.int64
        ),
    }

    return inputs


# ============================================================
# Recommendation Logic
# ============================================================

def build_recommendation(pred: int, prob: float) -> str:
    if pred == 1:
        if prob >= 0.80:
            return "High risk: manual location verification is required before dispatch."
        elif prob >= 0.60:
            return "Medium risk: review coordinates and task location before dispatch."
        else:
            return "Low-to-moderate risk: quick location check is recommended."

    return "Ready to Dispatch."


# ============================================================
# API Endpoints
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Location Risk Prediction API is running",
        "version": "1.3",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_format": "ONNX",
        "task": "Location Risk Prediction",
        "validation_gate": "enabled",
        "allowed_values_validation": "enabled",
        "coordinate_validation": "enabled",
        "task_area_coordinate_consistency": "enabled",
        "automation_layer": "enabled",
        "automation_mode": "simulated_poc",
    }


@app.post("/predict")
def predict(task: TaskInput):
    """
    Scientific prediction flow:
    1. Validate required fields.
    2. Validate allowed categorical values.
    3. Parse coordinates.
    4. Missing coordinates → Needs Location Verification.
    5. Invalid coordinates or outside KSA → Invalid Input.
    6. Task area / coordinates mismatch → Needs Location Verification.
    7. Only then run ONNX ML model.
    8. Build automation response based on final decision.
    """

    # 1. Required fields validation
    required_errors, cleaned_fields = validate_required_fields(task)

    if required_errors:
        raise_invalid_input(required_errors)

    # 2. Allowed values validation
    allowed_value_errors = validate_allowed_values(cleaned_fields)

    if allowed_value_errors:
        raise_invalid_input(allowed_value_errors)

    # 3. Parse coordinates
    task_lat, task_lng = parse_coordinates(task)

    # 4. Missing coordinates are treated as a location-risk condition
    if pd.isna(task_lat) or pd.isna(task_lng):
        return needs_location_verification(
            "Coordinates are missing. Verify or add location coordinates before dispatch."
        )

    # 5. Coordinate validation
    coordinate_errors = validate_coordinates(task_lat, task_lng)

    if coordinate_errors:
        raise_invalid_input(coordinate_errors)

    # 6. Task area and coordinate consistency check
    if is_coordinate_inconsistent_with_task_area(cleaned_fields["task_area"], task_lat, task_lng):
        return needs_location_verification(
            "Selected task area and coordinates are inconsistent. Verify the location before dispatch."
        )

    # 7. Run ML model only after all validation gates pass
    onnx_inputs = make_onnx_inputs(cleaned_fields, task_lat, task_lng)
    outputs = session.run(None, onnx_inputs)

    pred = int(outputs[0][0])
    prob = float(outputs[1][0, 1])

    prediction_label = (
        "Needs Location Verification"
        if pred == 1
        else "Ready to Dispatch"
    )

    recommendation = build_recommendation(pred, prob)
    rounded_prob = round(prob, 4)

    # 8. Build automation response based on final decision
    automation = build_automation_alert(
        final_status=prediction_label,
        risk_probability=rounded_prob,
        recommendation=recommendation,
    )

    return {
        "final_status": prediction_label,
        "prediction": pred,
        "prediction_label": prediction_label,
        "risk_probability": rounded_prob,
        "recommendation": recommendation,
        "automation": automation,
    }

#.\.venv\Scripts\python.exe -m uvicorn app:app --reload