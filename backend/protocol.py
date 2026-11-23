PREDICTION_RESPONSE = "PREDICTION"
STATUS_RESPONSE = "STATUS"
ERROR_RESPONSE = "ERROR"
LOCAL_ROI_CONTEXT = "_eventmamba_effective_roi"
LOCAL_TIMING_CONTEXT = "_eventmamba_timing"


def make_status_response(message, **extra):
    payload = {"msg_type": STATUS_RESPONSE, "message": str(message)}
    payload.update(extra)
    return payload


def make_error_response(message, **extra):
    payload = {"msg_type": ERROR_RESPONSE, "message": str(message)}
    payload.update(extra)
    return payload


def make_prediction_response(values, cropped=True, mode=None, inference_ms=None, stage_ms=None,
                             execution=None):
    response = {
        "msg_type": PREDICTION_RESPONSE,
        "values": list(values),
        "cropped": bool(cropped),
        "mode": mode,
    }
    if inference_ms is not None:
        response["inference_ms"] = max(0.0, float(inference_ms))
    if stage_ms is not None:
        response["stage_ms"] = dict(stage_ms)
    if execution is not None:
        response["execution"] = dict(execution)
    return response
