"""Validating the data to keep users informed about training ranges"""



CHECKED_FIELDS = ["ap_hi", "ap_lo", "height", "weight", "age"]

def check_out_range(patient, baseline):
    """Return a list of human-readable warnings per field outside the range"""

    if not baseline:
        return []

    warnings = []
    for field in CHECKED_FIELDS:
        bounds = baseline.get(field, {})

        if not bounds:
            continue

        value = patient[field]
        if value > bounds["max"] or value < bounds["min"]:
            warnings.append(
                f"{field} = {value} is out of training range"
                f"[{bounds["min"]:.1f}, {bounds["max"]:.1f}]"
            )

    return warnings