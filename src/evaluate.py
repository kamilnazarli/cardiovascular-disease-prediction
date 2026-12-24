"""
    Model performance evaluation
"""

import numpy as np

def engineer_features(df):
    """Engineering additional features"""

    df_updated = df.copy()

    # BMI category engineered from height and weight
    df_updated['BMI'] = (df_updated['weight'] / ((df_updated['height'] / 100) ** 2))  # height divided by 100 to convert from cm to m

    # pulse pressure(difference between systolic and diastolic pressure)
    df_updated['pulse_pressure'] = df_updated['ap_hi'] - df_updated['ap_lo']

    # mean arterial pressure(MAP)
    df_updated['mean_ap'] = (df_updated['ap_hi'] + 2 * df_updated['ap_lo']) / 3


    # BP categories
    ap_hi, ap_lo = df_updated['ap_hi'], df_updated['ap_lo']

    conditions = [
        (ap_hi > 180) | (ap_lo > 120),
        (ap_hi >= 140) | (ap_lo >= 90),
        (ap_hi.between(130, 139)) | (ap_lo.between(80, 89)),
        (ap_hi.between(120, 129)) & (ap_lo < 80),
        (ap_hi < 120) & (ap_lo < 80),
    ]

    # Categories to corresponding conditions
    results = [
        'Crisis',
        'Stage 2',
        'Stage 1',
        'Elevated',
        'Normal',
    ]

    df_updated['bp_category'] = np.select(conditions, results, default='Unknown')


    return df_updated