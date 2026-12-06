import pandas as pd

def build_applicant_from_dictionary(d, expectd_cols):
    df = pd.DataFrame([d])

    for c in df.select_dtypes(include=['object']).columns:
        df[c] =  df[c].str.strip()

    missing = [c for c in expectd_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input columns : {missing}")
    return df[expectd_cols]