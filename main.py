from app.loader import load_models
from app.utils import build_applicant_from_dictionary
from app.predict import two_stage_predict
import yaml

config = yaml.safe_load(open("config.yaml"))

cls, reg = load_models(config)

def run_cli():
    data = {
    'no_of_dependents' : input("Enter the no. of dependents : "),
    'education' : 'Graduate',
    'self_employed' : "No",
    'income_annum' : 1200000,
    'loan_amount' : 30000,
    'loan_term' : 12,
    'cibil_score' : 80,
    'residential_assets_value' : 2000000,
    'commercial_assets_value' : 2000000,
    'luxury_assets_value' : 0,
    'bank_asset_value' : 55000
    }

    df = build_applicant_from_dictionary(data, list(cls.feature_names_in_))
    print(two_stage_predict(cls, reg, df))

if __name__ == "__main__":
    run_cli()