import requests
import pandas as pd

class ProphetAPIClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url

    def fit(self, df: pd.DataFrame, date_col, value_col, params, model_type="prophet", test_size=0.2):
        payload = {
            "ds": df[date_col].astype(str).tolist(),
            "y": df[value_col].tolist(),
            "params": params,
            "model_type": model_type,
            "test_size": test_size
        }

        r = requests.post(f"{self.base_url}/fit", json=payload)
        return r.json()

    def forecast(self, periods, model_type="prophet"):
        r = requests.post(
            f"{self.base_url}/forecast",
            json={"periods": periods, "model_type": model_type}
        )
        return r.json()
    
    def get_metrics(self, model_type="prophet"):
        r = requests.post(
            f"{self.base_url}/metrics",
            json={"model_type": model_type}
        )
        return r.json()
    
    def compare_models(self):
        r = requests.post(f"{self.base_url}/compare", json={})
        return r.json()