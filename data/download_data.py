import os
import urllib.request

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(RAW_DIR, exist_ok=True)

BASE_URL = "https://data.dft.gov.uk/road-accidents-safety-data"
YEARS = [2021, 2022, 2023, 2024, 2025]
TABLES = ["collision", "vehicle", "casualty"]

for table in TABLES:
    for year in YEARS:
        filename = f"dft-road-casualty-statistics-{table}-{year}.csv"
        filepath = os.path.join(RAW_DIR, filename)
        if not os.path.exists(filepath):
            print(f"Dang tai {filename}...")
            urllib.request.urlretrieve(f"{BASE_URL}/{filename}", filepath)
        else:
            print(f"Da co san: {filename}")
