"""Optional: python train.py "path/to/LengthOfStay(2).csv" """
import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

df = pd.read_csv(sys.argv[1], dtype={"rcount": str})
train = df[pd.to_datetime(df["discharged"]) < "2012-10-20"]
X = train[["gender", "rcount", "facid"]]
model = make_pipeline(OneHotEncoder(drop="first", sparse_output=False),
                      DecisionTreeRegressor(random_state=42))
model.fit(X, train["lengthofstay"])
joblib.dump(model, Path(__file__).with_name("model.joblib"), compress=3)
print(len(train), joblib.__version__)
