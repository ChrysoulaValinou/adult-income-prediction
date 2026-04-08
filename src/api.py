from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib

# Αρχικοποίηση του FastAPI
app = FastAPI(title="Adult Income Prediction API")

# Φόρτωση του Best Model και του Scaler
model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# Παίρνουμε τα ονόματα των 99 στηλών που περιμένει το μοντέλο
expected_cols = model.feature_names_in_

# Ορισμός του σχήματος εισόδου με το Pydantic
class AdultData(BaseModel):
    age: int
    workclass: str
    fnlwgt: int
    education: str
    education_num: int
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: float
    capital_loss: float
    hours_per_week: float
    native_country: str

    class Config:
        json_schema_extra = {
            "example": {
                "age": 39,
                "workclass": "State-gov",
                "fnlwgt": 77516,
                "education": "Bachelors",
                "education_num": 13,
                "marital_status": "Never-married",
                "occupation": "Adm-clerical",
                "relationship": "Not-in-family",
                "race": "White",
                "sex": "Male",
                "capital_gain": 2174.0,
                "capital_loss": 0.0,
                "hours_per_week": 40.0,
                "native_country": "United-States"
            }
        }

@app.post("/predict")
def predict_income(data: AdultData):
    # 1. Μετατροπή JSON σε DataFrame
    df = pd.DataFrame([data.model_dump()])

    # 2. Outlier Capping (Από τα αποτελέσματα που είδαμε στο δικό σου τερματικό)
    df['capital_gain'] = df['capital_gain'].clip(lower=0.0, upper=0.0)
    df['capital_loss'] = df['capital_loss'].clip(lower=0.0, upper=0.0)
    df['age'] = df['age'].clip(lower=-2.0, upper=78.0)
    df['hours_per_week'] = df['hours_per_week'].clip(lower=32.5, upper=52.5)

    # 3. Feature Engineering
    df['capital_net'] = df['capital_gain'] - df['capital_loss']
    df['work_index'] = df['age'] * df['hours_per_week']

    # 4. Encoding
    # Το Label Encoder έκανε το Female=0 και Male=1 αλφαβητικά
    df['sex'] = 1 if df['sex'].values[0] == 'Male' else 0
    
    cat_cols = ['workclass', 'education', 'marital_status', 'occupation', 'relationship', 'race', 'native_country']
    df = pd.get_dummies(df, columns=cat_cols)

    # 5. Ευθυγράμμιση (Align) για να έχουμε ακριβώς 99 στήλες!
    df = df.reindex(columns=expected_cols, fill_value=0)

    # 6. Scaling
    df_scaled = scaler.transform(df)
    df_final = pd.DataFrame(df_scaled, columns=df.columns)

    # 7. Πρόβλεψη
    prediction = model.predict(df_final)[0]
    probability = model.predict_proba(df_final)[0][1]

    label = ">50K" if prediction == 1 else "<=50K"

    # Επιστροφή αποτελέσματος όπως ακριβώς το ζητάει η εκφώνηση
    return {
        "prediction": int(prediction),
        "label": label,
        "probability": round(float(probability), 2)
    }