import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
# Εισάγουμε τις συναρτήσεις μας από το preprocessing
from preprocessing import load_and_split_data, handle_missing_values, handle_outliers, add_features, encode_features, scale_features

def train_classical():
    # 1. Επανάληψη του preprocessing για να πάρουμε τα καθαρά δεδομένα
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    X_train, X_val, X_test = add_features(X_train, X_val, X_test)
    X_train, X_val, X_test, y_train, y_val, y_test = encode_features(X_train, X_val, X_test, y_train, y_val, y_test)
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)

    print("Training Random Forest model...")
    
    # 2. Ορισμός και εκπαίδευση του μοντέλου (Task 3.1)
    # Χρησιμοποιούμε class_weight='balanced' λόγω της ανισορροπίας στο income [cite: 150]
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    # 3. Αξιολόγηση στο Validation set (όχι ακόμα στο Test!) [cite: 146]
    val_preds = model.predict(X_val)
    print("\nValidation Performance (Classical Model):")
    print(classification_report(y_val, val_preds))

    # 4. Αποθήκευση του μοντέλου [cite: 15, 147]
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/classical_model.pkl')
    print("Model saved as 'models/classical_model.pkl'")

    # Επιθεώρηση σημαντικότητας χαρακτηριστικών 
    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    print("\nTop 5 Important Features:")
    print(importances.sort_values(ascending=False).head(5))

if __name__ == "__main__":
    train_classical()