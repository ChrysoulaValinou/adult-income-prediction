import joblib
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score
from preprocessing import load_and_split_data, handle_missing_values, handle_outliers, add_features, encode_features, scale_features

def tune_random_forest():
    # 1. Φόρτωση και Προεπεξεργασία
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    X_train, X_val, X_test = add_features(X_train, X_val, X_test)
    X_train, X_val, X_test, y_train, y_val, y_test = encode_features(X_train, X_val, X_test, y_train, y_val, y_test)
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)

    print("Ξεκινάει το Hyperparameter Tuning για το Random Forest...\n")

    # 2. Ορισμός του Baseline Μοντέλου (το αρχικό μας) για σύγκριση
    baseline_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    baseline_model.fit(X_train, y_train)

    # 3. Ορισμός του Search Space (ο χώρος αναζήτησης)
    param_distributions = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    # Αρχικό, άδειο μοντέλο για το search
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')

    # 4. Ορισμός του RandomizedSearchCV
    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_distributions,
        n_iter=15,          # Πόσους τυχαίους συνδυασμούς να δοκιμάσει
        cv=3,               # 3-Fold Cross-Validation
        scoring='roc_auc',  # Βελτιστοποίηση με βάση το ROC-AUC
        n_jobs=-1,          # Χρήση όλων των πυρήνων του επεξεργαστή για ταχύτητα
        random_state=42,
        verbose=1           # Για να βλέπουμε την πρόοδο
    )

    # 5. Τρέξιμο της αναζήτησης ΜΟΝΟ στο Training set
    random_search.fit(X_train, y_train)

    # Αποθήκευση του καλύτερου μοντέλου που βρέθηκε
    best_model = random_search.best_estimator_
    print(f"\n[Αποτέλεσμα] Best Parameters Found:\n{random_search.best_params_}")

    # 6. Σύγκριση στο Validation Set (Επιβεβαίωση)
    base_val_probs = baseline_model.predict_proba(X_val)[:, 1]
    tuned_val_probs = best_model.predict_proba(X_val)[:, 1]
    
    print("\n[Validation Confirmation] ROC-AUC on X_val:")
    print(f"Baseline: {roc_auc_score(y_val, base_val_probs):.4f} -> Tuned: {roc_auc_score(y_val, tuned_val_probs):.4f}")

    # 7. Τελική Σύγκριση στο Test Set
    base_test_probs = baseline_model.predict_proba(X_test)[:, 1]
    tuned_test_probs = best_model.predict_proba(X_test)[:, 1]
    
    print("\n[Test Set Improvement] ROC-AUC on X_test:")
    print(f"Baseline: {roc_auc_score(y_test, base_test_probs):.4f} -> Tuned: {roc_auc_score(y_test, tuned_test_probs):.4f}")

    # 8. Αποθήκευση του νέου βελτιωμένου μοντέλου
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/tuned_classical_model.pkl')
    print("\nΤο βελτιωμένο μοντέλο αποθηκεύτηκε ως 'models/tuned_classical_model.pkl'.")

if __name__ == "__main__":
    tune_random_forest()