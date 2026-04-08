import torch
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from train_neural import IncomeNN # Εισαγωγή της αρχιτεκτονικής
from preprocessing import (load_and_split_data, handle_missing_values, 
                           handle_outliers, add_features, encode_features, scale_features)

def evaluate_models():
    # 1. Φόρτωση και πλήρης προεπεξεργασία (για να πάρουμε το Test Set)
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    X_train, X_val, X_test = add_features(X_train, X_val, X_test)
    X_train, X_val, X_test, y_train, y_val, y_test = encode_features(X_train, X_val, X_test, y_train, y_val, y_test)
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)

    # 2. Αξιολόγηση Random Forest
    rf_model = joblib.load('models/classical_model.pkl')
    rf_preds = rf_model.predict(X_test)
    rf_probs = rf_model.predict_proba(X_test)[:, 1]

    # 3. Αξιολόγηση Neural Network
    input_dim = X_test.shape[1]
    nn_model = IncomeNN(input_dim)
    nn_model.load_state_dict(torch.load('models/neural_network.pt'))
    nn_model.eval()
    
    X_test_t = torch.FloatTensor(X_test.values)
    with torch.no_grad():
        nn_probs = nn_model(X_test_t).numpy()
        nn_preds = (nn_probs > 0.5).astype(int)

    # 4. Εκτύπωση αποτελεσμάτων (Task 4.1) [cite: 179]
    print("\n" + "="*20 + " RANDOM FOREST " + "="*20)
    print(classification_report(y_test, rf_preds))
    print(f"ROC-AUC: {roc_auc_score(y_test, rf_probs):.4f}")

    print("\n" + "="*20 + " NEURAL NETWORK " + "="*20)
    print(classification_report(y_test, nn_preds))
    print(f"ROC-AUC: {roc_auc_score(y_test, nn_probs):.4f}")

    # 5. Confusion Matrices (Task 4.1) [cite: 179]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(confusion_matrix(y_test, rf_preds), annot=True, fmt='d', ax=ax[0], cmap='Blues')
    ax[0].set_title('Random Forest CM')
    sns.heatmap(confusion_matrix(y_test, nn_preds), annot=True, fmt='d', ax=ax[1], cmap='Greens')
    ax[1].set_title('Neural Network CM')
    plt.savefig('confusion_matrices.png')
    plt.close()

if __name__ == "__main__":
    evaluate_models()