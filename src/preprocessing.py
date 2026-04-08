import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data(filepath='data/dataset.csv'):
    """
    Task 2.1 Φορτώνει το dataset και το χωρίζει σε Train (80%), Validation (10%) και Test (10%).
    Η διαδικασία γίνεται με stratified split βάσει της μεταβλητής-στόχου.
    """
    # 1. Φόρτωση των δεδομένων
    df = pd.read_csv(filepath)
    
    # 2. Διαχωρισμός των χαρακτηριστικών (X) από τον στόχο (y)
    X = df.drop('income', axis=1)
    y = df['income']
    
    # 3. Πρώτο Split: Αφαιρούμε το 10% για το Test set. 
    # Το υπόλοιπο 90% αποθηκεύεται προσωρινά στα temp.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, 
        test_size=0.10, 
        random_state=42, 
        stratify=y
    )
    
    # 4. Δεύτερο Split: Από το προσωρινό 90%, βγάζουμε το 10% του αρχικού συνόλου για το Validation set.
    # Μαθηματικά, το 10% είναι το 1/9 του 90%. 
    # Έτσι, το τελικό train θα έχει ακριβώς το 80% των αρχικών δεδομένων.
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, 
        test_size=(1/9), 
        random_state=42, 
        stratify=y_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

# (Προαιρετικό) Ένας μικρός έλεγχος για να δούμε ότι δουλεύει σωστά
if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    print(f"Συνολικό μέγεθος Train: {X_train.shape[0]} γραμμές (80%)")
    print(f"Συνολικό μέγεθος Validation: {X_val.shape[0]} γραμμές (10%)")
    print(f"Συνολικό μέγεθος Test: {X_test.shape[0]} γραμμές (10%)")

def handle_missing_values(X_train, X_val, X_test):
    """
    Task 2.2: Διαχείριση ελλειπουσών τιμών. 
    Υπολογισμός στατιστικών μόνο στο X_train και εφαρμογή σε όλα τα sets.
    """
    # Αντιγράφουμε τα dataframes για να μην πειράξουμε τα αρχικά
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    # Λίστα με τις στήλες που έχουν missing values (στο Adult dataset είναι κυρίως κατηγορικές)
    categorical_cols = ['workclass', 'occupation', 'native_country']

    for col in categorical_cols:
        # 1. Υπολογισμός του Mode ΜΟΝΟ από το training set [cite: 60]
        mode_value = X_train[col].mode()[0]
        
        # 2. Γέμισμα των κενών σε όλα τα sets με την τιμή του training [cite: 67]
        X_train[col] = X_train[col].fillna(mode_value)
        X_val[col] = X_val[col].fillna(mode_value)
        X_test[col] = X_test[col].fillna(mode_value)
        
        print(f"Filled missing values in '{col}' with mode: {mode_value}")

    return X_train, X_val, X_test

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    
    # Τρέχουμε το missing value treatment
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    
    print("\nMissing values after treatment:")
    print(X_train[ ['workclass', 'occupation', 'native_country'] ].isnull().sum())
    print("\nΌλα τα κενά συμπληρώθηκαν επιτυχώς!")

def handle_outliers(X_train, X_val, X_test):
    """
    Task 2.3: Ανίχνευση και διαχείριση outliers με τη μέθοδο IQR.
    Τα όρια υπολογίζονται μόνο στο X_train και εφαρμόζονται (cap) σε όλα τα sets.
    """
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()
    
    # Επιλέγουμε τις στήλες με έντονα outliers
    numerical_cols = ['capital_gain', 'capital_loss', 'age', 'hours_per_week']
    
    for col in numerical_cols:
        # 1. Υπολογισμός Q1, Q3 και IQR ΜΟΝΟ στο training set [cite: 71, 79]
        Q1 = X_train[col].quantile(0.25)
        Q3 = X_train[col].quantile(0.75)
        IQR = Q3 - Q1
        
        # 2. Ορισμός ορίων [cite: 77, 79]
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # 3. Winsorization: Περιορισμός τιμών στα όρια (Capping) [cite: 81, 84]
        X_train[col] = X_train[col].clip(lower=lower_bound, upper=upper_bound)
        X_val[col] = X_val[col].clip(lower=lower_bound, upper=upper_bound)
        X_test[col] = X_test[col].clip(lower=lower_bound, upper=upper_bound)
        
        print(f"Outlier limits for '{col}': Lower={lower_bound}, Upper={upper_bound}")
        
    return X_train, X_val, X_test

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    
    # Τρέχουμε το outlier treatment
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    
    print("\nΠεριγραφή του capital_gain μετά το capping στο Train set:")
    print(X_train['capital_gain'].describe())
    print("\nΤο outlier treatment ολοκληρώθηκε!")


from sklearn.preprocessing import LabelEncoder

def encode_features(X_train, X_val, X_test, y_train, y_val, y_test):
    """
    Task 2.4: Μετατροπή κατηγορικών μεταβλητών σε αριθμητικές[cite: 86].
    """
    X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()

    # Label Encoding για το Sex (δυαδικό) [cite: 89]
    le_sex = LabelEncoder()
    X_train['sex'] = le_sex.fit_transform(X_train['sex'])
    X_val['sex'] = le_sex.transform(X_val['sex'])
    X_test['sex'] = le_sex.transform(X_test['sex'])

    # Label Encoding για το Target (income) [cite: 89]
    le_y = LabelEncoder()
    y_train = le_y.fit_transform(y_train)
    y_val = le_y.transform(y_val)
    y_test = le_y.transform(y_test)

    # One-Hot Encoding για τις υπόλοιπες κατηγορικές [cite: 88]
    # Χρησιμοποιούμε drop_first=True για αποφυγή multicollinearity [cite: 92]
    cat_cols = ['workclass', 'education', 'marital_status', 'occupation', 
                'relationship', 'race', 'native_country']
    
    X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True)
    X_val = pd.get_dummies(X_val, columns=cat_cols, drop_first=True)
    X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=True)

    # Ευθυγράμμιση στηλών (για να έχουν και τα 3 sets τις ίδιες στήλες)
    X_train, X_val = X_train.align(X_val, join='left', axis=1, fill_value=0)
    X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)

    return X_train, X_val, X_test, y_train, y_val, y_test

def add_features(X_train, X_val, X_test):
    """
    Task 2.5: Δημιουργία 2 νέων features.
    """
    for df in [X_train, X_val, X_test]:
        # Feature 1: Capital Net (Gain - Loss) - Συνολικό οικονομικό όφελος [cite: 96]
        df['capital_net'] = df['capital_gain'] - df['capital_loss']
        
        # Feature 2: Age * Hours per Week - Δείκτης συνολικής εργασιακής εμπειρίας/προσπάθειας [cite: 96]
        df['work_index'] = df['age'] * df['hours_per_week']
        
    print("Feature Engineering complete: Added 'capital_net' and 'work_index'.")
    return X_train, X_val, X_test

if __name__ == "__main__":
    # Task 2.1
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    # Task 2.2
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    # Task 2.3
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    # Task 2.5 (Πριν το encoding για ευκολία στους υπολογισμούς)
    X_train, X_val, X_test = add_features(X_train, X_val, X_test)
    # Task 2.4
    X_train, X_val, X_test, y_train, y_val, y_test = encode_features(X_train, X_val, X_test, y_train, y_val, y_test)
    
    print(f"Τελικές στήλες μετά το Encoding: {X_train.shape[1]} [cite: 98]")



from sklearn.preprocessing import StandardScaler
import joblib
import os

def scale_features(X_train, X_val, X_test):
    """
    Task 2.6: Εφαρμογή StandardScaler.
    Fit μόνο στο train, transform σε όλα τα sets.
    """
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    
    # 1. Fit & Transform στο Training set
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 2. Transform στα Validation και Test sets
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Μετατροπή ξανά σε DataFrames
    X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_val = pd.DataFrame(X_val_scaled, columns=X_val.columns)
    X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    # 3. Αποθήκευση του scaler (απαραίτητο για το Homework 2)
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    
    print("Feature Scaling complete. Scaler saved at 'models/scaler.pkl'.")
    return X_train, X_val, X_test

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    X_train, X_val, X_test = add_features(X_train, X_val, X_test)
    X_train, X_val, X_test, y_train, y_val, y_test = encode_features(X_train, X_val, X_test, y_train, y_val, y_test)
    
    # Τρέχουμε το Scaling
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)
    
    print("\nΠρώτες γραμμές του εκπαιδευμένου συνόλου (scaled):")
    print(X_train.head())

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import numpy as np

def run_pca_exploration(X_train, y_train):
    """
    Task 2.7: Exploratory PCA analysis.
    Αποθηκεύει το Scree Plot και το 2D Scatter Plot ως αρχεία εικόνας.
    """
    pca = PCA()
    X_pca = pca.fit_transform(X_train)
    
    # 1. Scree Plot
    plt.figure(figsize=(10, 5))
    exp_var_cum = np.cumsum(pca.explained_variance_ratio_)
    plt.bar(range(1, len(exp_var_cum)+1), pca.explained_variance_ratio_, alpha=0.5, align='center', label='Individual variance')
    plt.step(range(1, len(exp_var_cum)+1), exp_var_cum, where='mid', label='Cumulative variance')
    plt.ylabel('Explained variance ratio')
    plt.xlabel('Principal components')
    plt.legend(loc='best')
    plt.title('Scree Plot')
    plt.savefig('pca_scree_plot.png') # Αποθήκευση αντί για show
    plt.close()

    # 2. PCA Loadings
    loadings = pd.DataFrame(
        pca.components_.T, 
        columns=[f'PC{i+1}' for i in range(len(X_train.columns))],
        index=X_train.columns
    )
    print("\nTop features for PC1:")
    print(loadings['PC1'].abs().sort_values(ascending=False).head(5))

    # 3. 2D Scatter Plot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_train, alpha=0.3)
    plt.title('PCA 2D Projection')
    plt.xlabel('First Principal Component (PC1)')
    plt.ylabel('Second Principal Component (PC2)')
    plt.savefig('pca_2d_projection.png') # Αποθήκευση αντί για show
    plt.close()

    print("PCA plots saved as 'pca_scree_plot.png' and 'pca_2d_projection.png'.")

if __name__ == "__main__":
    # Task 2.1
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    # Task 2.2
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    # Task 2.3
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    # Task 2.5
    X_train, X_val, X_test = add_features(X_train, X_val, X_test)
    # Task 2.4
    X_train, X_val, X_test, y_train, y_val, y_test = encode_features(X_train, X_val, X_test, y_train, y_val, y_test)
    # Task 2.6
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)
    
    # ΑΥΤΟ ΕΙΝΑΙ ΤΟ ΒΗΜΑ ΠΟΥ ΛΕΙΠΕΙ (Task 2.7)
    print("\nStarting PCA exploration...")
    run_pca_exploration(X_train, y_train)