import pandas as pd
import os

# Δημιουργία του φακέλου data αν δεν υπάρχει ήδη
os.makedirs('data', exist_ok=True)

# Καθορισμός των ονομάτων των στηλών
columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]

# Κατέβασμα απευθείας από το UCI Repository
# Χρησιμοποιούμε sep=',\s*' για να αφαιρέσουμε τα περιττά κενά 
# και na_values='?' για να δηλώσουμε σωστά τις ελλείπουσες τιμές
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
df = pd.read_csv(url, names=columns, sep=',\s*', engine='python', na_values='?')

# Αποθήκευση στο σωστό μονοπάτι σύμφωνα με τη δομή της εργασίας
df.to_csv('data/dataset.csv', index=False)

print(f"Το dataset κατέβηκε με επιτυχία!")
print(f"Συνολικές γραμμές: {df.shape[0]}")
print(f"Συνολικές στήλες: {df.shape[1]}")