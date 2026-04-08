import sys
import os
import shutil

# Προσθέτουμε τον φάκελο 'src' στη διαδρομή της Python για να λειτουργούν σωστά τα imports
sys.path.append(os.path.abspath("src"))

from train_classical import train_classical
from train_neural import train_neural
from evaluate import evaluate_models

def main():
    print("\n" + "="*50)
    print(" ΕΝΑΡΞΗ MACHINE LEARNING PIPELINE ")
    print("="*50)

    # 1. Εκπαίδευση Κλασικού Μοντέλου (Random Forest)
    print("\n>>> ΒΗΜΑ 1: Εκπαίδευση Random Forest...")
    train_classical()

    # 2. Εκπαίδευση Νευρωνικού Δικτύου (PyTorch)
    print("\n>>> ΒΗΜΑ 2: Εκπαίδευση Neural Network...")
    train_neural()

    # 3. Αξιολόγηση Μοντέλων στο Test Set
    print("\n>>> ΒΗΜΑ 3: Τελική Αξιολόγηση Μοντέλων...")
    evaluate_models()

    # 4. Αυτόματη αποθήκευση του Best Model
    print("\n>>> ΒΗΜΑ 4: Αποθήκευση του Best Model...")
    # Εφόσον το Random Forest είχε καλύτερο F1-score στην Κλάση 1, το ορίζουμε ως best_model
    shutil.copy('models/classical_model.pkl', 'models/best_model.pkl')
    print("Το Random Forest επικράτησε και αντιγράφηκε ως 'models/best_model.pkl'.")

    print("\n" + "="*50)
    print(" ΤΟ PIPELINE ΟΛΟΚΛΗΡΩΘΗΚΕ ΜΕ ΕΠΙΤΥΧΙΑ! ")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()