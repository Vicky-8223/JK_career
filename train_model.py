import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
# Load quiz dataset
df = pd.read_csv("dataset.csv")   # <-- replace with your file

print(df.head())
print(df.columns)
# Encode the target variable (stream)
label_encoder = LabelEncoder()
df['stream'] = label_encoder.fit_transform(df['stream'])

# Save class names for later
class_names = list(label_encoder.classes_)
print("Class names:", class_names)
X = df.drop('stream', axis=1)   # quiz answers
y = df['stream']

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
print("Before SMOTE:", y.value_counts())
print("After SMOTE:", pd.Series(y_resampled).value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=class_names))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

joblib.dump(scaler, "Models/quiz_scaler.joblib")
joblib.dump(model, "Models/quiz_model.joblib")
joblib.dump(class_names, "Models/quiz_classes.joblib")

scaler = joblib.load("Models/quiz_scaler.joblib")
model = joblib.load("Models/quiz_model.joblib")
class_names = joblib.load("Models/quiz_classes.joblib")

def predict_stream(answers):
    """
    answers: list of 10 integers (1–4), e.g. [1,2,3,4,1,2,3,4,1,2]
    """
    features = np.array([answers]).reshape(1, -1)
    scaled_features = scaler.transform(features)
    probabilities = model.predict_proba(scaled_features)[0]
    
    top_idx = np.argmax(probabilities)
    recommended_stream = class_names[top_idx]
    
    prob_dict = {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}
    
    return recommended_stream, prob_dict

# Example usage
pred_stream, probs = predict_stream([1, 2, 3, 2, 3, 4, 3, 2, 1, 2])
print("Recommended Stream:", pred_stream)
print("Probabilities:", probs)

