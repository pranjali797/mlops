import pandas as pd 
import joblib
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv(r"C:\Users\Hp\OneDrive\Desktop\mlops_prac_2\iris\Iris.csv")

X = df[["SepalLengthCm", "SepalWidthCm"]]
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# A shallow, small forest is used to keep the demonstrated accuracy relatively low.
model = RandomForestClassifier(
    n_estimators=5,
    max_depth=1,
    random_state=42
)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred))

#joblib
joblib.dump(model, "iris_model.joblib")
