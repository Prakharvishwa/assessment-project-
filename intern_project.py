import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.ensemble import RandomForestClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# =====================================================
# 1. LOAD DATASET
# =====================================================

data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

print("\nFirst 5 Rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nMissing Values:")
print(data.isnull().sum())

# =====================================================
# 2. EDA VISUALIZATIONS
# =====================================================

# Correlation Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(data.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# Class Distribution
plt.figure(figsize=(6,4))
sns.countplot(x='DEATH_EVENT', data=data)
plt.title("Class Distribution")
plt.xlabel("DEATH_EVENT")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.show()

# =====================================================
# 3. FEATURE SELECTION
# =====================================================

X = data.drop("DEATH_EVENT", axis=1)
y = data["DEATH_EVENT"]

# =====================================================
# 4. FEATURE SCALING
# =====================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =====================================================
# 5. TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# =====================================================
# 6. NEURAL NETWORK MODEL
# =====================================================

model = Sequential()

model.add(Dense(16, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.1,
    verbose=1
)

# =====================================================
# 7. NEURAL NETWORK EVALUATION
# =====================================================

y_pred_nn = (model.predict(X_test) > 0.5).astype(int)

nn_accuracy = accuracy_score(y_test, y_pred_nn)

print("\n============================")
print("NEURAL NETWORK RESULTS")
print("============================")

print("Accuracy:", nn_accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_nn))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_nn))

# =====================================================
# 8. ACCURACY GRAPH
# =====================================================

plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("accuracy_graph.png")
plt.show()

# =====================================================
# 9. LOSS GRAPH
# =====================================================

plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("loss_graph.png")
plt.show()

# =====================================================
# 10. RANDOM FOREST MODEL
# =====================================================

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)


rf_accuracy = accuracy_score(y_test, rf_pred)

print("\n============================")
print("RANDOM FOREST RESULTS")
print("============================")

print("Accuracy:", rf_accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# =====================================================
# 11. FEATURE IMPORTANCE
# =====================================================

importance = rf.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

plt.figure(figsize=(10,6))
sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

# =====================================================
# 12. MODEL COMPARISON
# =====================================================

comparison = pd.DataFrame({
    'Model': [
        'Neural Network',
        'Random Forest'
    ],
    'Accuracy': [
        nn_accuracy,
        rf_accuracy
    ]
})

print("\n============================")
print("MODEL COMPARISON")
print("============================")
print(comparison)

plt.figure(figsize=(6,4))
sns.barplot(
    x='Model',
    y='Accuracy',
    data=comparison
)

plt.title("Model Comparison")
plt.ylim(0,1)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()