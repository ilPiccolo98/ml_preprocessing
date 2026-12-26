from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

dataset = load_wine()

print(dataset.feature_names)
print(dataset.target_names)
print(dataset.data.shape)
print(dataset.DESCR)

x, y = load_wine(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33)

model = LogisticRegression().fit(x_train, y_train)
predictions = model.predict(x_test)

print(f"Accuracy: {accuracy_score(y_test, predictions)}")
print(confusion_matrix(y_test, predictions))
print(classification_report(y_test, predictions))

scaler = StandardScaler()
scaled_x_train = scaler.fit_transform(x_train)
scaled_x_test = scaler.transform(x_test)

scaled_model = LogisticRegression().fit(scaled_x_train, y_train)
scaled_predictions = scaled_model.predict(scaled_x_test)

print(f"Accuracy: {accuracy_score(y_test, scaled_predictions)}")
print(confusion_matrix(y_test, scaled_predictions))
print(classification_report(y_test, scaled_predictions))

kneighbors_model = KNeighborsClassifier().fit(x_train, y_train)
kneighbors_predictions = kneighbors_model.predict(x_test)
print(f"Accuracy: {accuracy_score(y_test, kneighbors_predictions)}")
print(confusion_matrix(y_test, kneighbors_predictions))
print(classification_report(y_test, kneighbors_predictions))

scaled_kneighbors_model = KNeighborsClassifier().fit(scaled_x_train, y_train)
scaled_kneighbors_predictions = kneighbors_model.predict(scaled_x_test)
print(f"Accuracy: {accuracy_score(y_test, scaled_kneighbors_predictions)}")
print(confusion_matrix(y_test, scaled_kneighbors_predictions))
print(classification_report(y_test, scaled_kneighbors_predictions))