from src.preprocessing import load_image
from src.segmentation import segment_leaf
from src.feature_extraction import extract_features
import os

data = []
labels = []

for label in ["healthy", "diseased"]:
    folder = f"data/raw/{label}"

    for file in os.listdir(folder):

        if not (file.endswith(".jpg") or file.endswith(".png") or file.endswith(".JPG")):
            continue

        path = os.path.join(folder, file)

        img = load_image(path)

        if img is not None:
            seg = segment_leaf(img)

            features = extract_features(seg)

            data.append(features)
            labels.append(0 if label == "healthy" else 1)

print("Total samples:", len(data))
print("Feature length:", len(data[0])) 


from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler()
x=scaler.fit_transform(data)
y=labels

from sklearn.model_selection import train_test_split
# X_train,y_train,X_test,y_test=train_test_split(X,y,train_size=0.8,random_state=54)
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.8,random_state=7)

from sklearn.ensemble import RandomForestClassifier
model=RandomForestClassifier(n_estimators=100)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)


from sklearn.metrics import accuracy_score
acc=accuracy_score(y_test,y_pred)
# print(f"Accuracy: {acc:.2f*}*100%")
print("Accuracy:",acc*100,"%")


#model save krna hai
import pickle
with open("models/model.pkl","wb") as f:
    pickle.dump(model,f)
       
print('model saved as model.pkl')

# scaler save karo
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Scaler saved!")


from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
import matplotlib.pyplot as plt
cm=confusion_matrix(y_test,y_pred)
print("Confusion Matrix:\n",cm)

disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Healthy","Diseased"])
disp.plot()
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report,roc_curve, auc

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Healthy", "Diseased"]))

y_prob = model.predict_proba(x_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
import matplotlib.pyplot as plt

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.show()