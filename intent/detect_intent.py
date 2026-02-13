import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score

df = pd.read_json("archive/Intent copy.json")


print(df.head())
print(df.info())

# X_train, X_test, y_train, y_test = train_test_split(
#     df['query'], df['label'], test_size=0.33, random_state=2)


vectorizer = TfidfVectorizer(stop_words="english")
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# print(X_train)

# clf = svm.SVC()
# clf.fit(X_train, y_train)

# y_pred = clf.predict(X_test)

# print(f1_score(y_test, y_pred, average="weighted"))

# print(accuracy_score(y_test, y_pred))







