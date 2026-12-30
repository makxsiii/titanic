# Здесь должен быть твой код
import pandas as pd

df = pd.read_csv('titanic.csv')
print(df.groupby('Sex')['Survived'].mean())
print(df.pivot_table(index= 'Survived', columns='Pclass', values='Age', aggfunc='mean'))
df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis = 1, inplace = True)
print(df['Embarked'].fillna('S', inplace = True))
df = pd.get_dummies(df, columns=['Embarked'])
print(df['Embarked'].value_counts())
age_1 = df[df['Pclass'] == 1]['Age'].median()
age_2 = df[df['Pclass'] == 2]['Age'].median()
age_3 = df[df['Pclass'] == 3]['Age'].median()
print(df.info())
def fill_age(row):
    if pd.isnull(row['Age']):
        if row['Pclass'] == 1:
            return age_1
        if row['Pclass'] == 2:
            return age_2
        return age_3
    return row['Age']
df['Age'] = df.apply(fill_age, axis = 1)
def fill_sex(sex):
    if sex == 'male':
        return 1
    return 0
df['Sex'] = df['Sex'].apply(fill_sex)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

x = df.drop('Survived', axis = 1) #Данные о пассажирах
y = df['Survived'] #Целевая переменная
print(df.dtypes)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25)
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)
classifier = KNeighborsClassifier(n_neighbors = 5)
classifier.fit(x_train, y_train)
y_pred = classifier.predict(x_test)
percent = accuracy_score(y_test, y_pred) * 100
print(percent)