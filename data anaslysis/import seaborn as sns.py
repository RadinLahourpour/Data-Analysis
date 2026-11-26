import seaborn as sns 
import pandas as pd
import os
import matplotlib.pyplot as plt

class DataBaseConnection():
    """Index(['PassengerId', 'Survived', 'Pclass'--> (Passengerclass)
              'Name', 'Sex', 'Age', 'SibSp'--> (Siblings/Spouses)
              'Parch', 'Ticket', 'Fare', 'Cabin', 
              'Embarked']-->(c:france , q:Irland , S:england),
              dtype='object') """
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DataBaseConnection, cls).__new__(cls)
            cls._instance._load_data()
            
        return cls._instance
    
    def _load_data(self):
        try:
            base_path = os.path.dirname(os.path.abspath(__file__))
            file_path = os.path.join(base_path, "Titanic-Dataset.csv")
            
            print(f"--- Loading data from: {file_path} ---")
            self.data = pd.read_csv(file_path)
            print("--- Data loaded successfully! ---")

        except Exception as e:
            print(f"Error loading data: {e}")
            self.data = pd.DataFrame() 

    def get_data(self) -> pd.DataFrame:
        return self.data

class CleaningDataSet():

    def __init__(self):
        self.Ds = DataBaseConnection().get_data()

    def Cleaning_Nan(self):
        _Nan_values ,_droped_values = [] , []

        for i in self.Ds.isna().sum().items():
            if i[1] :
                if  len(self.Ds)*0.5 <= i[1] :
                    _droped_values.append(i[0])
                _Nan_values.append(i)

        print(f"we have {len(_Nan_values)} cloumns that they have Nan values --> {_Nan_values}")
        Cleaned_Data = self.Ds.dropna(thresh = (len(self.Ds)*0.5),axis=1)

        if _droped_values:
            print(f"we droped {_droped_values} columns")

        remaining_columns = [] 

        for j in _Nan_values :
            if "Embarked" in j[0]:
                Cleaned_Data["Embarked"] = Cleaned_Data["Embarked"].fillna('N')
            else :
                if j[0] in _droped_values:
                    continue
                else :
                    Cleaned_Data[j[0]] = Cleaned_Data[j[0]].fillna(Cleaned_Data[j[0]].median())
                    remaining_columns.append(i)
        return Cleaned_Data

class ShowDataSetInfos():

    def __init__(self):
        self.Dataset = CleaningDataSet().Cleaning_Nan()

    def DrawhistSurvivesAge(self):
        base_path = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_path, "survive_age_distribution.png")

        D = self.Dataset
        plt.figure(figsize=(10, 6)) 
        survived_age = D[D['Survived'] == 1]['Age']
        dead_age = D[D['Survived'] == 0]['Age']

        plt.hist(survived_age, bins=20, alpha=0.5, label='Survived', color='green')
        plt.hist(dead_age, bins=20, alpha=0.5, label='Did not survive', color='red')
        plt.xlabel('Age')
        plt.ylabel('Count')
        plt.title('Age Distribution: Survived vs Dead')
        plt.legend()
        
        plt.savefig(file_path)
        plt.show()

    def DrawhistSurvivePclas(self):
        D = self.Dataset

        base_path = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_path, "pclass_survive_distribution.png")

        plt.figure(figsize=(10, 6)) 
        
        survive_p1 = D[(D['Survived'] == 1) ]['Pclass']
        plt.hist(survive_p1, bins=15, alpha=0.5, label='PClass', color='green')

        plt.xlabel('Pclass')
        plt.ylabel('Count')
        plt.title('Survivors by PClass')
        plt.legend()

        plt.savefig(file_path) 
        plt.show()

        file_path = os.path.join(base_path, "pclass_notsurvive_distribution.png")
        
        plt.figure(figsize=(10, 6)) 

        survive_p2 = D[(D['Survived'] == 0) ]['Pclass']

        plt.hist(survive_p2, bins=15, alpha=0.5, label='PClass', color='red')
        
        plt.xlabel('Pclass')
        plt.ylabel('Count')
        plt.title('Not Survivored by PClass')
        plt.legend()

        plt.savefig(file_path) 
        plt.show()

    def DrawhistSurviveCountry(self):
        D = self.Dataset

        base_path = os.path.dirname(os.path.abspath(__file__))

        survivors = D[D['Survived'] == 1]

        country_counts = survivors['Embarked'].value_counts()

        plt.figure(figsize=(8, 6))

        plt.bar(country_counts.index, country_counts.values, color=['green', 'blue', 'black'])

        plt.xlabel('Embarked -- (c:france , q:Irland , S:england , N = missing value)')
        plt.ylabel('Number of Survivors')
        plt.title('Total Survivors per Country/Port')
        
        for i, v in enumerate(country_counts.values):
            plt.text(i, v + 0.5, str(v), ha='center', fontweight='bold')

        file_path = os.path.join(base_path, "survivors_count_by_country.png")
        plt.savefig(file_path)
        plt.show()

        d_survivors = D[D['Survived'] == 0]
        
        country_counts = d_survivors['Embarked'].value_counts()

        plt.figure(figsize=(8, 6))

        plt.bar(country_counts.index, country_counts.values, color=['green', 'blue', 'black'])

        plt.xlabel('Embarked -- (c:france , q:Irland , S:england)')
        plt.ylabel('Number of Survivors')
        plt.title('Total Survivors per Country/Port')
        
        for i, v in enumerate(country_counts.values):
            plt.text(i, v + 0.5, str(v), ha='center', fontweight='bold')

        file_path = os.path.join(base_path, "not_survivors_count_by_country.png")
        plt.savefig(file_path)
        plt.show()

    def DrawhistEmbarkPclass(self):
        base_path = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_path, "PclassvsEmbarked_distribution.png")

        D = self.Dataset
        plt.figure(figsize=(10, 6)) 
        pclass1 = D[D['Pclass'] == 1]['Embarked']
        pclass2 = D[D['Pclass'] == 2]['Embarked']
        pclass3 = D[D['Pclass'] == 3]['Embarked']

        plt.hist(pclass1, bins=20, alpha=0.5, label='Pclass1', color='blue')
        plt.hist(pclass2, bins=20, alpha=0.5, label='Pclass2', color='red')
        plt.hist(pclass3, bins=20, alpha=0.5, label='Pclass3', color='green')
        plt.xlabel('Age')
        plt.ylabel('Count')
        plt.title('Class Distribution: Embarked vs Pclass')
        plt.legend()
        
        plt.savefig(file_path)
        plt.show()

    def DrawhistPclassAge(self):
        base_path = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_path, "PclassvsAge_distribution.png")

        D = self.Dataset
        plt.figure(figsize=(10, 6)) 
        pclass1 = D[D['Pclass'] == 1]['Age']
        pclass2 = D[D['Pclass'] == 2]['Age']
        pclass3 = D[D['Pclass'] == 3]['Age']

        plt.hist(pclass1, bins=20, alpha=0.5, label='Pclass1', color='blue')
        plt.hist(pclass2, bins=20, alpha=0.5, label='Pclass2', color='red')
        plt.hist(pclass3, bins=20, alpha=0.5, label='Pclass3', color='green')
        plt.xlabel('Age')
        plt.ylabel('Count')
        plt.title('Class Distribution: Age vs Pclass')
        plt.legend()
        
        plt.savefig(file_path)
        plt.show()

    def DrawhistEmbarkedsAge(self):
            base_path = os.path.dirname(os.path.abspath(__file__))
            file_path = os.path.join(base_path, "EmbarkedvsAge_distribution.png")
    
            D = self.Dataset
            plt.figure(figsize=(10, 6)) 
            France = D[D['Embarked'] == 'C']['Age']
            Irland = D[D['Embarked'] == 'Q']['Age']
            England = D[D['Embarked'] == 'S']['Age']

            plt.hist(France, bins=20, alpha=0.5, label='Pclass1', color='blue')
            plt.hist(Irland, bins=20, alpha=0.5, label='Pclass2', color='red')
            plt.hist(England, bins=20, alpha=0.5, label='Pclass3', color='green')
            plt.xlabel('Age')
            plt.ylabel('Count')
            plt.title('Class Distribution: Age vs Embarked')
            plt.legend()
            
            plt.savefig(file_path)
            plt.show()

sf = ShowDataSetInfos()
sf.DrawhistEmbarkedsAge()