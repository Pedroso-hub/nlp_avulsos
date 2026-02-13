import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("fake_job_postings.csv")

print(df.head())

print