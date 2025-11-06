import pandas as pd
df = pd.read_csv('campus_policies.csv', engine='python', on_bad_lines='skip')
print(df.columns)
