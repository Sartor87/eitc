import pandas as pd

# Step 1 — Create a dictionary with data
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'Diana'],
    'Age':  [28, 34, 22, 45]
}

# Step 2 — Create a DataFrame from the dictionary
df = pd.DataFrame(data)

print(df)
#       Name  Age
# 0    Alice   28
# 1      Bob   34
# 2  Charlie   22
# 3    Diana   45

# Step 3 — Access the 'Age' column (returns a Series)
print(df['Age'])
# 0    28
# 1    34
# 2    22
# 3    45
# Name: Age, dtype: int64

# Alternative access methods
print(df.Age)              # dot notation
print(df.loc[:, 'Age'])    # by label
print(df.iloc[:, 1])       # by position (Age is column index 1)