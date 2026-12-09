import numpy as np
import pandas as pd

np.random.seed(42)

n = 5000

cgpa = np.round(np.random.uniform(4, 10, n), 2)
attendance = np.random.randint(40, 101, n)
backlogs = np.random.randint(0, 6, n)
internships = np.random.randint(0, 4, n)
coding_score = np.random.randint(0, 101, n)

score = (
    0.8 * (cgpa - 7)
    + 0.03 * (attendance - 70)
    - 0.6 * backlogs
    + 0.7 * internships
    + 0.04 * (coding_score - 50)
)

probability = 1 / (1 + np.exp(-score))

placed = np.random.binomial(1, probability)

df = pd.DataFrame({
    "cgpa": cgpa,
    "attendance": attendance,
    "backlogs": backlogs,
    "internships": internships,
    "coding_score": coding_score,
    "placed": placed
})

df.to_csv("data/students.csv", index=False)

print(df.head())
print("Dataset generated successfully!")
print("Total records:", len(df))