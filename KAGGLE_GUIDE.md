# How to Run Topic Classification on Kaggle (Free GPU)

Your laptop was heating up because Zero-Shot Classification is a very heavy NLP task. By moving this to Kaggle, you get access to a **Free NVIDIA T4 GPU** which will run the larger `bart-large-mnli` model in a fraction of the time without burning up your Mac.

I already exported your 25,754 unclassified posts to `data/posts_for_kaggle.csv`.

### Step 1: Upload Data to Kaggle
1. Go to [Kaggle.com](https://www.kaggle.com/) and create a free account if you don't have one.
2. Click **Create** > **New Dataset**.
3. Title it `Geopo Unclassified Posts`.
4. Upload the `data/posts_for_kaggle.csv` file from your project folder and click **Create**.

### Step 2: Create a Notebook
1. In Kaggle, click **Create** > **New Notebook**.
2. **CRITICAL:** On the right sidebar, click **Session Options** (the three dots/accelerator menu) and change **Accelerator** to **GPU T4 x2**. Wait for the session to restart (the power icon turns green).
3. On the right sidebar, click **Add Input** and select the `Geopo Unclassified Posts` dataset you just uploaded.

### Step 3: Run the Code
Paste this exact code into a cell and run it:

```python
!pip install transformers pandas torch

import pandas as pd
from transformers import pipeline
import os

print("Looking for dataset...")
# Kaggle mounts datasets in /kaggle/input/
# Find the exact path:
data_path = ""
for dirname, _, filenames in os.walk('/kaggle/input'):
  for filename in filenames:
    if filename.endswith(".csv"):
      data_path = os.path.join(dirname, filename)

print(f"Loading dataset from: {data_path}")
df = pd.read_csv(data_path)

print("Loading BART-large on GPU...")
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=0  # 0 forces it to use the GPU!
)

GEOPOLITICAL_TOPICS = [
    "Iran nuclear deal oil sanctions", "OPEC oil production cuts",
    "China trade war tariffs", "Federal Reserve interest rates economy",
    "Tariffs imports trade deficit", "US economy jobs GDP growth",
    "Cryptocurrency Bitcoin digital assets", "Russia Ukraine war energy prices",
    "Middle East conflict military", "North Korea threats military",
    "Israel Palestine Gaza conflict", "Immigration border wall policy",
    "Election campaign political rally", "Legal investigation court indictment",
    "Media criticism fake news attacks", "NATO alliance European defense",
    "India trade technology partnership"
]

results = []
print(f"Classifying {len(df)} posts on GPU...")

for i, row in df.iterrows():
    text = row['text']
    try:
        res = classifier(str(text)[:512], GEOPOLITICAL_TOPICS, multi_label=False)
        primary_topic = res['labels'][0]
        confidence = round(res['scores'][0], 4)
    except Exception as e:
        primary_topic = "Other"
        confidence = 0.0

    results.append({
        'id': row['id'],
        'primary_topic': primary_topic,
        'topic_confidence': confidence
    })
    
    if i % 500 == 0:
      print(f"Processed {i}/{len(df)} posts...")
      # Save backup every 500 posts
      pd.DataFrame(results).to_csv('classified_posts_backup.csv', index=False)

results_df = pd.DataFrame(results)
results_df.to_csv('classified_posts.csv', index=False)
print("Done! Saved to classified_posts.csv")
```

### Step 4: Download Results
When the cell finishes running, look at the **Output** folder on the right sidebar. 
Download `classified_posts.csv` and move it into your local `data/` folder as `classified_posts.csv`.

### Step 5: Import Back to Database
Once you have downloaded the file to your `data/` folder, run the import script I just created for you:
```bash
python collect/import_kaggle.py
```
