from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 42
N_FOLDS = 5

df = pd.read_csv(DATA / "all_corpora.csv", dtype=str, keep_default_na=False)
df = df[df["main_sample"] == "1"].copy()
df["group"] = df["child_id"].where(df["corpus"] != "ferfulice", "ferfulice_twins")

sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
df["fold"] = -1
for k, (_, test_idx) in enumerate(sgkf.split(df, df["label3"], df["group"])):
    df.iloc[test_idx, df.columns.get_loc("fold")] = k

df[["group", "child_id", "corpus", "fold"]].drop_duplicates() \
    .sort_values(["fold", "group"]).to_csv(DATA / "folds.csv", index=False)

print("main sample utterances:", len(df))
print("\nutterances per fold:", df["fold"].value_counts().sort_index().to_dict())
print("groups per fold    :", df.drop_duplicates("group")["fold"].value_counts().sort_index().to_dict())
print("\nlabel3 share per fold")
print(pd.crosstab(df["fold"], df["label3"], normalize="index").round(3))
print("\nutterances by corpus and fold")
print(pd.crosstab(df["corpus"], df["fold"]))
