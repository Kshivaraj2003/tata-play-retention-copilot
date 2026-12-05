import pandas as pd
for f in ["few_shot_examples","policy_eval","tickets"]:
    d=pd.read_csv(f"data//raw//{f}.csv",dtype=str)
    print(f,d.shape)
    print(d.columns.tolist())
    print(d.head(3).to_string())
    print("-----------")