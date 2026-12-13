"""Verify archived results without a GPU or model downloads."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
ROOT=Path(__file__).resolve().parents[1]/"results"/"final"
p=pd.read_csv(ROOT/"predictions.csv"); m=pd.read_csv(ROOT/"metrics.csv")
keys=["experiment","shots","seed"]
assert len(p)==462000 and not p.duplicated(keys+["row_id"]).any()
assert len(m)==150 and set(p.experiment)=={f"E{i:02d}" for i in range(1,26)}
rows=[]
for key,g in p.groupby(keys):
    assert len(g)==3080
    y=g.true_label.to_numpy(); pred=g.pred_label.to_numpy()
    top3=(g[["pred_label","top2_label","top3_label"]].to_numpy()==y[:,None]).any(axis=1).mean()
    rows.append(dict(zip(keys,key),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average="macro",labels=list(range(77)),zero_division=0),top3_accuracy=top3))
a=pd.DataFrame(rows); joined=a.merge(m,on=keys,suffixes=("_calc","_saved"),validate="one_to_one")
for name in ("accuracy","macro_f1","top3_accuracy"):
    assert np.allclose(joined[name+"_calc"],joined[name+"_saved"],atol=1e-10),name
print("Verified 150 runs, 462,000 predictions, Accuracy, Macro-F1 and Top-3 Accuracy.")
