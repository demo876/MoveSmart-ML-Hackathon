"""Compare route profiles using training dates only."""

import pandas as pd
import numpy as np
from forecast import train
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def profile(g):
    w=g[g.weekday<5]
    return pd.Series(dict(hourly=g.actual.mean(),morning=w[w.hour.between(7,9)].actual.sum()/w.actual.sum(),evening=w[w.hour.between(16,18)].actual.sum()/w.actual.sum(),weekend=g[g.weekday>=5].actual.mean()/w.actual.mean(),transfer=g.transfers.sum()/g.actual.sum()))
p=pd.DataFrame({r:profile(g) for r,g in train.groupby('route')}).T.rename_axis('route')
X=StandardScaler().fit_transform(p)
labels={k:KMeans(n_clusters=k,n_init=30,random_state=42).fit_predict(X) for k in range(2,5)}
quality={k:silhouette_score(X,v) for k,v in labels.items()}
p['group']=labels[max(quality,key=quality.get)]+1
print(quality)
print(p.groupby('group').mean().round(3))
print(p['group'])
