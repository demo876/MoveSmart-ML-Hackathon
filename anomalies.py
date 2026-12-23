"""Calibrate alert thresholds and prediction ranges using earlier dates."""

import numpy as np
import pandas as pd
from forecast import cal, test, nextday

for rows in [cal,test]:
    rows['gap']=rows.actual-rows.forecast
    rows['score']=rows.gap.abs()/np.sqrt(rows.forecast+25)
limits=cal.groupby('route').score.quantile(.99)
test['limit']=test.route.map(limits)
test['alert']=test.score>test.limit
alerts=test[test.alert].sort_values('score',ascending=False)
print(len(alerts),'of',len(test))
print(alerts[['route','time','actual','forecast','gap']].head())

width=cal.groupby('route').score.quantile(.90,interpolation='higher')
for frame in (test,nextday):
    radius=frame.route.map(width)*np.sqrt(frame.forecast+25)
    frame['low']=np.floor(frame.forecast-radius).clip(lower=0).astype(int)
    frame['high']=np.ceil(frame.forecast+radius).astype(int)
test['covered']=test.actual.between(test.low,test.high)
test['span']=test.high-test.low
coverage=test.groupby('route').agg(coverage=('covered','mean'),average_width=('span','mean')).reset_index()
print('Observed test coverage: %.1f%%' % (100*test.covered.mean()))
print(coverage.round(3))
print(nextday.nlargest(1,'forecast')[['route','time','low','forecast','high']])
