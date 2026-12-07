import sys, types, numpy as np
sys.path.insert(0, 'arhtmodelviewer/cpu/shim'); sys.path.insert(0, '.')
from arhtmodelviewer.lightning import LightningLog
lg = LightningLog(1)
lg.t = np.array([100.0, 3000.0, 3590.0]); lg.x = np.array([1000.0, 2000.0, 3000.0]); lg.y = np.array([5000.0, 6000.0, 7000.0])
r = lg.recent(3600.0, 2); print(r)
assert r == [[3.0, 7.0, 10, 3590.0], [2.0, 6.0, 600, 3000.0]]
assert lg.recent(3600.0, 10)[-1][2] == 3500
print('ok')
