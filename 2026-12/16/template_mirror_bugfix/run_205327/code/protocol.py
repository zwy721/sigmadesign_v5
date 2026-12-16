from common_io import *
import shutil
X=Path(os.environ['ARCHIVE']);C=O/'checks'
p=readj(X/'PROTOCOL.json')
a={'M1_MAIN':'P_W2_MAIN','M1_ZERO':'P_W1_L','M1_W1':'P_W1_L','M2_MAIN':'P_W2_MAIN','M2_ZERO':'P_W1_L','M2_W1':'P_W1_L','R_M2_MAIN':'R_W2_MAIN','R_M2_W1':'R_W1_L','R_M2_W2_MAIN':'R_W2_MAIN','R_M2_W2':'R_W2_RW'}
p.update(arms=list(a),grids={k:p['grids'][v] for k,v in a.items()},sources={k:k[:2]+'_MAIN' for k in a if k.startswith('M') and not k.endswith('MAIN')}|{'R_M2_W1':'R_M2_MAIN','R_M2_W2':'R_M2_W2_MAIN'},
 repulsion=['M1_W1','M2_W1','R_M2_W1','R_M2_W2_MAIN','R_M2_W2'],selection='fixed L, no search, no training, all 384 paired',basis=readj(C/'inputs.json'),geometry=readj(C/'static_lock.json'),
 intervention={'M1':'original layout; subtract flagged representatives only from decoder domain patterns','M2':'rebuild bank before merging; no mask'},
 gates=['focus folds cleared','planar symmetry and CCC controls identical','all 541 chemistry edges with all 128 joint patterns; independently report pre-existing H capacity errors'],
 review_patch='conditional on gates, full paired replay, review paired M2 quality vs M1 and archived controls and disclose all coverage changes',
 preflight='Two rejected CPU candidates under preflight/ and preflight_unique/. No new inference used. Single-map angle defense reserves 1.75 A + original merge radius, with no changes for multiple maps.')
p.pop('gain_multipliers',None)
shutil.copyfile(X/'checks/calibration.json',C/'calibration.json')
assert readj(C/'calibration.json')['protocol']==p['basis']['baseline_protocol']
assert p['allocation']['physical']==0
dump(O/'PROTOCOL.json',p)
