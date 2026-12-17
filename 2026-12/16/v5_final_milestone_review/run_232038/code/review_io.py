from common_io import *
ROOT=Path(os.environ['ROOT']);MIRROR=Path(os.environ['MIRROR'])
ORIG='OLD18_ORIG';TREE='OLD18_TREE';OPEN='OLD18_TREE_OPEN';OT=OPEN+'_TRIG';OU=OPEN+'_UNCOND';TT=TREE+'_RW_TRIG'
BASELINE='M2_OPEN_BASE';ZERO='M2_OPEN_ZERO_UNCOND';ZU='M2_OPEN_ZERO_TRIG';W='M2_OPEN_W1_UNCOND';FINAL='M2_OPEN_W1_TRIG';SP='M2_OPEN_W1_SPARSE';DENSE=FINAL+'_DENSE'
metrics='connected ok_nonbond ok_overlap ok_protein ok_target ok_direction region_ok physical success'.split()
panels=['official','holdout']
def oldarms(p):return [ORIG,TREE,OPEN,OU,OT] if p=='official' else [ORIG,TREE,TT]
def tarms(p):return [BASELINE]+([ZERO,ZU] if p=='official' else [])+[W,FINAL,DENSE]
