"""Judge-side masks. Limit recognition before assigning any public color names."""
from dataclasses import replace


def initialize(board,cfg):
    if cfg.salt:
        # Common salt, independent of actions. Used only by Board.item.
        board.salt+=int(cfg.salt)*2044703187
    if cfg.mask!='default':
        board.extra_seen=set()
        board.was_mixed=False


def observe(board,mode):
    if board.foggy and not board.was_mixed:
        board.extra_seen.clear()
        board.was_mixed=True
    old=board.partial
    if mode in ('strict','bright','limited'):
        keep=set()
        if mode!='bright':
            board.extra_seen.update(board.active)
            for i in old:
                if i not in board.extra_seen:
                    covered=0
                    for j,area in board.above[i]:
                        if board.live>>j&1:covered|=area
                    if covered.bit_count()<=20:board.extra_seen.add(i)
                if i in board.extra_seen:keep.add(i)
        board.partial=keep
    try:
        s,ids=board.observe()
    finally:
        board.partial=old
    if mode in ('binary','limited','nopile'):
        # Never change a reserve tile or a public click index.
        thickness=int(mode!='nopile')
        s=replace(s,tiles=[replace(t,pile=thickness)if t.pile>0 else t for t in s.tiles])
    return s,ids


def options(p):
    p.add_argument('--salt',type=int,default=0)
    p.add_argument('--mask',choices=('default','strict','bright','binary','limited','nopile'),default='default')
    p.add_argument('--subset',choices=('all','none','cards','items','move','other','exceptmove','revive','exceptcards'),default='all')


def allowed(within,src,dst):
    # Only called for a deviation. Keep all forced fallbacks and the same
    # terminal shield for every arm, including the ablation controls.
    if within=='all':return True
    if within=='none':return False
    if within=='cards':return -24<=src<1000 and -24<=dst<1000
    if within=='items':return dst in (-101,-102,-103)
    if within=='move':return dst==-101
    if within=='other':return dst in (-102,-103)
    if within=='exceptmove':return dst!=-101
    if within=='revive':return dst>=1000
    if within=='exceptcards':return src< -24 or src>=1000 or dst< -24 or dst>=1000
    raise ValueError(within)
