import sys,re
from concurrent.futures import ProcessPoolExecutor
R='/private/tmp/claude-503/s/773764448880/scratchpad/g4/res/'
def one(f):
    g=0;c=dict(upd=0,term=0,page=0,num=0,f_upd=0,f_term=0,f_close=0)
    for l in open(f):
        s,_,n=l.rstrip().rpartition(' ')
        try:n=float(n)
        except: continue
        g+=n
        if 'UPDATE' not in s.upper() and 'TERMINAL' not in s.upper() and 'KernelPage' not in s and 'LoopNumerator' not in s and 'coef' not in s: continue
        if 'KernelPage' in s or 'LoopNumerator' in s: c['num']+=n
        leaf=s.split(';')[-1]
        if re.search(r'madmatrix::\w+_UPDATE<',leaf): c['upd']+=n
        elif re.search(r'madmatrix::\w+_TERMINAL<',leaf): c['term']+=n
        elif 'KernelPage' in leaf: c['page']+=n
        elif re.search(r'update_wl',leaf,re.I): c['f_upd']+=n
        elif re.search(r'terminal_wl',leaf,re.I): c['f_term']+=n
        elif re.search(r'create_loop_coefs|merge_wl|add_coefs',leaf,re.I): c['f_close']+=n
    return f.split('/')[-4]+' '+f.split('/')[-2]+'  '+'  '.join('%s %.2f%%'%(k,100*v/g) for k,v in c.items() if v)
if __name__=='__main__':
    import glob
    fs=[f for p in ('latest_new_3perf','latest_main_3perf','ttjj_new_1perf','ttjj_main_1perf') for f in glob.glob(R+p+'/data/samples/*/*/perf.folded')]
    with ProcessPoolExecutor(3) as e:
        for r in e.map(one,fs): print(r)
