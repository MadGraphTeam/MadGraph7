"""Make the scratch copy of models/loop_sm_onia used by bc_octet_decay.py: the
c_mass restriction card (m_c 1.55, m_b 4.7) with the Wolfenstein lambda and A of
restrict_ckm.dat and rho = eta = 0 (a real CKM matrix, so that time reversal
holds), written as restrict_c_mass_vcb.dat. The repository is only read.

Usage: make_model.py REPO DEST_MODELS_DIR"""
import os, re, shutil, sys
repo, dest = sys.argv[1:3]
src = os.path.join(repo, 'models', 'loop_sm_onia')
out = os.path.join(dest, 'loop_sm_onia')
if os.path.isdir(out):
    shutil.rmtree(out)
shutil.copytree(src, out, ignore=shutil.ignore_patterns('*.pkl', '*.log', '__pycache__'))
text = open(os.path.join(src, 'restrict_c_mass.dat')).read()
for num, name, value in ((1, 'lamWS', 2.253e-1), (2, 'AWS', 8.08e-1)):
    text, n = re.subn(r'(?m)^(\s*%d\s+)\S+(\s*#\s*%s)' % (num, name), r'\g<1>%.6e\g<2>' % value, text)
    assert n == 1, name
open(os.path.join(out, 'restrict_c_mass_vcb.dat'), 'w').write(text)
print('wrote', os.path.join(out, 'restrict_c_mass_vcb.dat'))
