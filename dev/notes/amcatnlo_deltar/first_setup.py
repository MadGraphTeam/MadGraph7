#!/usr/bin/env python3
"""Recover the common unmerged 32-site prescription from all 21 runs.

Read archived settings with --archive PATH. With no arguments, check that the
shipped MG7 commands and FKS card encode the recorded generation-grid marker.
The process definition, PDF and cut choices are separate from this fragment.
"""
from pathlib import Path
import argparse,csv,hashlib,json,re,struct

DATA=Path(__file__).resolve().parent/'data'
NAMES=('first_mode3.mg7','first_mode3_fks.dat','first_mode3_grid.txt')
HASHES=('962d3dd02d1c6b68d8dc809305b290e233023ef117c7d6975492d03eee50fb74',
        'f089cbc7e5af20cfab7257d93bb00da4700b82adc51e160e7db41438345f30e7',
        'fa4c6e6f8440805fcee33d6944c242b931e37da76648812841b1232b95a2df5f')
BASE='parton_shower mcatnlo_delta ickkw reweight_scale reweight_pdf folding born_spreading'.split()
FIELDS=('qcut ratio density running virtual_in_s explicit_sum kl_sum copies '
        'fold_xi fold_y fold_phi kernel sudakov_remnant run_hard screen pt0 project '
        'dipoles pdf ordering shared ordered fsr_ptmin isr_cover isr_restore hf_guard '
        'born_scales evolution isr_shape lattice label_average isr_control').split()
REALS={'qcut','ratio','density','pt0','shared','fsr_ptmin'}
FKS=dict(virtual_in_s='MCVirtualInS',explicit_sum='FKSExplicitSum',
         kl_sum='MCExplicitKLSum',copies='MCSFoldCopies')
def require(condition,*what):
    if not condition:raise ValueError(what)
def digest(b):return hashlib.sha256(b).hexdigest()
def number(s):
    t=s.strip().lower()
    if t in ('t','.true.','true'):return 1
    if t in ('f','.false.','false'):return 0
    return float(t.replace('d','e'))
def ordered(blob):
    text=blob.decode().splitlines()
    commands={}
    for line in text:
        prefix,kind,k,value=line.split(None,3)
        require((prefix,kind)==('set','run_card') and k not in commands,k)
        commands[k]=value
    return commands
def verify(artifacts):
    cmd,params,stamp=artifacts
    r=ordered(cmd)
    require(len(r)==33 and [r[k] for k in BASE]==['PYTHIA8','True','0','False','False','4 4 2','False'])
    require(r['deltar_mode']=='3')
    fks=[x.split('!',1)[0].strip() for x in params.decode().splitlines()]
    fks=[x for x in fks if x]
    def technical(k):
        key='#'+k
        require(fks.count(key)==1,key)
        return number(fks[1+fks.index(key)])
    require(all(technical(k)==v for k,v in
        dict(MCSubtractionAtFixedFlow=1,MCSumVirtualHelicities=1,MCGroupHistoryRows=0,
             MCSumHistoryFlows=0,MCOrdinaryEnvelopeFactor=2,MCHistoryScaleFolds=1,
             SeparateFlavourConfigurations=0).items()))
    folds=dict(zip(('fold_xi','fold_y','fold_phi'),map(int,r['folding'].split())))
    words=['IDE','18','11']
    interpreted={'version':11}
    for field in FIELDS:
        if field in FKS:v=technical(FKS[field])
        elif field in folds:v=folds[field]
        else:v=number(r['deltar_'+field])
        interpreted[field]=v
        if field in REALS:words.extend(map(str,struct.unpack('<ii',struct.pack('<d',v))))
        else:
            require(int(v)==v,field)
            words.append(str(int(v)))
    require(words==stamp.decode().split(),'generation grid')
    require(tuple(map(digest,artifacts))==HASHES,'archived configuration')
    return interpreted
def archived_fks(path):
    """Keep the technical settings intact, stripping four comment line endings."""
    raw=path.read_bytes()
    require(digest(raw)=='7b70d7d43279665b644b461bc3c135a038c95f53d06376fb5015699d83ec69dd',path)
    cleaned=re.sub(rb"(?m)^(![^\n]*?)[ \t]+$",rb"\1",raw)
    require(digest(cleaned)==HASHES[1],path)
    return cleaned

def check_card(path,commands):
    """Cross-check every recorded setting with the installed MadGraph parser."""
    from madgraph.various.banner import RunCardNLO
    card=RunCardNLO(str(path))
    card.check_deltar()
    for k,v in commands.items():
        parsed=card[k]
        if isinstance(parsed,list):
            parsed=' '.join(map(str,parsed))
        require(str(parsed)==v,path,k,v,parsed)
    for k in ('store_rwgt_info','fxfx_delta'):
        require(not card[k],path,k)
    return card


def check_editor(commands, source=None):
    """Exercise the launch-time editor without touching a process directory."""
    from io import StringIO
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from madgraph.interface.common_run_interface import AskforEditCard
    from madgraph.various.banner import RunCardNLO

    with TemporaryDirectory() as root:
        directory = Path(root) / 'Cards'
        directory.mkdir()
        cards = {'run': str(directory / 'run_card.dat'),
                 'run_default': str(directory / 'run_card_default.dat')}
        for path in cards.values():
            if source is None:
                RunCardNLO().write(path)
            else:
                Path(path).write_bytes(source.read_bytes())
        before = RunCardNLO(cards['run'])
        launch = SimpleNamespace(me_dir=root, inputfile=NAMES[0],
                                 do_define_transfer_fct='', complete_define_transfer_fct='',
                                 help_define_transfer_fct='')
        editor = AskforEditCard('', cards=cards, mode='auto', mother_interface=launch)
        for k, value in commands.items():
            editor.do_set(f'run_card {k} {value}')
        editor.write_card('run')
        card = check_card(cards['run'], commands)
        for k in ('ptj', 'ebeam1', 'ebeam2', 'pdlabel', 'lhaid', 'jetalgorithm', 'jetradius'):
            if k in before:
                require(before[k] == card[k], 'changed input', source, k)
        include = StringIO()
        card.write_include_file(None, output_file=include)
        values = dict(re.findall(r'(?mi)^\s*(\w+)\s*=\s*([^\n!]+)', include.getvalue().lower()))
        for k, value in commands.items():
            if k.startswith('deltar_') or k in ('mcatnlo_delta', 'ickkw', 'born_spreading'):
                require(number(values[k]) == number(value), 'include', source, k)
        require(number(values['store_rwgt_info']) == number(values['fxfx_delta']) == 0)


def common(archive,parse=False):
    samples=[a for a in csv.DictReader((DATA/'first_campaign.csv').read_text().splitlines()) if a['method']=='rb']
    require(len(samples)==len({x['process'] for x in samples})==21)
    all_inputs=set()
    slots=0
    for row in samples:
        tag=row['process']
        c=archive/'cards'/tag/'rb';s=archive/'records'/tag/'rb'
        command=[]
        for line in (c/'run.mg7').read_text().splitlines():
            pieces=line.split()
            if pieces[:2]==['set','run_card'] and (pieces[2] in BASE or pieces[2].startswith('deltar_')):
                command.append(line)
        grids=json.loads((s/'generation_grids.json').read_bytes())
        require(grids['markers'][:2]==[['IDE','15'],['IDE','14']] and len(grids['markers'])==3,tag)
        artifacts=(('\n'.join(command)+'\n').encode(),archived_fks(c/'FKS_params.dat'),
                   (' '.join(grids['markers'][2])+'\n').encode())
        require(verify(artifacts)==grids['settings'],tag,'settings')
        compiled=(c/'run_card.inc').read_bytes()
        require(digest(compiled)==json.loads((s/'compiled_inputs.json').read_bytes())['include_sha256'],tag,'include')
        inc={k.lower():v.strip() for k,v in re.findall(r'(?mi)^\s*(\w+)\s*=\s*([^\n!]+)',compiled.decode())}
        r=ordered(artifacts[0])
        if parse:check_card(c/'run_card.dat',r)
        for k in r:
            if k.startswith('deltar_') or k in ('mcatnlo_delta','ickkw','born_spreading'):
                require(number(inc[k])==number(r[k]),tag,k)
        require(number(inc['store_rwgt_info'])==0,tag)
        receipt=json.loads((s/'rates.json').read_bytes())
        require(receipt['sha256']==row['sha256'] and int(receipt['seed'])==int(row['seed']),tag,'hard receipt')
        require(grids['grid_sha256'] and all(re.fullmatch('[a-f0-9]{64}',h) for h in grids['grid_sha256'].values()))
        slots+=len(grids['grid_sha256'])
        all_inputs.add(artifacts)
    require(len(all_inputs)==1,'configuration changed across processes')
    print(len(samples),'archived hard samples,',slots,'generation inputs')
    return all_inputs.pop()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--parse-cards',action='store_true',
                        help='also validate archived run cards using MadGraph7 on PYTHONPATH')
    parser.add_argument('--check-editor',action='store_true',
                        help='apply the commands to a temporary NLO template and read back its Fortran include')
    args=parser.parse_args()
    archive=args.archive
    if args.parse_cards and not archive:
        parser.error('--parse-cards needs --archive PATH')
    if archive:
        for name,blob in zip(NAMES,common(archive,args.parse_cards)):
            (DATA/name).write_bytes(blob)
    checks=verify([(DATA/name).read_bytes() for name in NAMES])
    print(len(checks)-1,'mode-3 grid fields checked, IDE 18 version',checks['version'])
    if args.check_editor:
        commands = ordered((DATA/NAMES[0]).read_bytes())
        check_editor(commands)
        print('Launch commands and Fortran include checked on a fresh NLO template')
        if archive:
            for row in csv.DictReader((DATA/'first_campaign.csv').read_text().splitlines()):
                if row['method'] == 'rb':
                    check_editor(commands, archive/'cards'/row['process']/'df/run_card.dat')
            print('Verified 21 private conversions of the folded Delta run cards')
if __name__=='__main__':main()
