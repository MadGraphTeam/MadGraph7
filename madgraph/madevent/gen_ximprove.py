################################################################################
#
# Copyright (c) 2014 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which 
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this 
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
""" A python file to replace the fortran script gen_ximprove.
    This script analyses the result of the survey/ previous refine and 
    creates the jobs for the following script.
"""
from __future__ import division

from __future__ import absolute_import
import collections
import os
import glob
import logging
import math
import re
import subprocess
import shutil
import stat
import sys
import time
try:
    import madgraph
except ImportError:
    MADEVENT = True
    import internal.sum_html as sum_html
    import internal.banner as bannermod
    import internal.misc as misc
    import internal.files as files
    import internal.cluster as cluster
    import internal.combine_grid as combine_grid
    import internal.combine_runs as combine_runs
    import internal.lhe_parser as lhe_parser
    import internal.hel_recycle as hel_recycle
else:
    MADEVENT= False
    import madgraph.madevent.sum_html as sum_html
    import madgraph.various.banner as bannermod
    import madgraph.various.misc as misc
    import madgraph.iolibs.files as files
    import madgraph.various.cluster as cluster
    import madgraph.madevent.combine_grid as combine_grid
    import madgraph.madevent.combine_runs as combine_runs
    import madgraph.various.lhe_parser as lhe_parser
    import madgraph.madevent.hel_recycle as hel_recycle

logger = logging.getLogger('madgraph.madevent.gen_ximprove')
pjoin = os.path.join

OW_MARKER = 'ow_enforced.dat'

def ow_marker_path(me_dir, readonly=False):
    """marker that enforce_overweight_limit ran on the current events: the event
    combination keeps the maximum weight only then"""
    return pjoin('.' if readonly else pjoin(me_dir, 'SubProcesses'), OW_MARKER)

def ow_clear_marker(me_dir, readonly=False):
    path = ow_marker_path(me_dir, readonly)
    if os.path.exists(path):
        os.remove(path)

def channel_result_formatter(Pdir, G):
    """results.dat formatter for one channel. Unlike the combined results,
    a NaN here must stop the run: written as 0 the channel would silently
    drop out of the cross section."""
    def fstr(nb):
        if math.isnan(nb):
            raise Exception("NaN cross section or weight in %s/G%s: cannot write its results.dat"
                            % (os.path.basename(Pdir), G))
        return sum_html.format_result(nb)
    return fstr


class gensym(object):
    """a class to call the fortran gensym executable and handle it's output
    in order to create the various job that are needed for the survey"""
    
    #convenient shortcut for the formatting of variable
    @ staticmethod
    def format_variable(*args):
        return bannermod.ConfigFile.format_variable(*args)
    
    combining_job = 2 # number of channel by ajob
    splitted_grid = False 
    min_iterations = 3
    mode= "survey"
    

    def __init__(self, cmd, opt=None):
        
        try:
            super(gensym, self).__init__(cmd, opt)
        except TypeError:
            pass
        
        # Run statistics, a dictionary of RunStatistics(), with 
        self.run_statistics = {}
        
        self.cmd = cmd
        self.run_card = cmd.run_card
        self.disable_multichannel = self.run_card.get('disable_multichannel')
        self.me_dir = cmd.me_dir
        
        
        # dictionary to keep track of the precision when combining iteration
        self.cross = collections.defaultdict(int)
        self.abscross = collections.defaultdict(int)
        self.sigma = collections.defaultdict(int)
        self.chi2 = collections.defaultdict(int)
        
        self.splitted_grid = False
        if self.cmd.proc_characteristics['loop_induced']:
            nexternal = self.cmd.proc_characteristics['nexternal']
            self.splitted_grid = max(2, (nexternal-2)**2)
            if hasattr(self.cmd, "opts") and self.cmd.opts['accuracy'] == 0.1:
                self.cmd.opts['accuracy'] = 0.02
        
        if isinstance(cmd.cluster, cluster.MultiCore) and self.splitted_grid > 1:
            self.splitted_grid = int(cmd.cluster.nb_core**0.5)
            if self.splitted_grid == 1 and cmd.cluster.nb_core >1:
                self.splitted_grid = 2
        
        #if the user defines it in the run_card:
        if self.run_card['survey_splitting'] != -1:
            self.splitted_grid = self.run_card['survey_splitting']
        if self.run_card['survey_nchannel_per_job'] != 1 and 'survey_nchannel_per_job' in self.run_card.user_set:
            self.combining_job = self.run_card['survey_nchannel_per_job']        
        elif self.run_card['hard_survey'] > 1:
            self.combining_job = 1
            
        
        self.splitted_Pdir = {}
        self.splitted_for_dir = lambda x,y: self.splitted_grid
        self.combining_job_for_Pdir = lambda x: self.combining_job
        self.lastoffset = {}
    
    done_warning_zero_coupling = False
    def get_helicity(self, to_submit=True, clean=True):
        """launch a single call to madevent to get the list of non zero helicity"""
    
        self.subproc = [l.strip() for l in open(pjoin(self.me_dir,'SubProcesses', 
                                                                 'subproc.mg'))]
        subproc = self.subproc
        P_zero_result = []
        nb_tot_proc = len(subproc)
        job_list = {}      
        # A directory routing through another group's matrix element (Track B
        # crossing, crossgroup.mk) is surveyed BEFORE the bases: its survey,
        # which runs the base's matrix element at its own (crossed) kinematics,
        # gives rows the base's recycled optim has to cover (see
        # crossgroup_shared.dat below).
        def routed(subdir):
            return os.path.exists(pjoin(self.me_dir, 'SubProcesses',
                                        subdir.strip(), 'crossgroup.mk'))
        subproc = [d for d in subproc if routed(d)] + \
                  [d for d in subproc if not routed(d)]
        surveys = {}

        for nb_proc,subdir in enumerate(subproc):
            self.cmd.update_status('Compiling for process %s/%s.' % \
                               (nb_proc+1,nb_tot_proc), level=None)

            subdir = subdir.strip()
            Pdir = pjoin(self.me_dir, 'SubProcesses',subdir)
            logger.info('    %s ' % subdir)

            #compile gensym
            self.cmd.compile(['gensym'], cwd=Pdir)
            if not os.path.exists(pjoin(Pdir, 'gensym')):
                raise Exception('Error make gensym not successful')

            # Launch gensym
            p = misc.Popen(['./gensym'], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, cwd=Pdir)
            #sym_input = "%(points)d %(iterations)d %(accuracy)f \n" % self.opts
            
            (stdout, _) = p.communicate(''.encode())
            stdout = stdout.decode('ascii',errors='ignore')
            if stdout:
                lines = stdout.strip().split('\n')
                nb_channel = max([math.floor(float(d)) for d in lines[-1].split()])
            else:
                if os.path.exists(pjoin(self.me_dir, 'error')):
                    os.remove(pjoin(self.me_dir, 'error'))
                for matrix_file in misc.glob('matrix*orig.f', Pdir):
                    files.cp(matrix_file, matrix_file.replace('orig','optim'))
                P_zero_result.append(Pdir)
                if os.path.exists(pjoin(self.me_dir, 'error')):
                    os.remove(pjoin(self.me_dir, 'error'))
                continue # bypass bad process
            
            self.cmd.compile(['madevent_forhel'], cwd=Pdir)
            if not os.path.exists(pjoin(Pdir, 'madevent_forhel')):
                raise Exception('Error make madevent_forhel not successful')  
            
            if not os.path.exists(pjoin(Pdir, 'Hel')):
                os.mkdir(pjoin(Pdir, 'Hel'))
                ff = open(pjoin(Pdir, 'Hel', 'input_app.txt'),'w')
                ff.write('1000 1 1 \n 0.1 \n 2\n 0\n -1\n -%s\n' % nb_channel)
                ff.close()
            else:
                try:
                    os.remove(pjoin(Pdir, 'Hel','results.dat'))
                except Exception:
                    pass         
            # Launch gensym
            p = misc.Popen(['../madevent_forhel < input_app.txt'], stdout=subprocess.PIPE, 
                                 stderr=subprocess.STDOUT, cwd=pjoin(Pdir,'Hel'), shell=True)
            #sym_input = "%(points)d %(iterations)d %(accuracy)f \n" % self.opts
            (stdout, _) = p.communicate(" ".encode())
            stdout = stdout.decode('ascii',errors='ignore')
            if os.path.exists(pjoin(self.me_dir, 'error')):
                raise Exception(pjoin(self.me_dir,'error')) 
                # note a continue is not enough here, we have in top to link
                # the matrixX_optim.f to matrixX_orig.f to let the code to work
                # after this error.
                #                for matrix_file in misc.glob('matrix*orig.f', Pdir):
                #    files.cp(matrix_file, matrix_file.replace('orig','optim'))

            if 'no events passed cuts' in stdout:
                raise Exception

            all_zamp = set()
            all_hel = set()
            zero_gc = list()
            all_zampperhel = set()
            all_bad_amps_perhel = set()
            all_csym_pairs = set()
            # matrix elements whose C-parity scan failed for some caller (a
            # crossed one included, see me_csym_bad_report)
            all_csym_bad = set()

            for line in stdout.splitlines():
                if "="  not in line and ":" not in line:
                    continue
                if ' GC_' in line:
                    lsplit = line.split()
                    if float(lsplit[2]) ==0 == float(lsplit[3]):
                        zero_gc.append(lsplit[0])
                if 'Matrix Element/Good Helicity:' in line:
                    all_hel.add(tuple(line.split()[3:5]))
                if 'CSYM PAIR:' in line:
                    # (me_index, representative_hel, dropped_partner_hel)
                    all_csym_pairs.add(tuple(line.split()[2:5]))
                if 'CSYM BAD:' in line:
                    all_csym_bad.add(line.split()[2])
                if 'Amplitude/ZEROAMP:' in line:
                    all_zamp.add(tuple(line.split()[1:3]))
                # A per-helicity zero amplitude is frame specific: one
                # diagram can vanish because the beams lie on the z axis
                # in the survey frame while |M|^2 is Lorentz invariant.
                # madevent_forhel runs the production auto_dsig, so the
                # survey frame (partonic CM, or the me_frame boost) is the
                # one the optim sees later; the optim is not valid for
                # momenta in any other frame (standalone's hel_warmup
                # boosts part of its points for that reason).
                if 'HEL/ZEROAMP:' in line:
                    nb_mat, nb_hel, nb_amp = line.split()[1:4]
                    if (nb_mat, nb_hel) not in all_hel:
                        continue
                    if (nb_mat,nb_amp) in all_zamp:
                        continue
                    all_zampperhel.add(tuple(line.split()[1:4]))

            surveys[subdir] = (set(all_hel), set(all_zamp), set(all_zampperhel),
                               set(all_csym_pairs), set(all_csym_bad))

            # A matrix element shared by a crossing (crossgroup_shared.dat:
            # `<me index> [P directories routing through it]`): its recycled
            # optim is entered by every crossing that routes through it, so it
            # must cover the rows each of them evaluates: the same rows for
            # every crossing (APPLY_CROSSING_ROWS) up to the frame-dependent
            # ones of a massive leg, so each crossing is still scanned at its
            # own kinematics:
            # a within-group router calls the base inside this very survey, a
            # cross-group one in its own directory's survey, done first. An
            # amplitude is only dropped where it vanishes for every caller.
            shared = {}
            sh_file = pjoin(Pdir, 'crossgroup_shared.dat')
            if os.path.exists(sh_file):
                for line in open(sh_file):
                    vals = line.split()
                    if vals:
                        shared[vals[0]] = vals[1:]
            for me_index, dep_dirs in shared.items():
                for dep in dep_dirs:
                    if dep not in surveys:
                        raise Exception('%s routes through %s but was not '
                                        'surveyed first' % (dep, subdir))
                    d_hel, d_zamp, d_zph, d_csym, d_bad = surveys[dep]
                    mine = set(h for (m, h) in all_hel if m == me_index)
                    theirs = set(h for (m, h) in d_hel if m == me_index)
                    all_zamp = set(z for z in all_zamp
                                   if z[0] != me_index or z in d_zamp)
                    all_zampperhel = set(
                        z for z in all_zampperhel
                        if z[0] != me_index or z[1] not in theirs or z in d_zph
                    ) | set(z for z in d_zph
                            if z[0] == me_index and z[1] not in mine)
                    all_hel |= set((me_index, h) for h in theirs)
                    # C-parity: the dependent evaluates the base rows too, so
                    # the pairs it confirmed join the base's, and a mismatch it
                    # found keeps the full helicity sum for everyone.
                    all_csym_pairs |= set(c for c in d_csym if c[0] == me_index)
                    all_csym_bad |= d_bad & set([me_index])

            if zero_gc and not gensym.done_warning_zero_coupling:
                gensym.done_warning_zero_coupling = True
                logger.warning("The optimizer detects that you have coupling evaluated to zero: \n"+\
                                "%s\n" % (' '.join(zero_gc)) +\
                               "This will slow down the computation. Please consider using restricted model:\n" +\
                               "https://answers.launchpad.net/mg5amcnlo/+faq/2312")
            
                
            all_good_hels = collections.defaultdict(list)
            for me_index, hel in all_hel:
                all_good_hels[me_index].append(int(hel))

            # C-parity de-duplication: (representative -> dropped partner) pairs
            # per matrix element, reported by matrix<i>_orig.f. rep < flip, and
            # both are good helicities with |M(rep)|^2 == |M(flip)|^2 at every
            # scan point. The partner keeps its row (helicity table / |M|^2 sum)
            # but its amplitudes are dropped from the recycled optim and its
            # |M|^2 reused from the representative.
            all_csym = collections.defaultdict(list)
            for me_index, rep, flip in all_csym_pairs:
                all_csym[me_index].append((int(rep), int(flip)))

            #print(all_hel)
            if self.run_card['hel_zeroamp']:
                all_bad_amps = collections.defaultdict(list)
                for me_index, amp in all_zamp:
                    all_bad_amps[me_index].append(int(amp))
                    
                all_bad_amps_perhel = collections.defaultdict(list)
                for me_index, hel, amp in all_zampperhel:
                    all_bad_amps_perhel[me_index].append((int(hel),int(amp)))    
                    
            elif all_zamp:
                nb_zero = sum(int(a[1]) for a in all_zamp)
                if zero_gc:
                    logger.warning("Those zero couplings lead to %s Feynman diagram evaluated to zero (on 10 PS point),\n" % nb_zero +\
                                   "This part can optimize if you set the flag  hel_zeroamp to True in the run_card."+\
                                   "Note that restricted model will be more optimal.")
                else:
                    logger.warning("The optimization detected that you have %i zero matrix-element for this SubProcess: %s.\n" % nb_zero +\
                                   "This part can optimize if you set the flag  hel_zeroamp to True in the run_card.")
            
            #check if we need to do something and write associate information"
            data = [all_hel, all_zamp, all_bad_amps_perhel]
            if not self.run_card['hel_zeroamp']:
                data[1] = ''
            if not self.run_card['hel_filtering']:
                data[0] = ''
            data = str(data)
            if os.path.exists(pjoin(Pdir,'Hel','selection')):
                old_data = open(pjoin(Pdir,'Hel','selection')).read()
                if old_data == data:
                    continue
                
            
            with open(pjoin(Pdir,'Hel','selection'),'w') as fsock:
                fsock.write(data)        
                
        
            for matrix_file in misc.glob('matrix*orig.f', Pdir):

                # Track B cross-group crossing: a dependent P directory reuses a
                # base group's compiled matrix element, so its matrix<i>_orig.f is
                # a SYMLINK and crossgroup.mk symlinks the base's already-recycled
                # matrix<i>_optim.o over it. Running the (expensive) recycler here
                # is redundant -- the resulting matrix<i>_optim.f is never compiled
                # (its .o comes from the base). But the P makefile discovers its
                # matrix objects by the presence of matrix<i>_optim.f, so a
                # placeholder must still exist: copy the source (cheap) instead of
                # recycling. The base directory, whose source is a real file, bakes
                # the shared optim over the UNION good-hel of the whole class.
                if os.path.islink(matrix_file):
                    files.cp(matrix_file, matrix_file.replace('orig', 'optim'))
                    continue

                split_file = matrix_file.split('/')
                me_index = split_file[-1][len('matrix'):-len('_orig.f')]

                basename = split_file[-1].replace('orig', 'optim')
                split_out = split_file[:-1] + [basename]
                out_file = pjoin('/', '/'.join(split_out))

                basename = 'template_%s' % split_file[-1].replace("_orig", "")
                split_templ = split_file[:-1] + [basename]
                templ_file = pjoin('/', '/'.join(split_templ))

                # Convert to sorted list for reproducibility
                #good_hels = sorted(list(good_hels))
                # The rows of every caller: the survey already merged those of
                # the crossings sharing this matrix element (see above).
                good_set = set(all_good_hels[me_index])
                shared_me = me_index in shared
                good_hels = [str(x) for x in sorted(good_set)]

                mtext = open(matrix_file).read()
                nb_amp = int(re.findall(r'PARAMETER \(NGRAPHS=(\d+)\)', mtext)[0])

                if self.run_card['hel_zeroamp']:
                    bad_amps = [str(x) for x in sorted(all_bad_amps[me_index])]
                    bad_amps_perhel = [x for x in sorted(all_bad_amps_perhel[me_index])]
                else:
                    bad_amps = []
                    bad_amps_perhel = []

                # C-parity de-duplication: for each surviving pair KEEP both rows
                # in the helicity table (so the |M|^2 sum and the event-helicity
                # CDF stay complete) but drop the partner's amplitudes -- add every
                # (partner, graph) to bad_amps_perhel so its HELAS calls are never
                # generated -- and reuse the representative's |M|^2 for it. The
                # reuse indices are the OPTIM's re-indexed positions in good_hels
                # (helicity indices are renumbered 1..len(good_hels) in the optim).
                # A matrix element shared by a crossing (shared_me) is entered
                # by every caller with the base rows (APPLY_CROSSING_ROWS), so
                # the base FLIP is their C-parity partner too: the reuse holds
                # unless some caller's scan -- this survey's or a dependent
                # directory's -- found a mismatch (CSYM BAD). Without it both
                # rows of a pair get computed: speed only, since AMP2/JAMP2
                # ratios do not depend on WHICH subset of the good configs is
                # summed (they are the same for a row and its mirror).
                csym_reuse_pairs = []
                if all_csym[me_index] and me_index not in all_csym_bad:
                    opt_index = {h: i + 1 for i, h in enumerate(sorted(good_set))}
                    bad_set = set(bad_amps_perhel)
                    for rep, flip in all_csym[me_index]:
                        if rep in good_set and flip in good_set:
                            for a in range(1, nb_amp + 1):
                                bad_set.add((flip, a))
                            csym_reuse_pairs.append((opt_index[rep], opt_index[flip]))
                    bad_amps_perhel = sorted(bad_set)
                if __debug__:
                    logger.debug('(%s) nb_hel: %s zero amp: %s bad_amps_hel: %s/%s', split_file[-1], len(good_hels),len(bad_amps),len(bad_amps_perhel), len(good_hels)*nb_amp )
                if len(good_hels) == 1:
                    files.cp(matrix_file, matrix_file.replace('orig','optim'))
                    files.cp(matrix_file.replace('.f','.o'), matrix_file.replace('orig','optim').replace('.f','.o'))
                    continue # avoid optimization if only one helicity
                
                gauge = self.cmd.proc_characteristics['gauge']
                for one in self.cmd.proc_characteristics['gauge_of_dirs']:
                    if one.split('=')[0] == os.path.basename(Pdir.rstrip(os.sep)):
                        gauge = one.split('=')[1]
                recycler = hel_recycle.HelicityRecycler(good_hels, bad_amps, bad_amps_perhel, gauge=gauge)
                # C-parity de-duplication: copy each dropped partner's |M|^2 from
                # its representative (both are real fortran helicity indices).
                if csym_reuse_pairs:
                    recycler.template_dict['csym_reuse'] = '\n'.join(
                        '      TS(%d) = TS(%d)' % (flip, rep)
                        for rep, flip in sorted(csym_reuse_pairs)) + '\n'
                # A crossing base's optim holds configs that are dead for
                # whichever member is calling it: dead for the crossing when the
                # base evaluates its own flavors, dead for the base when a
                # dependent's crossing enters. Their |M|^2 is zero and costs the
                # sum nothing, but their individual diagrams and JAMPs are not
                # zero, so letting them into AMP2 (multi-channel) and JAMP2
                # (colour flow) reweights channel and colour selection -- the
                # g g > q q~ defect. A dead config is not always an exact zero:
                # where diagrams cancel (p p > w+ j) it is left at the rounding
                # of that cancellation, so AMP2 takes only the configs above
                # the good-hel cut of the point, the test the filter itself is
                # trained on, and each caller accumulates over its own good set
                # as the uncrossed output does (HelicityRecycler.amp2_blocks).
                # Keyed on the matrix element being shared rather than on the
                # union having grown: a within-group router's rows already come
                # with the base's own survey.
                recycler.shared_rows = shared_me
                # In case of bugs you can play around with these:
                recycler.hel_filt = self.run_card['hel_filtering']
                recycler.amp_splt = self.run_card['hel_splitamp']
                recycler.amp_filt = self.run_card['hel_zeroamp']
                # The unrolled call sequence is the whole file at high
                # multiplicity; write it out in slices of this many statements
                # (0 keeps it inline) so that gfortran is not handed one
                # multi-million-line basic block.
                recycler.amp_chunk_size = self.run_card['amp_chunk_size']

                recycler.set_input(matrix_file)
                recycler.set_output(out_file)
                recycler.set_template(templ_file)              
                recycler.generate_output_file()
                del recycler

            # with misc.chdir():
            #     pass

            #files.ln(pjoin(Pdir, 'madevent_forhel'), Pdir, name='madevent') ##to be removed

        return {}, P_zero_result

    
    def launch(self, to_submit=True, clean=True):
        """ """

        if not hasattr(self, 'subproc'):
            self.subproc = [l.strip() for l in open(pjoin(self.me_dir,'SubProcesses', 
                                                                 'subproc.mg'))]
        subproc = self.subproc
        
        P_zero_result = [] # check the number of times where they are no phase-space
        
        nb_tot_proc = len(subproc)
        job_list = {}        
        for nb_proc,subdir in enumerate(subproc):
            self.cmd.update_status('Compiling for process %s/%s. <br> (previous processes already running)' % \
                               (nb_proc+1,nb_tot_proc), level=None)

            subdir = subdir.strip()
            Pdir = pjoin(self.me_dir, 'SubProcesses',subdir)
            logger.info('    %s ' % subdir)
            
            # clean previous run
            if clean:
                for match in misc.glob('*ajob*', Pdir):
                    if os.path.basename(match)[:4] in ['ajob', 'wait', 'run.', 'done']:
                        os.remove(match)
                for match in misc.glob('G*', Pdir):
                    if os.path.exists(pjoin(match,'results.dat')):
                        os.remove(pjoin(match, 'results.dat')) 
                    if os.path.exists(pjoin(match, 'ftn25')):
                        os.remove(pjoin(match, 'ftn25')) 
                        
            #compile gensym
            self.cmd.compile(['gensym'], cwd=Pdir)
            if not os.path.exists(pjoin(Pdir, 'gensym')):
                raise Exception('Error make gensym not successful')  
            
            # Launch gensym
            p = misc.Popen(['./gensym'], stdout=subprocess.PIPE, 
                                 stderr=subprocess.STDOUT, cwd=Pdir)
            #sym_input = "%(points)d %(iterations)d %(accuracy)f \n" % self.opts
            (stdout, _) = p.communicate(''.encode())
            stdout = stdout.decode('ascii',errors='ignore')
            if os.path.exists(pjoin(self.me_dir,'error')):
                files.mv(pjoin(self.me_dir,'error'), pjoin(Pdir,'ajob.no_ps.log'))
                P_zero_result.append(subdir)
                continue            
            
            jobs = stdout.split()
            job_list[Pdir] = jobs
            try:
                # check that all inputs are valid
                [float(s) for s in jobs]
            except Exception:
                logger.debug("unformatted string found in gensym. Please check:\n %s" % stdout)
                done=False
                job_list[Pdir] = []
                lines = stdout.split('\n')
                for l in lines:
                    try:
                        [float(s) for s in l.split()]
                    except:
                        continue
                    else:
                        if done:
                            raise Exception('Parsing error in gensym: %s' % stdout) 
                        job_list[Pdir] = l.split()        
                        done = True
                if not done:
                    raise Exception('Parsing error in gensym: %s' % stdout)
                     
            self.cmd.compile(['madevent'], cwd=Pdir)
            if to_submit:
                self.submit_to_cluster(job_list)
                job_list = {}
                
        return job_list, P_zero_result
            
    def resubmit(self, min_precision=1.0, resubmit_zero=False):
        """collect the result of the current run and relaunch each channel
        not completed or optionally a completed one with a precision worse than 
        a threshold (and/or the zero result channel)"""
        
        job_list, P_zero_result = self.launch(to_submit=False, clean=False)
        
        for P , jobs in dict(job_list).items():
            misc.sprint(jobs)
            to_resub = []
            for job in jobs:
                if os.path.exists(pjoin(P, 'G%s' % job)) and os.path.exists(pjoin(P, 'G%s' % job, 'results.dat')):
                    one_result = sum_html.OneResult(job)
                    try:
                        one_result.read_results(pjoin(P, 'G%s' % job, 'results.dat'))
                    except:
                        to_resub.append(job)
                    if one_result.xsec == 0:
                        if resubmit_zero:
                            to_resub.append(job)
                    elif max(one_result.xerru, one_result.xerrc)/one_result.xsec > min_precision:
                        to_resub.append(job)
                else:
                    to_resub.append(job)   
            if to_resub:
                for G in to_resub:
                    try:
                        shutil.rmtree(pjoin(P, 'G%s' % G))
                    except Exception as error:
                        misc.sprint(error)
                        pass
            misc.sprint(to_resub) 
            self.submit_to_cluster({P: to_resub})
                    
                    
                    
                    
                
                
                
        
        
           
            
    def submit_to_cluster(self, job_list):
        """ """

        if self.run_card['job_strategy'] > 0:
            if len(job_list) >1:
                for path, dirs in job_list.items():
                    self.submit_to_cluster({path:dirs})
                return
            path, value = list(job_list.items())[0]
            nexternal = self.cmd.proc_characteristics['nexternal']
            current = open(pjoin(path, "nexternal.inc")).read()
            ext = re.search(r"PARAMETER \(NEXTERNAL=(\d+)\)", current).group(1)
            
            if self.run_card['job_strategy'] == 2:
                self.splitted_grid = 2
                if nexternal == int(ext):
                    to_split = 2
                else:
                    to_split = 0
                if hasattr(self, 'splitted_Pdir'):
                    self.splitted_Pdir[path] = to_split
                else:
                    self.splitted_Pdir = {path: to_split}
                    self.splitted_for_dir = lambda x,y : self.splitted_Pdir[x]
            elif self.run_card['job_strategy'] == 1:
                if nexternal == int(ext):
                    combine = 1
                else:
                    combine = self.combining_job
                if hasattr(self, 'splitted_Pdir'):
                    self.splitted_Pdir[path] = combine
                else:
                    self.splitted_Pdir = {path: combine}
                    self.combining_job_for_Pdir = lambda x : self.splitted_Pdir[x]

        if not self.splitted_grid:
            return self.submit_to_cluster_no_splitting(job_list)
        elif self.cmd.cluster_mode == 0:
            return self.submit_to_cluster_no_splitting(job_list)
        elif self.cmd.cluster_mode == 2 and self.cmd.options['nb_core'] == 1:
            return self.submit_to_cluster_no_splitting(job_list)
        else:
            return self.submit_to_cluster_splitted(job_list)
        
    
    def submit_to_cluster_no_splitting(self, job_list):
        """submit the survey without the parallelization.
           This is the old mode which is still useful in single core"""
     
        # write the template file for the parameter file   
        self.write_parameter(parralelization=False, Pdirs=list(job_list.keys()))
        
        
        # launch the job with the appropriate grouping
        for Pdir, jobs in job_list.items():   
            jobs = list(jobs)
            i=0
            while jobs:
                i+=1
                to_submit = ['0'] # the first entry is actually the offset
                for _ in range(self.combining_job_for_Pdir(Pdir)):
                    if jobs:
                        to_submit.append(jobs.pop(0))
                        
                self.cmd.launch_job(pjoin(self.me_dir, 'SubProcesses', 'survey.sh'),
                                    argument=to_submit,
                                    cwd=pjoin(self.me_dir,'SubProcesses' , Pdir))

                        
    def create_resubmit_one_iter(self, Pdir, G, submit_ps, nb_job, step=0):
        """prepare the input_file for submitting the channel"""

        
        if 'SubProcesses' not in Pdir:
            Pdir = pjoin(self.me_dir, 'SubProcesses', Pdir)

        #keep track of how many job are sended
        self.splitted_Pdir[(Pdir, G)] = int(nb_job)


        # 1. write the new input_app.txt 
        run_card = self.cmd.run_card        
        options = {'event' : submit_ps,
                   'maxiter': 1,
                   'miniter': 1,
                   'accuracy': self.cmd.opts['accuracy'],
                   'suppress_amplitude': 0 if self.disable_multichannel else 1,
                   'helicity': run_card['nhel_survey'] if 'nhel_survey' in run_card \
                            else run_card['nhel'],
                   'gridmode': -2,
                   'channel' : G
                  } 
        
        Gdir = pjoin(Pdir, 'G%s' % G)
        self.write_parameter_file(pjoin(Gdir, 'input_app.txt'), options)   
        
        # 2. check that the grid the jobs start from exists: refine_splitted.sh
        #    copies G/ftn26 into each job's ftn25. A split survey puts it there
        #    when it combines its last iteration, an unsplit one
        #    (survey_splitting = 1) leaves the one madevent wrote.
        assert os.path.exists(pjoin(Gdir, "ftn26"))
        
        
        # 3. Submit the new jobs
        #call back function
        packet = cluster.Packet((Pdir, G, step+1), 
                                self.combine_iteration,
                                (Pdir, G, step+1))
        
        if step ==0:
            self.lastoffset[(Pdir, G)] = 0 
        
        # resubmit the new jobs            
        for i in range(int(nb_job)):
            name = "G%s_%s" % (G,i+1)
            self.lastoffset[(Pdir, G)] += 1
            offset = self.lastoffset[(Pdir, G)]            
            self.cmd.launch_job(pjoin(self.me_dir, 'SubProcesses', 'refine_splitted.sh'),
                                argument=[name, 'G%s'%G, offset],
                                cwd= Pdir,
                                packet_member=packet)


    def submit_to_cluster_splitted(self, job_list):
        """ submit the version of the survey with split grid creation
        """ 
        
        #if self.splitted_grid <= 1:
        #    return self.submit_to_cluster_no_splitting(job_list)

        for Pdir, jobs in job_list.items():
            if not jobs:
                continue
            if self.splitted_for_dir(Pdir, jobs[0]) <= 1:
                return self.submit_to_cluster_no_splitting({Pdir:jobs})

            self.write_parameter(parralelization=True, Pdirs=[Pdir])
            # launch the job with the appropriate grouping

            for job in jobs:
                packet = cluster.Packet((Pdir, job, 1), self.combine_iteration, (Pdir, job, 1))
                for i in range(self.splitted_for_dir(Pdir, job)):    
                    self.cmd.launch_job(pjoin(self.me_dir, 'SubProcesses', 'survey.sh'),
                                    argument=[i+1, job],
                                    cwd=pjoin(self.me_dir,'SubProcesses' , Pdir),
                                    packet_member=packet)

    def combine_iteration(self, Pdir, G, step):

        grid_calculator, cross, error = self.combine_grid(Pdir, G, step)
        
        # Compute the number of events used for this run.                      
        nb_events = grid_calculator.target_evt

        Gdirs = [] #build the list of directory
        for i in range(self.splitted_for_dir(Pdir, G)):
            path = pjoin(Pdir, "G%s_%s" % (G, i+1))
            Gdirs.append(path)
        
        # 4. make the submission of the next iteration
        #   Three cases - less than 3 iteration -> continue
        #               - more than 3 and less than 5 -> check error
        #               - more than 5 -> prepare info for refine
        need_submit = False
        if step < self.min_iterations and cross != 0:
            if step == 1:
                need_submit = True
            else:
                across = self.abscross[(Pdir,G)]/(self.sigma[(Pdir,G)]+1e-99)
                tot_across = self.get_current_axsec()
                if across / tot_across < 1e-6:
                    need_submit = False
                elif error <  self.cmd.opts['accuracy'] / 100:
                    need_submit = False
                else:
                    need_submit = True
                    
        elif step >= self.cmd.opts['iterations']:
            need_submit = False
        elif self.cmd.opts['accuracy'] < 0:
            #check for luminosity
            raise Exception("Not Implemented")
        elif self.abscross[(Pdir,G)] == 0:
            need_submit = False 
        else:   
            across = self.abscross[(Pdir,G)]/(self.sigma[(Pdir,G)]+1e-99)
            tot_across = self.get_current_axsec()
            if across == 0:
                need_submit = False
            elif across / tot_across < 1e-5:
                need_submit = False
            elif error >  self.cmd.opts['accuracy']:
                need_submit = True
            else:
                need_submit = False
        
        
        if cross:
            grid_calculator.write_grid_for_submission(Pdir,G,
                        self.splitted_for_dir(Pdir, G),
                        nb_events,mode=self.mode,
                        conservative_factor=5.0)
        
        xsec_format = '.%ig'%(max(3,int(math.log10(1.0/float(error)))+2) 
                              if float(cross)!=0.0 and float(error)!=0.0 else 8)        
        if need_submit:
            message = "%%s/G%%s is at %%%s +- %%.3g pb. Now submitting iteration #%s."%(xsec_format, step+1)
            logger.info(message%\
                        (os.path.basename(Pdir), G, float(cross), 
                                                     float(error)*float(cross)))
            self.resubmit_survey(Pdir,G, Gdirs, step)
        elif cross:
            logger.info("Survey finished for %s/G%s at %s"%(
                    os.path.basename(Pdir),G,('%%%s +- %%.3g pb'%xsec_format))%
                                      (float(cross), float(error)*float(cross)))
            # prepare information for refine
            newGpath = pjoin(self.me_dir,'SubProcesses' , Pdir, 'G%s' % G)
            if not os.path.exists(newGpath):
                os.mkdir(newGpath)
                
            # copy the new grid:
            files.cp(pjoin(Gdirs[0], 'ftn25'), 
                         pjoin(self.me_dir,'SubProcesses' , Pdir, 'G%s' % G, 'ftn26'))
                        
            # copy the events
            fsock = open(pjoin(newGpath, 'events.lhe'), 'w')
            for Gdir in Gdirs:
                fsock.write(open(pjoin(Gdir, 'events.lhe')).read()) 
            
            # copy one log
            files.cp(pjoin(Gdirs[0], 'log.txt'), 
                         pjoin(self.me_dir,'SubProcesses' , Pdir, 'G%s' % G))
            
                               
            # create the appropriate results.dat
            self.write_results(grid_calculator, cross, error, Pdir, G, step)
        else:
            logger.info("Survey finished for %s/G%s [0 cross]", os.path.basename(Pdir),G)
            
            Gdir = pjoin(self.me_dir,'SubProcesses' , Pdir, 'G%s' % G)
            if not os.path.exists(Gdir):
                os.mkdir(Gdir)
            # copy one log
            files.cp(pjoin(Gdirs[0], 'log.txt'), Gdir)
            # create the appropriate results.dat
            self.write_results(grid_calculator, cross, error, Pdir, G, step)
            
        return 0

    def combine_grid(self, Pdir, G, step, exclude_sub_jobs=[]):
        """ exclude_sub_jobs is to remove some of the subjobs if a numerical
            issue is detected in one of them. Warning is issue when this occurs.
        """
        
        # 1. create an object to combine the grid information and fill it
        grid_calculator = combine_grid.grid_information(self.run_card['nhel'])
        
        for i in range(self.splitted_for_dir(Pdir, G)):
            if i in exclude_sub_jobs:
                    continue
            path = pjoin(Pdir, "G%s_%s" % (G, i+1)) 
            fsock  = misc.mult_try_open(pjoin(path, 'results.dat'))
            one_result = grid_calculator.add_results_information(fsock)
            fsock.close()
            if one_result.axsec == 0:
                grid_calculator.onefail = True
                continue # grid_information might not exists
            fsock  = misc.mult_try_open(pjoin(path, 'grid_information'))
            grid_calculator.add_one_grid_information(fsock)
            fsock.close()
            os.remove(pjoin(path, 'results.dat'))
            #os.remove(pjoin(path, 'grid_information'))
            
            
             
        #2. combine the information about the total crossection / error
        # start by keep the interaction in memory
        cross, across, sigma = grid_calculator.get_cross_section()

        #3. Try to avoid one single PS point which ruins the integration
        #   Should be related to loop evaluation instability.
        maxwgt = grid_calculator.get_max_wgt(0.01)
        if maxwgt:
            nunwgt = grid_calculator.get_nunwgt(maxwgt)
        # Make sure not to apply the security below during the first step of the
        # survey. Also, disregard channels with a contribution relative to the 
        # total cross-section smaller than 1e-8 since in this case it is unlikely
        # that this channel will need more than 1 event anyway.
        apply_instability_security = False
        rel_contrib                = 0.0
        if (self.__class__ != gensym or step > 1):            
            Pdir_across = 0.0
            Gdir_across = 0.0
            for (mPdir,mG) in self.abscross.keys():
                if mPdir == Pdir:
                    Pdir_across += (self.abscross[(mPdir,mG)]/
                                                   (self.sigma[(mPdir,mG)]+1e-99))
                    if mG == G:
                        Gdir_across += (self.abscross[(mPdir,mG)]/
                                                   (self.sigma[(mPdir,mG)]+1e-99)) 
            rel_contrib = abs(Gdir_across/(Pdir_across+1e-99))
            if rel_contrib > (1.0e-8) and \
                                nunwgt < 2 and len(grid_calculator.results) > 1:
                apply_instability_security = True

        if apply_instability_security:
            # check the ratio between the different submit
            th_maxwgt = [(r.th_maxwgt,i) for i,r in enumerate(grid_calculator.results)]
            th_maxwgt.sort()
            ratio = th_maxwgt[-1][0]/th_maxwgt[-2][0]
            if ratio > 1e4:
                logger.warning(
""""One Event with large weight have been found (ratio = %.3g) in channel G%s (with rel.contrib=%.3g).
This is likely due to numerical instabilities. The associated job is discarded to recover.
For offline investigation, the problematic discarded events are stored in:
%s"""%(ratio,G,rel_contrib,pjoin(Pdir,'DiscardedUnstableEvents')))
                exclude_sub_jobs = list(exclude_sub_jobs)
                exclude_sub_jobs.append(th_maxwgt[-1][1])
                grid_calculator.results.run_statistics['skipped_subchannel'] += 1
                
                # Add some monitoring of the problematic events
                gPath = pjoin(Pdir, "G%s_%s" % (G, th_maxwgt[-1][1]+1)) 
                if os.path.isfile(pjoin(gPath,'events.lhe')):
                    lhe_file = lhe_parser.EventFile(pjoin(gPath,'events.lhe'))
                    discardedPath = pjoin(Pdir,'DiscardedUnstableEvents')
                    if not os.path.exists(discardedPath):
                        os.mkdir(discardedPath)    
                    if os.path.isdir(discardedPath):
                        # Keep only the event with a maximum weight, as it surely
                        # is the problematic one.
                        evtRecord = open(pjoin(discardedPath,'discarded_G%s.dat'%G),'a')
                        lhe_file.seek(0) #rewind the file
                        try:
                            evtRecord.write('\n'+str(max(lhe_file,key=lambda evt:abs(evt.wgt))))
                        except Exception:
                            #something wrong write the full file.
                            lhe_file.close()
                            evtRecord.write(pjoin(gPath,'events.lhe').read())
                        evtRecord.close()
                
                return self.combine_grid(Pdir, G, step, exclude_sub_jobs)

        
        if across !=0:
            if sigma != 0:
                self.cross[(Pdir,G)] += cross**3/sigma**2
                self.abscross[(Pdir,G)] += across * cross**2/sigma**2
                self.sigma[(Pdir,G)] += cross**2/ sigma**2
                self.chi2[(Pdir,G)] += cross**4/sigma**2
                # and use those iteration to get the current estimator
                cross = self.cross[(Pdir,G)]/self.sigma[(Pdir,G)]
                if step > 1:
                    error = math.sqrt(abs((self.chi2[(Pdir,G)]/cross**2 - \
                                 self.sigma[(Pdir,G)])/(step-1))/self.sigma[(Pdir,G)])
                else:
                    error = sigma/cross
            else:
                self.cross[(Pdir,G)] = cross
                self.abscross[(Pdir,G)] = across
                self.sigma[(Pdir,G)] = 0
                self.chi2[(Pdir,G)] = 0
                cross = self.cross[(Pdir,G)]
                error = 0
                
        else:
            error = 0
 
        grid_calculator.results.compute_values(update_statistics=True)
        if (str(os.path.basename(Pdir)), G) in self.run_statistics:
            self.run_statistics[(str(os.path.basename(Pdir)), G)]\
                   .aggregate_statistics(grid_calculator.results.run_statistics)
        else:
            self.run_statistics[(str(os.path.basename(Pdir)), G)] = \
                                          grid_calculator.results.run_statistics
    
        self.warnings_from_statistics(G, grid_calculator.results.run_statistics) 
        stats_msg = grid_calculator.results.run_statistics.nice_output(
                                     '/'.join([os.path.basename(Pdir),'G%s'%G]))

        if stats_msg:
            logger.log(5, stats_msg)

        # Clean up grid_information to avoid border effects in case of a crash
        for i in range(self.splitted_for_dir(Pdir, G)):
            path = pjoin(Pdir, "G%s_%s" % (G, i+1))
            try: 
                os.remove(pjoin(path, 'grid_information'))
            except OSError as oneerror:
                if oneerror.errno != 2:
                    raise
        return grid_calculator, cross, error

    def warnings_from_statistics(self,G,stats):
        """Possible warn user for worrying MadLoop stats for this channel."""

        if stats['n_madloop_calls']==0:
            return

        EPS_fraction = float(stats['exceptional_points'])/stats['n_madloop_calls']
        
        msg =  "Channel %s has encountered a fraction of %.3g\n"+ \
         "of numerically unstable loop matrix element computations\n"+\
         "(which could not be rescued using quadruple precision).\n"+\
         "The results might not be trusted."

        if 0.01 > EPS_fraction > 0.001:
             logger.warning(msg%(G,EPS_fraction))
        elif EPS_fraction > 0.01:
             logger.critical((msg%(G,EPS_fraction)).replace('might', 'can'))
             raise Exception((msg%(G,EPS_fraction)).replace('might', 'can'))
    
    def get_current_axsec(self):
        
        across = 0
        for (Pdir,G) in self.abscross:
            across += self.abscross[(Pdir,G)]/(self.sigma[(Pdir,G)]+1e-99)
        return across
    
    def write_results(self, grid_calculator, cross, error, Pdir, G, step):
        
        #compute the value
        if cross == 0:
            abscross,nw, luminosity = 0, 0, 0
            wgt, maxit,nunwgt, wgt, nevents = 0,0,0,0,0
            maxwgt = 0
            error = 0
        else:
            grid_calculator.results.compute_values()
            abscross = self.abscross[(Pdir,G)]/self.sigma[(Pdir,G)]
            nw = grid_calculator.results.nw
            wgt = grid_calculator.results.wgt
            maxit = step
            wgt = 0
            nevents = grid_calculator.results.nevents
            maxwgt = grid_calculator.get_max_wgt()
            nunwgt = grid_calculator.get_nunwgt()
            luminosity = nunwgt/cross
            
        #format the results.dat
        fstr = channel_result_formatter(Pdir, G)
        line = '%s %s %s %i %i %i %i %s %s %s %s 0.0 0\n' % \
            (fstr(cross), fstr(error*cross), fstr(error*cross), 
             nevents, nw, maxit,nunwgt,
             fstr(luminosity), fstr(wgt), fstr(abscross), fstr(maxwgt))
                    
        fsock = open(pjoin(self.me_dir,'SubProcesses' , Pdir, 'G%s' % G,
                       'results.dat'),'w') 
        fsock.writelines(line)
        fsock.close()
     
    def resubmit_survey(self, Pdir, G, Gdirs, step):
        """submit the next iteration of the survey"""

        # 1. write the new input_app.txt to double the number of points
        run_card = self.cmd.run_card        
        options = {'event' : 2**(step) * self.cmd.opts['points'] / self.splitted_grid,
               'maxiter': 1,
               'miniter': 1,
               'accuracy': self.cmd.opts['accuracy'],
               'suppress_amplitude': 0 if self.disable_multichannel else 1,
               'helicity': run_card['nhel_survey'] if 'nhel_survey' in run_card \
                            else run_card['nhel'],
               'gridmode': -2,
               'channel' : ''
               } 
        
        if int(options['helicity']) == 1:
            options['event'] = options['event'] * 2**(self.cmd.proc_characteristics['nexternal']//3)
            
        for Gdir in Gdirs:
            self.write_parameter_file(pjoin(Gdir, 'input_app.txt'), options)   
            
        
        #2. resubmit the new jobs
        packet = cluster.Packet((Pdir, G, step+1), self.combine_iteration, \
                                (Pdir, G, step+1))            
        nb_step = len(Gdirs) * (step+1)
        for i,subdir in enumerate(Gdirs):
            subdir = subdir.rsplit('_',1)[1]
            subdir = int(subdir)
            offset = nb_step+i+1
            offset=str(offset)
            tag = "%s.%s" % (subdir, offset)
            
            self.cmd.launch_job(pjoin(self.me_dir, 'SubProcesses', 'survey.sh'),
                                argument=[tag, G],
                                cwd=pjoin(self.me_dir,'SubProcesses' , Pdir),
                                packet_member=packet)
    



    def write_parameter_file(self, path, options):
        """ """
        
        template ="""         %(event)s         %(maxiter)s           %(miniter)s      !Number of events and max and min iterations
  %(accuracy)s    !Accuracy
  %(gridmode)s       !Grid Adjustment 0=none, 2=adjust
  %(suppress_amplitude)s       !Suppress Amplitude 1=yes
  %(helicity)s        !Helicity Sum/event 0=exact
  %(channel)s      """        
        options['event'] = int(options['event'])
        open(path, 'w').write(template % options)

    
    
    def write_parameter(self, parralelization, Pdirs=None):
        """Write the parameter of the survey run"""

        run_card = self.cmd.run_card
        
        options = {'event' : self.cmd.opts['points'],
                   'maxiter': self.cmd.opts['iterations'],
                   'miniter': self.min_iterations,
                   'accuracy': self.cmd.opts['accuracy'],
                   'suppress_amplitude': 0 if self.disable_multichannel else 1,
                   'helicity': run_card['nhel_survey'] if 'nhel_survey' in run_card \
                                else run_card['nhel'],
                   'gridmode': 2,
                   'channel': ''
                   }
        
        if int(options['helicity'])== 1:
            options['event'] = options['event'] * 2**(self.cmd.proc_characteristics['nexternal']//3)
        
        if parralelization:
            options['gridmode'] = -2
            options['maxiter'] = 1 #this is automatic in dsample anyway
            options['miniter'] = 1 #this is automatic in dsample anyway
            options['event'] /= self.splitted_grid
        
        if not Pdirs:
            Pdirs = self.subproc
               
        for Pdir in Pdirs:
            path =pjoin(Pdir, 'input_app.txt') 
            self.write_parameter_file(path, options)

        
        
class gen_ximprove(object):  
    
    
    # some hardcoded value which impact the generation
    gen_events_security = 1.2 # multiply the number of requested event by this number for security
    combining_job = 0         # allow to run multiple channel in sequence
    max_request_event = 1000          # split jobs if a channel if it needs more than that 
    max_event_in_iter = 5000
    min_event_in_iter = 1000
    max_splitting = 130       # maximum duplication of a given channel 
    min_iter = 3    
    max_iter = 9
    keep_grid_for_refine = False        # only apply if needed to split the job

    #convenient shortcut for the formatting of variable
    @ staticmethod
    def format_variable(*args):
        return bannermod.ConfigFile.format_variable(*args)


    def __new__(cls, cmd, opt):
        """Choose in which type of refine we want to be"""

        if hasattr(cls, 'force_class'):
            if cls.force_class == 'gridpack':
                return super(gen_ximprove, cls).__new__(gen_ximprove_gridpack)
            elif cls.force_class == 'loop_induced':
                return super(gen_ximprove, cls).__new__(gen_ximprove_share)
        
        if cmd.proc_characteristics['loop_induced']:
            return super(gen_ximprove, cls).__new__(gen_ximprove_share)
        elif gen_ximprove.format_variable(cmd.run_card['gridpack'], bool):
            return super(gen_ximprove, cls).__new__(gen_ximprove_gridpack)
        elif cmd.run_card["job_strategy"] == 2:
            return super(gen_ximprove, cls).__new__(gen_ximprove_share)
        else:
            return super(gen_ximprove, cls).__new__(gen_ximprove_v4)
            
            
    def __init__(self, cmd, opt=None):
        
        try:
            super(gen_ximprove, self).__init__(cmd, opt)
        except TypeError:
            pass
        
        self.run_statistics = {}
        self.cmd = cmd
        self.run_card = cmd.run_card
        run_card = self.run_card
        self.me_dir = cmd.me_dir
        
        #extract from the run_card the information that we need.
        self.gridpack = run_card['gridpack']
        self.nhel = run_card['nhel']
        if "nhel_refine" in run_card:
            self.nhel = run_card["nhel_refine"]
        self.disable_multichannel = run_card.get('disable_multichannel')
        
        if self.run_card['refine_evt_by_job'] != -1:
            self.max_request_event = run_card['refine_evt_by_job']
            
                
        # Default option for the run
        self.gen_events = True
        self.parralel = False
        # parameter which was input for the normal gen_ximprove run
        self.err_goal = 0.01
        self.max_np = 9
        self.split_channels = False
        # parameter for the gridpack run
        self.nreq = 2000
        self.iseed = 4321
        self.maxevts = 2500 
        
        # placeholder for information
        self.results = 0 #updated in launch/update_html

        if isinstance(opt, dict):
            self.configure(opt)
        elif isinstance(opt, bannermod.GridpackCard):
            self.configure_gridpack(opt)
            
    def __call__(self):
        return self.launch()
        
    def launch(self):
        """running """  
        
        #start the run
        self.handle_seed()
        self.results = sum_html.collect_result(self.cmd,
                                main_dir=pjoin(self.cmd.me_dir,'SubProcesses'),
                                apply_symmetry=not self.disable_multichannel)  #main_dir is for gridpack readonly mode
        if self.gen_events:
            # We run to provide a given number of events
            self.get_job_for_event()
        else:
            # We run to achieve a given precision
            self.get_job_for_precision()


    def configure(self, opt):
        """Defines some parameter of the run"""
        
        for key, value in opt.items():
            if key in self.__dict__:
                targettype = type(getattr(self, key))
                setattr(self, key, self.format_variable(value, targettype, key))
            else:
                raise Exception('%s not define' % key)
                        
            
        # special treatment always do outside the loop to avoid side effect
        if 'err_goal' in opt:
            if self.err_goal < 1:
                logger.info("running for accuracy %s%%" % (self.err_goal*100))
                self.gen_events = False
            elif self.err_goal >= 1:
                logger.info("Generating %s unweighted events." % self.err_goal)
                self.gen_events = True
                self.err_goal = self.err_goal * self.gen_events_security # security
                self.err_goal_security = self.gen_events_security
                
    def handle_seed(self):
        """not needed but for gridpack --which is not handle here for the moment"""
        return
                    
    
    def find_job_for_event(self):
        """return the list of channel that need to be improved"""
    
        assert self.err_goal >=1
        self.err_goal = int(self.err_goal)
        
        goal_lum = self.err_goal/(self.results.axsec+1e-99)    #pb^-1 
        logger.info('Effective Luminosity %s pb^-1', goal_lum)
        
        all_channels = sum([list(P) for P in self.results],[])
        all_channels.sort(key= lambda x:x.get('luminosity'), reverse=True) 
                          
        to_refine = []
        for C in all_channels:
            if C.get('axsec') == 0:
                continue
            if goal_lum/(C.get('luminosity')+1e-99) >= 1 + (self.gen_events_security-1)/2:
                logger.debug("channel %s need to improve by %.2f (xsec=%s pb, iter=%s)", C.name, goal_lum/(C.get('luminosity')+1e-99), C.get('xsec'), int(C.get('maxit')))
                to_refine.append(C)
            elif C.get('xerr') > max(C.get('axsec'),
              (1/(100*math.sqrt(self.err_goal)))*all_channels[-1].get('axsec')):
                to_refine.append(C)
         
        logger.info('need to improve %s channels' % len(to_refine))        
        return goal_lum, to_refine

    def update_html(self):
        """update the html from this object since it contains all the information"""
        

        run = self.cmd.results.current['run_name']
        # A read-only gridpack (concurrent generation) cannot write into me_dir;
        # the HTML / results.dat output here is only interactive bookkeeping, so
        # skip those writes when readonly (the post-refinement results already
        # live in the worker's cwd and are read from there as usual).
        readonly = getattr(self.cmd, 'readonly', False)
        if not readonly and not os.path.exists(pjoin(self.cmd.me_dir, 'HTML', run)):
            os.mkdir(pjoin(self.cmd.me_dir, 'HTML', run))

        unit = self.cmd.results.unit
        P_text = ""
        if self.results:
            Presults = self.results
        else:
            self.results = sum_html.collect_result(self.cmd, None,
                                                   apply_symmetry=not self.disable_multichannel)
            Presults = self.results

        for P_comb in Presults:
            P_text += P_comb.get_html(run, unit, self.cmd.me_dir)

        if not readonly:
            Presults.write_results_dat(pjoin(self.cmd.me_dir,'SubProcesses', 'results.dat'))

            fsock = open(pjoin(self.cmd.me_dir, 'HTML', run, 'results.html'),'w')
            fsock.write(sum_html.results_header)
            fsock.write('%s <dl>' % Presults.get_html(run, unit, self.cmd.me_dir))
            fsock.write('%s </dl></body>' % P_text)

        self.cmd.results.add_detail('cross', Presults.xsec)
        self.cmd.results.add_detail('error', Presults.xerru)

        return Presults.xsec, Presults.xerru

    
class gen_ximprove_v4(gen_ximprove):
    
    # some hardcoded value which impact the generation
    gen_events_security = 1.2 # multiply the number of requested event by this number for security
    combining_job = 0         # allow to run multiple channel in sequence
    max_request_event = 1000          # split jobs if a channel if it needs more than that 
    max_event_in_iter = 5000
    min_event_in_iter = 1000
    max_splitting = 130       # maximum duplication of a given channel 
    min_iter = 3    
    max_iter = 9
    keep_grid_for_refine = False        # only apply if needed to split the job



    def __init__(self, cmd, opt=None):     
              
        super(gen_ximprove_v4, self).__init__(cmd, opt)
        
        if cmd.opts['accuracy'] < cmd._survey_options['accuracy'][1]:
            self.increase_precision(cmd._survey_options['accuracy'][1]/cmd.opts['accuracy'])

    def reset_multijob(self):
        # In a read-only gridpack the jobs run from the worker's cwd (see the
        # write_dir='.' handling in gen_ximprove_gridpack.get_job_for_event), so
        # the multijob.dat files live under cwd, not the read-only me_dir.
        base = '.' if getattr(self, 'readonly', False) else pjoin(self.me_dir, 'SubProcesses')
        for path in misc.glob(pjoin('*', '*','multijob.dat'), base):
            open(path,'w').write('0\n')

    def write_multijob(self, Channel, nb_split):
        """ """
        base = '.' if getattr(self, 'readonly', False) else pjoin(self.me_dir, 'SubProcesses')
        path = pjoin(base, Channel.get('name'), 'multijob.dat')
        if nb_split <=1:
            try:
                os.remove(path)
            except OSError:
                pass
            return
        # under readonly, prepare_local_dir only created the local P dirs (with
        # symfact.dat); make the G subdir before writing into it.
        if getattr(self, 'readonly', False):
            gdir = os.path.dirname(path)
            if not os.path.exists(gdir):
                os.makedirs(gdir)
        f = open(path, 'w')
        f.write('%i\n' % nb_split)
        f.close()
    
    def increase_precision(self, rate=3):
        #misc.sprint(rate)
        if rate < 3:
            self.max_event_in_iter = 20000
            self.min_events = 7500
            self.gen_events_security = 1.3
        else:
            rate = rate -2
            self.max_event_in_iter = int((rate+1) * 10000)
            self.min_events = int(rate+2) * 2500
            self.gen_events_security = 1 + 0.1 * (rate+2) 
                        
        if int(self.nhel) == 1:
            self.min_event_in_iter *= 2**(self.cmd.proc_characteristics['nexternal']//3)
            self.max_event_in_iter *= 2**(self.cmd.proc_characteristics['nexternal']//2)

        
            

    def channel_job_info(self, C, goal_lum):
        """refine job parameters of channel C: (info, nb_split, needed_event)"""

        #1. Compute the number of points are needed to reach target
        needed_event = goal_lum*C.get('axsec')
        nb_split = int(max(1,((needed_event-1)// self.max_request_event) +1))
        if not self.split_channels:
            nb_split = 1
        if nb_split > self.max_splitting:
            nb_split = self.max_splitting
        nb_split=max(1, nb_split)

        #2. estimate how many points we need in each iteration
        if C.get('nunwgt') > 0:
            nevents =  needed_event / nb_split * (C.get('nevents') / C.get('nunwgt'))
            #split by iter
            nevents = int(nevents / (2**self.min_iter-1))
        else:
            nevents = self.max_event_in_iter

        if nevents < self.min_event_in_iter:
            nb_split = int(nb_split * nevents / self.min_event_in_iter) + 1
            nevents = self.min_event_in_iter
        #
        # forbid too low/too large value
        nevents = max(self.min_event_in_iter, min(self.max_event_in_iter, nevents))
        logger.debug("%s : need %s event. Need %s split job of %s points", C.name, needed_event, nb_split, nevents)

        #create the  info dict  assume no splitting for the default
        info = {'name': self.cmd.results.current['run_name'],
                'script_name': 'unknown',
                'directory': C.name,    # need to be change for split job
                'P_dir': C.parent_name, 
                'Ppath': pjoin(self.cmd.me_dir, 'SubProcesses', C.parent_name), # needed for RO gridpack
                'offset': 1,            # need to be change for split job
                'nevents': nevents,
                'maxiter': self.max_iter,
                'miniter': self.min_iter,
                'precision': -goal_lum/nb_split,
                'nhel': self.run_card['nhel'],
                'channel': C.name.replace('G',''),
                'suppress_amplitude': 0 if self.disable_multichannel else 1,
                'grid_refinment' : 0,    #no refinement of the grid
                'base_directory': '',   #should be change in split job if want to keep the grid
                'packet': None,
                }
        return info, nb_split, needed_event

    alphabet = "abcdefghijklmnopqrstuvwxyz"
    def get_job_for_event(self):
        """generate the script in order to generate a given number of event"""
        # correspond to write_gen in the fortran version
        
        
        goal_lum, to_refine = self.find_job_for_event()

        #reset the potential multijob of previous run
        self.reset_multijob()
        
        jobs = [] # list of the refine if some job are split is list of
                  # dict with the parameter of the run.

        # try to have a smart load on the cluster (not really important actually)
        if self.combining_job >1:
            # add a nice ordering for the jobs
            new_order = []
            if self.combining_job % 2 == 0:
                for i in range(len(to_refine) //2):
                    new_order.append(to_refine[i])
                    new_order.append(to_refine[-i-1])
                if len(to_refine) % 2:
                    new_order.append(to_refine[i+1])
            else:
                for i in range(len(to_refine) //3):
                    new_order.append(to_refine[i])
                    new_order.append(to_refine[-2*i-1])                    
                    new_order.append(to_refine[-2*i-2])
                if len(to_refine) % 3 == 1:
                    new_order.append(to_refine[i+1])                                        
                elif len(to_refine) % 3 == 2:
                    new_order.append(to_refine[i+2])  
            #ensure that the reordering is done nicely
            assert set([id(C) for C in to_refine]) == set([id(C) for C in new_order])
            to_refine = new_order      
            
                                                
        # loop over the channel to refine
        self.goal_lum = goal_lum
        self.ow_channels = {}
        for C in to_refine:
            info, nb_split, needed_event = self.channel_job_info(C, goal_lum)

            # write the multi-job information
            self.write_multijob(C, nb_split)

            info['packet'] = cluster.Packet((C.parent_name, C.name),
                                    combine_runs.CombineRuns,
                                    (pjoin(self.me_dir, 'SubProcesses', C.parent_name)),
                                    {"subproc": C.name, "nb_split":nb_split})
            self.ow_channels[(C.parent_name, C.name)] = self.ow_channel_entry(
                C, info, nb_split, needed_event)
            if self.ow_enabled():
                self.ow_save_grid(pjoin(self.me_dir, 'SubProcesses', C.parent_name), C.name)

            if nb_split == 1:
                jobs.append(info)
            else:
                for i in range(nb_split):
                    new_info = dict(info)
                    new_info['offset'] = i+1
                    new_info['directory'] += self.alphabet[i % 26] + str((i+1)//26)
                    if self.keep_grid_for_refine:
                        new_info['base_directory'] = info['directory']
                    jobs.append(new_info)
            
        self.create_ajob(pjoin(self.me_dir, 'SubProcesses', 'refine.sh'), jobs)

    ############################################################################
    # enforce_overweight_limit: per-channel overweight budget, with top-up jobs
    ############################################################################
    ow_max_rounds = 4       # top-up rounds
    ow_max_job_factor = 10  # a round adds at most this many times the channel's points
    ow_max_job_points = 200000 # points (non-zero weights) per single-iteration top-up job
    ow_max_job_events = 100000 # events a top-up job stores (unwgt keeps at most maxevents)
    ow_unit_margin = 1.1    # a top-up job's unit, below the pool's maximum by this factor
    ow_target_margin = 1.1  # a top-up aims at this many times the channel's share
    # a channel needs this many times its share: one left below it has a larger unit
    # than the others, and the event combination would raise the common maximum
    ow_short_margin = 1.03

    def ow_save_grid(self, pdir, G):
        """keep the channel's grid for the top-up jobs: a refine job running in the
        channel directory consumes G/ftn26 (refine.sh removes it)"""
        grid = pjoin(pdir, G, 'ftn26')
        if os.path.exists(grid):
            if not os.path.isdir(pjoin(pdir, G, 'ow_grid')):
                os.mkdir(pjoin(pdir, G, 'ow_grid'))
            shutil.copy(grid, pjoin(pdir, G, 'ow_grid', 'ftn26'))

    def ow_enabled(self):
        return self.run_card['enforce_overweight_limit'] and \
            self.run_card['max_overweight_truncation'] > 0

    def ow_channel_entry(self, C, info, nb_split, needed_event):
        """bookkeeping of a channel for enforce_overweight_limit"""
        base = '.' if getattr(self, 'readonly', False) else pjoin(self.me_dir, 'SubProcesses')
        pdir = pjoin(base, info['P_dir'])
        return {'G': C.name, 'P': info['P_dir'], 'pdir': pdir, 'gdir': pjoin(pdir, C.name),
                'info': info, 'split': nb_split, 'njobs': nb_split,
                'next_offset': nb_split + 1, 'needed': needed_event,
                'axsec0': abs(C.get('axsec'))}

    def ow_collect_channels(self):
        """channels the budget applies to: the refined ones, and the others that
        have events (survey); a top-up job of those is a refine job"""
        channels = dict(self.ow_channels)
        for P in self.results:
            for C in P:
                key = (C.parent_name, C.name)
                if key in channels or C.get('axsec') == 0:
                    continue
                info, nb_split, needed = self.channel_job_info(C, self.goal_lum)
                entry = self.ow_channel_entry(C, info, 1, needed)
                entry['next_offset'] = 1000 # its earlier jobs are not known
                self.ow_save_grid(entry['pdir'], C.name)
                channels[key] = entry
        return dict((k, e) for k, e in channels.items()
                    if os.path.exists(pjoin(e['gdir'], 'events.lhe')))

    def enforce_overweight_limit(self):
        """Enforce max_overweight_truncation on all the events of the channels:
        the maximum weight of a channel is raised until the events heavier than
        it carry at most the budget (mg7's definition: their full weight), in
        overweight_limit_mode
        - 'channel': max_overweight_truncation times the channel's budget of
          max(share, overweight_limit_min_events) events, for each channel;
        - 'process': max_overweight_truncation times the cross-section, shared by
          all the channels (raised where it costs the fewest additional points).
        A channel left with fewer events than its share gets additional refine
        jobs, pooled with its events (one unit per job), until its share is
        reached or overweight_limit_max_rounds (default ow_max_rounds) is
        exhausted. Events are never discarded for their weight: the large weights
        stay in the pool. A topped-up channel keeps its first-pass cross-section
        (ow_keep_first_pass): whether it gets top-up jobs depends on that
        estimate, so pooling the estimates is biased.
        With overweight_limit_max_rounds = 0 no top-up job is run: the budget is
        met by raising the maximum weights only, which is unbiased for every
        observable (the sample does not depend on its own outcome), at the price
        of fewer events than requested in the channels whose maximum rose."""

        trunc = self.run_card['max_overweight_truncation']
        if trunc <= 0:
            logger.warning('enforce_overweight_limit requires max_overweight_truncation > 0: not applied')
            return
        if not hasattr(self, 'ow_channels'):
            return # not an event generation (refine for a precision)
        mode = self.run_card['overweight_limit_mode']
        max_rounds = max(0, int(self.run_card.get('overweight_limit_max_rounds',
                                                  self.ow_max_rounds)))
        channels = list(self.ow_collect_channels().values())
        if not channels:
            return
        # the factor the requested events were multiplied with
        security = getattr(self, 'err_goal_security', self.gen_events_security)
        negative = [e for e in channels if e['axsec0'] <= 0]
        if negative:
            logger.warning('enforce_overweight_limit: %i channel(s) without a positive absolute '
                           'cross-section are left as they are', len(negative))
            channels = [e for e in channels if e['axsec0'] > 0]
            if not channels:
                return
        floor = self.run_card['overweight_limit_min_events']
        if floor < 0:
            floor = sum(abs(e['needed']) for e in channels) / security / len(channels)
        axsec0 = sum(e['axsec0'] for e in channels)
        for e in channels:
            e['new_jobs'] = []

        start = time.time()
        nb_jobs = 0
        active = channels
        for round in range(max_rounds + 1):
            # the channels' events (and those of their new jobs) under the budget;
            # in channel mode, only the channels with new jobs can change
            if mode == 'process':
                active = channels
            for e in active:
                self.ow_gather(e)
            # shares at the current cross-sections (the requested ones are the survey's)
            axsec = sum(abs(e['result'].axsec) for e in channels)
            for e in channels:
                e['share'] = abs(e['needed']) / security * \
                    (abs(e['result'].axsec) / e['axsec0']) / (axsec / axsec0)
                e['n_budget'] = max(e['share'], floor)
            if mode == 'process':
                budget = combine_runs.ProcessBudget(trunc)
                for e in channels:
                    budget.add(e['weights'], e['min_wgt'], self.ow_target_margin * e['share'],
                               e['result'].nevents)
                for e, m in zip(channels, budget.solve()):
                    e['m'] = m
            else:
                for e in active:
                    e['m'] = combine_runs.overweight_max_weight(e['weights'], e['n_budget'],
                                                                trunc, e['min_wgt'])
            for e in active:
                self.ow_apply(e)

            # a channel whose maximum was raised needs a margin above its share: below
            # the others' unit, the event combination would raise the common maximum
            short = [e for e in channels if e['nunwgt'] <
                     (self.ow_short_margin if e['raised'] else 1.) * e['share']]
            if not short or round == max_rounds:
                break
            jobs = []
            for e in short:
                jobs += self.ow_topup_jobs(e, round + 1)
            nb_jobs += len(jobs)
            active = short
            logger.info('enforce_overweight_limit (%s): %i channel(s) below their share of events, '
                        'running %i additional refine job(s) (round %i)', mode, len(short),
                        len(jobs), round + 1)
            self.run_ow_jobs(jobs)

        # the cross-sections are the first-pass ones: the top-up jobs only add events
        shift = sum(self.ow_keep_first_pass(e) for e in channels)
        topped = [e for e in channels if e.get('topped_up')]
        if topped:
            logger.info('enforce_overweight_limit (%s): %i topped-up channel(s) keep their first-pass '
                        'cross-section (pooling the top-up estimates would change the total by %.3g%%)',
                        mode, len(topped), 100 * shift / axsec0 if axsec0 else 0)

        raised = [e for e in channels if e['raised']]
        still = [e for e in channels if e['nunwgt'] < e['share']]
        total = sum(e['sigma'] for e in channels)
        ow = sum(e['ow'] for e in channels)
        logger.info('enforce_overweight_limit (%s): maximum weight raised in %i of %i channels '
                    '(largest raise x%.3g), overweight events carry %.3g%% of the cross-section, '
                    '%i additional refine job(s) [%s]', mode, len(raised), len(channels),
                    max([e['raise'] for e in raised] or [1]),
                    100 * ow / total if total else 0, nb_jobs,
                    misc.format_time(time.time() - start))
        for e in channels:
            shutil.rmtree(pjoin(e['gdir'], 'ow_grid'), ignore_errors=True)
        open(ow_marker_path(self.me_dir, getattr(self, 'readonly', False)), 'w').close()
        if still:
            logger.warning('enforce_overweight_limit: %i channel(s) below their share of '
                           'events %s (%s): fewer events than requested may be generated',
                           len(still),
                           'after %i rounds' % max_rounds if max_rounds else
                           '(overweight_limit_max_rounds = 0: no top-up job)',
                           ', '.join('%s/%s %i/%i' % (e['P'], e['G'], e['nunwgt'], e['share'])
                                     for e in still[:5]))

    def ow_topup_jobs(self, e, round):
        """refine jobs adding points to channel e, for about
        ow_target_margin*share events at its current maximum weight.
        With the channel's grid, a top-up job is a single iteration of a given
        number of points on it, whose events are unweighted at most at a unit
        finer than the pool's maximum (ow_threshold.dat): no iteration is
        discarded and a large weight it meets does not thin its other events.
        Without a grid it is the channel's refine job."""

        points = e['result'].nevents # non-zero points of the pool
        want = self.ow_target_margin * e['share']
        if e['nunwgt'] > 0 and points > 0:
            new_points = points * (want / e['nunwgt'] - 1)
        else:
            new_points = points * self.ow_max_job_factor
        new_points = min(new_points, self.ow_max_job_factor * points)

        grid = pjoin(e['gdir'], 'ow_grid', 'ftn26')
        if not os.path.exists(grid):
            grid = pjoin(e['gdir'], 'ftn26')
        if e['info']['base_directory'] not in ('', './'):
            grid = pjoin(e['info']['base_directory'], 'ftn26') # read-only gridpack
        single = points > 0 and e['nunwgt'] > 0 and e['m'] > 0 and os.path.exists(grid)
        if single:
            # a job stores about rate*points*ow_unit_margin events at its unit
            rate = e['nunwgt'] / points
            max_size = max(self.min_event_in_iter,
                           self.ow_max_job_events / (self.ow_unit_margin * rate))
            nb = max(1, int(math.ceil(new_points / min(self.ow_max_job_points, max_size))))
            size = max(self.min_event_in_iter, int(math.ceil(new_points / nb)))
            # its events, scaled by size/p_tot in the pool, must stay below the
            # pool's maximum, which scales by points/p_tot
            unit = e['m'] * points / size / self.ow_unit_margin
        else:
            if not os.path.exists(grid):
                logger.warning('enforce_overweight_limit: no grid for %s/%s, its top-up uses '
                               'full refine jobs', e['P'], e['G'])
            nb = max(1, min(int(math.ceil(e['njobs'] * new_points / max(points, 1))),
                            self.ow_max_job_factor * e['njobs']))
        jobs = []
        for i in range(nb):
            info = dict(e['info'])
            info['offset'] = e['next_offset']
            e['next_offset'] += 1
            info['directory'] = '%s_ow%i_%i' % (e['G'], round, i)
            info['packet'] = None
            if single:
                # refine.sh leaves an existing job directory (and its ftn25) alone
                job_dir = pjoin(e['pdir'], info['directory'])
                if os.path.isdir(job_dir):
                    shutil.rmtree(job_dir)
                os.mkdir(job_dir)
                shutil.copy(grid, pjoin(job_dir, 'ftn25'))
                with open(pjoin(job_dir, 'ow_threshold.dat'), 'w') as fsock:
                    fsock.write('%.16e\n' % unit)
                info.update(nevents=size, maxiter=1, miniter=1, grid_refinment=0)
            elif info['base_directory'] in ('', './') and \
                    os.path.exists(pjoin(e['gdir'], 'ow_grid', 'ftn26')):
                info['base_directory'] = pjoin(e['G'], 'ow_grid') # refine.sh copies its ftn26
            jobs.append(info)
            e['new_jobs'].append(info['directory'])
        return jobs

    def ow_gather(self, e):
        """read the channel's events and results, and those of its new jobs
        (e['new_jobs']): the sources of its pool, their weights, the pooled result"""

        gdir = e['gdir']
        result = sum_html.OneResult(e['G'])
        result.read_results(pjoin(gdir, 'results.dat'))
        new = []
        for d in e['new_jobs']:
            path = pjoin(e['pdir'], d)
            r = sum_html.OneResult(d)
            try:
                r.read_results(pjoin(path, 'results.dat'))
            except Exception as error:
                logger.warning('enforce_overweight_limit: job %s/%s failed and is ignored: %s',
                               e['P'], d, str(error).split('\n')[0])
                continue
            # a job that stored no event still counts with its points and estimate
            new.append((path if os.path.exists(pjoin(path, 'events.lhe')) else None, r))
        # the pool's estimate is the points-weighted average of its sources (one
        # sample of all their points); the events of a source sum to its estimate
        p_old = result.nevents
        rs = [r for path, r in new]
        p_tot = p_old + sum(r.nevents for r in rs)
        if not new or p_tot <= 0:
            sources = [(pjoin(gdir, 'events.lhe'), 1.)]
        else:
            sources = [(pjoin(gdir, 'events.lhe'), p_old / p_tot)] + \
                      [(pjoin(path, 'events.lhe'), r.nevents / p_tot) for path, r in new
                       if path]
            for key in ('axsec', 'xsec', 'xerrc'):
                setattr(result, key, (p_old * getattr(result, key) +
                                      sum(r.nevents * getattr(r, key) for r in rs)) / p_tot)
            result.xerru = math.sqrt((p_old * result.xerru)**2 +
                                     sum((r.nevents * r.xerru)**2 for r in rs)) / p_tot
            result.nevents = p_tot
            result.timing += sum(r.timing for r in rs)
        if 'first_pass' not in e:
            # the channel's own estimate, before any top-up job (see ow_keep_first_pass)
            e['first_pass'] = dict((key, getattr(result, key))
                                   for key in ('axsec', 'xsec', 'xerrc', 'xerru'))
        if new:
            e['topped_up'] = True
        weights, min_wgt = combine_runs.pool_weights(sources)
        e.update(result=result, sources=sources, weights=weights, min_wgt=min_wgt,
                 njobs=e['njobs'] + len(new), sigma=sum(weights))

    def ow_keep_first_pass(self, e):
        """give a topped-up channel its first-pass cross-section and error back,
        its events rescaled to sum to it.
        A channel gets top-up jobs when a large weight raised its maximum, i.e.
        when its first-pass estimate fluctuated up: pooling the estimates dilutes
        the upward fluctuations and never the downward ones, which biases the
        cross-section low (by 0.15% for pp > 4j at 1e5 events per run). The
        first pass is unbiased; the top-up jobs only add events."""

        if not e.get('topped_up'):
            return 0.
        result, first = e['result'], e['first_pass']
        if result.axsec <= 0 or first['axsec'] <= 0:
            return 0.
        shift = result.axsec - first['axsec']
        scale = first['axsec'] / result.axsec
        if e['nunwgt']:
            # max_wgt=0: every event kept, with its weight times scale
            combine_runs.write_pool(e['gdir'], [(pjoin(e['gdir'], 'events.lhe'), scale)], 0.)
        for key, value in first.items():
            setattr(result, key, value)
        result.maxwgt = e['m'] * scale
        result.luminosity = result.nunwgt / result.axsec
        sum_html.Combine_results.write_results_dat(result, pjoin(e['gdir'], 'results.dat'))
        e['maxwgt'] = result.maxwgt
        e['sigma'] *= scale
        e['ow'] *= scale
        return shift

    def ow_apply(self, e):
        """unweight the channel's pool at e['m']; update results.dat"""

        result, m = e['result'], e['m']
        nunwgt = combine_runs.write_pool(e['gdir'], e['sources'], m) if e['weights'] else 0
        result.nunwgt = nunwgt
        result.maxwgt = m
        result.luminosity = nunwgt / result.axsec if result.axsec else 0
        # Combine_results' writer only uses the OneResult fields
        sum_html.Combine_results.write_results_dat(result, pjoin(e['gdir'], 'results.dat'))
        for d in e['new_jobs']:
            shutil.rmtree(pjoin(e['pdir'], d), ignore_errors=True)
        e['new_jobs'] = []
        e['nunwgt'], e['maxwgt'] = nunwgt, m
        # raise over the natural unit, fixed at the first application: unit * points
        # is invariant under pooling (weights scale as 1/points)
        if 'unit0' not in e and e['min_wgt'] > 0:
            e['unit0'] = e['min_wgt'] * result.nevents
        e['raise'] = m * result.nevents / e['unit0'] if e.get('unit0') else 1.
        e['raised'] = e['raise'] > 1 + 1e-6
        e['ow'] = sum(w for w in e['weights'] if w > m)

    def run_ow_jobs(self, jobs):
        """run the top-up jobs of enforce_overweight_limit and wait for them"""

        P2jobs = collections.defaultdict(list)
        for j in jobs:
            P2jobs[j['P_dir']].append(j)
        template = pjoin(self.me_dir, 'SubProcesses', 'refine.sh')
        for Pdir in P2jobs:
            for match in misc.glob('ajob*', pjoin(self.me_dir, 'SubProcesses', Pdir)):
                os.remove(match)
        self.create_ajob(template, jobs)
        scripts = [(j['P_dir'], j['script_name']) for j in jobs]
        scripts = sorted(set(scripts), key=scripts.index)
        for i, (Pdir, script) in enumerate(scripts):
            self.cmd.launch_job(script, cwd=pjoin(self.me_dir, 'SubProcesses', Pdir),
                                remaining=len(scripts) - i - 1,
                                run_type='Overweight-limit refine jobs on %s' % Pdir)
        self.cmd.monitor(run_type='All overweight-limit refine jobs submitted', html=True)


    def create_ajob(self, template, jobs, write_dir=None):
        """create the ajob"""
        
        if not jobs:
            return

        if not write_dir:
            write_dir =  pjoin(self.me_dir, 'SubProcesses')
        
        #filter the job according to their SubProcess directory # no mix submission
        P2job= collections.defaultdict(list)
        for j in jobs:
            P2job[j['P_dir']].append(j)
        if len(P2job) >1:
            for P in P2job.values():
                self.create_ajob(template, P, write_dir)
            return
        
        
        #Here we can assume that all job are for the same directory.
        path = pjoin(write_dir, jobs[0]['P_dir'])
        
        template_text = open(template, 'r').read()
        # special treatment if needed to combine the script
        # computes how many submission miss one job
        if self.combining_job > 1:
            skip1=0
            n_channels = len(jobs)
            nb_sub = n_channels // self.combining_job
            nb_job_in_last = n_channels % self.combining_job
            if nb_sub == 0:
                nb_sub = 1
                nb_job_in_last =0
            if nb_job_in_last:
                nb_sub +=1
                skip1 = self.combining_job - nb_job_in_last
                if skip1 > nb_sub:
                    self.combining_job -=1
                    return self.create_ajob(template, jobs, write_dir)
            combining_job = self.combining_job
        else:
            #define the variable for combining jobs even in not combine mode
            #such that we can use the same routine
            skip1=0
            combining_job =1
            nb_sub = len(jobs)
            
            
        nb_use = 0
        for i in range(nb_sub):
            script_number = i+1
            if i < skip1:
                nb_job = combining_job -1
            else:
                nb_job = min(combining_job, len(jobs))
            fsock = open(pjoin(path, 'ajob%i' % script_number), 'w')
            for j in range(nb_use, nb_use + nb_job):
                if j> len(jobs):
                    break
                info = jobs[j]
                info['script_name'] = 'ajob%i' % script_number
                info['keeplog'] = 'false' if self.run_card['keep_log'] != 'debug' else 'true'
                if "base_directory" not in info:
                    info["base_directory"] = "./"
                fsock.write(template_text % info)
            nb_use += nb_job
        
        fsock.close()
        return script_number

    def get_job_for_precision(self):
        """create the ajob to achieve a give precision on the total cross-section"""

        
        assert self.err_goal <=1
        xtot = abs(self.results.xsec)
        logger.info("Working on precision:  %s %%" %(100*self.err_goal))
        all_channels = sum([list(P) for P in self.results if P.mfactor],[])
        limit = self.err_goal * xtot / len(all_channels)
        to_refine = []
        rerr = 0 #error of the job not directly selected
        for C in all_channels:
            cerr = C.mfactor*(C.xerru + len(all_channels)*C.xerrc)
            if  cerr > abs(limit):
                to_refine.append(C)
            else:
                rerr += cerr
        rerr *=rerr
        if not len(to_refine):
            return
        
        # change limit since most don't contribute 
        limit = math.sqrt((self.err_goal * xtot)**2 - rerr/math.sqrt(len(to_refine)))
        for C in to_refine[:]:
            cerr = C.mfactor*(C.xerru + len(to_refine)*C.xerrc)
            if cerr < limit:
                to_refine.remove(C)
            
        # all the channel are now selected. create the channel information
        logger.info('need to improve %s channels' % len(to_refine))

        
        jobs = [] # list of the refine if some job are split is list of
                  # dict with the parameter of the run.

        # loop over the channel to refine
        for C in to_refine:
            
            #1. Determine how many events we need in each iteration
            yerr = C.mfactor*(C.xerru+len(to_refine)*C.xerrc)
            nevents = 0.2*C.nevents*(yerr/limit)**2
            
            nb_split = int((nevents*(C.nunwgt/C.nevents)/self.max_request_event/ (2**self.min_iter-1))**(2/3))
            nb_split = max(nb_split, 1)
            # **(2/3) to slow down the increase in number of jobs            
            if nb_split > self.max_splitting:
                nb_split = self.max_splitting
                
            if nb_split >1:
                nevents = nevents / nb_split
                self.write_multijob(C, nb_split)
            # forbid too low/too large value
            nevents = min(self.min_event_in_iter, max(self.max_event_in_iter, nevents))
            
            
            #create the  info dict  assume no splitting for the default
            info = {'name': self.cmd.results.current['run_name'],
                    'script_name': 'unknown',
                    'directory': C.name,    # need to be change for split job
                    'P_dir': C.parent_name, 
                    'Ppath': pjoin(self.cmd.me_dir, 'SubProcesses', C.parent_name), # used for RO gridpack
                    'offset': 1,            # need to be change for split job
                    'nevents': nevents,
                    'maxiter': self.max_iter,
                    'miniter': self.min_iter,
                    'precision': yerr/math.sqrt(nb_split)/(C.get('xsec')+ yerr),
                    'nhel': self.run_card['nhel'],
                    'channel': C.name.replace('G',''),
                    'suppress_amplitude': 0 if self.disable_multichannel else 1,
                    'base_directory': C.name if self.keep_grid_for_refine else '',
                    'grid_refinment' : 1
                    }

            if nb_split == 1:
                jobs.append(info)
            else:
                for i in range(nb_split):
                    new_info = dict(info)
                    new_info['offset'] = i+1
                    new_info['directory'] += self.alphabet[i % 26] + str((i+1)//26)
                    jobs.append(new_info)
        self.create_ajob(pjoin(self.me_dir, 'SubProcesses', 'refine.sh'), jobs)            
        
    def update_html(self):
        """update the html from this object since it contains all the information"""
        

        run = self.cmd.results.current['run_name']
        # A read-only gridpack (concurrent generation) cannot write into me_dir;
        # the HTML / results.dat output here is only interactive bookkeeping, so
        # skip those writes when readonly (the post-refinement results already
        # live in the worker's cwd and are read from there as usual).
        readonly = getattr(self.cmd, 'readonly', False)
        if not readonly and not os.path.exists(pjoin(self.cmd.me_dir, 'HTML', run)):
            os.mkdir(pjoin(self.cmd.me_dir, 'HTML', run))

        unit = self.cmd.results.unit
        P_text = ""
        if self.results:
            Presults = self.results
        else:
            self.results = sum_html.collect_result(self.cmd, None,
                                                   apply_symmetry=not self.disable_multichannel)
            Presults = self.results

        for P_comb in Presults:
            P_text += P_comb.get_html(run, unit, self.cmd.me_dir)

        if not readonly:
            Presults.write_results_dat(pjoin(self.cmd.me_dir,'SubProcesses', 'results.dat'))

            fsock = open(pjoin(self.cmd.me_dir, 'HTML', run, 'results.html'),'w')
            fsock.write(sum_html.results_header)
            fsock.write('%s <dl>' % Presults.get_html(run, unit, self.cmd.me_dir))
            fsock.write('%s </dl></body>' % P_text)

        self.cmd.results.add_detail('cross', Presults.xsec)
        self.cmd.results.add_detail('error', Presults.xerru)

        return Presults.xsec, Presults.xerru       




class gen_ximprove_v4_nogridupdate(gen_ximprove_v4):

    # some hardcoded value which impact the generation
    gen_events_security = 1.1 # multiply the number of requested event by this number for security
    combining_job = 0         # allow to run multiple channel in sequence
    max_request_event = 400   # split jobs if a channel if it needs more than that 
    max_event_in_iter = 500
    min_event_in_iter = 250
    max_splitting = 260       # maximum duplication of a given channel 
    min_iter = 2    
    max_iter = 6
    keep_grid_for_refine = True


    def __init__(self, cmd, opt=None):     
              
        gen_ximprove.__init__(cmd, opt)
        
        if cmd.proc_characteristics['loopinduced'] and \
           cmd.proc_characteristics['nexternal']  > 2:
            self.increase_parralelization(cmd.proc_characteristics['nexternal'])
            
    def increase_parralelization(self, nexternal):

        self.max_splitting = 1000   
             
        if self.run_card['refine_evt_by_job'] != -1:
            pass
        elif nexternal == 3:
            self.max_request_event = 200
        elif nexternal == 4:
            self.max_request_event = 100
        elif nexternal >= 5:
            self.max_request_event = 50
            self.min_event_in_iter = 125
            self.max_iter = 5

class gen_ximprove_share(gen_ximprove, gensym):
    """Doing the refine in multicore. Each core handle a couple of PS point."""

    nb_ps_by_job = 2000 
    mode = "refine"
    gen_events_security = 1.15
    # Note the real security is lower since we stop the jobs if they are at 96%
    # of this target.

    def __init__(self, *args, **opts):
        
        super(gen_ximprove_share, self).__init__(*args, **opts)
        self.generated_events = {}
        self.splitted_for_dir = lambda x,y : self.splitted_Pdir[(x,y)]
        

    def get_job_for_event(self):
        """generate the script in order to generate a given number of event"""
        # correspond to write_gen in the fortran version
        

        goal_lum, to_refine = self.find_job_for_event()
        self.goal_lum = goal_lum
        
        # loop over the channel to refine to find the number of PS point to launch
        total_ps_points = 0
        channel_to_ps_point = []
        for C in to_refine:
            #0. remove previous events files
            try:
                os.remove(pjoin(self.me_dir, "SubProcesses",C.parent_name, C.name, "events.lhe"))
            except:
                pass
            
            #1. Compute the number of points are needed to reach target
            needed_event = goal_lum*C.get('axsec')
            if needed_event == 0:
                continue
            #2. estimate how many points we need in each iteration
            if C.get('nunwgt') > 0:
                nevents =  needed_event * (C.get('nevents') / C.get('nunwgt'))
                #split by iter
                nevents = int(nevents / (2**self.min_iter-1))
            else:
                nb_split = int(max(1,((needed_event-1)// self.max_request_event) +1))
                if not self.split_channels:
                    nb_split = 1
                if nb_split > self.max_splitting:
                    nb_split = self.max_splitting
                    nevents = self.max_event_in_iter * self.max_splitting          
                else:
                    nevents = self.max_event_in_iter * nb_split

            if nevents > self.max_splitting*self.max_event_in_iter:
                logger.warning("Channel %s/%s has a very low efficiency of unweighting. Might not be possible to reach target" % \
                                                (C.name, C.parent_name))
                nevents = self.max_event_in_iter * self.max_splitting 
                
            total_ps_points += nevents 
            channel_to_ps_point.append((C, nevents)) 
        
        if self.cmd.options["run_mode"] == 1:
            if self.cmd.options["cluster_size"]:
                nb_ps_by_job = total_ps_points /int(self.cmd.options["cluster_size"])
            else:
                nb_ps_by_job = self.nb_ps_by_job
        elif self.cmd.options["run_mode"] == 2:
            remain = total_ps_points % self.cmd.options["nb_core"]
            if remain:
                nb_ps_by_job = 1 + (total_ps_points - remain) / self.cmd.options["nb_core"]
            else:
                nb_ps_by_job = total_ps_points / self.cmd.options["nb_core"]
        else:
            nb_ps_by_job = self.nb_ps_by_job
            
        nb_ps_by_job = int(max(nb_ps_by_job, 500))

        for C, nevents in channel_to_ps_point:
            if nevents % nb_ps_by_job:
                nb_job = 1 + int(nevents // nb_ps_by_job)
            else:
                nb_job = int(nevents // nb_ps_by_job)
            submit_ps = min(nevents, nb_ps_by_job)
            if nb_job == 1:
                submit_ps = max(submit_ps, self.min_event_in_iter)
            self.create_resubmit_one_iter(C.parent_name, C.name[1:], submit_ps, nb_job, step=0)
            needed_event = goal_lum*C.get('xsec')
            logger.debug("%s/%s : need %s event. Need %s split job of %s points", C.parent_name, C.name, needed_event, nb_job, submit_ps)
            
        
    def combine_iteration(self, Pdir, G, step):
        
        grid_calculator, cross, error = self.combine_grid(Pdir, G, step)
        
        # collect all the generated_event
        Gdirs = [] #build the list of directory
        for i in range(self.splitted_for_dir(Pdir, G)):
            path = pjoin(Pdir, "G%s_%s" % (G, i+1))
            Gdirs.append(path)
        assert len(grid_calculator.results) == len(Gdirs) == self.splitted_for_dir(Pdir, G)
        
                
        # Check how many events are going to be kept after un-weighting.
        needed_event = cross * self.goal_lum
        if needed_event == 0:
            return 0
        # check that the number of events requested is not higher than the actual
        #  total number of events to generate.
        if self.err_goal >=1:
            if needed_event > self.gen_events_security * self.err_goal:
                needed_event = int(self.gen_events_security * self.err_goal)
        
        if (Pdir, G) in self.generated_events:
            old_nunwgt, old_maxwgt = self.generated_events[(Pdir, G)]
        else:
            old_nunwgt, old_maxwgt = 0, 0
        
        if old_nunwgt == 0 and os.path.exists(pjoin(Pdir,"G%s" % G, "events.lhe")):
            # possible for second refine.
            lhe = lhe_parser.EventFile(pjoin(Pdir,"G%s" % G, "events.lhe"))
            old_nunwgt = lhe.unweight(None, trunc_error=0.005, log_level=0)
            old_maxwgt = lhe.max_wgt
            
              

        maxwgt = max(grid_calculator.get_max_wgt(), old_maxwgt)
        new_evt = grid_calculator.get_nunwgt(maxwgt)
        efficiency = new_evt / sum([R.nevents for R in grid_calculator.results])
        nunwgt = old_nunwgt * old_maxwgt / maxwgt
        nunwgt += new_evt

        # check the number of event for this iteration alone
        one_iter_nb_event = max(grid_calculator.get_nunwgt(),1)
        drop_previous_iteration = False
        # compare the number of events to generate if we discard the previous iteration
        n_target_one_iter = (needed_event-one_iter_nb_event) / ( one_iter_nb_event/ sum([R.nevents for R in grid_calculator.results])) 
        n_target_combined = (needed_event-nunwgt) / efficiency
        if n_target_one_iter < n_target_combined:
            # the last iteration alone has more event that the combine iteration.
            # it is therefore interesting to drop previous iteration.          
            drop_previous_iteration = True
            nunwgt = one_iter_nb_event
            maxwgt = grid_calculator.get_max_wgt()
            new_evt = nunwgt
            efficiency = ( one_iter_nb_event/ sum([R.nevents for R in grid_calculator.results])) 
            
        try:
            if drop_previous_iteration:
                raise IOError
            output_file = open(pjoin(Pdir,"G%s" % G, "events.lhe"), 'a')
        except IOError:
            output_file = open(pjoin(Pdir,"G%s" % G, "events.lhe"), 'w')
                
        misc.call(["cat"] + [pjoin(d, "events.lhe") for d in Gdirs],
                  stdout=output_file)
        output_file.close()
        # For large number of iteration. check the number of event by doing the
        # real unweighting.
        if nunwgt < 0.6 * needed_event and step > self.min_iter:            
            lhe = lhe_parser.EventFile(output_file.name)
            old_nunwgt =nunwgt
            nunwgt = lhe.unweight(None, trunc_error=0.01, log_level=0)
        
    
        self.generated_events[(Pdir, G)] = (nunwgt, maxwgt)

        # misc.sprint("Adding %s event to %s. Currently at %s" % (new_evt, G, nunwgt))
        # check what to do
        if nunwgt >= int(0.96*needed_event)+1: # 0.96*1.15=1.10 =real security
            # We did it.
            logger.info("found enough event for %s/G%s" % (os.path.basename(Pdir), G))
            self.write_results(grid_calculator, cross, error, Pdir, G, step, efficiency)
            return 0
        elif step >= self.max_iter:
            logger.debug("fail to find enough event")
            self.write_results(grid_calculator, cross, error, Pdir, G, step, efficiency)
            return 0

        nb_split_before = len(grid_calculator.results)
        nevents = grid_calculator.results[0].nevents
        if nevents == 0: # possible if some integral returns 0
            nevents = max(g.nevents for g in grid_calculator.results)
        
        need_ps_point = (needed_event - nunwgt)/(efficiency+1e-99)
        need_job = need_ps_point // nevents + 1        
        
        if step < self.min_iter:
            # This is normal but check if we are on the good track
            job_at_first_iter = nb_split_before/2**(step-1) 
            expected_total_job = job_at_first_iter * (2**self.min_iter-1)
            done_job = job_at_first_iter * (2**step-1)
            expected_remaining_job = expected_total_job - done_job

            logger.debug("efficiency status (smaller is better): %s", need_job/expected_remaining_job)            
            # increase if needed but not too much
            need_job = min(need_job, expected_remaining_job*1.25)
            
            nb_job = (need_job-0.5)//(2**(self.min_iter-step)-1) + 1
            nb_job = max(1, nb_job)
            grid_calculator.write_grid_for_submission(Pdir,G,
                self.splitted_for_dir(Pdir, G), nb_job*nevents ,mode=self.mode,
                                              conservative_factor=self.max_iter)
            logger.info("%s/G%s is at %i/%i (%.2g%%) event. Resubmit %i job at iteration %i." \
                 % (os.path.basename(Pdir), G, int(nunwgt),int(needed_event)+1,
                 (float(nunwgt)/needed_event)*100.0 if needed_event>0.0 else 0.0,
                                                                  nb_job, step))
            self.create_resubmit_one_iter(Pdir, G, nevents, nb_job, step)
            #self.create_job(Pdir, G, nb_job, nevents, step)
        
        elif step < self.max_iter:
            if step + 1 == self.max_iter:
                need_job = 1.20 * need_job # avoid to have just too few event.

            nb_job = int(min(need_job, nb_split_before*1.5))
            grid_calculator.write_grid_for_submission(Pdir,G,
                self.splitted_for_dir(Pdir, G), nb_job*nevents ,mode=self.mode,
                                              conservative_factor=self.max_iter)
            
            
            logger.info("%s/G%s is at %i/%i ('%.2g%%') event. Resubmit %i job at iteration %i." \
              % (os.path.basename(Pdir), G, int(nunwgt),int(needed_event)+1,
                 (float(nunwgt)/needed_event)*100.0 if needed_event>0.0 else 0.0,
                                                                  nb_job, step))
            self.create_resubmit_one_iter(Pdir, G, nevents, nb_job, step)
            
            

        return 0
    
        
    def write_results(self, grid_calculator, cross, error, Pdir, G, step, efficiency):
        
        #compute the value
        if cross == 0:
            abscross,nw, luminosity = 0, 0, 0
            wgt, maxit,nunwgt, wgt, nevents = 0,0,0,0,0
            error = 0
        else:
            grid_calculator.results.compute_values()
            abscross = self.abscross[(Pdir,G)]/self.sigma[(Pdir,G)]
            nunwgt, wgt = self.generated_events[(Pdir, G)]
            nw = int(nunwgt / efficiency)
            nunwgt = int(nunwgt)
            maxit = step
            nevents = nunwgt
            # make the unweighting to compute the number of events:
            luminosity = nunwgt/cross
                      
        #format the results.dat
        fstr = channel_result_formatter(Pdir, G)
        line = '%s %s %s %i %i %i %i %s %s %s 0.0 0.0 0\n' % \
            (fstr(cross), fstr(error*cross), fstr(error*cross), 
             nevents, nw, maxit,nunwgt,
             fstr(luminosity), fstr(wgt), fstr(abscross))
                    
        fsock = open(pjoin(self.me_dir,'SubProcesses' , Pdir, 'G%s' % G,
                       'results.dat'),'w') 
        fsock.writelines(line)
        fsock.close()

    
    
    
class gen_ximprove_gridpack(gen_ximprove_v4):
    
    min_iter = 1    
    max_iter = 13
    max_request_event = 1e12         # split jobs if a channel if it needs more than that 
    max_event_in_iter = 4000
    min_event_in_iter = 500
    gen_events_security = 1.00

    def __new__(cls, cmd, opts):

        cls.force_class = 'gridpack'
        return super(gen_ximprove_gridpack, cls).__new__(cls, cmd, opts)

    def __init__(self, cmd, opts):
        
        self.ngran = -1
        self.nprocs = 1
        self.gscalefact = {}
        self.readonly = False
        if 'ngran' in opts:
            self.gran = opts['ngran']
#            del opts['ngran']
        if 'readonly' in opts:
            self.readonly = opts['readonly']
        if 'nprocs' in opts:
            self.nprocs = int(opts['nprocs'])
        if 'maxevts' in opts and self.nprocs > 1:
            self.max_request_event = int(opts['maxevts'])
        super(gen_ximprove_gridpack,self).__init__(cmd, opts)
        if self.ngran == -1:
            self.ngran = 1 

        if self.nprocs > 1:
            self.combining_job = 0
        else:
            self.combining_job = sys.maxsize
     
    def find_job_for_event(self):
        """return the list of channel that need to be improved"""
        import random
    
        assert self.err_goal >=1
        self.err_goal = int(self.err_goal)
        self.gscalefact = {}
        
        xtot = self.results.axsec
        goal_lum = self.err_goal/(xtot+1e-99)    #pb^-1 
#        logger.info('Effective Luminosity %s pb^-1', goal_lum)
        
        all_channels = sum([list(P) for P in self.results],[])
        all_channels.sort(key=lambda x : x.get('luminosity'), reverse=True)
                          
        to_refine = []
        for C in all_channels:
            tag = C.get('name')
            self.gscalefact[tag] = 0
            R = random.random()
            if C.get('axsec') == 0:
                continue
            if (goal_lum * C.get('axsec') < R*self.ngran ):
                continue # no event to generate events
            self.gscalefact[tag] = max(1, 1/(goal_lum * C.get('axsec')/ self.ngran))
            #need to generate events
            logger.debug('request events for %s cross=%d needed events = %d',
                         C.get('name'), C.get('axsec'), goal_lum * C.get('axsec'))
            to_refine.append(C) 
         
        logger.info('need to improve %s channels' % len(to_refine))    
        return goal_lum, to_refine

    def get_job_for_event(self):
        """generate the script in order to generate a given number of event"""
        # correspond to write_gen in the fortran version
        
        
        goal_lum, to_refine = self.find_job_for_event()

        jobs = [] # list of the refine if some job are split is list of
                  # dict with the parameter of the run.
        self.goal_lum = goal_lum
        self.ow_channels = {}

        # loop over the channel to refine
        for C in to_refine:
            #1. Compute the number of points are needed to reach target
            needed_event = max(goal_lum*C.get('axsec'), self.ngran)
            nb_split = int(max(1,((needed_event-1)// self.max_request_event) +1))
            if not self.split_channels:
                nb_split = 1
            if nb_split > self.max_splitting:
                nb_split = self.max_splitting
            nb_split=max(1, nb_split)
           
            #2. estimate how many points we need in each iteration
            if C.get('nunwgt') > 0:
                nevents =  needed_event / nb_split * (C.get('nevents') / C.get('nunwgt'))
                #split by iter
                nevents = int(nevents / (2**self.min_iter-1))
            else:
                nevents = self.max_event_in_iter

            if nevents < self.min_event_in_iter:
                nb_split = int(nb_split * nevents / self.min_event_in_iter) + 1 # sr dangerous?
                nevents = self.min_event_in_iter
            #
            # forbid too low/too large value
            nevents = max(self.min_event_in_iter, min(self.max_event_in_iter, nevents))
            logger.debug("%s : need %s event. Need %s split job of %s points", C.name, needed_event, nb_split, nevents)
            
            # write the multi-job information
            self.write_multijob(C, nb_split)
            
            #create the  info dict  assume no splitting for the default
            info = {'name': self.cmd.results.current['run_name'],
                    'script_name': 'unknown',
                    'directory': C.name,    # need to be change for split job
                    'P_dir': os.path.basename(C.parent_name), 
                    'offset': 1,            # need to be change for split job
                    'Ppath': pjoin(self.cmd.me_dir, 'SubProcesses', C.parent_name), # use for RO gridpack
                    'nevents': nevents, #int(nevents*self.gen_events_security)+1,
                    'maxiter': self.max_iter,
                    'miniter': self.min_iter,
                    'precision': -goal_lum/nb_split, # -1*int(needed_event)/C.get('axsec'),
                    'requested_event': needed_event,
                    'nhel': self.run_card['nhel'],
                    'channel': C.name.replace('G',''),
                    'suppress_amplitude': 0 if self.disable_multichannel else 1,
                    'grid_refinment' : 0,    #no refinement of the grid
                    'base_directory': '',   #should be change in split job if want to keep the grid
                    'packet': None, 
                    }

            if self.readonly:
                basedir = pjoin(os.path.dirname(__file__), '..','..','SubProcesses', info['P_dir'], info['directory'])
                info['base_directory'] = basedir

            self.ow_channels[(C.parent_name, C.name)] = self.ow_channel_entry(
                C, dict(info), nb_split, needed_event)
            if self.ow_enabled() and not self.readonly:
                self.ow_save_grid(pjoin(self.me_dir, 'SubProcesses', info['P_dir']), C.name)
            if nb_split == 1:
                jobs.append(info)
            else:
                for i in range(nb_split):
                    new_info = dict(info)
                    new_info['offset'] = i+1
                    new_info['directory'] += self.alphabet[i % 26] + str((i+1)//26)
                    new_info['base_directory'] = info['directory']
                    jobs.append(new_info)          

        self.run_gridpack_jobs(jobs)

        if self.readonly:
            # metadata from the read-only gridpack (me_dir); P/G dirs to combine
            # are in the worker's cwd
            combine_runs.CombineRuns(self.me_dir, readonly=True)
        else:
            combine_runs.CombineRuns(self.me_dir)
        if self.ow_enabled():
            # replaces check_events: the channels short of events get more jobs
            self.enforce_overweight_limit()
        else:
            write_dir = '.' if self.readonly else pjoin(self.me_dir, 'SubProcesses')
            self.check_events(goal_lum, to_refine, jobs, write_dir)

    def ow_collect_channels(self):
        """only the refined channels have events in a gridpack run"""
        return dict((k, e) for k, e in self.ow_channels.items()
                    if os.path.exists(pjoin(e['gdir'], 'events.lhe')))

    def run_ow_jobs(self, jobs):
        self.run_gridpack_jobs(jobs)

    def run_gridpack_jobs(self, jobs):
        """write the ajob scripts of jobs and run them (nprocs cores)"""

        write_dir = '.' if self.readonly else None  
        self.create_ajob(pjoin(self.me_dir, 'SubProcesses', 'refine.sh'), jobs, write_dir) 
        
        if self.nprocs > 1:
            nprocs_cluster = cluster.MultiCore(nb_core=self.nprocs)
            gridpack_start = time.time()
            def gridpack_wait_monitoring(Idle, Running, Done):
                if Idle+Running+Done == 0:
                    return
                logger.info("Gridpack event generation: %s Idle, %s Running, %s Done [%s]" 
                            % (Idle, Running, Done, misc.format_time(time.time()-gridpack_start)))

        done = []
        for j in jobs:
            if self.nprocs == 1:
                if j['P_dir'] in done:
                    continue
                done.append(j['P_dir'])
                # Give a little status. Sometimes these jobs run very long, and having hours without any
                # console output can be a bit frightening and make users think we are looping.
                if len(done)%5==0:
                    logger.info(f"Working on job {len(done)} of {len(jobs)}")

            # set the working directory path.
            pwd = pjoin(os.getcwd(),j['P_dir']) if self.readonly else pjoin(self.me_dir, 'SubProcesses', j['P_dir'])
            exe = pjoin(pwd, j['script_name'])
            st = os.stat(exe)
            os.chmod(exe, st.st_mode | stat.S_IEXEC)

            # run the code\
            if self.nprocs == 1:
                cluster.onecore.launch_and_wait(exe, cwd=pwd, packet_member=j['packet'])
            else:
                nprocs_cluster.cluster_submit(exe, cwd=pwd, packet_member=j['packet'])
        write_dir = '.' if self.readonly else pjoin(self.me_dir, 'SubProcesses')

        if self.nprocs > 1:
            nprocs_cluster.wait(self.me_dir, gridpack_wait_monitoring)
    
    def check_events(self, goal_lum, to_refine, jobs, Sdir):
        """check that we get the number of requested events if not resubmit."""
        
        new_jobs = []
        
        for C, job_info in zip(to_refine, jobs):
            P = job_info['P_dir']   
            G = job_info['channel']
            axsec = C.get('axsec')
            requested_events= job_info['requested_event']          
    

            new_results = sum_html.OneResult((P,G))
            new_results.read_results(pjoin(Sdir,P, 'G%s'%G, 'results.dat'))
    
            # need to resubmit?
            if new_results.get('nunwgt') < requested_events:
                pwd = pjoin(os.getcwd(),job_info['P_dir'],'G%s'%G) if self.readonly else \
                           pjoin(self.me_dir, 'SubProcesses', job_info['P_dir'],'G%s'%G)
                job_info['requested_event'] -= new_results.get('nunwgt')
                job_info['precision'] -= -1*job_info['requested_event']/axsec
                job_info['offset'] += 1
                new_jobs.append(job_info)
                files.mv(pjoin(pwd, 'events.lhe'), pjoin(pwd, 'events.lhe.previous'))
        
        if new_jobs:
            self.create_ajob(pjoin(self.me_dir, 'SubProcesses', 'refine.sh'), new_jobs, Sdir) 
            
            done = []
            for j in new_jobs:
                if j['P_dir'] in done:
                    continue
                G = j['channel']
                # set the working directory path.
                pwd = pjoin(os.getcwd(),j['P_dir']) if self.readonly \
                    else pjoin(self.me_dir, 'SubProcesses', j['P_dir'])
                exe = pjoin(pwd, 'ajob1')
                st = os.stat(exe)
                os.chmod(exe, st.st_mode | stat.S_IEXEC)

                # run the code
                cluster.onecore.launch_and_wait(exe, cwd=pwd, packet_member=j['packet'])
                pwd = pjoin(pwd, 'G%s'%G)
                # concatanate with old events file
                files.put_at_end(pjoin(pwd, 'events.lhe'),pjoin(pwd, 'events.lhe.previous'))

            return self.check_events(goal_lum, to_refine, new_jobs, Sdir)
                                 
        
        

        
