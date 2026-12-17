"""Sample the soft-collinear logarithm in a private MG7 NLO export.

The private binary deposits quadrature nodes instead of stochastic trial
sites. Its event stream is meaningless. Only the raw diagnostic is retained.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

DECLARATIONS = """      integer,parameter :: cells=8
      integer,save :: diagnostic=0,accepted=0
      integer :: block_id(max_fold),col(max_fold),line(max_fold)
      double precision,allocatable :: anchor_energy(:)
"""

# The FKS maps square the cube coordinates and regulate both lower ends.
# Invert them, so the independent integration uses d log x d log sqrt(y).
DRAW = """      subroutine local_draw()
      double precision,external :: ran2
      double precision :: x,y,ax(4),ay(4),step
      integer :: ix,iy,b,leg
      ax=[1d0,3.25d0,6.50d0,9.5d0]
      ay=[1d0,2.45d0,4.00d0,4.18d0]
      step=3d0/cells
      do leg=1,size(law)
         if (law(leg)%coefficient.le.0d0.or.law(leg)%mass_angle.gt.0d0) cycle
         do b=1,4
            do ix=0,cells-1
               do iy=0,cells-1-ix
                  nfold=nfold+1
                  if (nfold.gt.max_fold) error stop 'log-limit probe: insufficient capacity'
                  x=exp(-ax(b)-step*(ix+0.5d0))
                  y=exp(-2d0*(ay(b)+step*(iy+0.5d0)))
                  if (x.le.law(leg)%xi_min.or.y.le.law(leg)%angle_min)
     $               error stop 'log-limit probe: technical endpoint'
                  sites(1,nfold)=sqrt((x-law(leg)%xi_min)/(1d0-law(leg)%xi_min))
                  sites(2,nfold)=sqrt((y-law(leg)%angle_min)/(1d0-law(leg)%angle_min))
                  sites(3,nfold)=ran2()
                  local_emitter(nfold)=leg
                  block_id(nfold)=b
                  col(nfold)=ix
                  line(nfold)=iy
               enddo
            enddo
         enddo
      enddo
      ends(1:2)=nfold-naux
      end subroutine"""

LOCALS = """      double precision :: dx1,dx2,dx,dy,unit_g,refq,rawq,mu_alpha,dr_mu,probe_m
      double precision :: probe_k,probe_free,probe_real,probe_s,probe_w,probe_dist,probe_f,probe_miss
      double precision,allocatable :: pr(:),pm(:),pk(:),py(:),pf(:),pq(:),pl(:)
      integer :: ll_pdg
"""

# Use split_real itself. Remove ONLY the low scale limit of the diagnostic,
# reconstruct the coefficient by stripping one alpha_s at the actual mark,
# and compare with/without the cap. Use the leading (no extra ISR band)
# intensity of the standard proposal. All nominal arrays remain unchanged.
PROBE = """               if (f.gt.naux.and.flat.gt.0d0) then
                  if (diagnostic.eq.0) open(newunit=diagnostic,file='limit.dat',status='replace')
                  if (deltar_kernel.ne.1) error stop 'log-limit probe: kernel 1 required'
                  ll_pdg=parton_pdg_uborn(leg,jb,is)
                  dx1=1d0-law(leg)%xi_min
                  dx2=1d0-law(leg)%angle_min
                  dx=law(leg)%xi_min+dx1*sites(1,f)**2
                  dy=law(leg)%angle_min+dx2*sites(2,f)**2
                  dr_mu=dx*dy/(2d0*dx1*dx2*sites(1,f)*sites(2,f))
                  unit_g=law(leg)%coefficient/deltar_density/(2d0*dr_mu)
                  refq=anchor_energy(leg)*dx*sqrt(dy)
                  rawq=0d0
                  allocate(pr(lo:hi),pm(lo:hi),pk(lo:hi),py(lo:hi),pf(lo:hi),pq(lo:hi),pl(lo:hi))
                  pr=0d0
                  pm=0d0
                  pq=0d0
                  pl=1d0
                  do a=lo,hi
                     i=leader(sec(a),f)
                     if (i.eq.0) cycle
                     mu_alpha=g_strong(i)**2/(4d0*pi)
                     if (mu_alpha.le.0d0) error stop 'log-limit probe: invalid alpha_s'
                     pr(a)=r(a)*0.118d0/mu_alpha
                     pm(a)=m(a)*0.118d0/mu_alpha
                     pq(a)=q(sec(a),f)
                     rawq=max(rawq,pq(a))
                  enddo
                  call split_real(flat,pr,pm,pq,0d0,hard,deltar_ratio,pl,unit_g,
     $                 pk,py,pf,1,.false.,0,0d0,.false.)
                  probe_free=sum(pk)*unit_g
                  probe_dist=sum(abs(pk*unit_g-pr/flat))
                  probe_miss=0d0
                  if (law(leg)%density(sites(:,f)).le.0d0)
     $                 probe_miss=sum(pk,mask=pq.gt.q0)*unit_g
                  call split_real(flat,pr,pm,pq,0d0,hard,deltar_ratio,pl,unit_g,
     $                 pk,py,pf,1,.false.,1,0d0,.false.)
                  probe_k=sum(pk)*unit_g
                  probe_real=sum(pr)/flat
                  probe_m=sum(pm)/flat
                  probe_s=sum(py)*unit_g
                  probe_w=probe_s+sum(pf)/flat
                  probe_f=sum(abs(pf))/flat
                  write(diagnostic,'(7(i0,1x),16(es24.16e3,1x))')
     $              accepted,ib,leg,ll_pdg,block_id(f),col(f),line(f),flat,
     $              dx,dy,dr_mu,unit_g,refq,rawq,probe_real,probe_m,
     $              probe_free,probe_k,probe_s,probe_w,probe_dist,probe_f,probe_miss
                  deallocate(pr,pm,pk,py,pf,pq,pl)
               endif
"""


def instrument(source, sample, profile, *, draw=DRAW, locals_=LOCALS, report=PROBE,
               position="               pt0=merge(deltar_pt0,0d0,leg.le.nincoming)\n", after=False):
    """Match explicit anchors to avoid silently instrumenting another dialect."""
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Missing or ambiguous probe anchor {old!r}")
        source = source.replace(old, new)
    start = source.index("      subroutine local_draw()")
    stop = source.index("      end subroutine", start) + len("      end subroutine")
    if profile == "soft":
        draw = draw.replace("ay=[1d0,2.45d0,4.00d0,4.18d0]", "ay=0.1d0")
    if profile == "coll":
        draw = draw.replace("ax=[1d0,3.25d0,6.50d0,9.5d0]", "ax=0.1d0")
        draw = draw.replace("1d0,2.45d0,4.00d0,4.18d0", "1d0,2d0,3d0,4.18d0")
    source = source[:start] + draw + source[stop:]
    replace("      integer :: local_emitter(max_fold)\n", DECLARATIONS+"      integer :: local_emitter(max_fold)\n")
    mark = "         law(i)%coefficient=deltar_density*4d0*c*0.4d0/pi\n"
    replace(mark, mark+"""         if (.not.allocated(anchor_energy)) allocate(anchor_energy(size(law)))
         if (i.le.nincoming) then
            anchor_energy(i)=born%sqrtshat*law(i)%beam_log
         else
            anchor_energy(i)=2d0*born%p(0,i)
         endif
""")
    mark = "      integer,allocatable :: leader(:,:),sec(:),row(:)\n"
    replace(mark, locals_ + mark)
    mark = "      first_norms(7)=sum(born)\n"
    replace(mark, mark+"""      if (any(born.gt.0d0).and.ny.gt.0) accepted=accepted+1
""")
    replace(position, position + report if after else report + position)
    mark = "      end subroutine"
    index = source.rindex(mark)
    source = source[:index]+f"""      if (accepted.ge.{sample}) then
         close(diagnostic)
         write(*,*) 'LOG_LIMIT_COMPLETE',accepted
         stop
      endif
"""+source[index:]
    return source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_channel(channel, private):
    export = channel.parents[2]
    process = channel.parent
    if process.parent.name != "SubProcesses" or not process.name.startswith("P"):
        raise ValueError("expected <export>/SubProcesses/P.../GF...")
    def ignore(directory, names):
        directory = Path(directory)
        if directory == export:
            return set(names)-{"Cards", "Source", "lib", "SubProcesses"}
        if directory == process.parent:
            return {n for n in names if n.startswith("P") and (directory/n).is_dir() and n != process.name}
        if directory == process:
            return {n for n in names if n.startswith("GF") and n not in {channel.name, channel.name.split("_")[0]}}
        if directory == channel:
            return {"log.txt", "events.lhe", "mint_audit.dat", "first_audit.dat"}
        return set()
    shutil.copytree(export, private, symlinks=True, ignore=ignore)
    job = private/channel.relative_to(export)
    # Some exports use absolute links. Never build a diagnostic into the
    # original binaries and never overwrite any of the source grids.
    for item in (job, job.parent/"madevent_mintMC", job/"mint_grids",
                 job/"grid.MC_integer", job.parent/"deltar_local.o",
                 job/"limit.dat", job/"events.lhe"):
        if not item.resolve().is_relative_to(private.resolve()):
            raise ValueError(f"output outside the private export: {item}")
    return job


def run(channel, out, sample, work, profile, seed=None, inject=instrument):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="log-limit-") as temp:
        job = copy_channel(channel, Path(temp)/"export")
        source = job.parent.parent/"deltar_local.f"
        if source.is_symlink() or (job.parent/"deltar_local.f").resolve() != source:
            raise ValueError("expected private copy with a local template")
        provenance = {p.name: digest(p) for p in
                      [source, source.with_name("deltar_first.f90"), job/"input_app.txt",
                       job/"mint_grids", job/"grid.MC_integer", job/"randinit"]}
        provenance["process"] = channel.parent.name
        provenance["channel"] = channel.name
        provenance["sample"] = sample
        provenance["profile"] = profile
        provenance["export"] = channel.parents[2].name
        provenance["input_seed"] = (job/"randinit").read_text().strip()
        if seed is not None:
            if not 0 < seed < 2**31 or not (job/"randinit").resolve().is_relative_to(Path(temp)):
                raise ValueError("unsafe private random seed or destination")
            # MG reads randinit at the channel, including any split offset.
            (job/"randinit").write_text(f"r={seed}")
            provenance["new_seed"] = seed
        if (job/"moffset.dat").exists():
            provenance["moffset"] = (job/"moffset.dat").read_text().strip()
        source.write_text(inject(source.read_text(), sample, profile))
        provenance["instrumented"] = digest(source)
        with (out/"build.log").open("wb") as log:
            subprocess.run(["make", "-j1", "madevent_mintMC"], cwd=job.parent,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        with (job/"input_app.txt").open("rb") as data, (out/"probe.log").open("wb") as log:
            subprocess.run(["../madevent_mintMC"], cwd=job, stdin=data,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        if "LOG_LIMIT_COMPLETE" not in (out/"probe.log").read_text():
            raise RuntimeError(f"probe ended too soon, see {out/'probe.log'}")
        shutil.copyfile(job/"limit.dat", out/"limit.dat")
        provenance["raw"] = digest(out/"limit.dat")
        (out/"source.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--seed", type=int, help="replace randinit only inside the private copy")
    parser.add_argument("--profile", choices=["both", "soft", "coll"], default="both")
    opt = parser.parse_args()
    if opt.out.resolve().is_relative_to(opt.channel.resolve().parents[2]):
        parser.error("diagnostic directory must be outside the export")
    if opt.sample < 1:
        parser.error("--sample must be positive")
    run(opt.channel.resolve(), opt.out.resolve(), opt.sample, opt.work, opt.profile, opt.seed)
