c Synthetic exported Born metadata. Read real records through the
c production Les Houches chooser, including a second FKS sector.
      program check_fxfx_top_marker
      use mint_module, only: native_fxfx_marker,deltar_lattice_rule
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      include 'cuts.inc'
      include 'run.inc'
      include '../../Source/PDF/pdf.inc'
      integer idup(nexternal-1,maxproc),mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      integer marker(5),nattr,npnlo,nplo,nfksprocess,njet,core
      common /c_fxfx_delta_marker/ marker
      common /event_attributes/ nattr,npnlo,nplo
      common /c_nFKSprocess/ nfksprocess
      character*4 abrv
      common /to_abrv/ abrv
      character*16 fixture
      common /fixture/ fixture
      logical,parameter :: nlo_ps=.true.,MCVirtualInS=.true.,MCSumVirtualHelicities=.true.
      logical,parameter :: history_options=.false.,separate_flavour_configs=.false.
      logical,parameter :: MCSubtractionAtFixedFlow=.true.
      integer,parameter :: MCSFoldCopies=1,ini_fin_fks=0,native_mc_capacity=1
      character*7,parameter :: event_norm='average'
      logical MCExplicitKLSum,FKSExplicitSum
      integer ixi_i,iy_ij,iphi_i,imode
      call get_command_argument(1,fixture)
      read(*,*) core,njet,deltar_mode,ptj
      read(*,*) idup(:,1)
      iproc_born=2
      idup(:,2)=idup(:,1)
      if (fixture.eq.'mixed') idup(3,2)=22
      if (fixture.eq.'empty') iproc_born=0
      if (fixture.eq.'missing') idup(3,1)=21
      if (fixture.eq.'incoming') idup(1,1)=6
      if (fixture.eq.'same_sign') idup(4,1)=idup(3,1)
      if (fixture.eq.'zero') idup(1,1)=0
      if (fixture.eq.'wminus') idup(3,1)=-24
      fxfx_delta=fixture.ne.'native'
      shower_mc='PYTHIA8'
      ickkw=3
      abrv='all'
      pdlabel='nn23nlo'
      fixed_ren_scale=.false.
      fixed_fac_scale=.false.
      fixed_QES_scale=.false.
      dynamical_scale_choice=-1
      jetalgo=1d0
      jetradius=1d0
      maxjetflavor=5
      if (fixture.eq.'four') maxjetflavor=4
      shower_scale_factor=1d0
      ebeam=6500d0
      deltar_lattice=.true.
      deltar_label_average=.true.
      deltar_isr_control=3
      deltar_kernel=2
      deltar_ratio=1.5d0
      deltar_qcut=1d0
      deltar_density=1d0
      deltar_run_hard=.false.
      deltar_running=.true.
      deltar_sudakov_remnant=.true.
      deltar_screen=1
      deltar_pt0=2d0
      deltar_project=.false.
      deltar_dipoles=.false.
      deltar_pdf=.true.
      deltar_ordering=2
      deltar_shared=0d0
      deltar_ordered=.false.
      deltar_fsr_ptmin=0d0
      deltar_isr_cover=.true.
      deltar_isr_restore=.true.
      deltar_hf_guard=.true.
      deltar_born_scales=.false.
      deltar_evolution=merge(3,1,fixture.eq.'rho')
      deltar_isr_shape=2
      if (fixture.eq.'kernel') deltar_kernel=1
      mcatnlo_delta=fxfx_delta
      if (fixture.eq.'unopted') fxfx_delta=.false.
      born_spreading=.false.
      delta_scalar_h=fixture.eq.'scalar_h'
      FKSExplicitSum=fixture.ne.'sum'
      MCExplicitKLSum=.false.
      if (fixture.eq.'kl'.or.fixture.eq.'step0_kl') MCExplicitKLSum=.not.MCExplicitKLSum
      imode=merge(0,1,fixture.eq.'step0_kl')
      ixi_i=merge(4,2,deltar_mode.eq.3)
      iy_ij=ixi_i
      iphi_i=ixi_i/2
      if (fixture.eq.'folds') ixi_i=1
      include 'gate.inc'
      call set_fxfx_grid_marker()
      if (fxfx_delta) then
         if (any(marker.ne.[merge(8,7,core.eq.6),deltar_mode,njet,transfer(ptj,[0,0])]))
     $       error stop 'wrong joint marker'
      else
         if (any(native_fxfx_marker.ne.[merge(6,5,core.eq.6),nexternal,transfer(ptj,[0,0])]))
     $       error stop 'wrong native marker'
      endif
      call setup_event_attributes()
      if (nattr.ne.2.or.npnlo.ne.njet.or.nplo.ne.-1.or.nfksprocess.ne.1)
     $    error stop 'wrong light-jet count or changed sector'
      print *,'PASS ',trim(fixture)
      end

      subroutine fks_inc_chooser()
      end

      double precision function get_mass_from_id(i)
      implicit none
      integer i
      character*16 fixture
      common /fixture/ fixture
      get_mass_from_id=0d0
      if (abs(i).eq.6.and.fixture.ne.'massless') get_mass_from_id=173d0
      if (i.eq.-6.and.fixture.eq.'different') get_mass_from_id=172d0
      if (abs(i).eq.5.and.fixture.eq.'bottom') get_mass_from_id=4.8d0
      end

      integer function get_spin(i)
      implicit none
      integer i
      character*16 fixture
      common /fixture/ fixture
      get_spin=merge(1,2,fixture.eq.'scalar')
      end

      integer function get_color(i)
      implicit none
      integer i
      character*16 fixture
      common /fixture/ fixture
      get_color=sign(merge(8,3,fixture.eq.'octet'),i)
      end
