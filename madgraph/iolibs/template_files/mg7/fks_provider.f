c The matrix-element blocks of the FKS integrand from the Fortran of an
c aMC@NLO output, for madgraph/mg7/nlo/provider.py, the Fortran provider
c of the FKS integrand of madspace. It is linked in a P* directory as
c check_poles (the objects of madevent_mintFO without its driver) and
c serves requests over two pipes, whose file descriptors are its two
c arguments. With the arguments worker, a P* directory and a param_card
c it is a worker process of the UMAMI libraries of that directory
c (fks_provider_umami.cpp), which passes the momenta and the values
c through shared memory (provider_worker_point). Every block is taken
c with the strong coupling g = 1, so that each split-order position
c carries no power of g. The answers are those of the calls that sigint
c of driver_mintFO.f and fks_integrand_dump.f make:
c - REAL: smatrix_real_frame at the event of one FKS configuration,
c   amp_split per position.
c - BORN: sborn_frame at the Born with the azimuthal part of the
c   configuration, amp_split per position (the Born orders), the
c   counterterm parts amp_split_cnt(:,1:2,:) and amp2 of the Born
c   diagrams of the channels (mapconfig(:,0)).
c - LINKS: sborn_sf_frame for the given pairs of legs of the real
c   process of one configuration, amp_split_soft per position.
c - VIRTUAL: sloopmatrixhel_thres of MadLoop at the Born with mu_R given,
c   the finite part, the poles and the accuracy per position, for the
c   orders of the NLO, with the return code of MadLoop, and with tagged
c   photons and QED corrections the change between alpha(0) and G_mu of
c   their couplings (get_virtual_a0Gmu_conv), as BinothLHA adds it.
c - CHANNELS: the Born configurations (born_conf.inc, born_props.inc),
c   per configuration its diagram, for each propagator its two daughters,
c   sprop and tprid, then the masses and widths of the propagators, as
c   write_born_forest of fks_kinematics_dump.f writes them.
c - COUPLINGS: the number of tagged photons (get_n_tagged_photons), the QED
c   coupling gal(1)^2 / (4 pi) of the counterterms, and for the given
c   powers of e the factor of a contribution with tagged photons
c   (get_rescale_alpha_factor), by which add_wgt multiplies its weight.
c - SCALE: the reference scale of the user (user_dynamical_scale of
c   dummy_fct.f) at kinematics of the real process, for
c   dynamical_scale_choice 0 and 10.
c - EXTRA: extra_cnt_frame at the Born of a configuration with an extra
c   counterterm (born_cnt_<n>.f, the Born of the other mother of a quark
c   pair), its counterterm parts amp_split_cnt(:,1:2,:), as sborncol_fsr
c   and sborncol_isr of fks_singular.f take them.
c - EWSUDAKOV_INFO: whether the output has the Sudakov approximation of
c   the EW corrections (--ewsudakov), its sizes, the base amplitude of
c   each helicity combination of the Born and of each interference, and
c   its parameters (fks_provider_ewsudakov.f).
c - EWSUDAKOV: the matrix elements of the Sudakov approximation per
c   helicity combination at the Born of one configuration, those that
c   sudakov_wrapper of ewsudakov_wrapper.f takes, for EWSudakov of
c   madspace.
c - EWSUDAKOV_WEIGHTS: the weights of compute_ewsudakov of fks_singular.f
c   at the Born of one configuration and a renormalization scale per
c   point, for the tests.
c - FLOWS: the number of colour flows of the Born and per point jamp2 of
c   sborn_frame, the weights of the colour flows with which MC@NLO picks
c   the flow of the Born (mc_born_flow_weight of mc_native_runtime.f).
c - MC_SCALE: the reference scale of the shower of MC@NLO at Born
c   kinematics with their integration channels (get_global_ref_scale of
c   scale_module.f90), the smallest scale of cluster_and_reweight with
c   for_mcatnlo_scale along the Born configurations, or with an FKS
c   configuration as argument at kinematics of its real process (p_ev)
c   along its real configurations, as for the H events.
c - REAL_CHANNELS: the configurations of the real process of an FKS
c   configuration (iforest, sprop, tprid, pmass and pwidth of
c   c_configurations, as fill_configurations_common sets them), in the
c   layout of CHANNELS, then real_from_born_conf of the configuration,
c   the real configuration of each Born configuration.
c - CLASS (17): the FKS configuration of the blocks that depend on none
c   (1 without it). With merged flavors (nlo_flavor_grouping) the
c   configurations are those of several Borns, the flavor classes of
c   fks_configurations.json, and a server serves one of them.
c A request is three integers (command, number of points, argument)
c then its data, an answer is a status (0 for success) then its data,
c all in the native byte order. Command 0 stops the server, 1 gives
c the sizes and the orders of the split-order positions.
      module fks_provider_io
      use iso_c_binding
      implicit none
      integer(c_int) fd_in,fd_out
      integer :: first_configuration=1
      interface
         function c_read(fd,buf,n) bind(C,name='read')
         import c_int,c_ptr,c_size_t,c_long
         integer(c_int),value :: fd
         type(c_ptr),value :: buf
         integer(c_size_t),value :: n
         integer(c_long) c_read
         end function c_read
         function c_write(fd,buf,n) bind(C,name='write')
         import c_int,c_ptr,c_size_t,c_long
         integer(c_int),value :: fd
         type(c_ptr),value :: buf
         integer(c_size_t),value :: n
         integer(c_long) c_write
         end function c_write
      end interface
      contains
      subroutine transfer_bytes(buf,nbytes,reading)
      type(c_ptr) buf
      integer(c_size_t) nbytes,done
      integer(c_long) got
      logical reading
      integer(c_int8_t),pointer :: bytes(:)
      if (nbytes.eq.0) return
      call c_f_pointer(buf,bytes,[nbytes])
      done=0
      do while (done.lt.nbytes)
         if (reading) then
            got=c_read(fd_in,c_loc(bytes(done+1)),nbytes-done)
         else
            got=c_write(fd_out,c_loc(bytes(done+1)),nbytes-done)
         endif
         if (got.le.0) then
            write (*,*) 'fks_provider: the pipe closed'
            stop 1
         endif
         done=done+got
      enddo
      end subroutine transfer_bytes
      subroutine read_ints(n,values)
      integer n
      integer(c_int32_t),target :: values(n)
      call transfer_bytes(c_loc(values),int(4*n,c_size_t),.true.)
      end subroutine read_ints
      subroutine read_reals(n,values)
      integer n
      real(c_double),target :: values(n)
      call transfer_bytes(c_loc(values),int(8*n,c_size_t),.true.)
      end subroutine read_reals
      subroutine write_ints(n,values)
      integer n
      integer(c_int32_t),target :: values(n)
      call transfer_bytes(c_loc(values),int(4*n,c_size_t),.false.)
      end subroutine write_ints
      subroutine write_reals(n,values)
      integer n
      real(c_double),target :: values(n)
      call transfer_bytes(c_loc(values),int(8*n,c_size_t),.false.)
      end subroutine write_reals
      subroutine write_status(status)
      integer status
      integer(c_int32_t) values(1)
      values(1)=status
      call write_ints(1,values)
      end subroutine write_status
      end module fks_provider_io


      program fks_provider
      use fks_provider_io
      implicit none
      integer(c_int32_t) header(3)
      character*1024 arg,param_card
      call get_command_argument(1,arg)
      if (arg.eq.'worker') then
         call get_command_argument(2,arg)
         call get_command_argument(3,param_card)
c does not return
         call fks_worker_run(trim(arg)//c_null_char,param_card)
      endif
      read (arg,*) fd_in
      call get_command_argument(2,arg)
      read (arg,*) fd_out
      call provider_init('param_card.dat')
      do
         call read_ints(3,header)
         select case (header(1))
         case (0)
            exit
         case (1)
            call provider_info
         case (2)
            call provider_real(header(2),header(3))
         case (3)
            call provider_born(header(2),header(3))
         case (4)
            call provider_links(header(2),header(3))
         case (5)
            call provider_virtual(header(2),header(3))
         case (6)
            call provider_channels
         case (7)
            call provider_extra(header(2),header(3))
         case (8)
            call provider_couplings(header(2))
         case (9)
            call provider_scale(header(2))
         case (10)
            call provider_ewsudakov_info
         case (11)
            call provider_ewsudakov(header(2),header(3))
         case (12)
            call provider_ewsudakov_weights(header(2),header(3))
         case (13)
            call provider_flows(header(2),header(3))
         case (14)
            call provider_mc_scale(header(2),header(3))
         case (15)
            call provider_real_channels(header(3))
         case (17)
            call provider_first_configuration(header(3))
            call write_status(0)
         case default
            call write_status(1)
         end select
      enddo
      end


c The setup of init_test_limits of test_soft_col_limits.f at fixed
c order, with g = 1.
      subroutine provider_init(param_card)
      use FKSParams, only: FKSParamReader,paramFileName,
     $     print_fks_isr_mapping,configure_fxfx_sudakov
      use mint_module
      use process_module
      use scale_module
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'run.inc'
      include 'born_nhel.inc'
      include 'genps.inc'
      include 'coupl.inc'
      character*(*) param_card
      logical Hevents
      common/SHevents/Hevents
      nlo_ps=.false.
      fixed_order=.true.
      call setrun
      call FKSParamReader(paramFileName,.true.,.false.)
      call configure_fxfx_sudakov(ickkw,nlo_ps,shower_mc,.true.)
      call print_fks_isr_mapping(nlo_ps,shower_mc)
      call setpara(param_card)
      call setcuts
      call fill_configurations_common
      call check_amp_split
      call init_process_module_global(shower_mc,'all ',nexternal
     $     ,nincoming,mcatnlo_delta,ebeam(1)+ebeam(2),max_bcol,maxflow
     $     ,ickkw)
      call init_process_module_nbody_wrapper()
      call init_scale_module(nexternal,shower_scale_factor,fks_configs
     $     ,1)
      Hevents=.true.
      g=1d0
      call update_as_param()
      end


c The configuration of the FKS integrand, as sigint sets it for the
c n+1-body contributions.
c The FKS configuration nfks, or for nfks=0 that of the blocks that
c depend on none, which provider_first_configuration sets.
      subroutine provider_configuration(nfks)
      use fks_provider_io, only: first_configuration
      implicit none
      integer nfks,dum
      if (nfks.gt.0) then
         call update_fks_dir(nfks)
      else
         call update_fks_dir(first_configuration)
      endif
      call init_process_module_n1body_wrapper(dum)
      end


      subroutine provider_first_configuration(nfks)
      use fks_provider_io, only: first_configuration
      implicit none
      integer nfks
      first_configuration=nfks
      end


      subroutine provider_info
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'orders.inc'
      double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs)
      double precision pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
      integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer sprop(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer tprid(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer mapconfig(0:lmaxconfigs,0:fks_configs)
      common /c_configurations/pmass,pwidth,iforest,sprop,tprid
     $     ,mapconfig
      integer(c_int32_t) values(9+(amp_split_size+2)*nsplitorders)
      integer orders(nsplitorders),iamp,k,i
      values(1:9)=[nexternal,nincoming,amp_split_size
     $     ,amp_split_size_born,nsplitorders,qcd_pos,qed_pos
     $     ,fks_integrated,mapconfig(0,0)]
      i=9
      do iamp=1,amp_split_size
         call amp_split_pos_to_orders(iamp,orders)
         do k=1,nsplitorders
            values(i+k)=orders(k)
         enddo
         i=i+nsplitorders
      enddo
      values(i+1:i+nsplitorders)=born_orders
      values(i+nsplitorders+1:i+2*nsplitorders)=nlo_orders
      call write_status(0)
      call write_ints(size(values),values)
      end


c The real per split-order position at count events of configuration
c nfks, the momenta in the order of its real process.
      subroutine provider_real(count,nfks)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      integer count,nfks,k
      double precision, allocatable :: p(:,:,:),out(:,:)
      allocate(p(0:3,nexternal,count),out(amp_split_size,count))
      call read_reals(4*nexternal*count,p)
      call provider_configuration(nfks)
      do k=1,count
         call provider_real_point(p(0,1,k),out(1,k))
      enddo
      call write_status(0)
      call write_reals(amp_split_size*count,out)
      deallocate(p,out)
      end


      subroutine provider_real_point(p,out)
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      double precision p(0:3,nexternal),out(amp_split_size),wme
      call smatrix_real_frame(p,wme)
      out=amp_split(1:amp_split_size)
      end


c The Born at count Born kinematics, with the azimuthal part of
c configuration nfks: per point amp_split, amp_split_cnt (real and
c imaginary parts in the order of memory) and amp2 of the Born
c diagrams of the channels.
      subroutine provider_born(count,nfks)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      integer count,nfks,k,width,provider_born_width
      external provider_born_width
      double precision, allocatable :: p(:,:,:),out(:,:)
      width=provider_born_width()
      allocate(p(0:3,nexternal-1,count),out(width,count))
      call read_reals(4*(nexternal-1)*count,p)
      call provider_configuration(nfks)
      do k=1,count
         call provider_born_point(p(0,1,k),out(1,k))
      enddo
      call write_status(0)
      call write_reals(width*count,out)
      deallocate(p,out)
      end


      integer function provider_born_width()
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'orders.inc'
      double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs)
      double precision pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
      integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer sprop(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer tprid(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer mapconfig(0:lmaxconfigs,0:fks_configs)
      common /c_configurations/pmass,pwidth,iforest,sprop,tprid
     $     ,mapconfig
      provider_born_width=amp_split_size*(1+4*nsplitorders)
     $     +mapconfig(0,0)
      end


c One point of provider_born, provider_born_width values.
      subroutine provider_born_point(p,out)
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'orders.inc'
      double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs)
      double precision pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
      integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer sprop(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer tprid(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer mapconfig(0:lmaxconfigs,0:fks_configs)
      common /c_configurations/pmass,pwidth,iforest,sprop,tprid
     $     ,mapconfig
      double precision amp2(ngraphs),jamp2(0:ncolor)
      common/to_amps/amp2,jamp2
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      double precision p(0:3,nexternal-1),out(*),wme
      integer i,size_cnt
      size_cnt=4*amp_split_size*nsplitorders
      calculatedBorn=.false.
      call sborn_frame(p,wme)
      out(1:amp_split_size)=amp_split(1:amp_split_size)
      out(amp_split_size+1:amp_split_size+size_cnt)=
     $     transfer(amp_split_cnt,0d0,size_cnt)
      do i=1,mapconfig(0,0)
         out(amp_split_size+size_cnt+i)=amp2(mapconfig(i,0))
      enddo
      end


c The weights of the colour flows of the Born at count Born kinematics:
c the number of colour flows, then per point jamp2(1:ncolor) of
c sborn_frame (with the configuration nfks, which does not change them).
      subroutine provider_flows(count,nfks)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      double precision amp2(ngraphs),jamp2(0:ncolor)
      common/to_amps/amp2,jamp2
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      integer count,nfks,k
      integer(c_int32_t) values(1)
      double precision, allocatable :: p(:,:,:),out(:,:)
      double precision wme
      allocate(p(0:3,nexternal-1,count),out(ncolor,count))
      call read_reals(4*(nexternal-1)*count,p)
      call provider_configuration(nfks)
      do k=1,count
         calculatedBorn=.false.
         call sborn_frame(p(0,1,k),wme)
         out(:,k)=jamp2(1:ncolor)
      enddo
      call write_status(0)
      values(1)=ncolor
      call write_ints(1,values)
      call write_reals(ncolor*count,out)
      deallocate(p,out)
      end


c The reference scale of the shower of MC@NLO at count Born kinematics,
c each with its integration channel (this_config), as
c get_global_ref_scale of scale_module.f90 takes it from
c cluster_and_reweight for the n-body kinematics, or with nfks > 0 at
c count kinematics of the real process of FKS configuration nfks (p_ev)
c for the n+1-body kinematics of its H events.
      subroutine provider_mc_scale(count,nfks)
      use fks_provider_io
      use fks_phase_space_data, only: p_born,p_ev
      implicit none
      include 'nexternal.inc'
      integer this_config
      common/to_mconfigs/this_config
      integer count,nfks,k,nscales,need_matching(nexternal),next
      integer(c_int32_t), allocatable :: configs(:)
      double precision, allocatable :: p(:,:,:),out(:)
      double precision scales(0:nexternal),fac_scale(2),sudakov
     $     ,expanded_sudakov
      next=nexternal-1
      if (nfks.gt.0) next=nexternal
      allocate(p(0:3,next,count),configs(count),out(count))
      call read_reals(4*next*count,p)
      call read_ints(count,configs)
      call provider_configuration(nfks)
      do k=1,count
         this_config=configs(k)
         if (nfks.gt.0) then
            p_ev(0:3,1:nexternal)=p(0:3,1:nexternal,k)
            call cluster_and_reweight(nfks,sudakov,expanded_sudakov
     $           ,nscales,scales(0),fac_scale(1),need_matching,.true.)
         else
            p_born(0:3,1:nexternal-1)=p(0:3,1:nexternal-1,k)
            call cluster_and_reweight(-1,sudakov,expanded_sudakov
     $           ,nscales,scales(0),fac_scale(1),need_matching,.true.)
         endif
         out(k)=minval(scales(0:nscales))
      enddo
      call write_status(0)
      call write_reals(count,out)
      deallocate(p,configs,out)
      end


c The reference scale of the user at count kinematics of the real process
c (nexternal momenta, in the partonic center-of-mass frame as sigint takes
c them).
      subroutine provider_scale(count)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      integer count,k
      double precision, allocatable :: p(:,:,:),out(:)
      double precision user_dynamical_scale
      external user_dynamical_scale
      allocate(p(0:3,nexternal,count),out(count))
      call read_reals(4*nexternal*count,p)
      do k=1,count
         out(k)=user_dynamical_scale(p(0,1,k))
      enddo
      call write_status(0)
      call write_reals(count,out)
      deallocate(p,out)
      end


c The number of tagged photons, the QED coupling and the factors of the
c contributions with tagged photons for count powers of e.
      subroutine provider_couplings(count)
      use fks_provider_io
      implicit none
      include 'coupl.inc'
      integer count,k
      integer(c_int32_t) ntag(1)
      integer(c_int32_t), allocatable :: powers(:)
      double precision, allocatable :: out(:)
      integer get_n_tagged_photons
      double precision get_rescale_alpha_factor
      external get_n_tagged_photons,get_rescale_alpha_factor
      double precision pi
      parameter (pi=3.1415926535897932385d0)
      allocate(powers(count),out(count+1))
      call read_ints(count,powers)
      call provider_configuration(0)
      ntag(1)=get_n_tagged_photons()
      out(1)=abs(gal(1))**2/(4d0*pi)
      do k=1,count
         out(k+1)=get_rescale_alpha_factor(ntag(1),powers(k))
      enddo
      call write_status(0)
      call write_ints(1,ntag)
      call write_reals(count+1,out)
      deallocate(powers,out)
      end


c Whether the output has the Sudakov approximation of the EW corrections:
c five integers (one with it, the number of helicity combinations of the
c Born and of interferences, has_lo1 and has_lo2), with it then the base
c amplitude of each helicity combination and of each interference and
c nine parameters.
      subroutine provider_ewsudakov_info
      use fks_provider_io
      implicit none
      integer(c_int32_t) sizes(5)
      integer(c_int32_t), allocatable :: bases(:)
      double precision parameters(9)
      integer ncomb,nint
      call provider_sdk_sizes(sizes)
      call write_status(0)
      call write_ints(5,sizes)
      if (sizes(1).eq.0) return
      ncomb=sizes(2)
      nint=sizes(3)
      allocate(bases(ncomb+nint))
      call provider_sdk_info(ncomb,nint,bases(1),bases(ncomb+1),
     $     parameters)
      call write_ints(ncomb+nint,bases)
      call write_reals(9,parameters)
      deallocate(bases)
      end


c The matrix elements of the Sudakov approximation at count Born
c kinematics of configuration nfks (in the partonic center-of-mass
c frame), per point those of provider_sdk_evaluate, status 2 for an
c output without it.
      subroutine provider_ewsudakov(count,nfks)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      integer count,nfks,k,width
      integer(c_int32_t) sizes(5)
      double precision, allocatable :: p(:,:,:),out(:,:)
      call provider_sdk_sizes(sizes)
      width=8*sizes(2)+2*sizes(3)*sizes(2)
      allocate(p(0:3,nexternal-1,count),out(max(width,1),count))
      call read_reals(4*(nexternal-1)*count,p)
      if (sizes(1).eq.0) then
         call write_status(2)
         deallocate(p,out)
         return
      endif
      call provider_configuration(nfks)
      do k=1,count
         call provider_sdk_evaluate(p(0,1,k),sizes(2),sizes(3),out(1,k))
      enddo
      call write_status(0)
      call write_reals(width*count,out)
      deallocate(p,out)
      end


c The weights of compute_ewsudakov at count Born kinematics of
c configuration nfks (in the partonic center-of-mass frame) and a
c renormalization scale per point, per point those of
c provider_sdk_weights (per sud_mod the weight at the NLO order of the
c LO1 and the sum of the others), status 2 for an output without it.
      subroutine provider_ewsudakov_weights(count,nfks)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      integer count,nfks,k
      integer(c_int32_t) sizes(5)
      double precision, allocatable :: p(:,:,:),scales(:),out(:,:)
      allocate(p(0:3,nexternal-1,count),scales(count),out(4,count))
      call read_reals(count,scales)
      call read_reals(4*(nexternal-1)*count,p)
      call provider_sdk_sizes(sizes)
      if (sizes(1).eq.0) then
         call write_status(2)
         deallocate(p,scales,out)
         return
      endif
      call provider_configuration(nfks)
      do k=1,count
         call provider_sdk_weights(p(0,1,k),scales(k),out(1,k))
      enddo
      call write_status(0)
      call write_reals(4*count,out)
      deallocate(p,scales,out)
      end


c The counterterm parts amp_split_cnt of the Born of the extra counterterm
c of configuration nfks at count Born kinematics (real and imaginary parts
c in the order of memory), status 2 for a configuration without one.
      subroutine provider_extra(count,nfks)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      integer iextra_cnt,isplitorder_born,isplitorder_cnt
      common /c_extra_cnt/iextra_cnt,isplitorder_born,isplitorder_cnt
      integer count,nfks,k,size_cnt
      double precision, allocatable :: p(:,:,:),out(:,:)
      size_cnt=4*amp_split_size*nsplitorders
      allocate(p(0:3,nexternal-1,count),out(size_cnt,count))
      call read_reals(4*(nexternal-1)*count,p)
      call provider_configuration(nfks)
      if (iextra_cnt.le.0) then
         call write_status(2)
         deallocate(p,out)
         return
      endif
      do k=1,count
         call provider_extra_point(p(0,1,k),out(1,k))
      enddo
      call write_status(0)
      call write_reals(size_cnt*count,out)
      deallocate(p,out)
      end


      subroutine provider_extra_point(p,out)
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      integer iextra_cnt,isplitorder_born,isplitorder_cnt
      common /c_extra_cnt/iextra_cnt,isplitorder_born,isplitorder_cnt
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      double precision p(0:3,nexternal-1)
      double precision out(4*amp_split_size*nsplitorders)
      double complex cnts(2,nsplitorders)
      calculatedBorn=.false.
      call extra_cnt_frame(p,iextra_cnt,cnts)
      out=transfer(amp_split_cnt,0d0,size(out))
      end


c The colour- or charge-linked Borns of sborn_sf at count Born
c kinematics for npairs pairs of legs of the real process of
c configuration nfks (that sbornsoft takes, fks_j_from_i of i_fks),
c amp_split_soft per pair.
      subroutine provider_links(count,npairs)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      double precision amp_split_soft(amp_split_size)
      common /to_amp_split_soft/amp_split_soft
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      integer count,npairs,k,l
      integer(c_int32_t) nfks(1)
      integer(c_int32_t), allocatable :: pairs(:,:)
      double precision, allocatable :: p(:,:,:),out(:,:,:)
      double precision wme
      allocate(pairs(2,npairs),p(0:3,nexternal-1,count)
     $     ,out(amp_split_size,npairs,count))
      call read_ints(1,nfks)
      call read_ints(2*npairs,pairs)
      call read_reals(4*(nexternal-1)*count,p)
      call provider_configuration(nfks(1))
      do k=1,count
         calculatedBorn=.false.
         call sborn_frame(p(0,1,k),wme)
         do l=1,npairs
            call sborn_sf_frame(p(0,1,k),pairs(1,l),pairs(2,l),wme)
            out(:,l,k)=amp_split_soft(1:amp_split_size)
         enddo
      enddo
      call write_status(0)
      call write_reals(amp_split_size*npairs*count,out)
      deallocate(pairs,p,out)
      end


c The virtual of MadLoop at count Born kinematics, each with its
c renormalization scale (the scale of the finite part), summed over
c helicities, or for sampled=1 with a random number per point that picks
c one of them (provider_pick_helicity): per point the return code of
c MadLoop, then per split-order position the finite part, the single and
c double poles and the accuracy MadLoop estimates, zero outside the
c orders of the NLO. Without the pole check of BinothLHA. The points of
c an output with C++ matrix elements go to its library together (see
c provider_worker_record).
      subroutine provider_virtual(count,sampled)
      use fks_provider_io
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      integer count,sampled,k,ret_code
      double precision accuracy
      logical recording
      double precision, allocatable :: p(:,:,:),out(:,:,:),scales(:)
     $     ,random(:)
      integer(c_int32_t), allocatable :: codes(:)
      allocate(scales(count),p(0:3,nexternal-1,count),random(count)
     $     ,out(4,amp_split_size,count),codes(count))
      call read_reals(count,scales)
      call read_reals(4*(nexternal-1)*count,p)
      random=-1d0
      if (sampled.eq.1) call read_reals(count,random)
      call provider_configuration(0)
      call provider_virtual_recording(.true.,recording)
      if (recording) then
         do k=1,count
            call provider_virtual_point(p(0,1,k),scales(k),random(k)
     $           ,ret_code,accuracy,out(1,1,k))
         enddo
         call provider_virtual_recording(.false.,recording)
      endif
      do k=1,count
         call provider_virtual_point(p(0,1,k),scales(k),random(k)
     $        ,ret_code,accuracy,out(1,1,k))
         codes(k)=ret_code
      enddo
      call write_status(0)
      call write_ints(count,codes)
      call write_reals(4*amp_split_size*count,out)
      deallocate(scales,p,random,out,codes)
      end


c The helicity ihel of the virtual for a random number in [0,1) and the
c weight of its virtual, which averages over the random numbers to the
c sum over helicities, as PickHelicityMC of BinothLHA: the probabilities
c are those of the squared Born amplitudes in the frame of the matrix
c elements, with the same share for each squared order. For one helicity
c MadLoop does not average over the two helicities of each beam. The sum
c (ihel=-1, weight 1) for a negative number, for a decay, for fewer
c independent helicities than min_helicities or NHelForMCoverHels of
c FKS_params.dat (none is sampled for -1) and where the Born does not have
c the equal helicities of MadLoop's filter. With fewer helicities the sum
c takes hardly longer than one of them, whose virtual spreads more: at
c the same precision sampling takes 1.2 times as long for the 5 of
c g g > t t~, 1.7 to 2 times for the 8 of p p > e+ e- j, but 0.35 to 0.5
c times for the 16 and 32 of p p > t t~ j.
      subroutine provider_pick_helicity(p,random,ihel,weight)
      use FKSParams, only: NHelForMCoverHels
      implicit none
      include 'nexternal.inc'
      include 'born_nhel.inc'
      double precision p(0:3,nexternal-1),random,weight,wgt
      integer ihel,nsqso,good,min_helicities
      parameter (min_helicities=10)
      double precision wgt_hel(max_bhel)
      common/c_born_hel_split/wgt_hel
      integer hel(0:max_bhel),multiplicity(max_bhel)
      logical firsttime
      data firsttime/.true./
      save firsttime,hel,multiplicity
      ihel=-1
      weight=1d0
      if (random.lt.0d0 .or. nincoming.ne.2 .or.
     $     NHelForMCoverHels.lt.0) return
      if (firsttime) then
         firsttime=.false.
         call provider_helicity_filter(hel,multiplicity)
      endif
      if (hel(0).lt.max(NHelForMCoverHels,min_helicities)) return
      call sborn_hel(p,wgt)
      call get_nsqso_b(nsqso)
      call provider_pick(wgt_hel,nsqso,hel,multiplicity,random,good
     $     ,weight)
      if (good.eq.0) return
      ihel=hel(good)
      weight=dble(multiplicity(good))/(4d0*weight)
      end


c The index good in hel of the helicity that random picks and its
c probability, good=0 and probability=1 where there is none.
      subroutine provider_pick(wgt_hel,nsqso,hel,multiplicity,random
     $     ,good,probability)
      implicit none
      include 'born_nhel.inc'
      integer nsqso,hel(0:max_bhel),multiplicity(max_bhel),good,i,j
      double precision wgt_hel(nsqso,max_bhel),random,probability
      double precision total(nsqso),all,accum,prob(max_bhel)
      integer orders
      good=0
      probability=1d0
      orders=0
      prob=0d0
      do i=1,nsqso
         total(i)=0d0
         do j=1,hel(0)
            total(i)=total(i)+multiplicity(j)*wgt_hel(i,hel(j))
         enddo
         all=sum(wgt_hel(i,:))
         if (abs(total(i)-all).gt.1d-6*abs(all)) return
         if (total(i).le.0d0) cycle
         orders=orders+1
         do j=1,hel(0)
            prob(j)=prob(j)+multiplicity(j)*wgt_hel(i,hel(j))/total(i)
         enddo
      enddo
      if (orders.eq.0) return
      prob=prob/orders
      accum=0d0
      do j=1,hel(0)
         if (prob(j).le.0d0) cycle
         good=j
         accum=accum+prob(j)
         if (random.lt.accum) exit
      enddo
      probability=prob(good)
      end


c The independent helicities hel(1:hel(0)) of the virtual and how many
c each stands for, from the filter that MadLoop writes at its first
c points, as BinothLHA reads it (integers, or T and F of the loop output
c that is not optimized). None if there is no such file. Its name has the
c number of the flavor where MadLoop has one filter per flavor, which is
c found from the files, as fks_info.inc of older outputs does not tell it.
      subroutine provider_helicity_filter(hel,multiplicity)
      implicit none
      include 'nexternal.inc'
      include 'born_nhel.inc'
      integer hel(0:max_bhel),multiplicity(max_bhel),i,ios
      integer value(max_bhel)
      character*1 flags(max_bhel)
      character*50 path
      integer provider_loop_flavor
      external provider_loop_flavor
      hel(0)=0
      write (path,'(a,i0,a)') './MadLoop5_resources/HelFilter_'
     $     ,provider_loop_flavor(),'.dat'
      open (unit=67,file='./MadLoop5_resources/HelFilter.dat',
     $     status='old',action='read',iostat=ios)
      if (ios.ne.0) open (unit=67,file=trim(path),
     $     status='old',action='read',iostat=ios)
      if (ios.ne.0) return
      read (67,*,iostat=ios) value
      if (ios.ne.0) then
         rewind (67)
         read (67,*,iostat=ios) flags
         value=0
         if (ios.eq.0) where (flags.eq.'T') value=1
      endif
      close (67)
      do i=1,max_bhel
         if (value(i).le.0) cycle
         hel(0)=hel(0)+1
         hel(hel(0))=i
         multiplicity(hel(0))=value(i)
      enddo
      end


c One point of provider_virtual, with the accuracy of the sum of the
c split orders of MadLoop.
      subroutine provider_virtual_point(p,ren_scale,random,ret_code
     $     ,accuracy,out)
      use FKSParams, only: PrecisionVirtualAtRunTime
      implicit none
      include 'nexternal.inc'
      include 'coupl.inc'
      include 'orders.inc'
      double precision p(0:3,nexternal-1),ren_scale,random,weight
      double precision accuracy
      double precision out(4,amp_split_size)
      double precision qes2
      common /coupl_es/ qes2
      logical updateloop
      common /to_updateloop/updateloop
      integer i,j,ret_code,amp_orders(nsplitorders),pos
      integer nsqso,MLResArrayDim,ntagph,qed_pow_b,ihel
      integer getordpowfromindex_ml5,orders_to_amp_split_pos
      integer get_n_tagged_photons
      double precision get_virtual_a0Gmu_conv,born_wgt
      external get_n_tagged_photons,get_virtual_a0Gmu_conv
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      double precision pf(0:3,nexternal-1)
      integer ids(nexternal-1)
      double precision, allocatable, save :: virt_wgts(:,:)
      double precision, allocatable, save :: accuracies(:)
      logical, allocatable, save :: keep_order(:)
      logical firsttime
      data firsttime/.true./
      save firsttime,nsqso,MLResArrayDim,ntagph
      if (firsttime) then
         firsttime=.false.
c the tagged photons of the Born, those of every configuration
         ntagph=get_n_tagged_photons()
         call set_forbid_hel_doublecheck(.true.)
         call get_nsqso_loop(nsqso)
         call get_answer_dimension(MLResArrayDim)
         allocate(accuracies(0:nsqso),virt_wgts(0:3,0:MLResArrayDim)
     $        ,keep_order(nsqso))
         call force_stability_check(.true.)
         call collier_compute_uv_poles(.true.)
         call collier_compute_ir_poles(.true.)
         do i=1,nsqso
            keep_order(i)=.true.
            do j=1,nsplitorders
               if (getordpowfromindex_ml5(j,i).gt.nlo_orders(j))
     $              keep_order(i)=.false.
            enddo
         enddo
      endif
      call get_frame_mask_born(ids)
      out=0d0
c the couplings of the loops as well, as BinothLHA updates them
      mu_r=ren_scale
      qes2=ren_scale**2
      updateloop=.true.
      call update_as_param()
      updateloop=.false.
      call boost_to_me_frame(p,nexternal-1,ids,pf)
      call provider_pick_helicity(pf,random,ihel,weight)
      call provider_loop(pf,ihel,virt_wgts
     $     ,PrecisionVirtualAtRunTime,accuracies,ret_code)
      accuracy=accuracies(0)
      do i=1,nsqso
         if (.not.keep_order(i)) cycle
         do j=1,nsplitorders
            amp_orders(j)=getordpowfromindex_ml5(j,i)
         enddo
         pos=orders_to_amp_split_pos(amp_orders)
         out(1:3,pos)=weight*virt_wgts(1:3,i)
         out(4,pos)=accuracies(i)
      enddo
c the change of scheme of the couplings of tagged photons, per Born order
c at the order of its QED correction
      if (ntagph.ne.0 .and. qed_pos.gt.0) then
         calculatedBorn=.false.
         call sborn_frame(p,born_wgt)
         do i=1,amp_split_size_born
            call amp_split_pos_to_orders(i,amp_orders)
            born_wgt=amp_split(i)
            qed_pow_b=amp_orders(qed_pos)
            amp_orders(qed_pos)=amp_orders(qed_pos)+2
            if (amp_orders(qed_pos).gt.nlo_orders(qed_pos)) cycle
            pos=orders_to_amp_split_pos(amp_orders)
            out(1,pos)=out(1,pos)+
     $           get_virtual_a0Gmu_conv(qed_pow_b,ntagph,0,born_wgt)
            out(2,pos)=out(2,pos)+
     $           get_virtual_a0Gmu_conv(qed_pow_b,ntagph,1,born_wgt)
         enddo
      endif
      end


c The requests of a worker process (fks_provider_worker.c, which calls
c these two): provider_worker_prepare sets the FKS configuration nfks of
c a request (0 for a block that depends on none), then
c provider_worker_point evaluates a block at one point. The blocks have
c the numbers of the commands above, and their rows are
c - REAL: the momenta of the real process, amp_split per position,
c - BORN: the momenta of the Born, the values of provider_born, jamp2 of
c   the colour flows, then amp_split_soft per position for each of the
c   npairs pairs of legs of the real process, as provider_links,
c - VIRTUAL: the momenta of the Born, the renormalization scale and the
c   random number of the helicity (negative for the sum), the return code
c   of MadLoop, then the values of provider_virtual,
c - EXTRA, SCALE and EWSUDAKOV: as provider_extra (for a configuration
c   with an extra counterterm), provider_scale and provider_ewsudakov,
c - MASSES (16): no input, the masses of the legs of the real process of
c   the configuration, or for nfks = 0 of the Born.
      subroutine provider_worker_prepare(nfks)
      implicit none
      integer nfks
      call provider_configuration(nfks)
      end


      subroutine provider_worker_point(block,nfks,npairs,pairs,in,out)
      use iso_c_binding
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'orders.inc'
      integer block,nfks,npairs,pairs(2,*)
      double precision in(*),out(*)
      double precision amp_split_soft(amp_split_size)
      common /to_amp_split_soft/amp_split_soft
      double precision amp2(ngraphs),jamp2(0:ncolor)
      common/to_amps/amp2,jamp2
      double precision user_dynamical_scale,wme
      integer provider_born_width
      external user_dynamical_scale,provider_born_width
      integer(c_int32_t) sizes(5)
      integer l,n,ret_code
      select case (block)
      case (2)
         call provider_real_point(in,out)
      case (3)
         call provider_born_point(in,out)
         n=provider_born_width()
         out(n+1:n+ncolor)=jamp2(1:ncolor)
         n=n+ncolor
         do l=1,npairs
            call sborn_sf_frame(in,pairs(1,l),pairs(2,l),wme)
            out(n+1:n+amp_split_size)=amp_split_soft
            n=n+amp_split_size
         enddo
      case (5)
         call provider_virtual_point(in,in(4*(nexternal-1)+1)
     $        ,in(4*(nexternal-1)+2),ret_code,out(2),out(3))
         out(1)=dble(ret_code)
      case (7)
         call provider_extra_point(in,out)
      case (9)
         out(1)=user_dynamical_scale(in)
      case (11)
         call provider_sdk_sizes(sizes)
         call provider_sdk_evaluate(in,sizes(2),sizes(3),out)
      case (16)
         call provider_masses(nfks,out)
      case default
         write (*,*) 'fks_provider: unknown block',block
         stop 1
      end select
      end


c The inputs of the virtual in count rows, before provider_worker_point
c evaluates them one after the other. The first pass over the points gives
c the calls of MadLoop's entry points without their answers, the library of
c an output with C++ matrix elements evaluates these together at the first
c call of the second pass, which gets the same values as from one call per
c point. No first pass with the MadLoop of a Fortran output.
      subroutine provider_worker_record(count,inputs,in)
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      integer count,inputs,i,ret_code
      double precision in(inputs,count),accuracy,out(4,amp_split_size)
      logical recording
      call provider_virtual_recording(.true.,recording)
      if (.not.recording) return
      do i=1,count
         call provider_virtual_point(in(1,i),in(4*(nexternal-1)+1,i)
     $        ,in(4*(nexternal-1)+2,i),ret_code,accuracy,out)
      enddo
      call provider_virtual_recording(.false.,recording)
      end


      subroutine provider_masses(nfks,mass)
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      integer nfks,i
      double precision mass(*),get_mass_from_id
      external get_mass_from_id
      integer idup(nexternal,maxproc),mothup(2,nexternal,maxproc),
     &     dummy(2,nexternal,maxflow),niprocs
      common /c_leshouche_inc/idup,mothup,dummy,niprocs
      if (nfks.eq.0) then
         call provider_born_masses(mass)
         return
      endif
      do i=1,nexternal
         mass(i)=get_mass_from_id(idup(i,1))
      enddo
      end


      subroutine provider_born_masses(mass)
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      integer i
      double precision mass(*),get_mass_from_id
      external get_mass_from_id
      integer idup(nexternal-1,maxproc)
      integer mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      do i=1,nexternal-1
         mass(i)=get_mass_from_id(idup(i,1))
      enddo
      end


c The Born configurations: their number and that of the propagators,
c then per configuration its diagram (mapconfig) and per propagator
c iforest(1:2), sprop and tprid, then per configuration and propagator
c the mass and the width.
      subroutine provider_channels
      use fks_provider_io
      implicit none
      include 'genps.inc'
      include 'nexternal.inc'
      include 'born_conf.inc'
      include 'coupl.inc'
      double precision pmass(-nexternal:0,lmaxconfigs)
      double precision pwidth(-nexternal:0,lmaxconfigs)
      integer pow(-nexternal:0,lmaxconfigs)
      integer i,k,branches,l
      integer(c_int32_t), allocatable :: ints(:)
      double precision, allocatable :: reals(:)
      pmass=0d0
      pwidth=0d0
      include 'born_props.inc'
      branches=nexternal-(2+nincoming)
      allocate(ints(2+mapconfig(0)*(1+4*branches))
     $     ,reals(2*branches*mapconfig(0)))
      ints(1)=mapconfig(0)
      ints(2)=branches
      l=2
      do i=1,mapconfig(0)
         ints(l+1)=mapconfig(i)
         l=l+1
         do k=-1,-branches,-1
            ints(l+1:l+4)=[iforest(1,k,i),iforest(2,k,i),sprop(k,i)
     $           ,tprid(k,i)]
            l=l+4
         enddo
      enddo
      l=0
      do i=1,mapconfig(0)
         do k=-1,-branches,-1
            reals(l+1:l+2)=[pmass(k,i),pwidth(k,i)]
            l=l+2
         enddo
      enddo
      call write_status(0)
      call write_ints(size(ints),ints)
      call write_reals(size(reals),reals)
      deallocate(ints,reals)
      end


c The configurations of the real process of FKS configuration nfks
c (c_configurations of fill_configurations_common) in the layout of
c provider_channels, then real_from_born_conf(:,nfks) for the Born
c configurations.
      subroutine provider_real_channels(nfks)
      use fks_provider_io
      implicit none
      include 'genps.inc'
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'real_from_born_configs.inc'
      double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs)
      double precision pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
      integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer sprop(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer tprid(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer mapconfig(0:lmaxconfigs,0:fks_configs)
      common /c_configurations/pmass,pwidth,iforest,sprop,tprid
     $     ,mapconfig
      integer nfks,i,k,branches,l,count
      integer(c_int32_t), allocatable :: ints(:)
      double precision, allocatable :: reals(:)
      if (nfks.lt.1 .or. nfks.gt.fks_configs) then
         call write_status(1)
         return
      endif
      count=mapconfig(0,nfks)
      branches=nexternal-(1+nincoming)
      allocate(ints(3+count*(1+4*branches)+mapconfig(0,0))
     $     ,reals(2*branches*count))
      ints(1)=count
      ints(2)=branches
      l=2
      do i=1,count
         ints(l+1)=mapconfig(i,nfks)
         l=l+1
         do k=-1,-branches,-1
            ints(l+1:l+4)=[iforest(1,k,i,nfks),iforest(2,k,i,nfks)
     $           ,sprop(k,i,nfks),tprid(k,i,nfks)]
            l=l+4
         enddo
      enddo
      ints(l+1)=mapconfig(0,0)
      l=l+1
      do i=1,mapconfig(0,0)
         ints(l+1)=real_from_born_conf(i,nfks)
         l=l+1
      enddo
      l=0
      do i=1,count
         do k=-1,-branches,-1
            reals(l+1:l+2)=[pmass(k,i,nfks),pwidth(k,i,nfks)]
            l=l+2
         enddo
      enddo
      call write_status(0)
      call write_ints(size(ints),ints)
      call write_reals(size(reals),reals)
      deallocate(ints,reals)
      end


c The wrappers of init_test_limits (test_soft_col_limits.f) for the
c process module, which this program links without that file.
      subroutine init_process_module_nbody_wrapper()
      use process_module
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      integer colour(1:nexternal-1),i,get_color
      external get_color
      double precision mass(1:nexternal-1),get_mass_from_id
      external get_mass_from_id
      logical valid_dipole(1:nexternal-1,1:nexternal-1,1:max_bcol)
      integer idup(nexternal-1,maxproc)
      integer mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      do i=1,nexternal-1
         mass(i)=get_mass_from_id(idup(i,1))
         colour(i)=get_color(idup(i,1))
      enddo
      valid_dipole=.false.
      call init_process_module_nbody(nexternal-1,mass,colour
     $     ,max_bcol,valid_dipole)
      end


      subroutine init_process_module_n1body_wrapper(dum)
      use process_module
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      integer colour(1:nexternal),i,get_color,dum
      double precision mass(1:nexternal),get_mass_from_id
      external get_color
      external get_mass_from_id
      logical valid_dipole(1:nexternal,1:nexternal)
      integer idup(nexternal,maxproc),mothup(2,nexternal,maxproc),
     &     dummy(2,nexternal,maxflow),niprocs
      common /c_leshouche_inc/idup,mothup,dummy,niprocs
      do i=1,nexternal
         mass(i)=get_mass_from_id(idup(i,1))
         colour(i)=get_color(idup(i,1))
      enddo
      valid_dipole=.false.
      call init_process_module_n1body(nexternal,mass,colour
     $     ,maxflow,valid_dipole)
      end
