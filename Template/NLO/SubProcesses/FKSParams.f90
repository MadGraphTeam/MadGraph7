!====================================================================
!
!  Define common block with all general parameters used by MadFKS 
!  See their definitions in the file FKS_params.dat.
!
!====================================================================
module FKSParams
  character(len=64), parameter ::  paramFileName='FKS_params.dat'
  integer,parameter :: maxContribsSelected=100, &
                       maxCouplingsSelected=100, &
                       maxContribType=15, &
                       maxCouplingTypes=20
  real*8 :: IRPoleCheckThreshold,Virt_fraction, PrecisionVirtualAtRunTime,Min_virt_fraction
  integer  :: NHelForMCoverHels,VetoedContributionTypes(0:maxContribsSelected), &
              SelectedContributionTypes(0:maxContribsSelected),QED_squared_selected, &
              SelectedCouplingOrders(maxCouplingTypes,0:maxCouplingsSelected), &
              QCD_squared_selected
  logical :: separate_flavour_configs,IncludeBornContributions,use_poly_virtual
  ! Native virtual surrogate: 0 = grid/polynomial, 1 = colour dipoles,
  ! 2 = colour dipoles and logarithms of all Born pairs (default).
  integer :: VirtTrickSurrogate=2
  logical :: MCExplicitKLSum=.false.
  logical :: MCSubtractionAtFixedFlow=.true.
  logical :: FKSExplicitSum=.true.
  logical :: FxFxPythia8FiniteTerms=.false.
  logical, private :: FxFxPythia8Matching=.false.
  integer :: FKSFinalRecoil=0
  integer :: FKSISRMapping=0
  ! Tiled S-event integral: learned sector radiation tile maps.
  logical :: FKSSectorLearning=.false.
  real*8 :: FKSSectorLearningBudget=0.20d0
  ! Negative weights (fold_tiling.f90). BornSpreading as written ('auto' or
  ! a logical): the run interface resolves it with the run_card's
  ! negweight_reduction and passes the result in run.inc (born_spreading,
  ! fold_auto_max, fold_tiling_on).
  character(len=16) :: BornSpreading='auto'
  ! Spread the soft-virtual S terms with a table of their own, learned
  ! together with the Born table (born_spreading.f90, spread mode 2).
  logical :: BornSpreadingVirtual=.false.
  ! Fold only the points whose Born hardness lies in a region chosen per
  ! job by the probes (fold_tiling.f90; negweight_reduction auto only).
  logical :: FoldBornDependent=.false.
  ! Stencil probes per job of the fold tiling and the automatic folding.
  integer :: FoldTilingProbes=200
  real*8 :: Pythia8MMaxGamma=10d0

contains

  subroutine FKSParamReader(filename, printParam, force)
    ! Reads the file 'filename' and sets the parameters found in that file.
    implicit none
    logical, save :: HasReadOnce=.False.,paramPrinted=.false.
    logical :: force,couldRead,printParam,budget_unreadable
    character(*) :: filename
    CHARACTER(len=64) :: buff
    include "orders.inc"
    integer :: i,j,ios
    couldRead=.False.
    budget_unreadable=.false.
    if (HasReadOnce.and..not.force) then
       goto 901
    endif
! Make sure to have default parameters if not set in the FKSParams.dat card
! (if it is an old one for instance)
    call DefaultFKSParam()
! Overwrite the default parameters from file:
    open(68, file=fileName, err=676, action='READ')
    do
       read(68,*,end=999) buff
       if(index(buff,'#').eq.1) then
          if (buff .eq. '#IRPoleCheckThreshold') then
             read(68,*,end=999) IRPoleCheckThreshold
             if (IRPoleCheckThreshold .lt. -1.01d0 ) then
                stop 'IRPoleCheckThreshold must be >= -1.0d0.'
             endif
          elseif (buff .eq. '#PrecisionVirtualAtRunTime') then
             read(68,*,end=999) PrecisionVirtualAtRunTime
             if (PrecisionVirtualAtRunTime .lt. -1.01d0 ) then
                stop 'PrecisionVirtualAtRunTime must be >= -1.0d0.'
             endif
          else if (buff .eq. '#NHelForMCoverHels') then
             read(68,*,end=999) NHelForMCoverHels
             if (NHelForMCoverHels .lt. -1) then
                stop 'NHelForMCoverHels must be >= -1.'
             endif
          else if (buff .eq. '#QCD^2==') then
             read(68,*,end=999) QCD_squared_selected
             if (QCD_squared_selected .lt. -1) then
                stop 'QCD_squared_selected must be >= -1.'
             endif
          else if (buff .eq. '#QED^2==') then
             read(68,*,end=999) QED_squared_selected
             if (QED_squared_selected .lt. -1) then
                stop 'QED_squared_selected must be >= -1.'
             endif
          else if (buff .eq. '#VirtualFraction') then
             read(68,*,end=999) Virt_fraction
             if (Virt_fraction .lt. 0 .or. virt_fraction .gt.1) then
                stop 'VirtualFraction should be a fraction between 0 and 1'
             endif
          else if (buff .eq. '#MinVirtualFraction') then
             read(68,*,end=999) Min_Virt_fraction
             if (min_virt_fraction .lt. 0 .or. min_virt_fraction .gt.1) then
                stop 'VirtualFraction should be a fraction between 0 and 1'
             endif
          else if (buff .eq. '#SeparateFlavourConfigurations') then
             read(68,*,end=999) separate_flavour_configs
          else if (buff .eq. '#FKSISRMapping') then
             read(68,*,end=999) FKSISRMapping
             if (FKSISRMapping.lt.0.or.FKSISRMapping.gt.2) then
                write(*,*) 'FKSISRMapping must be 0, 1 or 2.'
                stop 1
             endif
          else if (buff .eq. '#FKSFinalRecoil') then
             read(68,*,end=999) FKSFinalRecoil
             if (FKSFinalRecoil.lt.0.or.FKSFinalRecoil.gt.2) then
                write(*,*) 'FKSFinalRecoil must be 0, 1 or 2.'
                stop 1
             endif
          else if (buff .eq. '#Pythia8MMaxGamma') then
             read(68,*,end=999) Pythia8MMaxGamma
             if (.not.(Pythia8MMaxGamma.ge.0.001d0.and. &
                       Pythia8MMaxGamma.le.5000d0)) then
                write(*,*) 'Pythia8MMaxGamma must be between 0.001 and 5000 GeV.'
                stop 1
             endif
          else if (buff .eq. '#FKSSectorLearning') then
             read(68,*,end=999,iostat=ios) FKSSectorLearning
             if(ios.ne.0)then
                write(*,*) 'FKSSectorLearning must be .true. or .false.'
                stop 1
             endif
          else if (buff .eq. '#FKSSectorLearningBudget') then
             read(68,*,end=999,iostat=ios) FKSSectorLearningBudget
             ! Checked below, and only with learning on.
             budget_unreadable=ios.ne.0
             if(budget_unreadable)FKSSectorLearningBudget=0.20d0
          else if (buff .eq. '#BornSpreading') then
             read(68,*,end=999,iostat=ios) BornSpreading
             if(ios.ne.0.or..not.auto_or_logical(BornSpreading))then
                write(*,*) 'BornSpreading must be auto, .true. or .false.'
                stop 1
             endif
          else if (buff .eq. '#BornSpreadingVirtual') then
             read(68,*,end=999,iostat=ios) BornSpreadingVirtual
             if(ios.ne.0)then
                write(*,*) 'BornSpreadingVirtual must be .true. or .false.'
                stop 1
             endif
          else if (buff .eq. '#FoldBornDependent') then
             read(68,*,end=999,iostat=ios) FoldBornDependent
             if(ios.ne.0)then
                write(*,*) 'FoldBornDependent must be .true. or .false.'
                stop 1
             endif
          else if (buff .eq. '#FoldTilingProbes') then
             read(68,*,end=999,iostat=ios) FoldTilingProbes
             if(ios.ne.0.or.FoldTilingProbes.lt.0)then
                write(*,*) 'FoldTilingProbes must be a non-negative integer.'
                stop 1
             endif
          else if (buff .eq. '#MCExplicitKLSum') then
             read(68,*,end=999) MCExplicitKLSum
          else if (buff .eq. '#MCSubtractionAtFixedFlow') then
             read(68,*,end=999) MCSubtractionAtFixedFlow
          else if (buff .eq. '#FxFxPythia8FiniteTerms') then
             read(68,*,end=999) FxFxPythia8FiniteTerms
          else if (buff .eq. '#FKSExplicitSum') then
             read(68,*,end=999) FKSExplicitSum
          else if (buff .eq. '#UsePolyVirtual') then
             read(68,*,end=999) use_poly_virtual
          else if (buff .eq. '#VirtTrickSurrogate') then
             read(68,*,end=999) VirtTrickSurrogate
             if (VirtTrickSurrogate.lt.0.or.VirtTrickSurrogate.gt.2) then
                write(*,*) 'VirtTrickSurrogate must be 0, 1 or 2.'
                stop 1
             endif
          else if (buff .eq. '#VetoedContributionTypes') then
             read(68,*,end=999) VetoedContributionTypes(0)
             if (VetoedContributionTypes(0) .lt. 0.or. &
                  VetoedContributionTypes(0) .gt. maxContribsSelected) then
                write(*,*) 'VetoedContributionTypes length should be >= 0 and <=', &
                     maxContribsSelected
                stop 'Format error in FKS_params.dat.'
             endif
             read(68,*,end=999) (VetoedContributionTypes(I),I=1,VetoedContributionTypes(0))
             do I=1,VetoedContributionTypes(0)
                if (VetoedContributionTypes(I).lt.1.or. &
                     VetoedContributionTypes(I).gt.maxContribType) then
                   write(*,*) 'VetoedContributionTypes must be >=1 and <=',maxContribType
                   stop 'Format error in FKS_params.dat.'
                endif
             enddo
             do I=VetoedContributionTypes(0)+1,maxContribsSelected
                VetoedContributionTypes(I)=-1
             enddo

          else if (buff .eq. '#SelectedContributionTypes') then
             read(68,*,end=999) SelectedContributionTypes(0)
             if (SelectedContributionTypes(0) .lt. 0 .or. &
                  SelectedContributionTypes(0) .gt. maxContribsSelected) then
                write(*,*) 'SelectedContributionTypes length should be >= 0 and <=', &
                     maxContribsSelected
                stop 'Format error in FKS_params.dat.'
             endif
             read(68,*,end=999) (SelectedContributionTypes(I),I=1,SelectedContributionTypes(0))
             do I=1,SelectedContributionTypes(0)
                if (SelectedContributionTypes(I).lt.1.or. &
                     SelectedContributionTypes(I).gt.maxContribType) then
                   write(*,*) 'SelectedContributionTypes must be >=1 and <=',maxContribType
                   stop 'Format error in FKS_params.dat.'
                endif
             enddo
             do I=SelectedContributionTypes(0)+1,maxContribsSelected
                SelectedContributionTypes(I)=-1
             enddo
          else if (buff .eq. '#SelectedCouplingOrders') then
             read(68,*,end=999) SelectedCouplingOrders(1,0)
             if (SelectedCouplingOrders(1,0) .lt. 0 .or. &
                  SelectedCouplingOrders(1,0) .gt. maxCouplingsSelected) then
                write(*,*) 'SelectedCouplingOrders length should be >= 0 and <=', &
                     maxCouplingsSelected
                stop 'Format error in FKS_params.dat.'                
             endif
             do j = 2, maxCouplingTypes
                SelectedCouplingOrders(j,0) = SelectedCouplingOrders(1,0)
             enddo
             do j = 1, SelectedCouplingOrders(1,0)
                read(68,*,end=999) (SelectedCouplingOrders(i,j),i=1,nsplitorders)
                do i=nsplitorders+1,maxCouplingTypes
                   SelectedCouplingOrders(i,j)=-1
                enddo
             enddo
          else
             write(*,*) 'The parameter name ',buff(2:),'is not reckognized.'
             stop 'Format error in FKS_params.dat.'
          endif
       endif
    enddo
999 continue
! The budget only steers learning; with learning off it is not used.
    if (FKSSectorLearning.and.budget_unreadable) then
       write(*,*) 'FKSSectorLearningBudget must be a number in (0,1].'
       stop 1
    endif
    if (FKSSectorLearning.and..not.(FKSSectorLearningBudget.gt.0d0.and. &
         FKSSectorLearningBudget.le.1d0)) then
       write(*,*) 'FKSSectorLearningBudget must be in (0,1].'
       stop 1
    endif
    couldRead=.True.
    goto 998      

676 continue
    write(*,*) 'ERROR :: MadFKS parameter file ',fileName, &
         ' could not be found or is malformed. Please specify it.'
    stop 
    !   Below is the code if one desires to let the code continue with
    !   a non existing or malformed parameter file
    write(*,*) 'WARNING :: The file ',fileName,' could not be ', &
         ' open or did not contain the necessary information. The ', &
         ' default MadFKS parameters will be used.'
    call DefaultFKSParam()
    goto 998
998 continue

    if(printParam.and..not.paramPrinted) then
       write(*,*) &
            '==============================================================='
       if (couldRead) then      
          write(*,*) 'INFO: MadFKS read these parameters from ',filename
       else
          write(*,*) 'INFO: MadFKS used the default parameters.'
       endif
       write(*,*) &
            '==============================================================='
       write(*,*) ' > IRPoleCheckThreshold      = ',IRPoleCheckThreshold
       write(*,*) ' > PrecisionVirtualAtRunTime = ',PrecisionVirtualAtRunTime
       if (SelectedContributionTypes(0).gt.0) then
          write(*,*) ' > SelectedContributionTypes = ', &
               (SelectedContributionTypes(I),I=1,SelectedContributionTypes(0))
       else
          write(*,*) ' > SelectedContributionTypes = All'
       endif
       if (VetoedContributionTypes(0).gt.0) then
          write(*,*) ' > VetoedContributionTypes   = ', &
               (VetoedContributionTypes(I),I=1,VetoedContributionTypes(0))
       else
          write(*,*) ' > VetoedContributionTypes   = None'
       endif
       if (QCD_squared_selected.eq.-1) then
          write(*,*) ' > QCD_squared_selected      = All'
       else
          write(*,*) ' > QCD_squared_selected      = ',QCD_squared_selected
       endif
       if (QED_squared_selected.eq.-1) then
          write(*,*) ' > QED_squared_selected      = All'
       else
          write(*,*) ' > QED_squared_selected      = ',QED_squared_selected
       endif
       if (SelectedCouplingOrders(1,0).gt.0) then
          do j=1,SelectedCouplingOrders(1,0)
             write(*,*) ' > SelectedCouplingOrders(',j,') = ', &
                  (SelectedCouplingOrders(i,j),i=1,nsplitorders)
          enddo
       else
          write(*,*) ' > SelectedCouplingOrders    = All'
       endif
       write(*,*) ' > NHelForMCoverHels         = ',NHelForMCoverHels
       write(*,*) ' > VirtualFraction           = ',Virt_fraction
       write(*,*) ' > MinVirtualFraction        = ',Min_virt_fraction
       write(*,*) ' > SeparateFlavourConfigs    = ',separate_flavour_configs
       write(*,*) ' > UsePolyVirtual            = ',use_poly_virtual
       write(*,*) ' > VirtTrickSurrogate        = ',VirtTrickSurrogate
       write(*,*) ' > FKSFinalRecoil            = ',FKSFinalRecoil
       write(*,*) ' > FKSISRMapping             = ',FKSISRMapping
       write(*,*) ' > Pythia8MMaxGamma           = ',Pythia8MMaxGamma
       write(*,*) ' > FKSSectorLearning         = ',FKSSectorLearning
       if(FKSSectorLearning)write(*,*) ' > FKSSectorLearningBudget   = ',FKSSectorLearningBudget
       write(*,*) ' > BornSpreading             = ',trim(BornSpreading)
       write(*,*) ' > BornSpreadingVirtual      = ',BornSpreadingVirtual
       write(*,*) ' > FoldTilingProbes          = ',FoldTilingProbes
       write(*,*) ' > FoldBornDependent         = ',FoldBornDependent
       write(*,*) ' > MCExplicitKLSum           = ',MCExplicitKLSum
       write(*,*) ' > MCSubtractionAtFixedFlow  = ',MCSubtractionAtFixedFlow
       write(*,*) ' > FKSExplicitSum            = ',FKSExplicitSum
       write(*,*) ' > FxFxPythia8FiniteTerms     = ',FxFxPythia8FiniteTerms
       write(*,*) &
            '==============================================================='
       paramPrinted=.TRUE.
    endif

    close(68)
    HasReadOnce=.TRUE.
901 continue
  end subroutine FKSParamReader

  logical function auto_or_logical(value)
    ! 'auto', or a logical as list-directed input reads it (an optional '.',
    ! then T or F in either case), as the run interface reads the card.
    character(len=*), intent(in) :: value
    character(len=len(value)) :: v
    integer :: i
    v=adjustl(value)
    do i=1,len(v)
       if (v(i:i).ge.'A'.and.v(i:i).le.'Z') v(i:i)=achar(iachar(v(i:i))+32)
    enddo
    i=1
    if (v(1:1).eq.'.') i=2
    auto_or_logical=v(1:4).eq.'auto'.or.v(i:i).eq.'t'.or.v(i:i).eq.'f'
  end function auto_or_logical

  subroutine DefaultFKSParam() 
    ! Sets the default parameters
    implicit none
    integer i,j
    IRPoleCheckThreshold=1.0d-5
    NHelForMCoverHels=5
    PrecisionVirtualAtRunTime=1d-3
    Virt_fraction=1d0
    QED_squared_selected=-1
    QCD_squared_selected=-1
    Min_virt_fraction=0.005d0
    separate_flavour_configs=.false.
    use_poly_virtual=.true.
    VirtTrickSurrogate=2
    FKSFinalRecoil=0
    FKSISRMapping=0
    FKSSectorLearning=.false.
    FKSSectorLearningBudget=0.20d0
    BornSpreading='auto'
    BornSpreadingVirtual=.false.
    FoldTilingProbes=200
    FoldBornDependent=.false.
    Pythia8MMaxGamma=10d0
    MCExplicitKLSum=.false.
    MCSubtractionAtFixedFlow=.true.
    FKSExplicitSum=.true.
    FxFxPythia8FiniteTerms=.false.
    IncludeBornContributions=.true.
    SelectedContributionTypes(0)=0
    VetoedContributionTypes(0)=0
    do i=1, maxContribsSelected
       SelectedContributionTypes(I)=-1
       VetoedContributionTypes(I)=-1
    enddo
    do j=1,maxCouplingTypes
       SelectedCouplingOrders(j,0) = 0
    enddo
    do j=1,maxCouplingsSelected
       do i=1,maxCouplingTypes
          SelectedCouplingOrders(i,j) = -1
       enddo
    enddo
  end subroutine DefaultFKSParam


  subroutine configure_fxfx_sudakov(ickkw,nlo_ps,shower,printParam)
    ! The run context is separate from the card so a later card read cannot
    ! disable the finite terms required by FxFx with Pythia8 matching.
    implicit none
    integer, intent(in) :: ickkw
    logical, intent(in) :: nlo_ps
    character(*), intent(in) :: shower
    logical, intent(in), optional :: printParam
    FxFxPythia8Matching=ickkw.eq.3.and.nlo_ps.and.trim(shower).eq.'PYTHIA8'
    if (present(printParam)) then
       if (printParam.and.FxFxPythia8Matching) then
          write(*,*) 'FxFx with PYTHIA8 matching: finite Sudakov terms enabled automatically.'
       endif
    endif
  end subroutine configure_fxfx_sudakov

  logical function use_fxfx_finite_terms()
    implicit none
    use_fxfx_finite_terms=FxFxPythia8FiniteTerms.or.FxFxPythia8Matching
  end function use_fxfx_finite_terms

  integer function get_fks_isr_mapping(nlo_ps,shower) result(mapping)
    ! Resolve run settings on every entry so forward/inverse maps agree,
    ! including diagnostics which read the FKS card after setrun.
    implicit none
    logical, intent(in) :: nlo_ps
    character(*), intent(in) :: shower
    select case (FKSISRMapping)
    case (0)
       ! Preserve the current default: controlled fixed-order comparisons
       ! do not establish a variance benefit from reverting globally.
       mapping=2
    case (1,2)
       mapping=FKSISRMapping
    case default
       write(*,*) 'FKSISRMapping must be 0, 1 or 2.'
       stop 1
    end select
    if (mapping.eq.1.and.nlo_ps) then
       write(*,*) 'FKSISRMapping=1 (symmetric) is not supported with ',trim(shower),' matching.'
       write(*,*) 'Use FKSISRMapping=0 (automatic) or 2 (asymmetric), or run at fixed order.'
       stop 1
    endif
  end function get_fks_isr_mapping

  subroutine print_fks_isr_mapping(nlo_ps,shower)
    implicit none
    logical, intent(in) :: nlo_ps
    character(*), intent(in) :: shower
    integer mapping
    mapping=get_fks_isr_mapping(nlo_ps,shower)
    if (mapping.eq.1) then
       write(*,*) 'FKS ISR mapping: symmetric'
    else
       write(*,*) 'FKS ISR mapping: asymmetric'
    endif
  end subroutine print_fks_isr_mapping

end module FKSParams
