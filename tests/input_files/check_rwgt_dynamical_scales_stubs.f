c Stand-ins for the scale functions of setscales.f, with their interfaces.
c test_rwgt_momenta_labels.py puts them in the file of the routine that
c calls them (set_mu_central), so that gfortran checks every argument
c against them (setscales.f returns the two factorisation scales muF(2)).
c Both scales follow dynamical_scale_choice=3: muR is the sum of the
c final-state energies, muF(1) half of it and muF(2) a quarter.
      subroutine set_ren_scale(pp,muR)
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      integer i
      double precision pp(0:3,nexternal),muR
      if (dynamical_scale_choice.ne.3) stop 'stub: wrong scale choice'
      muR=0d0
      do i=nincoming+1,nexternal
         muR=muR+pp(0,i)
      enddo
      end

      subroutine set_fac_scale(pp,muF)
      implicit none
      include 'nexternal.inc'
      double precision pp(0:3,nexternal),muF(2),muR
      call set_ren_scale(pp,muR)
      muF(1)=muR/2d0
      muF(2)=muR/4d0
      end

c Access to dynamical_scale_choice for check_rwgt_dynamical_scales.f90,
c which is free form and cannot include run.inc
      subroutine check_set_scale_choice(choice)
      implicit none
      include 'run.inc'
      integer choice
      dynamical_scale_choice=choice
      end

      integer function check_scale_choice()
      implicit none
      include 'run.inc'
      check_scale_choice=dynamical_scale_choice
      end

