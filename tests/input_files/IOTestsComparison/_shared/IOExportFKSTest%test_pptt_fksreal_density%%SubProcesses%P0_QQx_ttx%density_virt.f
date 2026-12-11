      subroutine density_virt_set_w(w,n,on)
c     the projector W (n x n) of the density matrix for the virtual: with
c     on, MadLoop returns Re Tr(W rho) instead of the helicity sum
      implicit none
      integer n
      double complex w(n,n)
      logical on
c     no virtual in this subprocess
      end
