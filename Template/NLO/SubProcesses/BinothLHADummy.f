      subroutine BinothLHA(p_born,born_wgt,virt_wgt)
      implicit none
      include "nexternal.inc"
      double precision p_born(0:3,nexternal-1),virt_wgt,born_wgt
      virt_wgt=0d0
      return
      end

C     BinothLHA_vec has no caller: the NLO drivers call BinothLHA for one
C     point at a time. It is kept until fixed-order batching (Phase 3b of
C     dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md) decides
C     how batched virtuals are evaluated.
      subroutine BinothLHA_vec(p_born,born_wgt,virt_wgt)
      implicit none
      include "nexternal.inc"
      double precision p_born(0:3,nexternal-1),virt_wgt,born_wgt
      virt_wgt=0d0
      return
      end

      subroutine BinothLHAInit(filename)
      implicit none
      character*(*) filename
      return
      end
      
      subroutine ctsstatistics(n_mp,n_disc)
      implicit none
      integer n_mp,n_disc
      n_mp=0
      n_disc=0
      return
      end

      subroutine sloopmatrix(p_born,virt_wgts)
      implicit none
      include "nexternal.inc"
      double precision p_born(0:3,nexternal-1),virt_wgts(3)
      virt_wgts(1)=0d0
      virt_wgts(2)=0d0
      virt_wgts(3)=0d0
      return
      end
