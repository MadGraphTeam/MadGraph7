      INTEGER N_CHANGING_B, N_COMB_B
      PARAMETER (N_CHANGING_B=2, N_COMB_B=4)
      INTEGER POS_B(N_CHANGING_B)
      PARAMETER (POS_B=(/3,4/))
      INTEGER ALLOW_HEL_B(N_CHANGING_B*N_COMB_B)
      PARAMETER (ALLOW_HEL_B=(/-1,1,-1,-1,1,1,1,-1/))

C     the projector W of the density legs: with dens_w_on, the
C     matrix elements return Tr(W rho) instead of the helicity sum
      COMPLEX*16 DENS_W(N_COMB_B,N_COMB_B)
      LOGICAL DENS_W_ON
      COMMON/C_DENSITY_PROJ/DENS_W,DENS_W_ON

C     the projector set for the current element, before
C     density_frame_rephase turns it into that of the frame of
C     the matrix elements; and the HELAS wave function of each
C     density leg (1 OXXXXX, -1 IXXXXX, 3 VXXXXX, 0 other)
      COMPLEX*16 DENS_W_BASE(N_COMB_B,N_COMB_B)
      COMMON/C_DENSITY_BASE/DENS_W_BASE
      INTEGER DENS_WF_B(N_CHANGING_B)
      PARAMETER (DENS_WF_B=(/1,-1/))

C     the PDG code of each Born leg (first subprocess), for the
C     frame of the density options of Cards/reweight_card.dat
C     (density_rw_frame_fks.inc, read from density_frame.dat)
      INTEGER N_BORN_B
      PARAMETER (N_BORN_B=4)
      INTEGER DENS_BORN_PDG(N_BORN_B)
      PARAMETER (DENS_BORN_PDG=(/-81,81,6,-6/))
      INTEGER RWF_MAXSEL
      PARAMETER (RWF_MAXSEL=10)
      LOGICAL RWF_ON, RWF_SYM, RWF_HAVE_COMBOS
      INTEGER RWF_AXIS, RWF_N(3), RWF_OBS(3), RWF_NRANK(3)
      INTEGER RWF_PDG(RWF_MAXSEL,3), RWF_RANK(RWF_MAXSEL,3)
      INTEGER RWF_HEL(N_CHANGING_B*N_COMB_B)
      COMMON/C_DENSITY_RWF/RWF_ON, RWF_SYM, RWF_HAVE_COMBOS, RWF_AXIS,
     $  RWF_N, RWF_OBS, RWF_NRANK, RWF_PDG, RWF_RANK, RWF_HEL
