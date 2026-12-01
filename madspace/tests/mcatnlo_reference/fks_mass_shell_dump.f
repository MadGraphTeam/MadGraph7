c Dump of put_on_MC_mshell of add_write_info.f, appended to it by
c make_mcatnlo_mass_reference.py, for the MC masses of madspace
c (test_mcatnlo_mass_shell.py). With MADFKS_MASS_DUMP=N in the
c environment the first N events of a job that go on the mass shells of
c the shower write to mass_shell_dump.txt of the job directory:
c - MSBEGIN (H event 1 or S event 0, i_fks, j_fks, nexternal), MSPDG (the
c   PDG codes of the real process), MSMASS (xmi, xmj, xm1, xm2, emsum,
c   sqrt(2 min(p1.p2)) of the check against emsum, emass(1:nexternal) of
c   the generation, xmcmass(1:nexternal) of put_on_MC_mshell), MSPP and
c   MSPB (the event and the Born of MadGraph, in the c.m. frame of the
c   Born);
c - MSIN (shat, ybst_til_tolab, ybst_til_tocm after set_cms_stuff), MSP
c   (the regenerated momenta with the masses of the generation, the real
c   for an H event and the soft counter-event for an S event), only where
c   the generation ran;
c - MSOUT (mfail, xmcmass(1:nexternal)), MSQ (the momenta after
c   put_on_MC_mshell_Hev and put_on_MC_mshell_in) and MSEND.
      subroutine mshell_dump_open(active)
      implicit none
      logical active
      integer msd_unit,msd_count,msd_max
      common /mshell_dump/ msd_unit,msd_count,msd_max
      character*32 value
      integer length,status
      logical first
      data first/.true./
      save first
      if (first) then
         first=.false.
         msd_unit=0
         msd_count=0
         msd_max=0
         call get_environment_variable('MADFKS_MASS_DUMP',value,length
     $        ,status)
         if (status.eq.0.and.length.gt.0) then
            read(value(1:length),*) msd_max
            if (msd_max.gt.0) then
               msd_unit=87
               open(unit=msd_unit,file='mass_shell_dump.txt'
     $              ,status='unknown')
            endif
         endif
      endif
      active=msd_unit.gt.0.and.msd_count.lt.msd_max
      end

      subroutine mshell_dump_mg(Hevents,i_fks,j_fks,n,pdg,xmi,xmj,xm1
     $     ,xm2,emsum,tmpecm,emass,xmcmass,pp,p_born)
      implicit none
      integer n,i_fks,j_fks,pdg(n),i
      logical Hevents
      double precision xmi,xmj,xm1,xm2,emsum,tmpecm,emass(n)
     $     ,xmcmass(n),pp(0:3,n),p_born(0:3,n-1)
      integer msd_unit,msd_count,msd_max
      common /mshell_dump/ msd_unit,msd_count,msd_max
      logical active
      call mshell_dump_open(active)
      if (.not.active) return
      if (Hevents) then
         write(msd_unit,'(a,4(1x,i3))') 'MSBEGIN',1,i_fks,j_fks,n
      else
         write(msd_unit,'(a,4(1x,i3))') 'MSBEGIN',0,i_fks,j_fks,n
      endif
      write(msd_unit,'(a,99(1x,i9))') 'MSPDG',(pdg(i),i=1,n)
      write(msd_unit,'(a,200(1x,es24.16e3))') 'MSMASS',xmi,xmj,xm1,xm2
     $     ,emsum,tmpecm,(emass(i),i=1,n),(xmcmass(i),i=1,n)
      do i=1,n
         write(msd_unit,'(a,4(1x,es24.16e3))') 'MSPP',pp(0:3,i)
      enddo
      do i=1,n-1
         write(msd_unit,'(a,4(1x,es24.16e3))') 'MSPB',p_born(0:3,i)
      enddo
      end

      subroutine mshell_dump_in(n,p)
      use fks_phase_space_data, only: shat,ybst_til_tolab,ybst_til_tocm
      implicit none
      integer n,i
      double precision p(0:3,n)
      integer msd_unit,msd_count,msd_max
      common /mshell_dump/ msd_unit,msd_count,msd_max
      logical active
      call mshell_dump_open(active)
      if (.not.active) return
      write(msd_unit,'(a,3(1x,es24.16e3))') 'MSIN',shat,ybst_til_tolab
     $     ,ybst_til_tocm
      do i=1,n
         write(msd_unit,'(a,4(1x,es24.16e3))') 'MSP',p(0:3,i)
      enddo
      end

      subroutine mshell_dump_out(Hevents,n,mfail,xmcmass,p,p_soft)
      implicit none
      integer n,mfail,i
      logical Hevents
      double precision xmcmass(n),p(0:3,99),p_soft(0:3,n)
      integer msd_unit,msd_count,msd_max
      common /mshell_dump/ msd_unit,msd_count,msd_max
      logical active
      call mshell_dump_open(active)
      if (.not.active) return
      write(msd_unit,'(a,1x,i3,99(1x,es24.16e3))') 'MSOUT',mfail
     $     ,(xmcmass(i),i=1,n)
      do i=1,n
         if (Hevents) then
            write(msd_unit,'(a,4(1x,es24.16e3))') 'MSQ',p(0:3,i)
         else
            write(msd_unit,'(a,4(1x,es24.16e3))') 'MSQ',p_soft(0:3,i)
         endif
      enddo
      write(msd_unit,'(a)') 'MSEND'
      flush(msd_unit)
      msd_count=msd_count+1
      end
