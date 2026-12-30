c Utility routines for LHEF. Originally taken from collect_events.f

      block data
      integer event_id
      common /c_event_id/ event_id
      data event_id /-99/
c With MCExplicitKLSum and deltar_mode=3, the settings with which the
c hard remainder of the events was made (see hard_marker in MINT)
      integer hard_header(4)
      common /c_hard_header/ hard_header
      data hard_header /4*0/
      integer nattr,npNLO,npLO
      common/event_attributes/nattr,npNLO,npLO
      data nattr,npNLO,npLO /0,-1,-1/
      end

      subroutine write_lhef_header(ifile,nevents,MonteCarlo)
      use extra_weights
      implicit none 
      include 'run.inc'
      integer idwgt,kk,ii,jj,nn,n,i
      integer ifile,nevents
      character*10 MonteCarlo
      character*13 temp
c Scales
      character*80 muR_id_str,muF1_id_str,muF2_id_str,QES_id_str
      common/cscales_id_string/muR_id_str,muF1_id_str,
     #                         muF2_id_str,QES_id_str
      integer n_orderstags,oo,tag
      integer orderstags_glob(maxorders)
      common /c_orderstags_glob/n_orderstags, orderstags_glob
      double precision mcmass(-16:21)
      integer hard_header(4)
      common /c_hard_header/ hard_header
c
      write(ifile,'(a)')
     #     '<LesHouchesEvents version="3.0">'
      write(ifile,'(a)')
     #     '  <!--'
      if (do_rwgt_scale .or. do_rwgt_pdf) then
         write(ifile,'(a)') '  <initrwgt>'
         idwgt=1000
         if (do_rwgt_scale) then
            do oo=0,n_orderstags
               if (oo.eq.0) then
                   tag = 0
               else
                   tag = orderstags_glob(oo)
               endif
               do kk=1,dyn_scale(0)
                  write(ifile,'(a,i15,i4,a)') 
     &                 "    <weightgroup name='scale_variation ",
     &                 tag, dyn_scale(kk),"' combine='envelope'>"
                  if (lscalevar(kk)) then
                     do ii=1,nint(scalevarF(0))
                        do jj=1,nint(scalevarR(0))
                           idwgt=idwgt+1
                           write(ifile,
     $                           '(a,i4,a,i15,a,i4,a,e11.5,a,e11.5,a)')
     $                       "      <weight id='",idwgt,"'> tag=" ,tag,
     $                       " dyn=",dyn_scale(kk),
     $                       " muR=",scalevarR(jj)," muF="
     $                       ,scalevarF(ii)," </weight>"
                        enddo
                     enddo
                  else
                     idwgt=idwgt+1
                     write(ifile,'(a,i4,a,i15,a,i4,a,e11.5,a,e11.5,a)')
     $                       "      <weight id='",idwgt,"'> tag=" ,tag,
     $                       " dyn=",dyn_scale(kk),
     $                       " muR=",1d0 ," muF=",1d0
     $                       ," </weight>"
                  endif
                  write(ifile,'(a)') "    </weightgroup>"
               enddo
            enddo
         endif
         if (do_rwgt_pdf) then
            do nn=1,lhaPDFid(0)
               if (lpdfvar(nn)) then
                  write(ifile,'(a)') "    <weightgroup "/
     &                 /"name='PDF_variation "/
     &                 /trim(adjustl(lhaPDFsetname(nn)))/
     &                 /"' combine='unknown'>"
                  do n=0,nmemPDF(nn)
                     idwgt=idwgt+1
                     write(temp,'(a4,i8)') "PDF=",lhaPDFid(nn)+n
                     write(ifile,'(a,i4,a)') "      <weight id='" ,idwgt
     $                    ,"'> "//trim(adjustl(temp))//' '
     $                    //trim(adjustl(lhaPDFsetname(nn)))/
     $                    /" </weight>"
                  enddo
               else
                  write(ifile,'(a)') "    <weightgroup "/
     &                 /"name='PDF_variation' combine='none'>"
                  idwgt=idwgt+1
                  write(temp,'(a4,i8)') "PDF=",lhaPDFid(nn)
                  write(ifile,'(a,i4,a)') "      <weight id='" ,idwgt
     $                 ,"'> "//trim(adjustl(temp))//' '
     $                 //trim(adjustl(lhaPDFsetname(nn)))//" </weight>"
               endif
               write(ifile,'(a)') "    </weightgroup>"
            enddo
         endif
         write(ifile,'(a)') '  </initrwgt>'
      endif
      write(ifile,'(a)')'  <scalesfunctionalform>'
      write(ifile,'(a)')muR_id_str(1:len_trim(muR_id_str))
      write(ifile,'(a)')muF1_id_str(1:len_trim(muF1_id_str))
      write(ifile,'(a)')muF2_id_str(1:len_trim(muF2_id_str))
      write(ifile,'(a)')QES_id_str(1:len_trim(QES_id_str))
      write(ifile,'(a)')'  </scalesfunctionalform>'
c MonteCarlo Masses
      write(ifile,'(a)') '  <MonteCarloMasses>'
      call fill_MC_mshell_wrap(MonteCarlo,mcmass)
      do i=1,5
         write (ifile,'(2x,i6,3x,e12.6)')i,mcmass(i)
      enddo
      write (ifile,'(2x,i6,3x,e12.6)')11,mcmass(11)
      write (ifile,'(2x,i6,3x,e12.6)')13,mcmass(13)
      write (ifile,'(2x,i6,3x,e12.6)')15,mcmass(15)
      write (ifile,'(2x,i6,3x,e12.6)')21,mcmass(21)
      write(ifile,'(a)') '  </MonteCarloMasses>'
      if (hard_header(1).ne.0)
     #     write(ifile,'(a,4(1x,i0))') '  MCHardLaw:',hard_header
      write(ifile,'(a)')
     #     MonteCarlo
      write(ifile,'(a)')
     #     '  -->'
      write(ifile,'(a)')
     #     '  <header>'
      write(ifile,250) nevents
      write(ifile,'(a)')
     #     '  </header>'
 250  format(1x,i8)
      return
      end


      subroutine write_lhef_header_banner(ifile,nevents,MonteCarlo,path)
      use extra_weights
      implicit none 
      integer ifile, i, idwgt, nevents,iseed,ii,jj,kk,nn,n
      double precision mcmass(-16:21)
c     parameter to allow to include run_card.inc 
      include './run.inc'
      include './cuts.inc'
      integer pdfscheme
      character*20 pdlabel
      logical pineappl
      character*7 event_norm
      character*13 temp
c     other parameter
      integer nevents_old
      character*80 muR_id_str,muF1_id_str,muF2_id_str,QES_id_str
      common/cscales_id_string/muR_id_str,muF1_id_str,
     #                         muF2_id_str,QES_id_str
      character*10 MonteCarlo
      character*100 path
      character*250 buffer,buffer_lc,buffer2
      integer nread
      logical complete,eof
      integer event_id
      common /c_event_id/ event_id
      integer n_orderstags,oo,tag
      integer orderstags_glob(maxorders)
      common /c_orderstags_glob/n_orderstags, orderstags_glob

c     Set the event_id to 0. If 0 or positive, this value will be update
c     in write_lhe_event. It is set to -99 through a block data
c     statement.
      event_id=0
c
      write(ifile,'(a)') '<LesHouchesEvents version="3.0">'
      write(ifile,'(a)') '  <header>'
      write(ifile,'(a)') '  <MG5ProcCard>'
      open (unit=92,file=path(1:index(path," ")-1)//'proc_card_mg5.dat'
     &     ,err=99)
      call copy_open_file(92,ifile)
      close(92)
      write(ifile,'(a)') '  </MG5ProcCard>'
      write(ifile,'(a)') '  <slha>'
      open (unit=92,file=path(1:index(path," ")-1)//'param_card.dat'
     &     ,err=98)
      call copy_open_file(92,ifile)
      close(92)
      write(ifile,'(a)') '  </slha>'
      write(ifile,'(a)') '  <MGRunCard>'
c     import the parameter from the run_card 
      nevents_old = nevents
      include './run_card.inc'
      nevents = nevents_old
c Replace the random number seed with the one used...
      open (unit=93,file="randinit",status="old",err=96)
      read(93,'(a)') buffer2
      if (index(buffer2,'=').eq.0) goto 96
      buffer2=buffer2(index(buffer2,'=')+1:)
      read(buffer2,*) iseed
      close(93)
      goto 95
 96      write (*,*) '"randinit" file not found in write_lhef_header_'/
     &     /'banner: not overwriting iseed in event file header.'
c Scale variation
 95   continue

c     copy the run_card as part of the banner.
      open (unit=92,file=path(1:index(path," ")-1)//'run_card.dat'
     &     ,err=97)
      do
         call read_record_head(92,buffer,nread,complete,eof)
         if (eof) exit
         buffer_lc=buffer
         call case_trap3(72,buffer_lc)
c A record that does not fit in buffer cannot be the iseed or the
c nevents entry (those are short): it is simply copied over.
c Replace the random number seed with the one used...
         if(complete .and. index(buffer_lc,'iseed').ne.0 .and.
     &        buffer(1:1).ne.'#')then
            write(buffer,'(i11,a)')iseed,' =  iseed'
            nread=len_trim(buffer)
c Update the number of events
         elseif (complete .and. index(buffer_lc,'nevents').ne.0 .and.
     &           buffer(1:1).ne.'#' .and.
     &           ( index(buffer_lc,'!').eq.0 .or.
     &             index(buffer_lc,'!').gt.index(buffer_lc,'nevents')
     &           )) then
            write(buffer,'(i11,a)')nevents,' = nevents'
            nread=len_trim(buffer)
         endif
         call write_record(ifile,92,buffer,nread,complete)
      enddo
      close(92)
      write(ifile,'(a)') '  </MGRunCard>'
c Functional form of the scales
      write(ifile,'(a)') '  <scalesfunctionalform>'
      write(ifile,'(a)')muR_id_str(1:len_trim(muR_id_str))
      write(ifile,'(a)')muF1_id_str(1:len_trim(muF1_id_str))
      write(ifile,'(a)')muF2_id_str(1:len_trim(muF2_id_str))
      write(ifile,'(a)')QES_id_str(1:len_trim(QES_id_str))
      write(ifile,'(a)') '  </scalesfunctionalform>'
c MonteCarlo Masses
      write(ifile,'(a)') '  <MonteCarloMasses>'
      call fill_MC_mshell_wrap(MonteCarlo,mcmass)
      do i=1,5
         write (ifile,'(2x,i6,3x,e12.6)')i,mcmass(i)
      enddo
      write (ifile,'(2x,i6,3x,e12.6)')11,mcmass(11)
      write (ifile,'(2x,i6,3x,e12.6)')13,mcmass(13)
      write (ifile,'(2x,i6,3x,e12.6)')15,mcmass(15)
      write (ifile,'(2x,i6,3x,e12.6)')21,mcmass(21)
      write(ifile,'(a)') '  </MonteCarloMasses>'
c Write here the reweight information if need be
      if (do_rwgt_scale .or. do_rwgt_pdf) then
         write(ifile,'(a)') '  <initrwgt>'
         idwgt=1000
         if (do_rwgt_scale) then
            do oo=0,n_orderstags
               if (oo.eq.0) then
                   tag = 0
               else
                   tag = orderstags_glob(oo)
               endif
               do kk=1,dyn_scale(0)
                  write(ifile,'(a,i15,i4,a)') 
     &                 "    <weightgroup name='scale_variation ",
     &                 tag, dyn_scale(kk),"' combine='envelope'>"
                  if (lscalevar(kk)) then
                     do ii=1,nint(scalevarF(0))
                        do jj=1,nint(scalevarR(0))
                           idwgt=idwgt+1
                           write(ifile,
     $                           '(a,i4,a,i15,a,i4,a,e11.5,a,e11.5,a)')
     $                       "      <weight id='",idwgt,"'> tag=" ,tag,
     $                       " dyn=",dyn_scale(kk),
     $                       " muR=",scalevarR(jj)," muF="
     $                       ,scalevarF(ii)," </weight>"
                        enddo
                     enddo
                  else
                     idwgt=idwgt+1
                     write(ifile,'(a,i4,a,i15,a,i4,a,e11.5,a,e11.5,a)')
     $                       "      <weight id='",idwgt,"'> tag=" ,tag,
     $                       " dyn=",dyn_scale(kk),
     $                       " muR=",1d0 ," muF=",1d0
     $                       ," </weight>"
                  endif
                  write(ifile,'(a)') "    </weightgroup>"
               enddo
            enddo
         endif
         if (do_rwgt_pdf) then
            do nn=1,lhaPDFid(0)
               if (lpdfvar(nn)) then
                  write(ifile,'(a)') "    <weightgroup "/
     &                 /"name='PDF_variation "/
     &                 /trim(adjustl(lhaPDFsetname(nn)))/
     &                 /"' combine='unknown'>"
                  do n=0,nmemPDF(nn)
                     idwgt=idwgt+1
                     write(temp,'(a4,i8)') "PDF=",lhaPDFid(nn)+n
                     write(ifile,'(a,i4,a)') "      <weight id='" ,idwgt
     $                    ,"'> "//trim(adjustl(temp))//' '
     $                    //trim(adjustl(lhaPDFsetname(nn)))/
     $                    /" </weight>"
                  enddo
               else
                  write(ifile,'(a)') "    <weightgroup "/
     &                 /"name='PDF_variation' combine='none'>"
                  idwgt=idwgt+1
                  write(temp,'(a4,i8)') "PDF=",lhaPDFid(nn)
                  write(ifile,'(a,i4,a)') "      <weight id='" ,idwgt
     $                 ,"'> "//trim(adjustl(temp))//' '
     $                 //trim(adjustl(lhaPDFsetname(nn)))//" </weight>"
               endif
               write(ifile,'(a)') "    </weightgroup>"
            enddo
         endif
         write(ifile,'(a)') '  </initrwgt>'
      endif
      write(ifile,'(a)') '  </header>'
      return
 99   write (*,*) 'ERROR in write_lhef_header_banner: '/
     &     /' proc_card_mg5.dat not found   :',path(1:index(path," ")-1)
     &     //'proc_card_mg5.dat'
      stop
 98   write (*,*) 'ERROR in write_lhef_header_banner: '/
     &     /' param_card.dat not found   :',path(1:index(path," ")-1)
     &     //'param_card.dat'
      stop
 97   write (*,*) 'ERROR in write_lhef_header_banner: '/
     &     /' run_card.dat not found   :',path(1:index(path," ")-1)
     &     //'run_card.dat'
      stop
      end


      subroutine read_lhef_header(ifile,nevents,MonteCarlo)
      use extra_weights
      implicit none 
      include './run.inc'
      logical already_found
      integer ifile,nevents,i,ii,ii2,iistr
      double precision temp
      character*10 MonteCarlo
      character*180 string,string0
      character*3 event_norm
      common/cevtnorm/event_norm
      character*80 muR_id_str,muF1_id_str,muF2_id_str,QES_id_str
      common/cscales_id_string/muR_id_str,muF1_id_str,
     #                         muF2_id_str,QES_id_str
      nevents = -1
      MonteCarlo = ''
c
      string='  '
      do while(string.ne.'  -->')
        string0=string
        if (index(string,'</header>').ne.0) return
        read(ifile,'(a)')string
        if(index(string,'= nevents').ne.0) read(string,*)nevents,string0
        if(index(string,'parton_shower').ne.0)then
           ii=iistr(string)
           ii2=min(index(string,'=')-1,ii+9)
           MonteCarlo=string(ii:ii2)
           call case_trap4(ii2-ii+1,MonteCarlo)
        endif
        if(index(string,'event_norm').ne.0)then
           ii=iistr(string)
           event_norm=string(ii:ii+2)
        endif
        if(index(string,'<scalesfunctionalform>').ne.0) then
           read(ifile,'(a)') muR_id_str
           read(ifile,'(a)') muF1_id_str
           read(ifile,'(a)') muF2_id_str
           read(ifile,'(a)') QES_id_str
        endif
c Find the reweight information for scale and PDF uncertainties
        if (index(string,'<initrwgt>').ne.0) then
           dyn_scale(0)=0
           lhaPDFid(0)=0
           lscalevar(1)=.false.
           lpdfvar(1)=.false.
           do_rwgt_scale=.false.
           do_rwgt_pdf=.false.
           do
c     find the start of a weightgroup
              do
                 read(ifile,'(a)')string
                 if (index(string,'<weightgroup').ne.0) exit
                 if (index(string,'</initrwgt').ne.0) exit
              enddo
              if (index(string,"name='scale_variation").ne.0) then
                 do_rwgt_scale=.true.
                 dyn_scale(0)=dyn_scale(0)+1
                 read(ifile,'(a)')string
                 read(string(index(string,'dyn=')+4:),*)
     $                dyn_scale(dyn_scale(0))
                 read(string(index(string,'muR=')+4:),*) scalevarR(1)
                 read(string(index(string,'muF=')+4:),*) scalevarF(1)
                 scalevarR(0)=1d0
                 scalevarF(0)=1d0
                 do
                    read(ifile,'(a)')string
                    if (index(string,'</weightgroup>').ne.0) exit
                    read(string(index(string,'muR=')+4:),*) temp
                    already_found=.false.
                    do i=1,nint(scalevarR(0))
                       if (temp.eq.scalevarR(i)) already_found=.true.
                    enddo
                    if (.not.already_found) then
                       scalevarR(0)=scalevarR(0)+1d0
                       scalevarR(nint(scalevarR(0)))=temp
                    endif
                    read(string(index(string,'muF=')+4:),*) temp
                    already_found=.false.
                    do i=1,nint(scalevarF(0))
                       if (temp.eq.scalevarF(i)) already_found=.true.
                    enddo
                    if (.not.already_found) then
                       scalevarF(0)=scalevarF(0)+1d0
                       scalevarF(nint(scalevarF(0)))=temp
                    endif
                 enddo
                 if (scalevarR(0).gt.1d0 .or. scalevarF(0).gt.1d0) then
                    lscalevar(dyn_scale(0))=.true.
                 else
                    lscalevar(dyn_scale(0))=.false.
                 endif
              elseif (index(string,"name='PDF_variation").ne.0) then
                 do_rwgt_pdf=.true.
                 lhaPDFid(0)=lhaPDFid(0)+1
                 nmemPDF(lhaPDFid(0))=-1
                 do 
                    read(ifile,'(a)')string
                    if (index(string,'</weightgroup>').ne.0) exit
                    nmemPDF(lhaPDFid(0))=nmemPDF(lhaPDFid(0))+1
                    if (nmemPDF(lhaPDFid(0)).eq.0) then
                       read(string(index(string,'PDF=')+4:),*)
     $                      lhaPDFid(lhaPDFid(0))
     $                      ,lhaPDFsetname(lhaPDFid(0))
                       lhaPDFsetname(lhaPDFid(0))
     $                      =trim(adjustl(lhaPDFsetname(lhaPDFid(0))))
                    endif
                 enddo
                 if (nmemPDF(lhaPDFid(0)).gt.0) then
                    lpdfvar(lhaPDFid(0))=.true.
                 else
                    lpdfvar(lhaPDFid(0))=.false.
                 endif
              elseif (index(string,'</initrwgt').ne.0) then
                 exit
              endif
           enddo
        endif
      enddo

c Works only if the name of the MC is the last line of the comments
      MonteCarlo=string0(1:10)
      call case_trap4(10,MonteCarlo)
c Here we are at the end of (user-defined) comments. Now go to end
c of headers
      do while(index(string,'</header>').eq.0)
        string0=string
        read(ifile,'(a)')string
      enddo
c if the file is a partial file the header is non-standard   
      if (MonteCarlo .ne. '')read(string0,250) nevents
 250  format(1x,i8)
      return
      end


c Same as read_lhef_header, except that more parameters are read.
c Avoid overloading read_lhef_header, meant to be used in utilities
      subroutine read_lhef_header_full(ifile,nevents,itempsc,itempPDF,
     #                                 MonteCarlo)
      use extra_weights
      implicit none
      include 'run.inc'
      logical already_found
      integer ifile,nevents,i,ii,ii2,iistr,ipart,itempsc,itempPDF
      integer banner_mode,banner_ickkw
      character*10 MonteCarlo
      character*180 string,string0
      character*3 event_norm
      common/cevtnorm/event_norm
      double precision temp,remcmass(-16:21)
      common/cremcmass/remcmass
c Scales
      character*80 muR_id_str,muF1_id_str,muF2_id_str,QES_id_str
      common/cscales_id_string/muR_id_str,muF1_id_str,
     #                         muF2_id_str,QES_id_str
      integer mg_rwgt_count
      common/rwgt_count/mg_rwgt_count
      mg_rwgt_count=0
      fxfx_delta=.false.
      banner_mode=0
      banner_ickkw=0
        
      ipart=-1000000
      nevents = -1
      MonteCarlo = ''
      itempsc=0
      itempPDF=0
c
      string='  '
      do while(string.ne.'  -->')
        string0=string
        if (index(string,'</header>').ne.0) return
        read(ifile,'(a)')string
        if (fxfx_delta.and.index(string,'<MCatNLOMatching>').ne.0) then
           do while (index(string,'</MCatNLOMatching>').eq.0)
              read(ifile,'(a)') string
           enddo
           cycle
        endif
        if(index(string,'= nevents').ne.0)
     #    read(string,*)nevents,string0
        if(index(string,'parton_shower').ne.0)then
           ii=iistr(string)
           ii2=min(index(string,'=')-1,ii+9)
           MonteCarlo=string(ii:ii2)
           call case_trap4(ii2-ii+1,MonteCarlo)
        endif
        if(index(string,'event_norm').ne.0)then
           ii=iistr(string)
           event_norm=string(ii:ii+2)
        endif
        if(index(string,'= fxfx_delta').ne.0) read(string,*) fxfx_delta
        if(index(string,'= deltar_mode').ne.0) read(string,*) banner_mode
        if(index(string,'= ickkw').ne.0) read(string,*) banner_ickkw
        if (fxfx_delta) then
           ickkw=banner_ickkw
           deltar_mode=banner_mode
        endif
        if(index(string,'MCatNLO_DELTA').ne.0 .or.
     &       index(string,'mcatnlo_delta').ne.0) then
           ii=iistr(string)
           if (string(ii:ii).eq.'t' .or. string(ii:ii).eq.'T' .or.
     $          string(ii:ii+1).eq.'.t' .or. string(ii:ii+1).eq.'.T')
     $          then
              mcatnlo_delta=.true.
           else
              mcatnlo_delta=.false.
           endif
        endif
        if( index(string,'<montecarlomasses>').ne.0 .or.
     #      index(string,'<MonteCarloMasses>').ne.0 )then
          read(ifile,'(a)')string
          do while( index(string,'</montecarlomasses>').eq.0 .and.
     #             index(string,'</MonteCarloMasses>').eq.0 )
            read(string,*)ipart,temp
            if(ipart.lt.-16.or.ipart.gt.21)then
              write(*,*)'Error in read_lhef_header:'
              write(*,*)' incomprehensible list of parton masses',ipart
              stop
            endif
            remcmass(ipart)=temp
            read(ifile,'(a)')string
          enddo
        endif
c Find the reweight information for scale and PDF uncertainties
        if (index(string,'<initrwgt>').ne.0) then
           dyn_scale(0)=0
           lhaPDFid(0)=0
           lscalevar(1)=.false.
           lpdfvar(1)=.false.
           do_rwgt_scale=.false.
           do_rwgt_pdf=.false.
           do
c     find the start of a weightgroup
              do
                 read(ifile,'(a)')string
                 if (index(string,'<weightgroup').ne.0) exit
                 if (index(string,'</initrwgt').ne.0) exit
              enddo
              if (index(string,"name='scale_variation").ne.0) then
                 do_rwgt_scale=.true.
                 dyn_scale(0)=dyn_scale(0)+1
                 read(ifile,'(a)')string
                 read(string(index(string,'dyn=')+4:),*)
     $                dyn_scale(dyn_scale(0))
                 read(string(index(string,'muR=')+4:),*) scalevarR(1)
                 read(string(index(string,'muF=')+4:),*) scalevarF(1)
                 scalevarR(0)=1d0
                 scalevarF(0)=1d0
                 do
                    read(ifile,'(a)')string
                    if (index(string,'</weightgroup>').ne.0) exit
                    read(string(index(string,'muR=')+4:),*) temp
                    already_found=.false.
                    do i=1,nint(scalevarR(0))
                       if (temp.eq.scalevarR(i)) already_found=.true.
                    enddo
                    if (.not.already_found) then
                       scalevarR(0)=scalevarR(0)+1d0
                       scalevarR(nint(scalevarR(0)))=temp
                    endif
                    read(string(index(string,'muF=')+4:),*) temp
                    already_found=.false.
                    do i=1,nint(scalevarF(0))
                       if (temp.eq.scalevarF(i)) already_found=.true.
                    enddo
                    if (.not.already_found) then
                       scalevarF(0)=scalevarF(0)+1d0
                       scalevarF(nint(scalevarF(0)))=temp
                    endif
                 enddo
                 if (scalevarR(0).gt.1d0 .or. scalevarF(0).gt.1d0) then
                    lscalevar(dyn_scale(0))=.true.
                 else
                    lscalevar(dyn_scale(0))=.false.
                 endif
              elseif (index(string,"name='PDF_variation").ne.0) then
                 do_rwgt_pdf=.true.
                 lhaPDFid(0)=lhaPDFid(0)+1
                 nmemPDF(lhaPDFid(0))=-1
                 do 
                    read(ifile,'(a)')string
                    if (index(string,'</weightgroup>').ne.0) exit
                    nmemPDF(lhaPDFid(0))=nmemPDF(lhaPDFid(0))+1
                    if (nmemPDF(lhaPDFid(0)).eq.0) then
                       read(string(index(string,'PDF=')+4:),*)
     $                      lhaPDFid(lhaPDFid(0))
     $                      ,lhaPDFsetname(lhaPDFid(0))
                       lhaPDFsetname(lhaPDFid(0))
     $                      =trim(adjustl(lhaPDFsetname(lhaPDFid(0))))
                    endif
                 enddo
                 if (nmemPDF(lhaPDFid(0)).gt.0) then
                    lpdfvar(lhaPDFid(0))=.true.
                 else
                    lpdfvar(lhaPDFid(0))=.false.
                 endif
              elseif (index(string,"name='mg_reweighting").ne.0) then
                      do
                        read(ifile,'(a)')string
                        if (index(string,'<weight id').ne.0) then
                                 mg_rwgt_count=mg_rwgt_count+1
                        endif
                        if (index(string,'</weightgroup>').ne.0) exit
                      enddo

              elseif (index(string,'</initrwgt').ne.0) then
                 exit
              endif
           enddo
        endif
        if(index(string,'<scalesfunctionalform>').ne.0) then
           read(ifile,'(a)') muR_id_str
           read(ifile,'(a)') muF1_id_str
           read(ifile,'(a)') muF2_id_str
           read(ifile,'(a)') QES_id_str
        endif
      enddo
c Works only if the name of the MC is the last line of the comments
      MonteCarlo=string0(1:10)
      call case_trap4(10,MonteCarlo)
c Here we are at the end of (user-defined) comments. Now go to end
c of headers
      do while(index(string,'</header>').eq.0)
        string0=string
        read(ifile,'(a)')string
      enddo
c if the file is a partial file the header is non-standard   
      if (MonteCarlo .ne. '') read(string0,250) nevents
 250  format(1x,i8)
      return
      end


      subroutine write_lhef_init(ifile,
     #  IDBMUP,EBMUP,PDFGUP,PDFSUP,IDWTUP,NPRUP,
     #  XSECUP,XERRUP,XMAXUP,LPRUP)
      implicit none
      integer ifile,i,IDBMUP(2),PDFGUP(2),PDFSUP(2),IDWTUP,NPRUP
     $     ,LPRUP(100)
      double precision EBMUP(2),XSECUP(100),XERRUP(100),XMAXUP(100)
c
      write(ifile,'(a)')
     # '  <init>'
      write(ifile,501)IDBMUP(1),IDBMUP(2),EBMUP(1),EBMUP(2),
     #                PDFGUP(1),PDFGUP(2),PDFSUP(1),PDFSUP(2),
     #                IDWTUP,NPRUP
      do i=1,NPRUP
         write(ifile,502) XSECUP(i),XERRUP(i),XMAXUP(i),LPRUP(i)
      enddo
      write(ifile,'(a)')
     # '  </init>'
 501  format(2(1x,i6),2(1x,e14.8),2(1x,i2),2(1x,i8),1x,i2,1x,i3)
 502  format(3(1x,e14.8),1x,i6)
c
      return
      end


      subroutine read_lhef_init(ifile,
     #  IDBMUP,EBMUP,PDFGUP,PDFSUP,IDWTUP,NPRUP,
     #  XSECUP,XERRUP,XMAXUP,LPRUP)
      implicit none
      integer ifile,i,IDBMUP(2),PDFGUP(2),PDFSUP(2),IDWTUP,NPRUP
     $     ,LPRUP(100)
      double precision EBMUP(2),XSECUP(100),XERRUP(100),XMAXUP(100)
      character*80 string
c
      read(ifile,'(a)')string
      read(ifile,*)IDBMUP(1),IDBMUP(2),EBMUP(1),EBMUP(2),
     #                PDFGUP(1),PDFGUP(2),PDFSUP(1),PDFSUP(2),
     #                IDWTUP,NPRUP
      do i=1,NPRUP
         read(ifile,*) XSECUP(i),XERRUP(i),XMAXUP(i),LPRUP(i)
      enddo
      read(ifile,'(a)')string
c
      return
      end

      subroutine write_lhef_event(ifile,
     # NUP,IDPRUP,XWGTUP,SCALUP,AQEDUP,AQCDUP,
     # IDUP,ISTUP,MOTHUP,ICOLUP,PUP,VTIMUP,SPINUP,buff,SCALUP_a)
      use mc_event_records, only: emit_event_line
      use extra_weights
      implicit none
      INTEGER NUP,IDPRUP,IDUP(*),ISTUP(*),MOTHUP(2,*),ICOLUP(2,*)
      DOUBLE PRECISION XWGTUP,SCALUP,AQEDUP,AQCDUP,
     # PUP(5,*),VTIMUP(*),SPINUP(*)
      character*256 event_line
      character*1000 buff
      integer ifile,i,kk,oo,cid
      character*9 ch1
      integer isorh_lhe,ifks_lhe,jfks_lhe,fksfather_lhe,ipartner_lhe
      double precision scale1_lhe,scale2_lhe
      integer ii,j,idwgt
      double precision wgtcentral,wgtmumin,wgtmumax,wgtpdfmin,wgtpdfmax
      integer event_id
      common /c_event_id/ event_id
      integer i_process
      common/c_i_process/i_process
      integer nattr,npNLO,npLO
      common/event_attributes/nattr,npNLO,npLO
      character*500 scale_str
      character*50 str_tmp
      CHARACTER(LEN=1000) ptclusstring
      common /c_ptclusstring/ ptclusstring
      include './run.inc'
      INTEGER MAXFKSLOC
      PARAMETER (MAXFKSLOC=512)
      CHARACTER(LEN=2000) clusterstrings(0:MAXFKSLOC)
      common /c_clusterstrings/ clusterstrings
      INTEGER MAXNUP
      PARAMETER (MAXNUP=500)
      DOUBLE PRECISION SCALUP_a(MAXNUP,MAXNUP)
      logical are_col_conn
      integer n_orderstags
      integer orderstags_glob(maxorders)
      common /c_orderstags_glob/n_orderstags, orderstags_glob
      INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
      integer ipos,qend,iproc_val,nFKS_map,nFKS_attr,ipos_nfks,ipos2,ipos_evt,qend_evt
      character*2000 tmpstr
      character*16 nFKSstr
      character*20 event_type_str
      logical do_rwgt, printed_real, do_print, match_real
      logical wrote_cluster
      logical is_fxfx_ptclusstring
c Matching scales also encode which FxFx partons need jet matching.
c Check before writing any part of the event; an omitted or truncated
c record would silently lose that information in the shower interface.
      if (ickkw.eq.3) then
         call require_lhef_fxfx_info(buff,'write_lhef_event')
         if (.not.is_fxfx_ptclusstring(ptclusstring)) then
            write(*,*) 'ERROR: Missing or invalid FxFx matching scales '
     &           //'in write_lhef_event (ickkw=3).'
            write(*,*) 'Expected a complete <scales pt_clust_...>'
     &           //'</scales> record; cannot write this FxFx event.'
            stop 1
         endif
      endif
      if (fxfx_delta) call check_fxfx_delta_event(.false.,nup,idup,istup,mothup,icolup,pup,
     $     scalup,scalup_a,buff)
c     if event_id is zero or positive (that means that there was a call
c     to write_lhef_header_banner) update it and write it
c RF: don't use the event_id:
      event_id = -99
c
      do_rwgt = do_rwgt_scale .or. do_rwgt_pdf .or. store_rwgt_info
      if (event_id.ge.0) then
         event_id=event_id+1
         if (event_id.le.9) then
            write(event_line,'(a,i1,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.99) then
            write(event_line,'(a,i2,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.999) then
            write(event_line,'(a,i3,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.9999) then
            write(event_line,'(a,i4,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.99999) then
            write(event_line,'(a,i5,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.999999) then
            write(event_line,'(a,i6,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.9999999) then
            write(event_line,'(a,i7,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.99999999) then
            write(event_line,'(a,i8,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         elseif(event_id.le.999999999) then
            write(event_line,'(a,i9,a)') "  <event id='",event_id,"'>"
            call emit_event_line(ifile,trim(event_line))
         else
            write (ifile,*) "ERROR: EVENT ID TOO LARGE",event_id
            write (*,*) "ERROR: EVENT ID TOO LARGE",event_id
            stop
         endif
      elseif(nattr.eq.2) then
         if ( (npLO.ge.10.or.npLO.lt.0) .and.
     &        (npNLO.ge.10.or.npNLO.lt.0)) then
            write(event_line,'(a,i2,a,i2,a)') "  <event npLO=' ",npLO
     $           ," ' npNLO=' ",npNLO," '>"
            call emit_event_line(ifile,trim(event_line))
         elseif( (npLO.lt.10.or.npLO.ge.0) .and.
     &        (npNLO.ge.10.or.npNLO.lt.0)) then
            write(event_line,'(a,i1,a,i2,a)') "  <event npLO=' ",npLO
     $           ," ' npNLO=' ",npNLO," '>"
            call emit_event_line(ifile,trim(event_line))
         elseif( (npLO.ge.10.or.npLO.lt.0) .and.
     &        (npNLO.lt.10.or.npNLO.ge.0)) then
            write(event_line,'(a,i2,a,i1,a)') "  <event npLO=' ",npLO
     $           ," ' npNLO=' ",npNLO," '>"
            call emit_event_line(ifile,trim(event_line))
         elseif( (npLO.lt.10.or.npLO.ge.0) .and.
     &        (npNLO.lt.10.or.npNLO.ge.0)) then
            write(event_line,'(a,i1,a,i1,a)') "  <event npLO=' ",npLO
     $           ," ' npNLO=' ",npNLO," '>"
            call emit_event_line(ifile,trim(event_line))
         endif
      else
         call emit_event_line(ifile,'  <event>')
      endif
      write(event_line,503)NUP,IDPRUP,XWGTUP,SCALUP,AQEDUP,AQCDUP
      call emit_event_line(ifile,trim(event_line))
      do i=1,nup
        write(event_line,504)IDUP(I),ISTUP(I),MOTHUP(1,I),MOTHUP(2,I),
     #                  ICOLUP(1,I),ICOLUP(2,I),
     #                  PUP(1,I),PUP(2,I),PUP(3,I),PUP(4,I),PUP(5,I),
     #                  VTIMUP(I),SPINUP(I)
        call emit_event_line(ifile,trim(event_line))
      enddo
      !! TV: changed this line below to output commented line in events
      !when no scale or pdf variation is performed
      !if(buff(1:1).eq.'#' .and. (do_rwgt .or.
!     &     jwgtinfo.lt.0)) then
      if(buff(1:1).eq.'#') then
         call emit_event_line(ifile,buff(1:len_trim(buff)))
         read(buff,*)ch1,iSorH_lhe,ifks_lhe,jfks_lhe,
     #                    fksfather_lhe,ipartner_lhe,
     #                    scale1_lhe,scale2_lhe,
     #                    jwgtinfo,mexternal,iwgtnumpartn,
     #         wgtcentral,wgtmumin,wgtmumax,wgtpdfmin,wgtpdfmax
         if(jwgtinfo.eq.-5.or.jwgtinfo.eq.-9) then
            call emit_event_line(ifile,'  <mgrwgt>')
            write(event_line,'(1x,d16.10,3(1x,i4))') wgtref,n_ctr_found
     &           ,n_mom_conf, nint(wgtcpower)
            call emit_event_line(ifile,trim(event_line))
            do i=1,n_mom_conf
               do j=1,mexternal
                  write(event_line,'(4(1x,d21.15))')
     &                 (momenta_str(ii,j,i),ii=0,3)
                  call emit_event_line(ifile,trim(event_line))
               enddo
            enddo
            do i=1,n_ctr_found
               call emit_event_line(ifile,trim(adjustl(n_ctr_str(i))))
            enddo
            call emit_event_line(ifile,'  </mgrwgt>')
         endif
         if(abs(jwgtinfo).eq.9)then
            if (do_rwgt_scale .or. do_rwgt_pdf) then
               call emit_event_line(ifile,'  <rwgt>')
               idwgt=1000
               if (do_rwgt_scale) then
                  do oo=0,n_orderstags
                     do kk=1,dyn_scale(0)
                        if (lscalevar(kk)) then
                           do i=1,nint(scalevarF(0))
                              do j=1,nint(scalevarR(0))
                                 idwgt=idwgt+1
                                 write(event_line,601)
     $                                "   <wgt id='",idwgt,"'>"
     $                                ,wgtxsecmu(oo,j,i,kk)," </wgt>"
                                 call emit_event_line(ifile,trim(event_line))
                              enddo
                           enddo
                        else
                           idwgt=idwgt+1
                           write(event_line,601) "   <wgt id='",idwgt,"'>"
     $                          ,wgtxsecmu(oo,1,1,kk)," </wgt>"
                           call emit_event_line(ifile,trim(event_line))
                        endif
                     enddo
                  enddo
               endif
               if (do_rwgt_pdf) then
                  do j=1,lhaPDFid(0)
                     if (lpdfvar(j)) then
                        do i=0,nmemPDF(j)
                           idwgt=idwgt+1
                           write(event_line,601) "   <wgt id='",idwgt,"'>"
     $                          ,wgtxsecPDF(i,j)," </wgt>"
                           call emit_event_line(ifile,trim(event_line))
                        enddo
                     else
                        idwgt=idwgt+1
                        write(event_line,601) "   <wgt id='",idwgt,"'>"
     $                       ,wgtxsecPDF(0,j)," </wgt>"
                        call emit_event_line(ifile,trim(event_line))
                     endif
                  enddo
               endif
               call emit_event_line(ifile,'  </rwgt>')
            endif
         endif
      endif
      printed_real = .false.
      wrote_cluster=.false.
c FxFx: ptclusstring holds the <scales ...> line with pt_clust_*,
c clusterstrings(iproc) one <clustering ...> line per iproc (0 = Born).
c Matching scales were validated before writing the event. Clustering
c strings are written only when set. S-events write the Born clustering
c (iproc=0), H-events at
c most one real clustering: the first whose iproc equals its nFKS
c attribute, or NFKSPROCESS if it has none (any, if NFKSPROCESS <= 0).
c event_type and nFKS attributes are added when absent.
      if (ickkw.eq.3) then
         call emit_event_line(ifile,trim(adjustl(ptclusstring)))
          do cid = 0, MAXFKSLOC
             if (len_trim(clusterstrings(cid)).gt.0) then
                if (index(clusterstrings(cid),'<clustering').ne.0) then
                   tmpstr = trim(adjustl(clusterstrings(cid)))
                   iproc_val = 0
                   ipos = index(tmpstr,'iproc="')
                   if (ipos.gt.0) then
                      qend = index(tmpstr(ipos+7:), '"')
                      if (qend.gt.1) then
                         read(tmpstr(ipos+7:ipos+7+qend-2),*,err=998) iproc_val
998                      continue
                      endif
                   endif
                  do_print = .false.
                  nFKS_attr = -1
                  ipos_nfks = index(tmpstr,'nFKS="')
                  if (ipos_nfks.gt.0) then
                     qend = index(tmpstr(ipos_nfks+6:), '"')
                     if (qend.gt.1) then
                        read(tmpstr(ipos_nfks+6:ipos_nfks+6+qend-2),*,err=999) 
     &                       nFKS_attr
 999                    continue
                     endif
                  endif
                  if (iSorH_lhe.eq.1 .and. iproc_val.eq.0) then
                     do_print = .true.
                  elseif (iSorH_lhe.eq.2 .and. iproc_val.ne.0) then
                     match_real = .false.
                     nFKS_map = NFKSPROCESS
                     if (nFKS_attr.gt.0) then
                        if (nFKS_attr.eq.iproc_val) match_real = .true.
                     elseif (nFKS_map.gt.0) then
                        if (iproc_val.eq.nFKS_map) match_real = .true.
                     else
                        match_real = .true.
                     endif
                     if (match_real .and. .not.printed_real) do_print = .true.
                  endif
                  if (.not.do_print) cycle
                  if (index(tmpstr,'event_type="').eq.0) then
                     if (iSorH_lhe.eq.1) then
                        event_type_str = 'event_type="S"'
                     else
                        event_type_str = 'event_type="H"'
                     endif
                     if (index(tmpstr,'iproc="').gt.0) then
                        ipos = index(tmpstr,'iproc="')
                        qend = index(tmpstr(ipos+7:), '"')
                        if (qend.gt.0) then
                           tmpstr = tmpstr(1:ipos+7+qend-1)//
     &                              ' '//trim(adjustl(event_type_str))//
     &                              tmpstr(ipos+7+qend:)
                        endif
                     endif
                  endif
                  if (nFKS_attr.le.0) then
                     nFKS_map = NFKSPROCESS
                     if (nFKS_map.gt.0) then
                        if (index(tmpstr,'nFKS="').eq.0) then
                           write(nFKSstr,'(I0)') nFKS_map
                           if (index(tmpstr,'iproc="').gt.0) then
                              ipos = index(tmpstr,'iproc="')
                              qend = index(tmpstr(ipos+7:), '"')
                              if (qend.gt.0) then
                                 ! insert after iproc="..." and event_type="..."
                                 ipos2 = ipos+7+qend
                                 if (index(tmpstr(ipos2:),'event_type="').gt.0) then
                                    ipos_evt = index(tmpstr(ipos2:),'event_type="')
                                    qend_evt = index(tmpstr(ipos2+ipos_evt+11:), '"')
                                    if (qend_evt.gt.0) then
                                       ipos2 = ipos2+ipos_evt+11+qend_evt
                                    endif
                                 endif
c ipos2 is the blank after the last attribute; keep it in front of step_1
                                 ipos2 = ipos2-1
                                 tmpstr = tmpstr(1:ipos2)//
     &                                 ' nFKS="'//trim(adjustl(nFKSstr))//'"'//
     &                                 tmpstr(ipos2+1:)
                              endif
                           endif
                        endif
                     endif
                  endif
                   if (fxfx_delta) then
                      if (wrote_cluster.or.index(tmpstr,'</clustering>').eq.0)
     $                   error stop 'fxfx_delta: invalid clustering history'
                      wrote_cluster=.true.
                   endif
                   call emit_event_line(ifile,trim(adjustl(tmpstr)))
                  if (iproc_val.ne.0) printed_real = .true.
                endif
             endif
          enddo
      endif
      if (fxfx_delta.and..not.wrote_cluster) error stop 'fxfx_delta: missing selected clustering'
      if (mcatnlo_delta.and..not.fxfx_delta) then
c Write the <scales> block only for scales related to valid colour lines
         scale_str="<scales muf='-.1E+01' mur='-.1E+01'"
         do i=1,NUP
            if (abs(ISTUP(i)).ne.1) cycle
            do j=1,NUP
               if (abs(ISTUP(j)).ne.1) cycle
               if(i.eq.j)cycle
               are_col_conn=
     &             (ICOLUP(1,i).ne.0.and.ICOLUP(1,i).eq.ICOLUP(1,j)).or.
     &             (ICOLUP(1,i).ne.0.and.ICOLUP(1,i).eq.ICOLUP(2,j)).or.
     &             (ICOLUP(2,i).ne.0.and.ICOLUP(2,i).eq.ICOLUP(1,j)).or.
     &             (ICOLUP(2,i).ne.0.and.ICOLUP(2,i).eq.ICOLUP(2,j))
               if(are_col_conn)then
                  if (.not.(SCALUP_a(i,j).ge.0d0.and.
     &                 SCALUP_a(i,j).le.huge(1d0))) then
                     write(*,*) 'Invalid MC@NLO-Delta dipole scale',
     &                    i,j,SCALUP_a(i,j)
                     stop 1
                  endif
                  write(str_tmp,701)
     &                 " scalup_",i,"_",j,"='",SCALUP_a(i,j),"'"
                  scale_str=trim(scale_str)//trim(str_tmp)
               endif
            enddo
         enddo
         call emit_event_line(ifile,"  "//trim(scale_str)//">")
         call emit_event_line(ifile,"  </scales>")
      endif
      call emit_event_line(ifile,'  </event>')
      do cid = 0, MAXFKSLOC
         clusterstrings(cid) = ''
      enddo
 503  format(1x,i2,1x,i6,4(1x,e14.8))
 504  format(1x,i8,1x,i2,4(1x,i4),5(1x,e24.17),2(1x,e10.4))
 601  format(a12,i4,a2,1x,e11.5,a7)
 701  format(a8,i1,a1,i1,a2,e14.8,a1)
c
      return
      end


c Core of a parton-level event: 24 for a single W+, 6 for a top pair,
c both with light partons in any order, and zero for all other events.
      integer function fxfx_stable_core(n,id)
      implicit none
      integer n,id(*),i,nw,nt,na
      fxfx_stable_core=0
      if (n.lt.3.or.n.gt.6) return
      nw=0
      nt=0
      na=0
      do i=1,n
         select case(id(i))
         case(-5:-1,1:5,21)
            cycle
         case(24)
            nw=nw+1
         case(6)
            nt=nt+1
         case(-6)
            na=na+1
         case default
            return
         end select
         if (i.le.2) return
      enddo
      if (nw.eq.1.and.nt+na.eq.0) fxfx_stable_core=24
      if (nw.eq.0.and.nt.eq.1.and.na.eq.1) fxfx_stable_core=6
      end

c fxfx_delta: is there a colour line between the legs i and j?
      logical function fxfx_delta_connected(i,j,col)
      implicit none
      integer i,j,col(2,*)
      fxfx_delta_connected=i.ne.j.and.(
     $    (col(1,i).gt.0.and.any(col(1,i).eq.col(:,j))).or.
     $    (col(2,i).gt.0.and.any(col(2,i).eq.col(:,j))))
      end

c The scale as it is read back from the event file.
      double precision function fxfx_delta_header(scale)
      implicit none
      double precision scale
      character*14 s
      write(s,'(e14.8)') scale
      read(s,*) fxfx_delta_header
      end

c fxfx_delta: fill the <scales> record with the starting scales of the
c shower for all colour lines, and with one label per final-state leg
c for the merging: the reference scale SCALUP for a parton that needs a
c matched jet, and SCALUP-0.001 GeV for the others.
      subroutine make_fxfx_delta_scales(n,col,scale,starts,match,is_first)
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      integer n,col(2,*),match(*),i,j
      double precision scale,starts(500,*),ref,v,fxfx_delta_header
      logical is_first,fxfx_delta_connected
      character*1000 labels
      common /c_ptclusstring/ labels
      character*48 part
      character*24 num
      if (n.lt.3.or.n.gt.6) error stop 'fxfx_delta: unsupported multiplicity'
      if (.not.is_first) then
         scale=-1d0
         do i=1,n
            do j=1,n
               if (fxfx_delta_connected(i,j,col)) scale=max(scale,starts(i,j))
            enddo
         enddo
      endif
      if (.not.ieee_is_finite(scale).or.scale.le.1d-3) error stop 'fxfx_delta: invalid SCALUP'
      ref=fxfx_delta_header(scale)
      labels='<scales'
      do i=3,n
         v=ref
         if (match(i).eq.-1) v=v-1d-3
         write(num,'(es24.16)') v
         write(part,'(a,i1,3a)') ' pt_clust_',i,'="',trim(adjustl(num)),'"'
         call append(part)
      enddo
      do i=1,n
         do j=1,n
            if (.not.fxfx_delta_connected(i,j,col)) cycle
            v=starts(i,j)
            if (.not.ieee_is_finite(v).or.v.le.0d0) error stop 'fxfx_delta: invalid directed start'
            write(part,'(a,i1,a,i1,a,e14.8,a)') ' scalup_',i,'_',j,'="',v,'"'
            call append(part)
         enddo
      enddo
      call append('></scales>')
      contains
      subroutine append(s)
      character*(*) s
      if (len_trim(labels)+len_trim(s).gt.len(labels)) error stop 'fxfx_delta: scales record overflow'
      labels=trim(labels)//trim(s)
      end subroutine
      end

c fxfx_delta: check an event when it is written and when it is read.
c The entries of <scales> must come in the order in which they are
c written, so that missing, unknown and repeated entries are found.
c Reading fills starts and leaves the labels as they are.
      subroutine check_fxfx_delta_event(reading,n,id,st,mother,col,pup,reference,starts,buff)
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      include 'run.inc'
      logical reading,fxfx_delta_connected
      integer n,id(*),st(*),mother(2,*),col(2,*),i,j,k,typ,kind,ios,ptr
      integer nattr,npNLO,npLO
      common/event_attributes/nattr,npNLO,npLO
      integer core,fxfx_stable_core
      double precision pup(5,*),mt,reference,starts(500,*),v,ref,hi,fxfx_delta_header
      character*(*) buff
      character*1000 labels,s
      common /c_ptclusstring/ labels
      character*16 key
      character*9 info
      character extra

      if (.not.mcatnlo_delta.or.ickkw.ne.3.or.(deltar_mode.ne.0.and.deltar_mode.ne.3))
     $     error stop 'fxfx_delta: inconsistent run parameters'
      if (nattr.ne.2.or.npLO.ne.-1.or.npNLO.lt.0.or.npNLO.gt.2)
     $     error stop 'fxfx_delta: invalid multiplicity attributes'
      read(buff,*,iostat=ios) info,typ
      if (ios.ne.0.or.info.ne.'#aMCatNLO'.or.(typ.ne.1.and.typ.ne.2))
     $     error stop 'fxfx_delta: invalid event type'
      core=fxfx_stable_core(n,id)
      if (core.eq.0.or.n.ne.npNLO+typ+merge(3,2,core.eq.6).or.(core.eq.6.and.npNLO.gt.1))
     $     error stop 'fxfx_delta: inconsistent core or event multiplicity'
      if (any(st(1:2).ne.-1).or.any(st(3:n).ne.1).or.any(mother(:,1:2).ne.0)
     $    .or.any(mother(1,3:n).ne.1).or.any(mother(2,3:n).ne.2))
     $     error stop 'fxfx_delta: need direct stable production'
      mt=0d0
      do i=1,n
         select case (id(i))
         case (24)
            if (i.le.2.or.any(col(:,i).ne.0)) error stop 'fxfx_delta: invalid W+'
         case (1:6)
            if (col(1,i).le.0.or.col(2,i).ne.0) error stop 'fxfx_delta: invalid quark'
         case (-6:-1)
            if (col(2,i).le.0.or.col(1,i).ne.0) error stop 'fxfx_delta: invalid antiquark'
         case (21)
            if (any(col(:,i).le.0).or.col(1,i).eq.col(2,i)) error stop 'fxfx_delta: invalid gluon'
         case default
            error stop 'fxfx_delta: unsupported particle'
         end select
         if (abs(id(i)).eq.6) then
            if (.not.ieee_is_finite(pup(5,i)).or.pup(5,i).le.0d0.or.(mt.gt.0d0.and.pup(5,i).ne.mt))
     $         error stop 'fxfx_delta: invalid top pair masses'
            mt=pup(5,i)
         endif
         do k=1,2
            if (col(k,i).eq.0) cycle
            if (count(col(:,1:n).eq.col(k,i)).ne.2.or.
     $          count(col(k,1:2).eq.col(k,i))+count(col(3-k,3:n).eq.col(k,i)).ne.1)
     $         error stop 'fxfx_delta: invalid colour line'
         enddo
      enddo
      if (.not.ieee_is_finite(reference).or.reference.le.1d-3) error stop 'fxfx_delta: invalid reference'
      ref=fxfx_delta_header(reference)
      k=index(buff,' DR3 ')
      if ((deltar_mode.eq.3).neqv.(k.ne.0)) error stop 'fxfx_delta: inconsistent DR3 marker'
      if (k.ne.0) then
         read(buff(k+5:),*,iostat=ios) kind,v
         if (ios.ne.0) error stop 'fxfx_delta: malformed DR3 marker'
         if (kind.lt.0.or.kind.gt.2.or.((kind.eq.0).neqv.(typ.eq.1)))
     $        error stop 'fxfx_delta: wrong DR3 event type'
         if (.not.ieee_is_finite(v).or.v.le.1d-3) error stop 'fxfx_delta: invalid DR3 ceiling'
         if (abs(v-ref).gt.5.1d-8*ref) error stop 'fxfx_delta: inconsistent DR3 ceiling'
         read(buff(k+5:),*,iostat=ios) kind,v,extra
         if (ios.ge.0) error stop 'fxfx_delta: extra DR3 data'
      endif
      s=adjustl(labels)
      if (s(:7).ne.'<scales') error stop 'fxfx_delta: missing combined scales'
      ptr=8
      do i=3,n
         write(key,'(a,i1,a)') ' pt_clust_',i,'="'
         call number(trim(key),v)
         if (min(abs(v-ref),abs(v-ref+1d-3)).gt.1d-8) error stop 'fxfx_delta: invalid matching label'
c Top quarks are never matched to a jet, but they radiate.
         if (abs(id(i)).eq.6.and.abs(v-ref+1d-3).gt.1d-8)
     $      error stop 'fxfx_delta: top cannot be a matched light jet'
      enddo
      if (reading) starts(:n,:n)=-1d0
      hi=-1d0
      do i=1,n
         do j=1,n
            if (.not.fxfx_delta_connected(i,j,col)) cycle
            write(key,'(a,i1,a,i1,a)') ' scalup_',i,'_',j,'="'
            call number(trim(key),v)
            if (reading) then
               starts(i,j)=v
            else
               if (v.ne.fxfx_delta_header(starts(i,j))) error stop 'fxfx_delta: altered directed start'
            endif
            if (deltar_mode.eq.3.and.v.ne.ref) error stop 'fxfx_delta: directed start differs from SCALUP'
            hi=max(hi,v)
         enddo
      enddo
      if (hi.ne.ref.or.s(ptr:).ne.'></scales>') error stop 'fxfx_delta: inconsistent scales record'
      contains
      subroutine number(prefix,x)
      character*(*) prefix
      double precision x
      integer q,err
      if (ptr+len(prefix).gt.len(s)) error stop 'fxfx_delta: truncated scales record'
      if (s(ptr:ptr+len(prefix)-1).ne.prefix) error stop 'fxfx_delta: missing or unexpected key'
      ptr=ptr+len(prefix)
      q=index(s(ptr:),'"')+ptr-1
      if (q.le.ptr.or.q.ge.len(s)) error stop 'fxfx_delta: missing number'
      if (verify(adjustl(trim(s(ptr:q-1))),' 0123456789.eE+-').ne.0)
     $     error stop 'fxfx_delta: invalid number'
      if (index(trim(adjustl(s(ptr:q-1))),' ').ne.0) error stop 'fxfx_delta: multiple values'
      read(s(ptr:q-1),*,iostat=err) x
      if (err.ne.0.or..not.ieee_is_finite(x).or.x.le.0d0) error stop 'fxfx_delta: invalid scale'
      ptr=q+1
      end subroutine
      end

      subroutine require_lhef_fxfx_info(buff,routine)
c FxFx history selection needs the S/H information in this record.
c AddInfoLHE is true by default; disabling it is unsupported for FxFx.
      implicit none
      character*(*) buff,routine
      if (buff(1:9).ne.'#aMCatNLO') then
         write(*,*) 'ERROR: FxFx event is missing the #aMCatNLO info '
     &        //'line in '//trim(routine)//'.'
         write(*,*) 'Enable AddInfoLHE when generating FxFx '
     &        //'(ickkw=3) events.'
         stop 1
      endif
      return
      end


      logical function is_fxfx_ptclusstring(line)
c Distinguish the one-line FxFx matching record from ordinary <scales>
c blocks and from the separate EW Sudakov <clustering> history.
      implicit none
      character*(*) line
      is_fxfx_ptclusstring=
     &     index(adjustl(line),'<scales ').eq.1 .and.
     &     index(line,'pt_clust_').ne.0 .and.
     &     index(line,'</scales>').ne.0
      return
      end


      subroutine read_lhef_event(ifile,
     # NUP,IDPRUP,XWGTUP,SCALUP,AQEDUP,AQCDUP,
     # IDUP,ISTUP,MOTHUP,ICOLUP,PUP,VTIMUP,SPINUP,buff,SCALUP_a)
      use extra_weights
      implicit none
      INTEGER NUP,IDPRUP,IDUP(*),ISTUP(*),MOTHUP(2,*),ICOLUP(2,*)
      DOUBLE PRECISION XWGTUP,SCALUP,AQEDUP,AQCDUP,
     # PUP(5,*),VTIMUP(*),SPINUP(*)
      integer ifile,i,kk,jj,oo
      character*1000 buff
      character*2000 string
      character*9 ch1
      integer isorh_lhe,ifks_lhe,jfks_lhe,fksfather_lhe,ipartner_lhe
      double precision scale1_lhe,scale2_lhe
      integer ii,j,idwgt
      double precision wgtcentral,wgtmumin,wgtmumax,wgtpdfmin,wgtpdfmax
      integer i_process
      common/c_i_process/i_process
      integer nattr,npNLO,npLO
      common/event_attributes/nattr,npNLO,npLO
      CHARACTER(LEN=1000) ptclusstring
      common /c_ptclusstring/ ptclusstring
      INTEGER FKS_CONFIGS
      PARAMETER (FKS_CONFIGS=512)
      CHARACTER(LEN=2000) clusterstrings(0:FKS_CONFIGS)
      common /c_clusterstrings/ clusterstrings
      integer n_orderstags
      integer orderstags_glob(maxorders)
      common /c_orderstags_glob/n_orderstags, orderstags_glob
      INTEGER MAXNUP
      PARAMETER (MAXNUP=500)
      include 'run.inc'
      DOUBLE PRECISION SCALUP_a(MAXNUP,MAXNUP)
      integer mg_rwgt_count
      common/rwgt_count/mg_rwgt_count
      logical is_fxfx_ptclusstring
c
      ptclusstring=' '
      read(ifile,'(a)')string
      nattr=0
      npNLO=-1
      npLO=-1
      if (index(string,'npLO').ne.0) then
         nattr=2
         read(string(index(string,'npLO')+6:),*) npLO
      endif
      if (index(string,'npNLO').ne.0) then
         nattr=2
         read(string(index(string,'npNLO')+7:),*) npNLO
      endif
      read(ifile,*)NUP,IDPRUP,XWGTUP,SCALUP,AQEDUP,AQCDUP
      if (fxfx_delta) then
         if (nup.lt.3.or.nup.gt.6.or.npNLO.lt.0.or.npNLO.gt.2)
     $      error stop 'fxfx_delta: invalid particle count'
         if (trim(adjustl(string)).ne."<event npLO=' -1 ' npNLO=' "//achar(48+npNLO)//" '>")
     $      error stop 'fxfx_delta: invalid event attributes'
      endif
      do i=1,nup
        read(ifile,*)IDUP(I),ISTUP(I),MOTHUP(1,I),MOTHUP(2,I),
     #                  ICOLUP(1,I),ICOLUP(2,I),
     #                  PUP(1,I),PUP(2,I),PUP(3,I),PUP(4,I),PUP(5,I),
     #                  VTIMUP(I),SPINUP(I)
      enddo
      read(ifile,'(a)')buff
      if (ickkw.eq.3) call require_lhef_fxfx_info(
     &     buff,'read_lhef_event')
      if(buff(1:1).eq.'#')then
         read(buff,*)ch1,iSorH_lhe,ifks_lhe,jfks_lhe,
     #                    fksfather_lhe,ipartner_lhe,
     #                    scale1_lhe,scale2_lhe,
     #                    jwgtinfo,mexternal,iwgtnumpartn,
     #         wgtcentral,wgtmumin,wgtmumax,wgtpdfmin,wgtpdfmax
         if(jwgtinfo.eq.-5 .or. jwgtinfo.eq.-9) then
            read(ifile,'(a)')string
            read(ifile,*) wgtref,n_ctr_found,n_mom_conf,wgtcpower
            if (.not.allocated(momenta_str)) allocate(momenta_str(0:3
     $           ,max_mext,max_mom_str))
            if (n_mom_conf.gt.max_mom_str .or. mexternal.gt.max_mext)
     $           then
               deallocate(momenta_str)
               max_mom_str=max(n_mom_conf,max_mom_str)
               max_mext=max(mexternal,max_mext)
               allocate(momenta_str(0:3,max_mext,max_mom_str))
            endif
            do i=1,n_mom_conf
               do j=1,mexternal
                  read (ifile,*) (momenta_str(ii,j,i),ii=0,3)
               enddo
            enddo
            if (.not.allocated(n_ctr_str))
     $           allocate(n_ctr_str(max_n_ctr))
            if (n_ctr_found.gt.max_n_ctr) then
               deallocate(n_ctr_str)
               max_n_ctr=n_ctr_found
               allocate(n_ctr_str(max_n_ctr))
            endif
            do i=1,n_ctr_found
               read (ifile,'(a)') n_ctr_str(i)
            enddo
            read(ifile,'(a)')string
         endif
         if(abs(jwgtinfo).eq.9)then
            if (do_rwgt_scale .or. do_rwgt_pdf) then
               read(ifile,'(a)')string
               wgtref=XWGTUP
               if (do_rwgt_scale) then
                  do oo=0,n_orderstags
                     do kk=1,dyn_scale(0)
                        if (lscalevar(kk)) then
                           do i=1,nint(scalevarF(0))
                              do j=1,nint(scalevarR(0))
                                 call read_rwgt_line(ifile,idwgt
     $                                ,wgtxsecmu(oo,j,i,kk))
                              enddo
                           enddo
                        else
                           call read_rwgt_line(ifile,idwgt,wgtxsecmu(oo,1,1
     $                       ,kk))
                        endif
                     enddo
                  enddo
               endif
               if (do_rwgt_pdf) then
                  do j=1,lhaPDFid(0)
                     if (lpdfvar(j)) then
                        do i=0,nmemPDF(j)
                           call read_rwgt_line(ifile,idwgt,wgtxsecPDF(i
     $                          ,j))
                        enddo
                     else
                        call read_rwgt_line(ifile,idwgt,wgtxsecPDF(0,j))
                     endif
                  enddo
               endif
               if(mg_rwgt_count.ne.0) then
                   do i=1,mg_rwgt_count
                      read(ifile,'(a)')string
                   enddo
                   read(ifile,'(a)')string
               else
                  read(ifile,'(a)')string ! this is for closing <\rwgt>
               endif
            else
               if(mg_rwgt_count.ne.0) then
                  read(ifile,'(a)')string ! this is for beginning <rwgt>
                  do i=1,mg_rwgt_count
                     read(ifile,'(a)')string
                  enddo
                  read(ifile,'(a)')string ! this is for closing <\rwgt>
               endif
            endif
         endif

          if (ickkw.eq.3) then
             read(ifile,'(a)') string
             if (is_fxfx_ptclusstring(string)) then
                if (len_trim(string).gt.len(ptclusstring)) then
                   write(*,*) 'ERROR: FxFx matching scales exceed '
     &                  //'the ptclusstring buffer in read_lhef_event.'
                   stop 1
                endif
                ptclusstring=string
                read(ifile,'(a)') string
             else if (fxfx_delta) then
                error stop 'fxfx_delta: missing scales record'
             endif
             if (fxfx_delta) call check_fxfx_delta_event(.true.,nup,idup,istup,mothup,icolup,pup,
     $            scalup,scalup_a,buff)
             ! Consume one or more <clustering ...> lines
             do i=0,FKS_CONFIGS
                clusterstrings(i) = ''
             enddo
             if (fxfx_delta.and.index(string,'<clustering').eq.0)
     $          error stop 'fxfx_delta: missing clustering history'
             do while (index(string,'<clustering').ne.0)
                ! slot = iproc attribute (0 if absent or out of range)
                ii = 0
                if (index(string,'iproc="').ne.0) then
                   jj = index(string,'iproc="')
                   kk = index(string(jj+7:), '"')
                   if (kk.gt.1) then
                      read(string(jj+7:jj+7+kk-2),*,err=1110) ii
                   endif
                endif
1110            continue
                if (ii.ge.0 .and. ii.le.FKS_CONFIGS) then
                   clusterstrings(ii) = trim(adjustl(string))
                else
                   clusterstrings(0) = trim(adjustl(string))
                endif
                if (fxfx_delta) then
                   if (index(string,'</clustering>').eq.0.or.index(string,'iproc="').eq.0.or.
     $                ii.lt.0.or.ii.gt.fks_configs.or.((ii.eq.0).neqv.(iSorH_lhe.eq.1)))
     $                error stop 'fxfx_delta: inconsistent clustering history'
                endif
                read(ifile,'(a)') string
                if (fxfx_delta.and.index(string,'<clustering').ne.0)
     $             error stop 'fxfx_delta: duplicate clustering history'
             enddo
             ! re-read the first non-<clustering> line
             backspace(ifile)
          endif
      else
         if(mg_rwgt_count.ne.0) then
             read(ifile,'(a)')string ! this is for beginning <rwgt>
             do i=1,mg_rwgt_count
                read(ifile,'(a)')string
             enddo
             read(ifile,'(a)')string ! this is for closing <\rwgt>
         endif
         string=buff(1:len_trim(buff))
         buff=' '
         backspace(ifile)
      endif
      if (mcatnlo_delta.and..not.fxfx_delta) then
c Read the <scales> block
         do i=1,NUP
            do j=1,NUP
               SCALUP_a(i,j)=-1d0
            enddo
         enddo
         read(ifile,'(a)')string
         do i=1,len(trim(string))-6
            if(string(i:i+5).eq.'scalup' .or.
     &           string(i:i+5).eq.'SCALUP')then
               read(string(i+7:i+7),*)ii
               read(string(i+9:i+9),*)jj
               read(string(i+12:i+25),*)SCALUP_a(ii,jj)
            endif
         enddo
         read(ifile,'(a)')string
         if(index(string,'</scales').eq.0)then
            write(*,*)'In read_lhef_event:'
            write(*,*)'Could not find the end of scales block:'
            write(*,*)string(1:len_trim(string))
            stop
         endif
      endif
      read(ifile,'(a)')string
      ! a <scales> block not read above is read here (SCALUP_a);
      ! otherwise the </event> check below would fail
      if(index(string,'<scales').ne.0) then
         if (fxfx_delta) error stop 'fxfx_delta: duplicate scales record'
         do i=1,NUP
            do j=1,NUP
               SCALUP_a(i,j)=-1d0
            enddo
         enddo
         do i=1,len(trim(string))-6
            if(string(i:i+5).eq.'scalup' .or.
     &           string(i:i+5).eq.'SCALUP')then
               read(string(i+7:i+7),*)ii
               read(string(i+9:i+9),*)jj
               read(string(i+12:i+25),*)SCALUP_a(ii,jj)
            endif
         enddo
         read(ifile,'(a)')string
         if(index(string,'</scales').eq.0)then
            write(*,*)'In read_lhef_event (late):'
            write(*,*)'Could not find the end of scales block:'
            write(*,*)string(1:len_trim(string))
            stop
         endif
         read(ifile,'(a)')string
      endif
      if(index(string,'</event').eq.0) then
         write (*,*) 'ERROR #3: Cannot find end of event in'/
     $        /' handling_lhe_event.f'
         write (*,*) string
         stop 1
      endif
c
      return
      end


c Same as read_lhef_event, except for the end-of-file catch
      subroutine read_lhef_event_catch(ifile,
     # NUP,IDPRUP,XWGTUP,SCALUP,AQEDUP,AQCDUP,
     # IDUP,ISTUP,MOTHUP,ICOLUP,PUP,VTIMUP,SPINUP,buff,SCALUP_a)
      use extra_weights
      implicit none
      INTEGER NUP,IDPRUP,IDUP(*),ISTUP(*),MOTHUP(2,*),ICOLUP(2,*)
      DOUBLE PRECISION XWGTUP,SCALUP,AQEDUP,AQCDUP,
     # PUP(5,*),VTIMUP(*),SPINUP(*)
      integer ifile,i,kk,jj,oo
      character*1000 buff
      character*2000 string
      character*9 ch1
      integer isorh_lhe,ifks_lhe,jfks_lhe,fksfather_lhe,ipartner_lhe
      double precision scale1_lhe,scale2_lhe
      integer ii,j,idwgt
      double precision wgtcentral,wgtmumin,wgtmumax,wgtpdfmin,wgtpdfmax
      integer i_process
      common/c_i_process/i_process
      integer nattr,npNLO,npLO
      common/event_attributes/nattr,npNLO,npLO
      integer n_orderstags
      integer orderstags_glob(maxorders)
      common /c_orderstags_glob/n_orderstags, orderstags_glob
      INTEGER MAXNUP
      PARAMETER (MAXNUP=500)
      include 'run.inc'
      DOUBLE PRECISION SCALUP_a(MAXNUP,MAXNUP)
      CHARACTER(LEN=1000) ptclusstring
      common /c_ptclusstring/ ptclusstring
      INTEGER FKS_CONFIGS
      PARAMETER (FKS_CONFIGS=512)
      CHARACTER(LEN=2000) clusterstrings(0:fks_configs)
      common /c_clusterstrings/ clusterstrings
      logical is_fxfx_ptclusstring
c
      ptclusstring=' '
      read(ifile,'(a)')string
      if(index(string,'<event').eq.0)then
        if(index(string,'</LesHouchesEvents>').ne.0)then
          buff='endoffile'
          return
        else
          write(*,*)'Unknown structure in read_lhef_event_catch:'
          write(*,*)string(1:len_trim(string))
          stop
        endif
      endif
      nattr=0
      npNLO=-1
      npLO=-1
      if (index(string,'npLO').ne.0) then
         nattr=2
         read(string(index(string,'npLO')+6:),*) npLO
      endif
      if (index(string,'npNLO').ne.0) then
         nattr=2
         read(string(index(string,'npNLO')+7:),*) npNLO
      endif
      read(ifile,*)NUP,IDPRUP,XWGTUP,SCALUP,AQEDUP,AQCDUP
      if (fxfx_delta) then
         if (nup.lt.3.or.nup.gt.6.or.npNLO.lt.0.or.npNLO.gt.2)
     $      error stop 'fxfx_delta: invalid particle count'
         if (trim(adjustl(string)).ne."<event npLO=' -1 ' npNLO=' "//achar(48+npNLO)//" '>")
     $      error stop 'fxfx_delta: invalid event attributes'
      endif
      do i=1,nup
        read(ifile,*)IDUP(I),ISTUP(I),MOTHUP(1,I),MOTHUP(2,I),
     #                  ICOLUP(1,I),ICOLUP(2,I),
     #                  PUP(1,I),PUP(2,I),PUP(3,I),PUP(4,I),PUP(5,I),
     #                  VTIMUP(I),SPINUP(I)
      enddo
      read(ifile,'(a)')buff
      if (ickkw.eq.3) call require_lhef_fxfx_info(
     &     buff,'read_lhef_event_catch')
      if(buff(1:1).eq.'#')then
         read(buff,*)ch1,iSorH_lhe,ifks_lhe,jfks_lhe,
     #                    fksfather_lhe,ipartner_lhe,
     #                    scale1_lhe,scale2_lhe,
     #                    jwgtinfo,mexternal,iwgtnumpartn,
     #         wgtcentral,wgtmumin,wgtmumax,wgtpdfmin,wgtpdfmax
         if(jwgtinfo.eq.-5 .or. jwgtinfo.eq.-9) then
            read(ifile,'(a)')string
            read(ifile,*) wgtref,n_ctr_found,n_mom_conf,wgtcpower
            if (.not.allocated(momenta_str)) allocate(momenta_str(0:3
     $           ,max_mext,max_mom_str))
            if (n_mom_conf.gt.max_mom_str .or. mexternal.gt.max_mext)
     $           then
               deallocate(momenta_str)
               max_mom_str=max(n_mom_conf,max_mom_str)
               max_mext=max(mexternal,max_mext)
               allocate(momenta_str(0:3,max_mext,max_mom_str))
            endif
            do i=1,n_mom_conf
               do j=1,mexternal
                  read (ifile,*) (momenta_str(ii,j,i),ii=0,3)
               enddo
            enddo
            if (.not.allocated(n_ctr_str))
     $           allocate(n_ctr_str(max_n_ctr))
            if (n_ctr_found.gt.max_n_ctr) then
               deallocate(n_ctr_str)
               max_n_ctr=n_ctr_found
               allocate(n_ctr_str(max_n_ctr))
            endif
            do i=1,n_ctr_found
               read (ifile,'(a)') n_ctr_str(i)
            enddo
            read(ifile,'(a)')string
         endif
         if(abs(jwgtinfo).eq.9)then
            if (do_rwgt_scale .or. do_rwgt_pdf) then
               read(ifile,'(a)')string
               wgtref=XWGTUP
               if (do_rwgt_scale) then
                  do oo=0,n_orderstags
                     do kk=1,dyn_scale(0)
                        if (lscalevar(kk)) then
                           do i=1,nint(scalevarF(0))
                              do j=1,nint(scalevarR(0))
                                 call read_rwgt_line(ifile,idwgt
     $                                ,wgtxsecmu(oo,j,i,kk))
                              enddo
                           enddo
                        else
                           call read_rwgt_line(ifile,idwgt,wgtxsecmu(oo
     $                          ,1,1,kk))
                        endif
                     enddo
                  enddo
               endif
               if (do_rwgt_pdf) then
                  do j=1,lhaPDFid(0)
                     if (lpdfvar(j)) then
                        do i=0,nmemPDF(j)
                           call read_rwgt_line(ifile,idwgt,wgtxsecPDF(i
     $                          ,j))
                        enddo
                     else
                        call read_rwgt_line(ifile,idwgt,wgtxsecPDF(0,j))
                     endif
                  enddo
               endif
               read(ifile,'(a)')string
            endif
         endif
          if (ickkw.eq.3) then
             read(ifile,'(a)') string
             if (is_fxfx_ptclusstring(string)) then
                if (len_trim(string).gt.len(ptclusstring)) then
                   write(*,*) 'ERROR: FxFx matching scales exceed the '
     &                  //'ptclusstring buffer in read_lhef_event_catch.'
                   stop 1
                endif
                ptclusstring=string
                read(ifile,'(a)') string
             else if (fxfx_delta) then
                error stop 'fxfx_delta: missing scales record'
             endif
             if (fxfx_delta) call check_fxfx_delta_event(.true.,nup,idup,istup,mothup,icolup,pup,
     $            scalup,scalup_a,buff)
             ! Consume one or more <clustering ...> lines
             do i=0,fks_configs
                clusterstrings(i) = ''
             enddo
             if (fxfx_delta.and.index(string,'<clustering').eq.0)
     $          error stop 'fxfx_delta: missing clustering history'
             do while (index(string,'<clustering').ne.0)
                ! slot = iproc attribute (0 if absent or out of range)
                ii = 0
                if (index(string,'iproc="').ne.0) then
                   jj = index(string,'iproc="')
                   kk = index(string(jj+7:), '"')
                   if (kk.gt.1) then
                      read(string(jj+7:jj+7+kk-2),*,err=2110) ii
                   endif
                endif
2110            continue
                if (ii.ge.0 .and. ii.le.fks_configs) then
                   clusterstrings(ii) = trim(adjustl(string))
                else
                   clusterstrings(0) = trim(adjustl(string))
                endif
                if (fxfx_delta) then
                   if (index(string,'</clustering>').eq.0.or.index(string,'iproc="').eq.0.or.
     $                ii.lt.0.or.ii.gt.fks_configs.or.((ii.eq.0).neqv.(iSorH_lhe.eq.1)))
     $                error stop 'fxfx_delta: inconsistent clustering history'
                endif
                read(ifile,'(a)') string
                if (fxfx_delta.and.index(string,'<clustering').ne.0)
     $             error stop 'fxfx_delta: duplicate clustering history'
             enddo
             backspace(ifile)
          endif
      else
         string=buff(1:len_trim(buff))
         buff=' '
         backspace(ifile)
      endif
      if (mcatnlo_delta.and..not.fxfx_delta) then
c Read the <scales> block
         do i=1,NUP
            do j=1,NUP
               SCALUP_a(i,j)=-1d0
            enddo
         enddo
         read(ifile,'(a)')string
         do i=1,len(trim(string))-6
            if(string(i:i+5).eq.'scalup' .or.
     &           string(i:i+5).eq.'SCALUP')then
               read(string(i+7:i+7),*)ii
               read(string(i+9:i+9),*)jj
               read(string(i+12:i+25),*)SCALUP_a(ii,jj)
            endif
         enddo
         read(ifile,'(a)')string
         if(index(string,'</scales').eq.0)then
            write(*,*)'In read_lhef_event:'
            write(*,*)'Could not find the end of scales block:'
            write(*,*)string(1:len_trim(string))
            stop
         endif
      endif
      read(ifile,'(a)')string
      ! a <scales> block not read above is read here (SCALUP_a);
      ! otherwise the </event> check below would fail
      if(index(string,'<scales').ne.0) then
         if (fxfx_delta) error stop 'fxfx_delta: duplicate scales record'
         do i=1,NUP
            do j=1,NUP
               SCALUP_a(i,j)=-1d0
            enddo
         enddo
         do i=1,len(trim(string))-6
            if(string(i:i+5).eq.'scalup' .or.
     &           string(i:i+5).eq.'SCALUP')then
               read(string(i+7:i+7),*)ii
               read(string(i+9:i+9),*)jj
               read(string(i+12:i+25),*)SCALUP_a(ii,jj)
            endif
         enddo
         read(ifile,'(a)')string
         if(index(string,'</scales').eq.0)then
            write(*,*)'In read_lhef_event_catch (late):'
            write(*,*)'Could not find the end of scales block:'
            write(*,*)string(1:len_trim(string))
            stop
         endif
         read(ifile,'(a)')string
      endif
      if(index(string,'</event').eq.0) then
         write (*,*) 'ERROR #4: Cannot find end of event in'/
     $        /' handling_lhe_event.f'
         stop 1
      endif
c
      return
      end



      subroutine copy_header(infile,outfile,nevts)
c Copy the header (banner) of the LHE file open on unit infile to the
c one open on unit outfile, updating the number of events. Records
c longer than buff2 are copied in several chunks, so that long entries
c of the run_card (e.g. systematics_arguments) are not truncated: the
c length of buff2 only sets how much of a record is inspected for the
c 'nevents' and 'ickkw' entries (both are short).
      implicit none
      include 'run.inc'
      character*250 buff2
      integer nevts,infile,outfile,nread
      logical complete,eof
c
      buff2=' '
      do while(.true.)
         call read_record_head(infile,buff2,nread,complete,eof)
         if(eof) exit
         if(index(buff2,'= nevents').eq.0)then
            call write_record(outfile,infile,buff2,nread,complete)
         elseif(.not.complete)then
            call skip_rest_of_record(infile)
         endif
         if(index(buff2,'= nevents').ne.0) exit
         if(index(buff2,'= ickkw').ne.0) read(buff2,*) ickkw
      enddo
      write(outfile,*)
     &     nevts,' = nevents    ! Number of unweighted events requested'
      do while(index(buff2,'</header>').eq.0)
         call read_record_head(infile,buff2,nread,complete,eof)
         if(eof) exit
         if(index(buff2,'= ickkw').ne.0) read(buff2,*) ickkw
         call write_record(outfile,infile,buff2,nread,complete)
      enddo
c
      return
      end


      subroutine read_record_head(iunit,buff,nread,complete,eof)
c Read into buff (at most len(buff) characters of) the next record of
c the file open on unit iunit. len(buff) is not a limit on the record
c length, it only sets how much of it is read at a time.
c nread is the number of characters
c actually read and buff is blank-padded beyond that. complete is
c .true. if the whole record has been read; when it is .false. the
c remaining part of the record is still to be read from iunit (use
c copy_rest_of_record or skip_rest_of_record for that). eof is .true.
c if the end of the file has been reached, in which case buff is blank.
      implicit none
      integer iunit,nread
      character*(*) buff
      logical complete,eof
c
      buff=' '
      nread=0
      complete=.false.
      eof=.false.
      read(iunit,'(a)',advance='no',size=nread,eor=10,end=20) buff
      return
 10   complete=.true.
      return
 20   eof=.true.
      return
      end


      subroutine copy_rest_of_record(iunit,ofile)
c Copy to ofile whatever is left of the record being read on unit
c iunit, and terminate the record on ofile.
      implicit none
      integer iunit,ofile,nread
      character*250 chunk
      logical complete,eof
c
      do
         call read_record_head(iunit,chunk,nread,complete,eof)
         if(complete.or.eof)then
            write(ofile,'(a)') chunk(1:nread)
            return
         endif
         write(ofile,'(a)',advance='no') chunk(1:nread)
      enddo
      end


      subroutine skip_rest_of_record(iunit)
c Discard whatever is left of the record being read on unit iunit.
      implicit none
      integer iunit,nread
      character*250 chunk
      logical complete,eof
c
      do
         call read_record_head(iunit,chunk,nread,complete,eof)
         if(complete.or.eof) return
      enddo
      end


      subroutine write_record(ofile,iunit,buff,nread,complete)
c Write buff(1:nread) to ofile as a complete record. If the record read
c from unit iunit did not fit in buff (complete=.false.), the rest of
c it is copied from iunit to ofile before terminating the record.
      implicit none
      integer ofile,iunit,nread
      character*(*) buff
      logical complete
c
      if(complete)then
         write(ofile,'(a)') buff(1:nread)
      else
         write(ofile,'(a)',advance='no') buff(1:nread)
         call copy_rest_of_record(iunit,ofile)
      endif
      return
      end


      subroutine copy_open_file(iunit,ofile)
c Copy the whole content of the file open on unit iunit to ofile,
c preserving records of arbitrary length.
      implicit none
      integer iunit,ofile,nread
      character*250 buff
      logical complete,eof
c
      do
         call read_record_head(iunit,buff,nread,complete,eof)
         if(eof) return
         call write_record(ofile,iunit,buff,nread,complete)
      enddo
      end


      subroutine fill_MC_mshell_wrap(MC,masses)
      double precision mcmass(-16:21),masses(-16:21)
      common/cmcmass/mcmass
      character*10 MonteCarlo,MC
      common/cMonteCarloType/MonteCarlo
      MonteCarlo=MC
      call case_trap4(10,MonteCarlo)
      call fill_MC_mshell()
      do i=-16,21
         masses(i)=mcmass(i)
      enddo
      return
      end


      function iistr(string)
c returns the position of the first non-blank character in string
      implicit none
      logical is_i
      character*(*) string
      integer i,iistr
c
      is_i=.false.
      iistr=0
      do i=1,len(string)
         if(string(i:i).ne.' '.and..not.is_i)then
            is_i=.true.
            iistr=i
         endif
      enddo

      return
      end


      subroutine case_trap3(ilength,name)
c**********************************************************    
c change the string to lowercase if the input is not
c**********************************************************
      implicit none
c
c     ARGUMENT
c      
      character*(*) name
c
c     LOCAL
c
      integer i,k,ilength

      do i=1,ilength
         k=ichar(name(i:i))
         if(k.ge.65.and.k.le.90) then  !upper case A-Z
            k=ichar(name(i:i))+32   
            name(i:i)=char(k)        
         endif
      enddo

      return
      end


      subroutine case_trap4(ilength,name)
c**********************************************************    
c change the string to uppercase if the input is not
c**********************************************************
      implicit none
c
c     ARGUMENT
c      
      character*(*) name
c
c     LOCAL
c
      integer i,k,ilength

      do i=1,ilength
         k=ichar(name(i:i))
         if(k.ge.97.and.k.le.122) then  !lower case A-Z
            k=ichar(name(i:i))-32   
            name(i:i)=char(k)        
         endif
      enddo

      return
      end


      subroutine read_rwgt_line(unit,id,wgt)
c read a line in the <rwgt> tag. The syntax should be
c  <wgt id='1001'> 0.1234567e+01 </wgt>
c The id should be exactly 4 digits long.
      implicit none
      integer unit,id,wgt_start,id_start
      double precision wgt
      character*100 buff
      read (unit,'(a)') buff
c Use char() to make sure that the non-standard characters are compiler
c independent (char(62)=">", char(61)="=", char(39)="'")
      wgt_start=index(buff,CHAR(39)//CHAR(62))+2
      id_start=index(buff,'id'//CHAR(61)//CHAR(39))+4
      read (buff(id_start:100),'(i4)') id
      read (buff(wgt_start:100),*) wgt
      return
      end

