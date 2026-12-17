      double precision function transport(beam,q,ir,jr,ib,jb,mode)
      use weight_lines, only: bjx,parton_pdg,parton_pdg_uborn,scales2
      implicit none
      include 'run.inc'
      integer,intent(in) :: beam,ir,jr,ib,jb,mode
      double precision,intent(in) :: q
      integer fr,fb,ps
      double precision xr,xb,mur,mub,t,ar,ab,cr,cb
      double precision,external :: drpdf,pdg2pdf
      if (lpp(beam).ne.1) error stop 'proton beams required'
      fr=parton_pdg(beam,jr,ir)
      fb=parton_pdg_uborn(beam,jb,ib)
      if (fr.eq.21) fr=0
      if (fb.eq.21) fb=0
      xr=bjx(beam,ir)
      xb=bjx(beam,ib)
      mur=sqrt(scales2(3,ir))
      mub=sqrt(scales2(3,ib))
      t=merge(max(2d0,q),q,mode.eq.7)
      ps=merge(15,13,mode.eq.6.or.mode.eq.10)
      ar=drpdf(ps,fr,xr,t)
      ab=drpdf(ps,fb,xb,t)
      if (mode.lt.9) then
         cr=drpdf(ps,fr,xr,mur)
         cb=drpdf(ps,fb,xb,mub)
      else
! Direct change of the relative luminosity. This comparison changes
! the hard-scale anchor. Use it for a diagnostic of the rate only.
         cr=pdg2pdf(lpp(beam),fr,beam,xr,mur)
         cb=pdg2pdf(lpp(beam),fb,beam,xb,mub)
      endif
! Follow evolution() where an evolution ratio cannot be defined.
      transport=1d0
      if (min(ar,ab,cr,cb).gt.0d0) transport=(ar/cr)*(cb/ab)
      if (.not.ieee_is_finite(transport)) error stop 'invalid transport factor'
      end function

      double precision function profile_alpha(q,pt0)
      implicit none
      double precision,intent(in) :: q,pt0
      double precision c,b
      if (q.gt.@MB@) then
         c=@L5@
         b=23d0
      else if (q.gt.@MC@) then
         c=@L4@
         b=25d0
      else
         c=@L3@
         b=27d0
      endif
      profile_alpha=12d0*acos(-1d0)/(b*log((q*q+pt0*pt0)/c**2))
      end function
