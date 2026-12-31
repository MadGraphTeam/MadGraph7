c MadLoop's entry points of an mg7 output whose P directory has a C++
c virtual (PMM_B<n>_V): BinothLHA.f, check_poles.f and check_sudakov.f
c call them as they call MadLoop's, and they call its MadMatrix library
c through mc_virtual_madmatrix (Source/BornSupport). nlo_virtual.inc,
c written with the output, names the library. nlo_virtual.mk links this
c file instead of libMadLoop.a.

      subroutine virtual_madmatrix_load()
      use mc_virtual_madmatrix, only: mmv_load, mmv_lanes
      implicit none
      include 'nlo_virtual.inc'
      call mmv_load(NLO_VIRTUAL_LIBRARY, NLO_VIRTUAL_MODEL,
     $     NLO_VIRTUAL_FINGERPRINT, NLO_VIRTUAL_SPLIT_ORDERS,
     $     NLO_VIRTUAL_NSQSO_BORN, NLO_VIRTUAL_FILTER_PREFIX)
      call virtual_note_lanes(mmv_lanes())
      end

c MadLoop's helicity of the following calls, USERHEL: -1 sums them. A
c call with a helicity keeps it for the calls without one, as MadLoop's
c SLOOPMATRIXHEL_FLAVOR does (check_sudakov.f resets it to -1).
      block data virtual_madmatrix_userhel
      implicit none
      integer userhel
      common/userchoice/userhel
      data userhel/-1/
      end

      subroutine sloopmatrixhel_thres_flavor(p, hel, flav_idx, ans,
     $     prec_asked, prec_found, ret_code)
      implicit none
      double precision p(0:3,*), ans(0:3,0:*), prec_asked
      double precision prec_found(0:*)
      integer hel, flav_idx, ret_code
      integer userhel
      common/userchoice/userhel
      userhel = hel
      call sloopmatrix_thres_flavor(p, flav_idx, ans, prec_asked,
     $     prec_found, ret_code)
      end

c The constants of the evolution of the parameters that running.py evolves
c (nlo_virtual_running.f), once, at the first call: they need ALPHAS,
c which the run sets up before it
      subroutine virtual_madmatrix_running()
      use mc_virtual_madmatrix, only: mmv_set_running
      implicit none
      include 'nlo_virtual.inc'
      double precision flavours, g0(max(1,nlo_virtual_nrunning_scales))
      logical done
      save done
      data done/.false./
      if (done) return
      done = .true.
      if (nlo_virtual_nrunning_scales.eq.0) return
      call mg7_nlo_virtual_running_constants(flavours, g0)
      call mmv_set_running(flavours, g0, nlo_virtual_running_blocks)
      end

      subroutine sloopmatrix_thres_flavor(p, flav_idx, ans, prec_asked,
     $     prec_found, ret_code)
      use mc_virtual_madmatrix, only: mmv_evaluate, mmv_record,
     $     mmv_answer_dimension
      implicit none
      double precision p(0:3,*), ans(0:3,0:*), prec_asked
      double precision prec_found(0:*)
      integer flav_idx, ret_code
      integer userhel
      common/userchoice/userhel
      logical virtual_recording
      external virtual_recording
c the strong coupling at the extra scale of running.py (GOTHER) that the
c model's last UPDATE_AS_PARAM set, and that scale (the model's mu'), as
c MadLoop's couplings read them
      double precision gx, mg7_nlo_virtual_extra_scale_g
      double precision mux, mg7_nlo_virtual_extra_scale
      external mg7_nlo_virtual_extra_scale_g, mg7_nlo_virtual_extra_scale
      include 'coupl.inc'
      include 'nlo_virtual.inc'
      call virtual_madmatrix_load()
      call virtual_madmatrix_running()
      gx = mg7_nlo_virtual_extra_scale_g()
      mux = mg7_nlo_virtual_extra_scale()
c As MadLoop: a flavour it does not have gives zeros, and the return code
c and accuracies are left as they are
      if (flav_idx.lt.1.or.flav_idx.gt.nlo_virtual_nflavours) then
         ans(0:3,0:mmv_answer_dimension()) = 0d0
         return
      endif
c The record pass of a fixed-order cohort (mint_module): the call is
c recorded, evaluated with the others of the cohort and found by the same
c call of the integrand (mc_virtual_madmatrix)
      if (virtual_recording()) then
         call mmv_record(p, userhel, flav_idx, g, gx, mux, mu_r,
     $        prec_asked)
         ans(0:3,0:mmv_answer_dimension()) = 0d0
         ret_code = 0
         return
      endif
      call mmv_evaluate(p, userhel, flav_idx, g, gx, mux, mu_r,
     $     prec_asked,
     $     ans, prec_found, ret_code)
      end

      subroutine get_nsqso_loop(nsqso)
      use mc_virtual_madmatrix, only: mmv_nsqso
      implicit none
      integer nsqso
      call virtual_madmatrix_load()
      nsqso = mmv_nsqso()
      end

      subroutine get_answer_dimension(ans_dim)
      use mc_virtual_madmatrix, only: mmv_answer_dimension
      implicit none
      integer ans_dim
      call virtual_madmatrix_load()
      ans_dim = mmv_answer_dimension()
      end

      integer function getordpowfromindex_ml5(iorder, indx)
      use mc_virtual_madmatrix, only: mmv_power
      implicit none
      integer iorder, indx
      call virtual_madmatrix_load()
      getordpowfromindex_ml5 = mmv_power(iorder, indx)
      end

      integer function ml_get_ret_code_library()
      use mc_virtual_madmatrix, only: mmv_code_library
      implicit none
      ml_get_ret_code_library = mmv_code_library()
      end

      subroutine force_stability_check(onoff)
      use mc_virtual_madmatrix, only: mmv_option
      implicit none
      logical onoff
      call mmv_option('force_stability_check', onoff)
      end

      subroutine set_forbid_hel_doublecheck(onoff)
      use mc_virtual_madmatrix, only: mmv_option
      implicit none
      logical onoff
      call mmv_option('forbid_helicity_double_check', onoff)
      end

      subroutine collier_compute_uv_poles(onoff)
      use mc_virtual_madmatrix, only: mmv_option
      implicit none
      logical onoff
      call mmv_option('collier_uv_poles', onoff)
      end

      subroutine collier_compute_ir_poles(onoff)
      use mc_virtual_madmatrix, only: mmv_option
      implicit none
      logical onoff
      call mmv_option('collier_ir_poles', onoff)
      end
