from __future__ import division 
from __future__ import absolute_import
import math
from math import sqrt, pow
from itertools import product


class _WView:
    """A writable view into the spin-representation part of a WaveFunction.
    
    WaveFunction stores the 4-momentum in indices 0-1 (as complex numbers)
    and the spin components starting at index 2.  This view provides
    zero-based indexed access to those spin components so that ALOHA
    routines can use ``wf.W[0]``, ``wf.W[1]``, … instead of
    ``wf[2]``, ``wf[3]``, …
    """

    __slots__ = ('_wf',)

    def __init__(self, wf):
        self._wf = wf

    def __getitem__(self, i):
        return self._wf[i + 2]

    def __setitem__(self, i, value):
        self._wf[i + 2] = value

    def __len__(self):
        return len(self._wf) - 2

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class FLV_Coupling_py:
    """Python counterpart of the Fortran FLV_COUPLING type.

    Holds numerical flavor-indexed coupling values for use inside Python
    ALOHA routines generated with the ``M`` flag (flavor-merged models).

    Attributes
    ----------
    partner  : dict {k1 -> k2}
        Given the flavor index *k1* of the first fermion, gives the
        expected flavor index *k2* of the second fermion.
    partner2 : dict {k2 -> k1}
        Reverse mapping.
    val      : dict {k1 -> complex}
        Actual coupling value indexed by the first-fermion flavor.
    """

    def __init__(self, flavors_dict):
        """Build the coupling tables from a resolved-value dictionary.

        Parameters
        ----------
        flavors_dict : dict
            Maps flavor-index tuples ``(k1, k2, …)`` to complex coupling
            values.  Exactly two non-zero entries are expected in each key.
        """
        self.partner = {}
        self.partner2 = {}
        self.val = {}
        for key, value in flavors_dict.items():
            non_zero = [i for i in key if i != 0]
            if len(non_zero) == 2:
                k1, k2 = non_zero
            elif len(non_zero) == 1:
                # Single merged leg: the unmerged partner gets flavor index 1,
                # and which fermion (F1 or F2) carries the merged leg is decided
                # by the position of the non-zero entry in the key (merged leg is
                # F1 iff it is the first entry).  This must match the Fortran and
                # C++ backends (base_objects.FLV_Coupling.get_partner_indices);
                # otherwise single-merged-leg vertices such as `w+ ta+ vt~`
                # (unmerged tau + merged neutrino) evaluate to zero here.
                k = non_zero[0]
                if key[0] == k:
                    k1, k2 = k, 1
                else:
                    k1, k2 = 1, k
            else:
                continue
            self.partner[k1] = k2
            self.partner2[k2] = k1
            self.val[k1] = value


class WaveFunction(list):
    """A WaveFunction object with momenta, W (spin representation), and flavor."""

    spin_to_size = {0: 1,
                    1: 3,
                    2: 6,
                    3: 6,
                    4: 18,
                    5: 18}

    def __init__(self, spin=None, size=None):
        """Init the list with zero value and set extra attributes."""

        if spin:
            size = self.spin_to_size[spin]
        list.__init__(self, [0] * size)
        # Writable zero-based view into the spin components (list[2:])
        self.W = _WView(self)
        # Four-momentum [p0, p1, p2, p3] stored with the sign convention
        # of the wavefunction initialisation function (ixxxxx uses −p·nsf,
        # oxxxxx/vxxxxx/sxxxxx use +p·ns).
        self.momenta = [0.0, 0.0, 0.0, 0.0]
        # Flavor index for merged-particle models (−1 = no flavor / not merged)
        self.flavor = -1


def ixxxxx(p, fmass, nhel, nsf, flavor=-1):
    """Defines an inflow fermion."""
    
    fi = WaveFunction(2)
    
    fi[0] = complex(-p[0]*nsf,-p[3]*nsf)
    fi[1] = complex(-p[1]*nsf,-p[2]*nsf)
    fi.momenta = [-p[0]*nsf, -p[1]*nsf, -p[2]*nsf, -p[3]*nsf]
    fi.flavor = flavor
    nh = nhel*nsf 
    if (fmass != 0.):
        pp = min(p[0],sqrt(p[1]**2 + p[2]**2 + p[3]**2 ))
        if (pp == 0.): 
            sqm = [sqrt(abs(fmass))]
            sqm.append(sign(sqm[0],fmass)) 
            ip = (1+nh)//2 
            im = (1-nh)//2 

            fi[2] = ip*sqm[ip]
            fi[3] = im*nsf*sqm[ip]
            fi[4] = ip*nsf*sqm[im]
            fi[5] = im*sqm[im]

        else:
            sf = [(1+nsf+(1-nsf)*nh)*0.5,(1+nsf-(1-nsf)*nh)*0.5]
            omega = [sqrt(p[0]+pp),fmass/(sqrt(p[0]+pp))]
            ip = (1+nh)//2
            im = (1-nh)//2
            sfomeg = [sf[0]*omega[ip],sf[1]*omega[im]]
            pp3 = max(pp+p[3],0.)
            if (pp3 == 0.):
                chi1 = complex(-nh,0.) 
            else:
                chi1 = complex(nh*p[1]/sqrt(2.*pp*pp3),\
                p[2]/sqrt(2.*pp*pp3))
            chi = [complex(sqrt(pp3*0.5/pp)),chi1]

            fi[2] = sfomeg[0]*chi[im]
            fi[3] = sfomeg[0]*chi[ip]
            fi[4] = sfomeg[1]*chi[im]
            fi[5] = sfomeg[1]*chi[ip] 
    
    else: 
        # p[0]+p[3] is a cancelling difference of two ~|p| numbers for a
        # backward-moving massless fermion, and everything below divides by
        # it. Take it from the light-cone identity p+ p- = pT^2 instead.
        if p[3] < 0. and (p[1] != 0. or p[2] != 0.):
            sqp0p3 = sqrt((p[1]**2 + p[2]**2)/(abs(p[0]) - p[3]))*nsf
        elif p[1] == 0. and p[2] == 0. and p[3] < 0.:
            sqp0p3 = 0.
        else:
            sqp0p3 = sqrt(max(p[0]+p[3],0.))*nsf
        if (sqp0p3 == 0.):
            chi1 = complex(-nhel*sqrt(2.*p[0]),0.)
        else:
            chi1 = complex(nh*p[1]/sqp0p3,p[2]/sqp0p3)
        chi = [complex(sqp0p3,0.),chi1]
        if (nh == 1):
            fi[2] = complex(0.,0.)
            fi[3] = complex(0.,0.)
            fi[4] = chi[0]
            fi[5] = chi[1] 
        else:
            fi[2] = chi[1]
            fi[3] = chi[0]
            fi[4] = complex(0.,0.)
            fi[5] = complex(0.,0.) 
    
    return fi 

def oxxxxx(p, fmass, nhel, nsf, flavor=-1):
    """ initialize an outgoing fermion"""
    
    fo = WaveFunction(2)
    fo[0] = complex(p[0]*nsf,p[3]*nsf)
    fo[1] = complex(p[1]*nsf,p[2]*nsf)
    fo.momenta = [p[0]*nsf, p[1]*nsf, p[2]*nsf, p[3]*nsf]
    fo.flavor = flavor
    nh = nhel*nsf
    if (fmass != 0.):
        pp = min(p[0],sqrt(p[1]**2 + p[2]**2 + p[3]**2 ))
        if (pp == 0.): 
            sqm = [sqrt(abs(fmass))]
            sqm.append( sign(sqm[0], fmass)) 
            ip = int(-((1-nh)//2) * nhel)
            im = int((1+nh)//2 * nhel)
            
            fo[2] = im*sqm[abs(im)]
            fo[3] = ip*nsf*sqm[abs(im)]
            fo[4] = im*nsf*sqm[abs(ip)]
            fo[5] = ip*sqm[abs(ip)]

        else:
            sf = [(1+nsf+(1-nsf)*nh)*0.5,(1+nsf-(1-nsf)*nh)*0.5]
            omega = [sqrt(p[0]+pp),fmass/(sqrt(p[0]+pp))]
            ip = (1+nh)//2
            im = (1-nh)//2
            sfomeg = [sf[0]*omega[ip],sf[1]*omega[im]]
            pp3 = max(pp+p[3],0.)
            if (pp3 == 0.):
                chi1 = complex(-nh,0.) 
            else:
                chi1 = complex(nh*p[1]/sqrt(2.*pp*pp3),\
                -p[2]/sqrt(2.*pp*pp3))
            chi = [complex(sqrt(pp3*0.5/pp)),chi1]

            fo[2] = sfomeg[1]*chi[im]
            fo[3] = sfomeg[1]*chi[ip]
            fo[4] = sfomeg[0]*chi[im]
            fo[5] = sfomeg[0]*chi[ip] 
            
    else: 
        # p[0]+p[3] is a cancelling difference of two ~|p| numbers for a
        # backward-moving massless fermion, and everything below divides by
        # it. Take it from the light-cone identity p+ p- = pT^2 instead.
        if p[3] < 0. and (p[1] != 0. or p[2] != 0.):
            sqp0p3 = sqrt((p[1]**2 + p[2]**2)/(abs(p[0]) - p[3]))*nsf
        elif p[1] == 0. and p[2] == 0. and p[3] < 0.:
            sqp0p3 = 0.
        else:
            sqp0p3 = sqrt(max(p[0]+p[3],0.))*nsf
        if (sqp0p3 == 0.):
            chi1 = complex(-nhel*sqrt(2.*p[0]),0.)
        else:
            chi1 = complex(nh*p[1]/sqp0p3,-p[2]/sqp0p3)
        chi = [complex(sqp0p3,0.),chi1]
        if (nh == 1):
            fo[2] = chi[0]
            fo[3] = chi[1]
            fo[4] = complex(0.,0.)
            fo[5] = complex(0.,0.) 
        else:
            fo[2] = complex(0.,0.)
            fo[3] = complex(0.,0.)
            fo[4] = chi[1]
            fo[5] = chi[0] 
    
    return fo

def vxxxxx(p,vmass,nhel,nsv):
    """ initialize a vector wavefunction. nhel=4 is for checking BRST"""
    
    vc = WaveFunction(3)
    
    sqh = sqrt(0.5)
    nsvahl = nsv*abs(nhel)
    pt2 = p[1]**2 + p[2]**2 
    pp = min(p[0],sqrt(pt2 + p[3]**2))
    pt = min(pp,sqrt(pt2))

    vc[0] = complex(p[0]*nsv,p[3]*nsv)
    vc[1] = complex(p[1]*nsv,p[2]*nsv)
    vc.momenta = [p[0]*nsv, p[1]*nsv, p[2]*nsv, p[3]*nsv]

    if (nhel == 4):
        if (vmass == 0.):
            vc[2] = 1.
            vc[3]=p[1]/p[0]
            vc[4]=p[2]/p[0]
            vc[5]=p[3]/p[0]
        else:
            vc[2] = p[0]/vmass
            vc[3] = p[1]/vmass
            vc[4] = p[2]/vmass
            vc[5] = p[3]/vmass
        
        return vc 

    if (vmass != 0.):
        hel0 = 1.-abs(nhel) 

        if (pp == 0.):
            vc[2] = complex(0.,0.)
            vc[3] = complex(-nhel*sqh,0.)
            vc[4] = complex(0.,nsvahl*sqh) 
            vc[5] = complex(hel0,0.)

        else:
            emp = p[0]/(vmass*pp)
            vc[2] = complex(hel0*pp/vmass,0.)
            vc[5] = complex(hel0*p[3]*emp+nhel*pt/pp*sqh)
            if (pt != 0.):
                pzpt = p[3]/(pp*pt)*sqh*nhel
                vc[3] = complex(hel0*p[1]*emp-p[1]*pzpt, \
                    -nsvahl*p[2]/pt*sqh)
                vc[4] = complex(hel0*p[2]*emp-p[2]*pzpt, \
                    nsvahl*p[1]/pt*sqh) 
            else:
                vc[3] = complex(-nhel*sqh,0.)
                vc[4] = complex(0.,nsvahl*sign(sqh,p[3]))
    else: 
        pp = p[0]
        pt = sqrt(p[1]**2 + p[2]**2)
        vc[2] = complex(0.,0.)
        vc[5] = complex(nhel*pt/pp*sqh)
        if (pt != 0.):
            pzpt = p[3]/(pp*pt)*sqh*nhel
            vc[3] = complex(-p[1]*pzpt,-nsv*p[2]/pt*sqh)
            vc[4] = complex(-p[2]*pzpt,nsv*p[1]/pt*sqh)
        else:
            vc[3] = complex(-nhel*sqh,0.)
            vc[4] = complex(0.,nsv*sign(sqh,p[3]))
    
    return vc

def vxxxxxr(p, vmass, nhel, nsv, r):
    """A vector wavefunction in the axial gauge of the reference momentum r,
    r.epsilon = 0: vxxxxx followed by eps - (r.eps)/(r.p) p (see vxxxxxr in
    aloha_functions.f). r is ignored for a massive vector, for nhel = 0 or 4
    and whenever r.p vanishes."""

    vc = vxxxxx(p, vmass, nhel, nsv)
    if vmass != 0. or abs(nhel) != 1:
        return vc
    q = vc.momenta
    rdotp = r[0]*q[0] - r[1]*q[1] - r[2]*q[2] - r[3]*q[3]
    if rdotp == 0.:
        return vc
    rdote = r[0]*vc[2] - r[1]*vc[3] - r[2]*vc[4] - r[3]*vc[5]
    if rdote == 0.:
        return vc
    cfac = rdote/rdotp
    for i in range(4):
        vc[2+i] = vc[2+i] - cfac*q[i]
    return vc

def _hlspxx(p, pp):
    """The two-component spinor of helicity +1 along the three-momentum of p
    (of norm pp), normalised to one, with a real first component; the one of
    helicity -1 is (-conjugate(chi[1]), chi[0]). Along +z for pp = 0."""

    if pp == 0.:
        return [complex(1.), complex(0.)]
    # light-cone identity, as in ixxxxx: no |p|+p3 cancellation
    if p[3] < 0.:
        pp3 = max((p[1]**2 + p[2]**2)/(pp - p[3]), 0.)
    else:
        pp3 = max(pp + p[3], 0.)
    if pp3 == 0.:
        return [complex(0.), complex(1.)]
    return [complex(sqrt(pp3*0.5/pp)), complex(p[1], p[2])/sqrt(2.*pp*pp3)]

def ixxxxxr(p, fmass, nhel, nsf, flavor, r):
    """A massive inflow fermion whose spin is quantised along the axis fixed
    by the reference momentum r instead of its own momentum (Kleiss-Stirling
    spinors, u(p,h;r) = (pslash + m) u0(r,-h)/sqrt(2 p.r)): see ixxxxxr in
    aloha_functions.f for the numerically stable form used here; the same
    arguments, the reference last. ixxxxx for a massless fermion or a
    reference without direction."""

    rr = sqrt(r[1]**2 + r[2]**2 + r[3]**2)
    if fmass == 0. or rr == 0.:
        return ixxxxx(p, fmass, nhel, nsf, flavor)
    fi = WaveFunction(2)
    fi[0] = complex(-p[0]*nsf, -p[3]*nsf)
    fi[1] = complex(-p[1]*nsf, -p[2]*nsf)
    fi.momenta = [-p[0]*nsf, -p[1]*nsf, -p[2]*nsf, -p[3]*nsf]
    fi.flavor = flavor
    pp = min(p[0], sqrt(p[1]**2 + p[2]**2 + p[3]**2))
    xi = _hlspxx(p, pp)
    rho = _hlspxx(r, rr)
    c = xi[0]*rho[0] + xi[1].conjugate()*rho[1]
    d = xi[0]*rho[1] - xi[1]*rho[0]
    omp2 = p[0] + pp
    omm2 = fmass**2/omp2
    rn = 1./sqrt(omp2*abs(d)**2 + omm2*abs(c)**2)
    fm = nsf*fmass*rn
    omp2 = omp2*rn
    omm2 = omm2*rn
    if nhel*nsf == 1:
        fi[2] = -fm*rho[1].conjugate()
        fi[3] = fm*rho[0]
        fi[4] = -omm2*(c*xi[1]).conjugate() - omp2*d.conjugate()*xi[0]
        fi[5] = omm2*c.conjugate()*xi[0] - omp2*d.conjugate()*xi[1]
    else:
        fi[2] = omm2*c*xi[0] - omp2*d*xi[1].conjugate()
        fi[3] = omm2*c*xi[1] + omp2*d*xi[0]
        fi[4] = fm*rho[0]
        fi[5] = fm*rho[1]
    return fi

def oxxxxxr(p, fmass, nhel, nsf, flavor, r):
    """The Dirac conjugate of ixxxxxr: a massive outflow fermion whose spin
    is quantised along the axis fixed by the reference momentum r. oxxxxx
    for a massless fermion or a reference without direction."""

    if fmass == 0. or (r[1] == 0. and r[2] == 0. and r[3] == 0.):
        return oxxxxx(p, fmass, nhel, nsf, flavor)
    fi = ixxxxxr(p, fmass, nhel, nsf, flavor, r)
    fo = WaveFunction(2)
    fo[0] = complex(p[0]*nsf, p[3]*nsf)
    fo[1] = complex(p[1]*nsf, p[2]*nsf)
    fo.momenta = [p[0]*nsf, p[1]*nsf, p[2]*nsf, p[3]*nsf]
    fo.flavor = flavor
    # fo = fi^dagger gamma0: the complex conjugate, with the upper and the
    # lower two components exchanged
    fo[2] = complex(fi[4]).conjugate()
    fo[3] = complex(fi[5]).conjugate()
    fo[4] = complex(fi[2]).conjugate()
    fo[5] = complex(fi[3]).conjugate()
    return fo

def sign(x,y):
    """Fortran's sign transfer function"""
    try:
        cmp = (y < 0.)
    except TypeError:
        # y should be complex
        if abs(y.imag) < 1e-6 * abs(y.real):
            y = y.real
        else:
            raise
    if (y < 0.):
        return -abs(x) 
    else:
        return abs(x) 

def sxxxxx(p,nss):
    """initialize a scalar wavefunction"""
    
    sc = WaveFunction(1)
    
    sc[2] = complex(1.,0.)
    sc[0] = complex(p[0]*nss,p[3]*nss)
    sc[1] = complex(p[1]*nss,p[2]*nss)
    sc.momenta = [p[0]*nss, p[1]*nss, p[2]*nss, p[3]*nss]
    return sc

def sfdxxx(p,nss):
    """initialize a scalar wavefunction for FD gauge"""

    sc = WaveFunction(size=7)

    sc[0] = complex(p[0]*nss,p[3]*nss)
    sc[1] = complex(p[1]*nss,p[2]*nss)
    sc.momenta = [p[0]*nss, p[1]*nss, p[2]*nss, p[3]*nss]
    sc[6] = complex(1.,0.)
    return sc

def define_gauge_dir(q):
    """define the gauge direction used in FD gauge"""

    qabs2 = q[1].real**2 + q[2].real**2 + q[3].real**2
    n = [0.0] * 5

    if qabs2 > 0.:
        qabs = sqrt(qabs2)
        n[0] = sign(1., q[0].real)
        n[1] = -q[1].real / qabs
        n[2] = -q[2].real / qabs
        n[3] = -q[3].real / qabs
        n[4] = 0.
    else:
        # q at rest: n = +-(1,0,0,-1), as for the external vector at rest in
        # vxxxxx (sign(-1., q0) would be +sign(q0), i.e. n = +-(1,0,0,1))
        n[0] = sign(1., q[0].real)
        n[1] = 0.
        n[2] = 0.
        n[3] = -sign(1., q[0].real)
        n[4] = 0.

    return n

def _fd_output_wavefunction(win):
    """The four-momentum of the off-shell FD wavefunction *win*, and the output
    wavefunction carrying that momentum and its flavor (components at zero).

    The two momentum representations are populated inconsistently across
    ALOHA routines: external FD wavefunctions (vfdxxxx / sfdxxx) fill the
    packed complex slots win[0]/win[1] but leave .momenta at zero, whereas
    off-shell ALOHA outputs (FFV.../VVV... routines) fill .momenta but leave
    the packed slots at zero.  Reading only the packed slots therefore gave
    q == 0 (hence n.q == 0 and a ZeroDivisionError) for every
    internally-produced wavefunction -- in particular the null wavefunction a
    merged-particle (M) routine returns on an invalid / unresolved flavor
    combination.  Fall back between the two representations so the propagator
    always sees the real momentum, and propagate it (in both representations)
    and the flavor to the output so downstream propagators / .momenta
    consumers keep working."""

    if any(win.momenta):
        mom = list(win.momenta)
    else:
        mom = [win[0].real, win[1].real, win[1].imag, win[0].imag]
    wout = WaveFunction(size=7)
    wout.momenta = mom
    wout[0] = complex(mom[0], mom[3])
    wout[1] = complex(mom[1], mom[2])
    wout.flavor = win.flavor
    return mom, wout

def multiply_propagator_factor(win, m):
    """apply the FD gauge propagator projector"""

    mom, wout = _fd_output_wavefunction(win)

    q = [0j] * 5
    q[0] = complex(-mom[0], 0.)
    q[1] = complex(-mom[1], 0.)
    q[2] = complex(-mom[2], 0.)
    q[3] = complex(-mom[3], 0.)
    q[4] = -1j * m

    n = define_gauge_dir(q)
    w0 = list(win[2:7])

    nq = n[0] * q[0].real - n[1] * q[1].real - n[2] * q[2].real - n[3] * q[3].real
    if nq == 0:
        # Genuinely zero momentum (never a real propagator); nothing to project.
        return wout

    js1 = (n[0] * w0[0] - n[1] * w0[1] - n[2] * w0[2] - n[3] * w0[3]) / nq
    # q[4] = -i*m enters as +i*m, not as its conjugate: the two only agree for
    # a real mass, and the complex-mass scheme needs the analytic form
    js2 = (q[0] * w0[0] - q[1] * w0[1] - q[2] * w0[2] - q[3] * w0[3] + q[4] * w0[4]) / nq

    for i in range(5):
        wout[i+2] = w0[i] - q[i] * js1 - n[i] * js2

    return wout

def fd_polarized_propagator(win, m, width, ipol):
    """FD gauge: polarised propagator of a massive vector.

    win is the off-shell wavefunction built with the ordinary FD numerator
    (vector in win[2:6], Goldstone boson in win[6]), before the FD projector.
    It is projected on one piece of the FD numerator
        N = sum_T eps eps* + eps0 eps0* + (q^2-M^2) n n/(n.q)^2,
    eps0 = (-M n/(n.q), i):
        ipol = 0 {0}, 1 {T}, 2 {+}, 3 {-}, 4 {A}, 5 {S}, 6 {0S}
    (aloha_writers.FD_POLARIZED_PROPAGATORS). {S} is {A} with its factor
    (q^2-M^2)/(q^2-M^2+i M width) replaced by 1."""

    mom, wout = _fd_output_wavefunction(win)

    q = [complex(-x, 0.) for x in mom] + [-1j * m]
    # a line at rest (|q| below 1e-10 q0, rounding): pin the axis of the
    # helicities to +z, as the unitary-gauge polarised routines do
    for i, pinned in ((1, 1e-30), (2, 0.), (3, 1e-15)):
        if abs(q[0].real) * 1e-10 > abs(q[i].real):
            q[i] = complex(pinned, 0.)
    n = define_gauge_dir(q)
    w0 = list(win[2:7])
    w1 = [0j] * 5
    nq = n[0] * q[0].real - n[1] * q[1].real - n[2] * q[2].real - n[3] * q[3].real
    if nq == 0:
        return wout
    q2 = q[0].real**2 - q[1].real**2 - q[2].real**2 - q[3].real**2
    nw = n[0] * w0[0] - n[1] * w0[1] - n[2] * w0[2] - n[3] * w0[3]
    qh = [-n[1], -n[2], -n[3]]

    if 1 <= ipol <= 3:
        sca = qh[0] * w0[1] + qh[1] * w0[2] + qh[2] * w0[3]
        for i in range(3):
            w1[i+1] = w0[i+1] - qh[i] * sca
        if ipol != 1:
            cross = [qh[1] * w0[3] - qh[2] * w0[2],
                     qh[2] * w0[1] - qh[0] * w0[3],
                     qh[0] * w0[2] - qh[1] * w0[1]]
            # helicity +1: (T - i qh x w)/2, -1: (T + i qh x w)/2
            s = -1. if ipol == 2 else 1.
            for i in range(3):
                w1[i+1] = 0.5 * (w1[i+1] + s * 1j * cross[i])
    if ipol in (0, 6):
        c = m / nq * nw - 1j * w0[4]
        for i in range(4):
            w1[i] -= m / nq * n[i] * c
        w1[4] += 1j * c
    if ipol == 4:
        for i in range(4):
            w1[i] -= (q2 - m * m) / nq**2 * n[i] * nw
    if ipol in (5, 6):
        for i in range(4):
            w1[i] -= (q2 - m * m + 1j * m * width) / nq**2 * n[i] * nw

    for i in range(5):
        wout[i+2] = w1[i]
    return wout

def vfdxxxx(p,vmass,nhel,nsv):
    """initialize a vector wavefunction for FD gauge"""

    vc = vxxxxx(p,vmass,nhel,nsv)
    vcfd = WaveFunction(size=7)

    for i in range(6):
        vcfd[i] = vc[i]
    # vxxxxx sets .momenta but the size-6 -> size-7 copy above only carries the
    # packed slots; propagate .momenta too so routines that read it (e.g. the
    # massless propagator denominator built from summed .momenta) get the real
    # momentum instead of zero.
    vcfd.momenta = list(vc.momenta)

    if vmass != 0.:
        pt2 = p[1]**2 + p[2]**2
        pp = min(p[0],sqrt(pt2 + p[3]**2))
        if pp > 0.:
            n = [sign(1., p[0]), -p[1]/pp, -p[2]/pp, -p[3]/pp, 0.]
        else:
            n = [sign(1., p[0]), 0., 0., -sign(1., p[0]), 0.]

        nk = n[0] * p[0] - n[1] * p[1] - n[2] * p[2] - n[3] * p[3]

        if abs(nhel) == 1:
            vcfd[6] = complex(0.,0.)
        else:
            vcfd[2] = -vmass / nk * n[0]
            vcfd[3] = -vmass / nk * n[1]
            vcfd[4] = -vmass / nk * n[2]
            vcfd[5] = -vmass / nk * n[3]
            vcfd[6] = -nsv * complex(0.,1.)
    else:
        vcfd[6] = complex(0.,0.)

    return vcfd


def txxxxx(p, tmass, nhel, nst):
    """ initialize a tensor wavefunction"""
    
    tc = WaveFunction(5)
    
    sqh = sqrt(0.5)
    sqs = sqrt(1/6)

    pt2 = p[1]**2 + p[2]**2
    pp = min(p[0],sqrt(pt2+p[3]**2))
    pt = min(pp,sqrt(pt2))

    ft = {}
    ft[(4,0)] = complex(p[0], p[3]) * nst
    ft[(5,0)] = complex(p[1], p[2]) * nst

    if ( nhel >= 0 ): 
        #construct eps+
        ep = [0] * 4
        
        if ( pp == 0 ):
            #ep[0] = 0
            ep[1] = -sqh
            ep[2] = complex(0, nst*sqh)
            #ep[3] = 0
        else:            
            #ep[0] = 0
            ep[3] = pt/pp*sqh
            if (pt != 0):
               pzpt = p[3]/(pp*pt)*sqh
               ep[1] = complex( -p[1]*pzpt , -nst*p[2]/pt*sqh )
               ep[2] = complex( -p[2]*pzpt ,  nst*p[1]/pt*sqh )
            else:
               ep[1] = -sqh 
               ep[2] = complex( 0 , nst*sign(sqh,p[3]) )
            
         
     
    if ( nhel <= 0 ): 
        #construct eps-
        em = [0] * 4
        if ( pp == 0 ):
            #em[0] = 0
            em[1] = sqh 
            em[2] = complex( 0 , nst*sqh )
            #em[3] = 0
        else:
            #em[0] = 0
            em[3] = -pt/pp*sqh
            if pt:
               pzpt = -p[3]/(pp*pt)*sqh
               em[1] = complex( -p[1]*pzpt , -nst*p[2]/pt*sqh )
               em[2] = complex( -p[2]*pzpt ,  nst*p[1]/pt*sqh )
            else:
               em[1] = sqh
               em[2] = complex( 0 , nst*sign(sqh,p[3]) )
            
    
    if ( abs(nhel) <= 1 ):  
        #construct eps0
        e0 = [0] * 4
        if ( pp == 0 ):
            #e0[0] = complex( rZero )
            #e0[1] = complex( rZero )
            #e0[2] = complex( rZero )
            e0[3] = 1
        else:
            emp = p[0]/(tmass*pp)
            e0[0] = pp/tmass 
            e0[3] = p[3]*emp
            if pt:
               e0[1] = p[1]*emp 
               e0[2] = p[2]*emp 
            #else:
            #   e0[1] = complex( rZero )
            #   e0[2] = complex( rZero )

    if nhel == 2:
        for j in range(4):
            for i in range(4):         
                ft[(i,j)] = ep[i]*ep[j]
    elif nhel == -2:
        for j in range(4):
            for i in range(4):         
                ft[(i,j)] = em[i]*em[j]
    elif tmass == 0:
        for j in range(4):
            for i in range(4):         
                ft[(i,j)] = 0
    elif nhel == 1:
        for j in range(4):
            for i in range(4): 
                ft[(i,j)] = sqh*( ep[i]*e0[j] + e0[i]*ep[j] )
    elif nhel == 0:
        for j in range(4):
            for i in range(4):       
                ft[(i,j)] = sqs*( ep[i]*em[j] + em[i]*ep[j] + 2 *e0[i]*e0[j] )
    elif nhel == -1:
        for j in range(4):
            for i in range(4): 
                ft[(i,j)] = sqh*( em[i]*e0[j] + e0[i]*em[j] )

    else:
        raise Exception('invalid helicity TXXXXXX') 



    tc[2] = ft[(0,0)]
    tc[3] = ft[(0,1)]
    tc[4] = ft[(0,2)]
    tc[5] = ft[(0,3)]
    tc[6] = ft[(1,0)]
    tc[7] = ft[(1,1)]
    tc[8] = ft[(1,2)]
    tc[9] = ft[(1,3)]
    tc[10] = ft[(2,0)]
    tc[11] = ft[(2,1)]
    tc[12] = ft[(2,2)]
    tc[13] = ft[(2,3)]
    tc[14] = ft[(3,0)]
    tc[15] = ft[(3,1)]
    tc[16] = ft[(3,2)]
    tc[17] = ft[(3,3)]
    tc[0] = ft[(4,0)]
    tc[1] = ft[(5,0)]
    tc.momenta = [ft[(4,0)].real, ft[(5,0)].real, ft[(5,0)].imag, ft[(4,0)].imag]

    return tc

def irxxxx(p, mass, nhel, nsr):
    """ initialize a incoming spin 3/2 wavefunction."""
    
    # This routines is a python translation of a routine written by
    # K.Mawatari in fortran dated from the 2008/02/26
    
    ri = WaveFunction(4)
    
    sqh = sqrt(0.5)
    sq2 = sqrt(2)
    sq3 = sqrt(3)
    
    pt2 = p[1]**2 + p[2]**2
    pp = min([p[0], sqrt(pt2+p[3]**2)])
    pt = min([pp,sqrt(pt2)])
    
    rc = {}
    rc[(4,0)] = -1*complex(p[0],p[3])*nsr
    rc[(5,0)] = -1*complex(p[1],p[2])*nsr
    

    nsv = -nsr # nsv=+1 for final, -1 for initial   
        
    # Construct eps+
    if nhel > 0:
        ep = [0] * 4
        if pp:
            #ep[0] = 0
            ep[3] = pt/pp*sqh
            if pt:
                pzpt = p[3]/(pp*pt)*sqh
                ep[1] = complex( -p[1]*pzpt , -nsv*p[2]/pt*sqh )
                ep[2] = complex( -p[2]*pzpt ,  nsv*p[1]/pt*sqh )
            else:
                ep[1] = -sqh 
                ep[2] = complex( 0 , nsv*sign(sqh,p[3]) )
        else:
            #ep[0] = 0d0
            ep[1] = -sqh
            ep[2] = complex(0, nsv * sqh)
            #ep[3] = 0d0

         
    if ( nhel < 0 ): 
        #construct eps-
        em = [0] * 4
        if ( pp == 0 ):
            #em[0] = 0
            em[1] = sqh 
            em[2] = complex( 0 , nsv*sqh )
            #em[3] = 0
        else:
            #em[0] = 0
            em[3] = -pt/pp*sqh
            if pt:
                pzpt = -p[3]/(pp*pt)*sqh
                em[1] = complex( -p[1]*pzpt , -nsv*p[2]/pt*sqh )
                em[2] = complex( -p[2]*pzpt ,  nsv*p[1]/pt*sqh )
            else:
                em[1] = sqh
                em[2] = complex( 0 , nsv*sign(sqh,p[3]) )            
                
    if ( abs(nhel) <= 1 ):  
        #construct eps0
        e0 = [0] * 4
        if ( pp == 0 ):
            #e0[0] = complex( rZero )
            #e0[1] = complex( rZero )
            #e0[2] = complex( rZero )
            e0[3] = 1
        else:
            emp = p[0]/(mass*pp)
            e0[0] = pp/mass 
            e0[3] = p[3]*emp
            if pt:
               e0[1] = p[1]*emp 
               e0[2] = p[2]*emp 
            #else:
            #   e0[1] = complex( rZero )
            #   e0[2] = complex( rZero )

    

    if ( nhel >= -1 ):
        # contract spinor+
        fip = [0] * 4
        sf, omega, sfomeg, chi = [0, 0], [0,0], [0,0], [0,0]
        nh = nsr
        if  mass:
            pp = min([p[0],sqrt(p[1]**2+p[2]**2+p[3]**2)])
            if pp == 0:
                sqm = sqrt(mass)
                ip = (1+nh)//2
                im = (1-nh)//2
                fip[0] = ip * sqm
                fip[1] = im * nsr * sqm
                fip[2] = ip * nsr * sqm
                fip[3] = im * sqm
            else:
                sf[0] = float(1+nsr+(1-nsr)*nh)*0.5
                sf[1] = float(1+nsr-(1-nsr)*nh)*0.5
                omega[0] = sqrt(p[0]+pp)
                omega[1] = mass/omega[0]
                ip = ((3+nh)//2) -1 # -1 since they are index 
                im = ((3-nh)//2) -1 # -1 since they are index
                sfomeg[0] = sf[0]*omega[ip]
                sfomeg[1] = sf[1]*omega[im]
                pp3 = max([pp+p[3],0])
                chi[0] = sqrt(pp3*0.5/pp)
                if  pp3 ==0:
                    chi[1] = -nh
                else:
                    chi[1] = complex( nh*p[1] , p[2] )/sqrt(2*pp*pp3)
            
                fip[0] = sfomeg[0]*chi[im]
                fip[1] = sfomeg[0]*chi[ip]
                fip[2] = sfomeg[1]*chi[im]
                fip[3] = sfomeg[1]*chi[ip]
        else:
            # p[0]+p[3] is a cancelling difference of two ~|p| numbers for a
            # backward-moving massless fermion, and everything below divides
            # by it. Take it from the light-cone identity p+ p- = pT^2.
            if p[3] < 0 and (p[1] != 0 or p[2] != 0):
                sqp0p3 = sqrt((p[1]**2 + p[2]**2)/(abs(p[0]) - p[3])) * nsr
            elif p[1] == 0 and p[2] == 0 and p[3] < 0:
                sqp0p3 = 0
            else:
                sqp0p3 = sqrt(max([p[0]+p[3],0])) * nsr
            chi[0] = sqp0p3
            if  sqp0p3 == 0:
                chi[1] = -nhel *  sqrt(2*p[0])
            else:
                chi[1] = complex( nh*p[1], p[2] )/sqp0p3
            if  nh == 1:
                #fip[0] = complex( rZero )
                #fip[1] = complex( rZero )
                fip[2] = chi[0]
                fip[3] = chi[1]
            else:
                fip[0] = chi[1]
                fip[1] = chi[0]
                #fip(3) = complex( rZero )
                #fip(4) = complex( rZero )
            
    if ( nhel <= 1 ):
        # contract spinor-
        fim = [0] * 4
        sf, omega, sfomeg, chi = [0, 0], [0,0], [0,0], [0,0]
        nh = -nsr
        if  mass:
            pp = min([p[0],sqrt(p[1]**2+p[2]**2+p[3]**2)])
            if pp == 0:
                sqm = sqrt(mass)
                ip = (1+nh)/2
                im = (1-nh)/2
                fim[0] = ip * sqm
                fim[1] = im * nsr * sqm
                fim[2] = ip * nsr * sqm
                fim[3] = im * sqm
            else:
                sf[0] = float(1+nsr+(1-nsr)*nh)*0.5
                sf[1] = float(1+nsr-(1-nsr)*nh)*0.5
                omega[0] = sqrt(p[0]+pp)
                omega[1] = mass/omega[0]
                ip = (3+nh)//2 -1
                im = (3-nh)//2 -1
                sfomeg[0] = sf[0]*omega[ip]
                sfomeg[1] = sf[1]*omega[im]
                pp3 = max([pp+p[3],0])
                chi[0] = sqrt(pp3*0.5/pp)
                if  pp3 ==0:
                    chi[1] = -nh
                else:
                    chi[1] = complex( nh*p[1] , p[2] )/sqrt(2*pp*pp3)
            
                fim[0] = sfomeg[0]*chi[im]
                fim[1] = sfomeg[0]*chi[ip]
                fim[2] = sfomeg[1]*chi[im]
                fim[3] = sfomeg[1]*chi[ip]
        else:
            # p[0]+p[3] is a cancelling difference of two ~|p| numbers for a
            # backward-moving massless fermion, and everything below divides
            # by it. Take it from the light-cone identity p+ p- = pT^2.
            if p[3] < 0 and (p[1] != 0 or p[2] != 0):
                sqp0p3 = sqrt((p[1]**2 + p[2]**2)/(abs(p[0]) - p[3])) * nsr
            elif p[1] == 0 and p[2] == 0 and p[3] < 0:
                sqp0p3 = 0
            else:
                sqp0p3 = sqrt(max([p[0]+p[3],0])) * nsr
            chi[0] = sqp0p3
            if  sqp0p3 == 0:
                chi[1] = -nhel *  sqrt(2*p[0])
            else:
                chi[1] = complex( nh*p[1], p[2] )/sqp0p3
            if  nh == 1:
                #fip[0] = complex( rZero )
                #fip[1] = complex( rZero )
                fim[2] = chi[0]
                fim[3] = chi[1]
            else:
                fim[0] = chi[1]
                fim[1] = chi[0]
                #fip(3) = complex( rZero )
                #fip(4) = complex( rZero )        
      
    

    # recurrent relation put her for optimization
    cond1  = (pt == 0 and p[3] >= 0)
    cond2  = (pt == 0 and p[3] < 0)
    
    # spin-3/2 fermion wavefunction
    if nhel == 3:
        for i,j in product(list(range(4)), list(range(4))):
            rc[(i, j)] = ep[i] *fip[j]
    
    elif nhel == 1:
        for i,j in product(list(range(4)), list(range(4))):
            if cond1:
                rc[(i,j)] = sq2/sq3*e0[i]*fip[j] +1/sq3*ep[i]*fim[j]
            elif cond2:
                rc[(i,j)] = sq2/sq3*e0[i]*fip[j] -1/sq3*ep[i]*fim[j]
            else:
                rc[(i,j)] = sq2/sq3*e0[i]*fip[j] + \
                                   1/sq3*ep[i]*fim[j] *complex(p[1],nsr*p[2])/pt  
    elif nhel == -1:
        for i,j in product(list(range(4)), list(range(4))):
            if cond1:
                rc[(i,j)] = 1/sq3*em[i]*fip[j] +sq2/sq3*e0[i]*fim[j]
            elif cond2:
                rc[(i,j)] = 1/sq3*em[i]*fip[j] -sq2/sq3*e0[i]*fim[j]
            else:
                rc[(i,j)] = 1/sq3*em[i]*fip[j] + \
                                sq2/sq3*e0[i]*fim[j] *complex(p[1],nsr*p[2])/pt  
    else:
        for i,j in product(list(range(4)), list(range(4))):
            if cond1:
                rc[(i, j)] = em[i] *fim[j]
            elif cond2:
                rc[(i, j)] = -em[i] *fim[j]
            else:
                rc[(i, j)] = em[i]*fim[j] *complex(p[1],nsr*p[2])/pt 
                
    ri[2] = rc[(0,0)]
    ri[3] = rc[(0,1)]
    ri[4] = rc[(0,2)]
    ri[5] = rc[(0,3)]
    ri[6] = rc[(1,0)]
    ri[7] = rc[(1,1)]
    ri[8] = rc[(1,2)]
    ri[9] = rc[(1,3)]
    ri[10] = rc[(2,0)]
    ri[11] = rc[(2,1)]
    ri[12] = rc[(2,2)]
    ri[13] = rc[(2,3)]
    ri[14] = rc[(3,0)]
    ri[15] = rc[(3,1)]
    ri[16] = rc[(3,2)]
    ri[17] = rc[(3,3)]
    ri[0] = rc[(4,0)]
    ri[1] = rc[(5,0)]
    ri.momenta = [-rc[(4,0)].real, -rc[(5,0)].real, -rc[(5,0)].imag, -rc[(4,0)].imag]

    return ri

def orxxxx(p, mass, nhel, nsr):
    """ initialize a incoming spin 3/2 wavefunction."""
    
    # This routines is a python translation of a routine written by
    # K.Mawatari in fortran dated from the 2008/02/26

   
    ro = WaveFunction(spin=4)
    
    sqh = sqrt(0.5)
    sq2 = sqrt(2)
    sq3 = sqrt(3)
    
    pt2 = p[1]**2 + p[2]**2
    pp = min([p[0], sqrt(pt2+p[3]**2)])
    pt = min([pp,sqrt(pt2)])
    rc = {}
    rc[(4,0)] = complex(p[0],p[3])*nsr
    rc[(5,0)] = complex(p[1],p[2])*nsr
    

    nsv = nsr # nsv=+1 for final, -1 for initial   
        
    # Construct eps+
    if nhel > 0:
        ep = [0] * 4
        if pp:
            #ep[0] = 0
            ep[3] = pt/pp*sqh
            if pt:
                pzpt = p[3]/(pp*pt)*sqh
                ep[1] = complex( -p[1]*pzpt , -nsv*p[2]/pt*sqh )
                ep[2] = complex( -p[2]*pzpt ,  nsv*p[1]/pt*sqh )
            else:
                ep[1] = -sqh 
                ep[2] = complex( 0 , nsv*sign(sqh,p[3]) )
        else:
            #ep[0] = 0d0
            ep[1] = -sqh
            ep[2] = complex(0, nsv * sqh)
            #ep[3] = 0d0
         
    if ( nhel < 0 ): 
        #construct eps-
        em = [0] * 4
        if ( pp == 0 ):
            #em[0] = 0
            em[1] = sqh 
            em[2] = complex( 0 , nsv*sqh )
            #em[3] = 0
        else:
            #em[0] = 0
            em[3] = -pt/pp*sqh
            if pt:
                pzpt = -p[3]/(pp*pt)*sqh
                em[1] = complex( -p[1]*pzpt , -nsv*p[2]/pt*sqh )
                em[2] = complex( -p[2]*pzpt ,  nsv*p[1]/pt*sqh )
            else:
                em[1] = sqh
                em[2] = complex( 0 , nsv*sign(sqh,p[3]) )            
                
    if ( abs(nhel) <= 1 ):  
        #construct eps0
        e0 = [0] * 4
        if ( pp == 0 ):
            #e0[0] = complex( rZero )
            #e0[1] = complex( rZero )
            #e0[2] = complex( rZero )
            e0[3] = 1
        else:
            emp = p[0]/(mass*pp)
            e0[0] = pp/mass 
            e0[3] = p[3]*emp
            if pt:
               e0[1] = p[1]*emp 
               e0[2] = p[2]*emp 
            #else:
            #   e0[1] = complex( rZero )
            #   e0[2] = complex( rZero )

    if nhel >= -1:
        #contract spinor+
        nh = nsr
        sqm, fop, omega, sf, sfomeg = [0]*2,[0]*4,[0]*2,[0]*2,[0]*2
        chi = [0]*2
        if mass:
            pp = min([p[0],sqrt(p[1]**2+p[2]**2+p[3]**2)])
            if ( pp == 0):
                sqm[0] = sqrt(abs(mass)) # possibility of negative fermion masses
                sqm[1] = sign(sqm[0],mass) # possibility of negative fermion masses
                ip = -((1+nh)/2)
                im =  (1-nh)/2
                fop[0] = im     * sqm[im]
                fop[1] = ip*nsr * sqm[im]
                fop[2] = im*nsr * sqm[-ip]
                fop[3] = ip     * sqm[-ip]
            else:
                pp = min(p[0],sqrt(p[1]**2+p[2]**2+p[3]**2))
                sf[0] = (1+nsr+(1-nsr)*nh)*0.5
                sf[1] = (1+nsr-(1-nsr)*nh)*0.5
                omega[0] = sqrt(p[0]+pp)
                omega[1] = mass/omega[0]
                ip = (3+nh)//2  -1 # -1 since this is index
                im = (3-nh)//2  -1 # -1 since this is index 
                sfomeg[0] = sf[0]*omega[ip]
                sfomeg[1] = sf[1]*omega[im]
                pp3 = max([pp+p[3],0])
                chi[0] = sqrt(pp3*0.5/pp)
                if pp3 == 0:
                    chi[1] = -nh 
                else:
                    chi[1] = complex( nh*p[1] , -p[2] )/sqrt(2*pp*pp3)

            
                fop[0] = sfomeg[1]*chi[im]
                fop[1] = sfomeg[1]*chi[ip]
                fop[2] = sfomeg[0]*chi[im]
                fop[3] = sfomeg[0]*chi[ip]

        else:
            # p[0]+p[3] is a cancelling difference of two ~|p| numbers for a
            # backward-moving massless fermion, and everything below divides
            # by it. Take it from the light-cone identity p+ p- = pT^2.
            if p[3] < 0 and (p[1] != 0 or p[2] != 0):
                sqp0p3 = sqrt((p[1]**2 + p[2]**2)/(abs(p[0]) - p[3]))*nsr
            elif(p[1] == 0 and p[2] == 0 and p[3] < 0):
                sqp0p3 = 0
            else:
                sqp0p3 = sqrt(max(p[0]+p[3], 0))*nsr
                
            chi[0] =  sqp0p3
            if ( sqp0p3 == 0 ):
                chi[1] = complex(-nhel )*sqrt(2*p[0])
            else:
                chi[1] = complex( nh*p[1], -p[2] )/sqp0p3
         
            if ( nh == 1 ):
                fop[0] = chi[0]
                fop[1] = chi[1]
                #fop[2] = 0
                #fop[3] = 0
            else:
                #fop[0] = 0
                #fop[1] = 0
                fop[2] = chi[1]
                fop[3] = chi[0]
         
    
    if ( nhel < 2 ):
        # contract spinor+
        sqm, fom, omega, sf, sfomeg = [0]*2,[0]*4,[0]*2,[0]*2,[0]*2
        chi = [0]*2

        
        nh = -nsr
        if mass:
            pp = min([p[0],sqrt(p[1]**2+p[2]**2+p[3]**2)])
            if ( pp == 0):
                sqm[0] = sqrt(abs(mass)) # possibility of negative fermion masses
                sqm[1] = sign(sqm[0],mass) # possibility of negative fermion masses
                ip = -((1+nh)/2)
                im =  (1-nh)/2
            
                fom[0] = im     * sqm[im]
                fom[1] = ip*nsr * sqm[im]
                fom[2] = im*nsr * sqm[-ip]
                fom[3] = ip     * sqm[-ip]
            
            else:
                pp = min([p[0],sqrt(p[1]**2+p[2]**2+p[3]**2)])
                sf[0] = (1+nsr+(1-nsr)*nh)*0.5
                sf[1] = (1+nsr-(1-nsr)*nh)*0.5
                omega[0] = sqrt(p[0]+pp)
                omega[1] = mass/omega[0]
                ip = (3+nh)//2 -1 #-1 since ip is an index
                im = (3-nh)//2 -1 
                sfomeg[0] = sf[0]*omega[ip]
                sfomeg[1] = sf[1]*omega[im]
                pp3 = max([pp+p[3], 0])
                chi[0] = sqrt(pp3*0.5/pp)
                if ( pp3 == 0):
                    chi[1] = -nh
                else:
                    chi[1] = complex( nh*p[1] , -p[2] )/sqrt(2*pp*pp3)
            
            
                fom[0] = sfomeg[1]*chi[im]
                fom[1] = sfomeg[1]*chi[ip]
                fom[2] = sfomeg[0]*chi[im]
                fom[3] = sfomeg[0]*chi[ip]
        else:
            # p[0]+p[3] is a cancelling difference of two ~|p| numbers for a
            # backward-moving massless fermion, and everything below divides
            # by it. Take it from the light-cone identity p+ p- = pT^2.
            if p[3] < 0 and (p[1] != 0 or p[2] != 0):
                sqp0p3 = sqrt((p[1]**2 + p[2]**2)/(abs(p[0]) - p[3]))*nsr
            elif(p[1] == 0 == p[2] and p[3] < 0):
                sqp0p3 = 0
            else:
                sqp0p3 = sqrt(max([p[0]+p[3],0]))*nsr
            chi[0] = sqp0p3
            if ( sqp0p3 == 0):
                chi[1] = complex(-nhel )*sqrt(2*p[0])
            else:
                chi[1] = complex( nh*p[1], -p[2] )/sqp0p3
            if ( nh == 1 ):
                fom[0] = chi[0]
                fom[1] = chi[1]
                #fom[2] = 0
                #fom[3] = 0
            else:
                #fom[1] = 0
                #fom[2] = 0
                fom[2] = chi[1]
                fom[3] = chi[0]

    cond1 = ( pt==0 and p[3]>=0)
    cond2= (pt==0 and p[3]<0)

   
    # spin-3/2 fermion wavefunction
    if nhel == 3:
        for i,j in product(list(range(4)), list(range(4))):
            rc[(i, j)] = ep[i] *fop[j]  
    

    elif nhel == 1:
        for i,j in product(list(range(4)), list(range(4))):
            if cond1:
                rc[(i,j)] = sq2/sq3*e0[i]*fop[j] + 1/sq3*ep[i]*fom[j]
            elif cond2:
                rc[(i,j)] = sq2/sq3*e0[i]*fop[j] - 1/sq3*ep[i]*fom[j]
            else:
                rc[(i,j)] = sq2/sq3*e0[i]*fop[j] + 1/sq3*ep[i]*fom[j] * \
                                                      complex(p[1],-nsr*p[2])/pt  
                
    elif nhel == -1:
        for i,j in product(list(range(4)), list(range(4))):
            if cond1:
                rc[(i,j)] = 1/sq3*em[i]*fop[j]+sq2/sq3*e0[i]*fom[j]
            elif cond2:
                rc[(i,j)] =1/sq3*em[i]*fop[j]-sq2/sq3*e0[i]*fom[j]
            else:
                rc[(i,j)] =  1/sq3*em[i]*fop[j] + sq2/sq3*e0[i]*fom[j] *\
                                                      complex(p[1],-nsr*p[2])/pt              
    else:
        for i,j in product(list(range(4)), list(range(4))):
            if cond1:
                rc[(i,j)] = em[i] * fom[j]
            elif cond2:
                rc[(i,j)] = - em[i] * fom[j]
            else:
                rc[(i,j)] = em[i] * fom[j] * complex(p[1],-nsr*p[2])/pt 



    ro[2] = rc[(0,0)]
    ro[3] = rc[(0,1)]
    ro[4] = rc[(0,2)]
    ro[5] = rc[(0,3)]
    ro[6] = rc[(1,0)]
    ro[7] = rc[(1,1)]
    ro[8] = rc[(1,2)]
    ro[9] = rc[(1,3)]
    ro[10] = rc[(2,0)]
    ro[11] = rc[(2,1)]
    ro[12] = rc[(2,2)]
    ro[13] = rc[(2,3)]
    ro[14] = rc[(3,0)]
    ro[15] = rc[(3,1)]
    ro[16] = rc[(3,2)]
    ro[17] = rc[(3,3)]
    ro[0] = rc[(4,0)]
    ro[1] = rc[(5,0)]
    ro.momenta = [rc[(4,0)].real, rc[(5,0)].real, rc[(5,0)].imag, rc[(4,0)].imag]
    
    return ro
    
