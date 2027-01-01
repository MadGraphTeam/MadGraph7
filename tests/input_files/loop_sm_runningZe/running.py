# Renormalisation group equation of the toy parameter cZe (one term):
#   d cZe / d log(mu) = value * aS * cZe = -aS/(2 pi) cZe
# i.e. cZe(mu) = cZe(Q) * (aS(mu)/aS(Q))**(1/beta0), Q = scale of block RUNTOY.
from __future__ import absolute_import
from . import parameters as P
from .object_library import all_running_elements, Running


RGE_cZe = Running(name        = 'RGE_cZe',
                  run_objects = [
                                  [P.cZe, P.cZe, P.aS]
                              ],
                  value       = '-(2.)/(4.*cmath.pi)')
