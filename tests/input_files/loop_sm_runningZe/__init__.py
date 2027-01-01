"""Test model: loop_sm with one running parameter.

The external parameter cZe (block RUNTOY, reference scale Q= MZ) multiplies
the two couplings of the Z e+ e- vertex only (GC_21_cZe, GC_24_cZe), and it
runs with alpha_s (running.py): d cZe / d log(mu) = -aS/(2 pi) cZe.  No
quark vertex and no counterterm depends on it, and the model has no
four-fermion vertex, so the NLO flavour grouping accepts it.  muprime
(block LOOP, code 2) is the extra scale of the running.
"""
from __future__ import absolute_import
from . import particles
from . import couplings
from . import CT_couplings
from . import lorentz
from . import parameters
from . import CT_parameters
from . import vertices
from . import CT_vertices
from . import write_param_card
from . import coupling_orders
from . import object_library
from . import function_library
from . import running

# model options
gauge = [0, 1]

all_particles = particles.all_particles
all_vertices = vertices.all_vertices
all_CTvertices = vertices.all_CTvertices
all_couplings = couplings.all_couplings
all_lorentz = lorentz.all_lorentz
all_parameters = parameters.all_parameters
all_CTparameters = CT_parameters.all_CTparameters
all_functions = function_library.all_functions
all_orders = coupling_orders.all_orders
all_running_elements = running.all_running_elements

__author__ = "V. Hirschi (loop_sm)"
__version__ = "1.2"
__email__ = "valentin.hirschi@gmail.com"
