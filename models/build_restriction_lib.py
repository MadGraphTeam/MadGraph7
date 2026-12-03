################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""The old location of madgraph/models/build_restriction_lib.py.

The build_restrict.py of some models from the model database, sm_onia among
them, import 'models.build_restriction_lib' (MG5 layout). Their __init__.py
silences the ImportError, so 'customize_model' lost their options without a
word. This module makes that name the MadGraph library itself, so
isinstance checks against its classes keep working.
"""

import sys

import madgraph.models.build_restriction_lib as _build_restriction_lib

sys.modules[__name__] = _build_restriction_lib
