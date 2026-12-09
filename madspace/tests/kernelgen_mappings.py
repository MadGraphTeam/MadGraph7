"""Phase-space mappings timed by kernelgen_mapping_benchmark.py."""

import madspace as ms

M_T, W_T, M_W, W_W = 173.0, 1.5, 80.4, 2.1
E_CM = 13000.0


def ttj():
    # g g > t t~ g, t-channel top chain
    top = ms.Propagator(mass=M_T, width=W_T, integration_order=0)
    d = ms.Diagram(
        [0.0, 0.0],
        [M_T, M_T, 0.0],
        [top, top],
        [["i0", "o0", "p0"], ["p0", "o2", "p1"], ["p1", "o1", "i1"]],
    )
    return ms.PhaseSpaceMapping(ms.Topology(d), E_CM)


def wjj():
    # u d~ > W+ (> e+ ve) g g: massless t-channel quarks, s-channel W
    q = ms.Propagator(mass=0.0, width=0.0, integration_order=0)
    w = ms.Propagator(mass=M_W, width=W_W, integration_order=0)
    d = ms.Diagram(
        [0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [q, w, q],
        [
            ["i0", "o2", "p0"],
            ["p0", "p1", "p2"],
            ["p2", "o3", "i1"],
            ["p1", "o0", "o1"],
        ],
    )
    return ms.PhaseSpaceMapping(ms.Topology(d), E_CM)


def tt_decayed():
    # g g > t t~ > b e+ ve b~ e- ve~ via s-channel gluon, top and W resonances
    g = ms.Propagator(mass=0.0, width=0.0, integration_order=0)
    t = ms.Propagator(mass=M_T, width=W_T, integration_order=0)
    w = ms.Propagator(mass=M_W, width=W_W, integration_order=0)
    d = ms.Diagram(
        [0.0, 0.0],
        [4.7, 0.0, 0.0, 4.7, 0.0, 0.0],
        [g, t, t, w, w],
        [
            ["i0", "i1", "p0"],
            ["p0", "p1", "p2"],
            ["p1", "o0", "p3"],
            ["p3", "o1", "o2"],
            ["p2", "o3", "p4"],
            ["p4", "o4", "o5"],
        ],
    )
    return ms.PhaseSpaceMapping(ms.Topology(d), E_CM)


def rambo4():
    return ms.PhaseSpaceMapping([0.0] * 6, E_CM, mode=ms.PhaseSpaceMapping.rambo)


def chili4():
    return ms.PhaseSpaceMapping([0.0] * 6, E_CM, mode=ms.PhaseSpaceMapping.chili)


MAPPINGS = dict(ttj=ttj, wjj=wjj, tt_decayed=tt_decayed, rambo4=rambo4, chili4=chili4)
