# Copyright 2026, FBPIC contributors
# License: 3-Clause-BSD-LBNL
"""Test high azimuthal modes with the Nyquist-limited Hankel transform.

A near-axis deposit can excite large, nearly cancelling Bessel coefficients.
Filtering the current breaks this cancellation and can overwhelm a weak
plasma wave. Check that the wave follows linear theory and that the cutoff
still allows a resolved vacuum mode to propagate without attenuation.
"""
import numpy as np
import pytest
from scipy.constants import c, e, epsilon_0, m_e
from scipy.special import jn_zeros, jv, jvp

from fbpic.main import Simulation


def test_vacuum_wave():
    """Propagate a standing TE wave superimposed on a static multipole."""
    m = 11
    Nr = 64
    R = 40.e-6
    dt = R/(2*Nr*c)
    sim = Simulation(4, R, Nr, R, m+1, dt, use_nyquist_hankel=True)
    grid = sim.fld.interp[m]

    # Use the last radial eigenmode below Nyquist. With no z dependence,
    # Bz is proportional to J_m(kr*r) and the wave frequency is c*kr.
    roots = jn_zeros(m, Nr-1)
    kr = roots[roots <= np.pi*Nr][-1]/R
    x = kr*grid.r
    Er = m*jv(m, x)/x
    Et = -1j*jvp(m, x)
    # The gradient of r**m exp(-im theta) is curl- and divergence-free.
    static = (grid.r/R)**(m-1)
    grid.Er[:] = Er + static
    grid.Et[:] = Et - 1j*static

    # Each call transforms the fields from the interpolation grid again.
    for _ in range(4):
        sim.step(1, show_progress=False)
        phase = c*kr*sim.time
        assert np.max(abs(grid.Er - static - Er*np.cos(phase))) < 1.e-11
        assert np.max(abs(grid.Et + 1j*static - Et*np.cos(phase))) < 1.e-11
        assert np.max(abs(c*grid.Bz + 1j*jv(m, x)*np.sin(phase))) < 1.e-11
        for field in (grid.Ez, c*grid.Br, c*grid.Bt):
            assert np.max(abs(field)) < 1.e-11


@pytest.mark.parametrize('particle_shape', ['linear', 'cubic'])
def test_high_mode_plasma_wave(particle_shape):
    """Compare a cold electrostatic wave with its linear plasma oscillation."""
    m = 9
    R = 40.e-6
    n_e = 2.e24
    wp = np.sqrt(n_e*e**2/(m_e*epsilon_0))
    dt = 2*np.pi/wp/64
    sim = Simulation(4, R, 128, R, m+1, dt, n_e=n_e, p_nz=1, p_nr=2,
                     p_nt=2*(m+1), particle_shape=particle_shape,
                     use_nyquist_hankel=True)

    # Start with v/c proportional to the negative gradient of
    # (r/r0)**m exp(-m*r**2/(2*r0**2)) cos(m theta), with zero fields.
    def velocity(r):
        x = r/(.4*R)
        u = 1.e-4*x**(m-1)*np.exp(.5*m*(1-x**2))
        return u*(x**2-1), u

    p = sim.ptcl[0]
    theta = np.arctan2(p.y, p.x)
    ur, ut = velocity(np.hypot(p.x, p.y))
    # The momenta are staggered by half a timestep relative to E.
    ur *= np.cos(m*theta)*np.cos(.5*wp*dt)
    ut *= np.sin(m*theta)*np.cos(.5*wp*dt)
    p.ux[:] = ur*np.cos(theta) - ut*np.sin(theta)
    p.uy[:] = ur*np.sin(theta) + ut*np.cos(theta)
    p.inv_gamma[:] = 1./np.sqrt(1 + p.ux**2 + p.uy**2)

    # E = m_e*wp*v(0)*sin(wp*t)/e. The positive harmonic carries half
    # the real amplitude in FBPIC's exp(-im theta) convention.
    grid = sim.fld.interp[m]
    ur, ut = velocity(grid.r)
    reference = ur**2 + ut**2
    # Compare during the rise and at the first maximum of the field.
    for _ in range(2):
        sim.step(8, show_progress=False)
        scale = .5*m_e*c*wp*np.sin(wp*sim.time)/e
        error = abs(grid.Er/scale - ur)**2 + abs(grid.Et/scale - 1j*ut)**2
        # Relative L2 error with cylindrical volume weighting.
        assert np.sqrt(np.mean(error @ grid.r)/(reference @ grid.r)) < .01
