"""
This file is part of the Fourier-Bessel Particle-In-Cell code (FB-PIC)
It defines inline functions that are compiled for both GPU and CPU, and
used in the ionization code.
"""
import math
from scipy.constants import c, e, m_e

# Field coefficients for pusher for an electron
econst_dt = -e/(m_e*c)
bconst_dt = -0.5*e/m_e

# ----------------------------
# Function for field amplitude
# ----------------------------
def get_E_amplitude( ux, uy, uz, Ex, Ey, Ez, cBx, cBy, cBz ):
    """
    For one given macroparticle, calculate the amplitude of the E field
    *in the rest frame of the macroparticle*.

    (This is necessary so that the ADK probability is fully Lorentz invariant
    and thus also works in a boosted frame.)
    """
    u_dot_E = ux*Ex + uy*Ey + uz*Ez
    gamma = math.sqrt( 1 + ux**2 + uy**2 + uz**2 )

    E2_on_particle = - (u_dot_E)**2 \
        + ( gamma*Ex + uy*cBz - uz*cBy )**2 \
        + ( gamma*Ey + uz*cBx - ux*cBz )**2 \
        + ( gamma*Ez + ux*cBy - uy*cBx )**2

    return( math.sqrt( E2_on_particle ), gamma )

# ----------------------------
# Function for ADK probability
# ----------------------------
def get_ionization_probability( E, gamma, prefactor, power, exp_prefactor ):
    """
    For one given macroparticle, calculate the ADK probability that the
    particle is ionized during this timestep.

    (The proper time of the particle is used, so that the ADK probability
    is fully Lorentz invariant and thus also works in a boosted frame.)
    """
    # Avoid singular expression for E = 0
    if E == 0:
        return(0)
    # The gamma factor takes into account the fact that the ionization
    # rate is multiplied by dtau (proper time of the ion), i.e. dt/gamma
    w_dtau = 1./ gamma * prefactor * E**power * math.exp( exp_prefactor/E )
    p = 1. - math.exp( - w_dtau )
    return( p )

# -----------------
# Copying functions
# -----------------

def copy_and_push_ionized_electrons_batch(
    i_batch, batch_size, elec_old_Ntot, ion_Ntot,
    cumulative_n_ionized, ionized_from,
    i_level, store_electrons_per_level,
    elec_x, elec_y, elec_z, elec_inv_gamma,
    elec_ux, elec_uy, elec_uz, elec_w,
    elec_Ex, elec_Ey, elec_Ez, elec_Bx, elec_By, elec_Bz,
    ion_x, ion_y, ion_z, ion_inv_gamma,
    ion_ux, ion_uy, ion_uz, ion_w,
    ion_Ex, ion_Ey, ion_Ez, ion_Bx, ion_By, ion_Bz, dt ):
    """
    Create the new electrons by copying the properties (position, momentum,
    etc) of the ions that they originate from and perform a half-step
    momentum push, required to retian correct momentum.

    Particles are handled by batch: this function goes through one batch
    of ion macroparticles and checks which macroparticles have been ionized
    during the present timestep (using the flag `ionized_from`, which
    is -1 if the ion is not ionized, and has the value of the original level
    otherwise).
    In order to know at which position, in the electron array, this data
    should be copied, the cumulated number of electrons `cumulative_n_ionized`
    (one element per batch) is used.
    """
    # Electron index: this is incremented each time
    # an ionized electron is identified
    elec_index = elec_old_Ntot + cumulative_n_ionized[i_level, i_batch]
    # Loop through the ions in this batch
    N_max = min( (i_batch+1)*batch_size, ion_Ntot )
    for ion_index in range( i_batch*batch_size, N_max ):

        # Determine if a new electron should be created from this ion
        create_electron = False
        # If electrons are not distinguished by level, take all ionized ions
        if (not store_electrons_per_level) and ionized_from[ion_index] >=0:
            create_electron = True
        # If electrons are to be distinguished by level, take only those
        # of the corresponding i_level
        if store_electrons_per_level and ionized_from[ion_index] == i_level:
            create_electron = True

        if create_electron:
            # Copy the ion coordinate data to the current electron_index
            elec_x[elec_index] = ion_x[ion_index]
            elec_y[elec_index] = ion_y[ion_index]
            elec_z[elec_index] = ion_z[ion_index]
            elec_w[elec_index] = ion_w[ion_index]

            # make local copies of u, gamma^-1 and EB
            ux_i = ion_ux[ion_index]
            uy_i = ion_uy[ion_index]
            uz_i = ion_uz[ion_index]
            inv_gamma_i = ion_inv_gamma[ion_index]
            Ex = ion_Ex[ion_index]
            Ey = ion_Ey[ion_index]
            Ez = ion_Ez[ion_index]
            Bx = ion_Bx[ion_index]
            By = ion_By[ion_index]
            Bz = ion_Bz[ion_index]

            # calculate field factors for pusher
            econst, bconst = 0.5*econst_dt*dt, 0.5*bconst_dt*dt

            # Get the magnetic rotation vector
            taux = bconst*Bx
            tauy = bconst*By
            tauz = bconst*Bz
            tau2 = taux**2 + tauy**2 + tauz**2

            # Get the momenta at the half timestep
            uxp = ux_i + econst*Ex \
            + inv_gamma_i*( uy_i*tauz - uz_i*tauy )
            uyp = uy_i + econst*Ey \
            + inv_gamma_i*( uz_i*taux - ux_i*tauz )
            uzp = uz_i + econst*Ez \
            + inv_gamma_i*( ux_i*tauy - uy_i*taux )
            sigma = 1 + uxp**2 + uyp**2 + uzp**2 - tau2
            utau = uxp*taux + uyp*tauy + uzp*tauz

            # Get the new 1./gamma
            inv_gamma_f = math.sqrt(
                2./( sigma + math.sqrt( sigma**2 + 4*(tau2 + utau**2 ) ) ) )

            # Get the rotation coefficients
            tx = inv_gamma_f*taux
            ty = inv_gamma_f*tauy
            tz = inv_gamma_f*tauz
            ut = inv_gamma_f*utau
            s = 1./( 1 + tau2*inv_gamma_f**2 )

            # Get the new u
            ux_f = s*( uxp + tx*ut + uyp*tz - uzp*ty )
            uy_f = s*( uyp + ty*ut + uzp*tx - uxp*tz )
            uz_f = s*( uzp + tz*ut + uxp*ty - uyp*tx )

            # copy u, gamma^-1 and EB
            elec_ux[elec_index] = ux_f
            elec_uy[elec_index] = uy_f
            elec_uz[elec_index] = uz_f
            elec_inv_gamma[elec_index] = inv_gamma_f

            elec_Ex[elec_index] = Ex
            elec_Ey[elec_index] = Ey
            elec_Ez[elec_index] = Ez
            elec_Bx[elec_index] = Bx
            elec_By[elec_index] = By
            elec_Bz[elec_index] = Bz

            # Update the electron_index
            elec_index += 1
