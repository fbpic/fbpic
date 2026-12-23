# Copyright 2026, FBPIC contributors
# License: 3-Clause-BSD-LBNL
"""
This test file is part of FB-PIC (Fourier-Bessel Particle-In-Cell).

It checks that the ids attributed by the ParticleTracker remain unique
after the ids have been overwritten, as is done when restarting a
simulation from a checkpoint.

Usage:
This file can be run by typing
$ python -m pytest tests/test_tracker_restart.py
"""
from types import SimpleNamespace
import numpy as np
import pytest
from fbpic.particles.tracking import ParticleTracker


class FakeMPIComm(object):
    """Mimics `allgather`, for a given list of values across MPI ranks"""
    def __init__( self, gathered ):
        self.gathered = gathered

    def allgather( self, value ):
        assert value in self.gathered
        return self.gathered


def test_new_ids_are_unique_after_restart_single_proc():
    "Check that new ids do not duplicate the ids read from the checkpoint"
    comm = SimpleNamespace( rank=0, size=1, mpi_comm=None )
    restarted_ids = np.arange( 100, 110, dtype=np.uint64 )

    tracker = ParticleTracker( comm.size, comm.rank, len(restarted_ids) )
    tracker.overwrite_ids( restarted_ids, comm )
    new_ids = tracker.generate_new_ids( 200 )

    assert np.intersect1d( restarted_ids, new_ids ).size == 0
    assert np.unique( new_ids ).size == 200


@pytest.mark.parametrize( "n_ranks", [2, 3] )
def test_new_ids_are_unique_after_restart_multi_proc( n_ranks ):
    "Same as above, with the particles distributed over several MPI ranks"
    # Before the restart, particles have moved from one rank to another:
    # distribute contiguous blocks of ids, instead of interleaved ids
    restarted_ids = np.split(
        np.arange( 600, 660, dtype=np.uint64 ), n_ranks )
    mpi_comm = FakeMPIComm( [ ids.max() for ids in restarted_ids ] )

    all_ids = list( restarted_ids )
    for rank in range( n_ranks ):
        comm = SimpleNamespace( rank=rank, size=n_ranks, mpi_comm=mpi_comm )
        tracker = ParticleTracker( n_ranks, rank, len(restarted_ids[rank]) )
        tracker.overwrite_ids( restarted_ids[rank], comm )
        all_ids.append( tracker.generate_new_ids( 700 ) )

    all_ids = np.concatenate( all_ids )
    assert np.unique( all_ids ).size == all_ids.size
