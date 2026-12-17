"""Iterators for analyzing trajectories."""

from collections.abc import Callable

import MDAnalysis
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..utils import DiscSelector


def shifted(
    fn: Callable,
    *,
    atoms: MDAnalysis.AtomGroup,
    selector: DiscSelector | None,
    segments: int = 10,
    window: float = 0.5,
    skip: float = 0.0,
    average: bool = True,
) -> pd.DataFrame:
    """
    Compute a correlation function over a shifted series of starting points.
    Handles functions returning scalars, 1D arrays, or histograms (e.g. Van Hove).
    """
    assert window + skip < 1.0

    traj = atoms.universe.trajectory
    first_frame = int(traj.n_frames * skip)
    window_size = int(traj.n_frames * window)

    starts = np.unique(
        np.linspace(
            int(first_frame),
            int(traj.n_frames * (1 - window)),
            num=segments,
            endpoint=False,
            dtype=int,
        )
    )
    lags = np.unique((np.logspace(0, np.log10(window_size), num=100)).astype(int))
    lags = np.concatenate(([0], lags))
    lags = lags[lags < window_size]

    n_spatial_bins = selector.n_bins if selector is not None else 1

    # -------------------------------------------------------------------------
    # 1. DYNAMIC SHAPE INSPECTION
    # -------------------------------------------------------------------------
    # Inspect a mock or initial execution pass to see what 'fn' natively outputs
    traj[starts[0]]
    if selector is not None:
        first_indices = next(
            selector.indices(coords=atoms.positions / 10), np.arange(len(atoms))
        )
    else:
        first_indices = np.arange(len(atoms))

    # If the first bin is empty, fallback to entire group for signature testing
    if len(first_indices) == 0:
        first_indices = np.arange(len(atoms))

    mock_ref = atoms[first_indices].positions.copy() / 10
    mock_window = np.repeat(mock_ref[np.newaxis, :, :], len(lags), axis=0)

    # Check shape of a single output slice
    sample_result = np.asarray(fn(mock_ref, mock_window))
    fn_extra_shape = sample_result.shape[1:]  # Drops the 'lags' dimension

    # 2. Allocate results matrix dynamically based on shape
    # Dimensions: (starts, lags, spatial_bins, *fn_extra_dims)
    full_matrix_shape = (len(starts), len(lags), n_spatial_bins) + fn_extra_shape
    results_mat = np.full(full_matrix_shape, np.nan)

    # -------------------------------------------------------------------------
    # MAIN COMPUTATION LOOP
    # -------------------------------------------------------------------------
    for start_idx, start in enumerate(tqdm(starts, "Computing correlation")):
        traj[start]

        if selector is not None:
            bin_indices_list = list(selector.indices(coords=atoms.positions / 10))
        else:
            bin_indices_list = [np.arange(len(atoms))]

        ref_positions_dict = {}
        window_positions_dict = {}
        for bin_idx, sel_indices in enumerate(bin_indices_list):
            if len(sel_indices) > 0:
                ref_positions_dict[bin_idx] = atoms[sel_indices].positions.copy() / 10
                window_positions_dict[bin_idx] = np.empty(
                    (len(lags), len(sel_indices), 3), dtype=float
                )

        for lag_idx, lag in enumerate(lags):
            traj[start + lag]
            for bin_idx, sel_indices in enumerate(bin_indices_list):
                if len(sel_indices) == 0:
                    continue
                window_positions_dict[bin_idx][lag_idx] = (
                    atoms[sel_indices].positions.copy() / 10
                )

        for bin_idx in ref_positions_dict.keys():
            window_result = fn(
                ref_positions_dict[bin_idx], window_positions_dict[bin_idx]
            )
            # Use ellipsis (...) to cleanly broadcast across any extra dimensions returned by fn
            results_mat[start_idx, :, bin_idx, ...] = window_result

    start_times = starts * traj.dt
    lag_times = lags * traj.dt

    # -------------------------------------------------------------------------
    # DATA COMPILATION & CONVERSION TO DATAFRAME
    # -------------------------------------------------------------------------
    # Setup spatial header columns
    if selector is not None and selector.bins is not None:
        sbins = selector.bins
        spatial_columns = [
            f"spatial_{sbins[i]:.2f}_to_{sbins[i + 1]:.2f}"
            for i in range(n_spatial_bins)
        ]
    else:
        spatial_columns = ["all_space"]

    # Calculate mean across starting segments if requested
    if average:
        calc_mat = np.nanmean(results_mat, axis=0)  # Drops 'starts' dimension
        # Remaining structure: (lags, spatial_bins, *fn_extra_dims)
    else:
        calc_mat = results_mat
        # Remaining structure: (starts, lags, spatial_bins, *fn_extra_dims)

    # Case A: Standard Scalar Outputs (1 value per lag/bin)
    if len(fn_extra_shape) == 0:
        if average:
            df = pd.DataFrame(calc_mat, columns=spatial_columns)
            df.insert(0, "times", lag_times)
            return df
        else:
            records = []
            for s_idx, s_time in enumerate(start_times):
                for l_idx, l_time in enumerate(lag_times):
                    records.append([s_time, l_time] + list(calc_mat[s_idx, l_idx, :]))
            cols = ["start_time", "lag_time"] + spatial_columns
            return pd.DataFrame(records, columns=cols)

    # Case B: Multi-Dimensional Math Returns (e.g., Van Hove Histograms)
    else:
        # Create meaningful structural index labels for internal math function states
        # Attempts to read embedded keywords if 'partial' wrappers or attributes hold bin values
        if hasattr(fn, "keywords") and "bins" in fn.keywords:
            fn_bins = fn.keywords["bins"]
            fn_centers = (fn_bins[:-1] + fn_bins[1:]) / 2
            func_columns = [f"{c:.2f}" for c in fn_centers]
        else:
            func_columns = [f"fn_val_{i}" for i in range(fn_extra_shape[0])]

        # Construct flat record matrices utilizing MultiIndexing for tidy representation
        records = []
        if average:
            for l_idx, l_time in enumerate(lag_times):
                for s_bin_idx, s_bin_name in enumerate(spatial_columns):
                    for f_idx, f_name in enumerate(func_columns):
                        val = calc_mat[l_idx, s_bin_idx, f_idx]
                        records.append([l_time, s_bin_name, f_name, val])

            return pd.DataFrame(
                records, columns=["times", "spatial_bin", "func_bin", "value"]
            )
        else:
            for s_idx, s_time in enumerate(start_times):
                for l_idx, l_time in enumerate(lag_times):
                    for s_bin_idx, s_bin_name in enumerate(spatial_columns):
                        for f_idx, f_name in enumerate(func_columns):
                            val = calc_mat[s_idx, l_idx, s_bin_idx, f_idx]
                            records.append([s_time, l_time, s_bin_name, f_name, val])

            return pd.DataFrame(
                records,
                columns=["start_time", "lag_time", "spatial_bin", "func_bin", "value"],
            )


def shifted_chi4(
    isf_per_atom_fn: Callable,
    *,
    atoms: "MDAnalysis.AtomGroup",
    selector: "DiscSelector | None",
    segments: int = 100,
    n_blocks: int = 5,
    window: float = 0.4,
    skip: float = 0.0,
) -> pd.DataFrame:
    """
    Dedicated shifted-window calculator for four-point susceptibility Chi-4.

    Expects `isf_per_atom_fn` to return an un-averaged array of shape
    (n_lags, n_atoms) representing individual particle structural states.
    """
    assert window + skip < 1.0
    assert segments % n_blocks == 0, "Segments must be perfectly divisible by n_blocks"

    traj = atoms.universe.trajectory
    first_frame = int(traj.n_frames * skip)
    window_size = int(traj.n_frames * window)

    # 1. Generate chronological time origins (starts)
    starts = np.unique(
        np.linspace(
            int(first_frame),
            int(traj.n_frames * (1 - window)),
            num=segments,
            endpoint=False,
            dtype=int,
        )
    )
    # Regenerate segment count if np.unique dropped any duplicates
    segments = len(starts)

    lags = np.unique((np.logspace(0, np.log10(window_size), num=100)).astype(int))
    lags = np.concatenate(([0], lags))
    lags = lags[lags < window_size]

    n_spatial_bins = selector.n_bins if selector is not None else 1
    lag_times = lags * traj.dt

    # 2. Allocate an intermediate matrix to hold the system-averaged ISF
    # for EVERY individual starting time origin. Shape: (starts, lags, spatial_bins)
    system_isf_matrix = np.zeros((segments, len(lags), n_spatial_bins))
    counts_matrix = np.zeros((segments, n_spatial_bins))

    # -------------------------------------------------------------------------
    # TRAJECTORY LOOP: Gather system averages per origin
    # -------------------------------------------------------------------------
    for start_idx, start in enumerate(tqdm(starts, "Computing Chi-4 Trajectories")):
        traj[start]

        if selector is not None:
            bin_indices_list = list(selector.indices(coords=atoms.positions / 10))
        else:
            bin_indices_list = [np.arange(len(atoms))]

        # Pre-allocate trajectory windows per active spatial bin
        ref_pos_dict = {}
        window_pos_dict = {}
        for bin_idx, sel_indices in enumerate(bin_indices_list):
            counts_matrix[start_idx, bin_idx] = len(sel_indices)
            if len(sel_indices) > 0:
                ref_pos_dict[bin_idx] = atoms[sel_indices].positions.copy() / 10
                window_pos_dict[bin_idx] = np.empty(
                    (len(lags), len(sel_indices), 3), dtype=float
                )

        # Gather lag coordinates
        for lag_idx, lag in enumerate(lags):
            traj[start + lag]
            for bin_idx, sel_indices in enumerate(bin_indices_list):
                if len(sel_indices) == 0:
                    continue
                window_pos_dict[bin_idx][lag_idx] = (
                    atoms[sel_indices].positions.copy() / 10
                )

        # Calculate raw un-averaged ISF, immediately compress to a system mean
        for bin_idx in ref_pos_dict.keys():
            # raw_isf shape: (n_lags, n_atoms_in_bin)
            raw_isf = isf_per_atom_fn(ref_pos_dict[bin_idx], window_pos_dict[bin_idx])

            # Compress instantly to system-averaged scalar per lag
            system_isf_matrix[start_idx, :, bin_idx] = np.mean(raw_isf, axis=1)

    # -------------------------------------------------------------------------
    # BLOCK-AVERAGED SUSCEPTIBILITY CALCULATION
    # -------------------------------------------------------------------------
    # Chop our time origins into chronological chunks to smooth out the variance
    block_indices = np.array_split(np.arange(segments), n_blocks)
    block_chi4_curves = []

    for b_indices in block_indices:
        if len(b_indices) < 2:
            continue

        # Isolate this block's system histories
        block_isfs = system_isf_matrix[
            b_indices, :, :
        ]  # (block_segments, lags, spatial_bins)
        block_counts = counts_matrix[b_indices, :]  # (block_segments, spatial_bins)

        # Compute variance across the time origins of this block
        variance_curve = np.nanvar(block_isfs, axis=0)  # (lags, spatial_bins)
        mean_N = np.nanmean(block_counts, axis=0)  # (spatial_bins,)

        # Scale: Chi4 = <N> * Var(F_s)
        block_chi4_curves.append(variance_curve * mean_N)

    # Final profile is the clean, averaged noise filter across the blocks
    final_chi4_matrix = np.mean(block_chi4_curves, axis=0)  # (lags, spatial_bins)

    # -------------------------------------------------------------------------
    # PACKAGE DATAFRAME
    # -------------------------------------------------------------------------
    if selector is not None and selector.bins is not None:
        sbins = selector.bins
        spatial_columns = [
            f"spatial_{sbins[i]:.2f}_to_{sbins[i + 1]:.2f}"
            for i in range(n_spatial_bins)
        ]
    else:
        spatial_columns = ["all_space"]

    df = pd.DataFrame(final_chi4_matrix, columns=spatial_columns)
    df.insert(0, "times", lag_times)

    return df


def time_averaged(
    fn: Callable,
    *,
    atoms: MDAnalysis.AtomGroup,
    selector: DiscSelector | None = None,
    skip: float = 0.0,
    step: int = 100,
) -> pd.DataFrame:
    """
    Compute a true unweighted time-average of a property over a trajectory,
    isolated dynamically across spatial bins or slabs.

    Parameters
    ----------
    fn
        Generic calculation function. Must accept an absolute reference position
        matrix of shape (n_selected_atoms, 3) and output either a scalar or 1D array.
    atoms
        Subset of atoms to include from the Universe.
    selector
        Optional DiscSelector configuration to slice calculation targets spatially.
    skip
        Percentage of initial trajectory to skip (as decimal).
    step
        Frame step interval to iterate through the trajectory.

    Returns
    -------
    data
        Pandas DataFrame containing the time-averaged profiles.
    """
    traj = atoms.universe.trajectory
    first_frame = int(traj.n_frames * skip)
    frame_indices = np.arange(first_frame, traj.n_frames, step, dtype=int)

    n_spatial_bins = selector.n_bins if selector is not None else 1

    # -------------------------------------------------------------------------
    # 1. DYNAMIC SHAPE INSPECTION
    # -------------------------------------------------------------------------
    # Inspect frame zero pass to see what 'fn' natively outputs per bin execution
    traj[frame_indices[0]]
    if selector is not None:
        first_indices = next(
            selector.indices(coords=atoms.positions / 10), np.arange(len(atoms))
        )
    else:
        first_indices = np.arange(len(atoms))

    # Fallback to absolute group if the targeted first bin happens to be empty
    if len(first_indices) == 0:
        first_indices = np.arange(len(atoms))

    mock_coords = atoms[first_indices].positions.copy() / 10
    sample_result = np.asarray(fn(mock_coords))
    fn_extra_shape = sample_result.shape  # Extra dimensions (e.g., histogram bins)

    # Allocate frame storage matrix: (frames, spatial_bins, *fn_extra_dims)
    full_matrix_shape = (len(frame_indices), n_spatial_bins) + fn_extra_shape
    results_mat = np.full(full_matrix_shape, np.nan)

    # -------------------------------------------------------------------------
    # 2. MAIN TIME EVALUATION LOOP
    # -------------------------------------------------------------------------
    for f_idx, frame in enumerate(tqdm(frame_indices, desc="Computing time average")):
        traj[frame]

        # Freeze local coordinate assignments frame-by-frame
        if selector is not None:
            bin_indices_list = list(selector.indices(coords=atoms.positions / 10))
        else:
            bin_indices_list = [np.arange(len(atoms))]

        for bin_idx, sel_indices in enumerate(bin_indices_list):
            if len(sel_indices) == 0:
                continue

            # Extract scaled coordinates matching selector expectations
            bin_coords = atoms[sel_indices].positions.copy() / 10

            # Execute calculation function specifically on this subset region slice
            bin_result = fn(bin_coords)
            results_mat[f_idx, bin_idx, ...] = bin_result

    # -------------------------------------------------------------------------
    # 3. POST-AVERAGING & DATAFRAME COMPILATION
    # -------------------------------------------------------------------------
    # Compute unweighted mean along the frames timeline axis (axis 0)
    # nanmean shields profiles if certain outer bins are occasionally vacant
    mean_mat = np.nanmean(results_mat, axis=0)  # Shape: (spatial_bins, *fn_extra_dims)

    # Setup uniform spatial header naming strings
    if selector is not None and selector.bins is not None:
        sbins = selector.bins
        spatial_columns = [
            f"spatial_{sbins[i]:.2f}_to_{sbins[i + 1]:.2f}"
            for i in range(n_spatial_bins)
        ]
    else:
        spatial_columns = ["all_space"]

    # Case A: Standard Scalar Outputs (1 value per spatial bin)
    if len(fn_extra_shape) == 0:
        # Transpose or wrap so spatial categories map cleanly to separate columns
        return pd.DataFrame([mean_mat], columns=spatial_columns)

    # Case B: Multi-Dimensional Math Returns (e.g., Distributions, Histograms)
    else:
        # Resolve mathematical sub-bin feature labeling
        if hasattr(fn, "keywords") and "bins" in fn.keywords:
            fn_bins = fn.keywords["bins"]
            fn_centers = (fn_bins[:-1] + fn_bins[1:]) / 2
            func_columns = [f"{c:.2f}" for c in fn_centers]
        else:
            func_columns = [f"fn_val_{i}" for i in range(fn_extra_shape[0])]

        # Build structural relational long-form record matrix
        records = []
        for s_bin_idx, s_bin_name in enumerate(spatial_columns):
            for f_idx, f_name in enumerate(func_columns):
                val = mean_mat[s_bin_idx, f_idx]
                records.append([s_bin_name, f_name, val])

        return pd.DataFrame(records, columns=["spatial_bin", "func_bin", "value"])
