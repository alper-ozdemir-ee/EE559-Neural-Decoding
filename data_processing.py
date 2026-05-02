import os
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter1d
import scipy.signal as signal
import h5py
from tqdm import tqdm
import multiprocessing
from multiprocessing import Pool

DATA_DIR = "Data"
OUTPUT_DIR = "processed_data"
BIN_SIZE_MS = 20
SAMPLING_RATE_HZ = 250
DT_CURSOR = 1 / SAMPLING_RATE_HZ
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)


os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_target_change_indices(target_pos):
    diff = np.diff(target_pos, axis=0)
    change_indices = np.where(np.any(diff != 0, axis=1))[0] + 1
    return change_indices


def process_file(filename):
    file_path = os.path.join(DATA_DIR, filename)
    print(f"Processing: {filename}...")

    try:
        mat_data = sio.loadmat(file_path)
        cursor_pos = mat_data.get("cursor_pos")
        target_pos = mat_data.get("target_pos")
        spikes = mat_data.get("spikes")
        t_vector = mat_data.get("t")
        if t_vector is not None:
            t_vector = t_vector.flatten()

    except NotImplementedError:
        print(f"Loading {filename} as v7.3 HDF5 file...")
        with h5py.File(file_path, "r") as f:
            cursor_pos = np.array(f["cursor_pos"]).T
            target_pos = np.array(f["target_pos"]).T
            t_vector = np.array(f["t"]).flatten()
            raw_spikes = np.array(f["spikes"]).T
            spikes = np.empty(raw_spikes.shape, dtype=object)

            for r in range(raw_spikes.shape[0]):
                for c in range(raw_spikes.shape[1]):
                    ref = raw_spikes[r, c]
                    try:

                        spikes[r, c] = np.array(f[ref]).flatten()
                    except:

                        spikes[r, c] = np.array([])

    target_changes = get_target_change_indices(target_pos)

    if len(target_changes) < 2:
        print(f"Skipping {filename}: Not enough target changes found.")
        return
    valid_start_idx = target_changes[0]

    processed_segments = {}
    samples_per_bin = int((BIN_SIZE_MS / 1000) / DT_CURSOR)

    kernel_size = 5
    sigma = 2.0
    full_kernel = signal.windows.gaussian(2 * kernel_size + 1, std=sigma)
    causal_kernel = full_kernel[: kernel_size + 1]
    causal_kernel = causal_kernel / np.sum(causal_kernel)

    for i in tqdm(
        range(len(target_changes) - 1), desc=f"Processing {filename}", leave=False
    ):
        seg_start_idx = target_changes[i]
        seg_end_idx = target_changes[i + 1]

        total_samples = seg_end_idx - seg_start_idx

        num_bins = total_samples // samples_per_bin

        if num_bins < 1:
            continue

        limit_idx = seg_start_idx + (num_bins * samples_per_bin)

        indices_start = np.arange(seg_start_idx, limit_idx, samples_per_bin)
        indices_end = indices_start + samples_per_bin

        p_starts = cursor_pos[indices_start]
        p_ends = cursor_pos[indices_end]

        dt_seconds = BIN_SIZE_MS / 1000.0
        velocities = (p_ends - p_starts) / dt_seconds

        velocities = np.clip(velocities, -100.0, 100.0)

        bin_edges_idx = np.arange(seg_start_idx, limit_idx + 1, samples_per_bin)
        bin_edges_t = t_vector[bin_edges_idx]

        segment_matrix = np.zeros((98, num_bins))

        segment_matrix[96:98, :] = velocities.T

        for ch in range(96):

            all_spikes_in_channel = []

            try:
                if spikes.ndim == 2:
                    units_in_channel = spikes[ch, :]
                else:
                    units_in_channel = [spikes[ch]]

                for u_data in units_in_channel:

                    if isinstance(u_data, np.ndarray) and u_data.size > 0:
                        all_spikes_in_channel.append(u_data.flatten())

            except:
                pass

            if all_spikes_in_channel:

                channel_spike_times = np.concatenate(all_spikes_in_channel)

                counts, _ = np.histogram(channel_spike_times, bins=bin_edges_t)

                raw_firing_rate = counts / dt_seconds

                if np.mean(raw_firing_rate) < 0.5:
                    continue

                smoothed_rate = signal.convolve(
                    raw_firing_rate, causal_kernel, mode="full"
                )[:num_bins]

                segment_matrix[ch, :] = smoothed_rate
            else:

                pass

        processed_segments[f"segment_{i}"] = segment_matrix

    output_filename = os.path.splitext(filename)[0] + "_processed.npy"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    np.save(output_path, processed_segments)


if __name__ == "__main__":

    if os.name == "nt":
        multiprocessing.freeze_support()

    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".mat")]

    num_cores = os.cpu_count()

    with Pool(processes=num_cores) as pool:

        results = list(
            tqdm(
                pool.imap(process_file, files),
                total=len(files),
                desc="Total File Processing",
            )
        )
