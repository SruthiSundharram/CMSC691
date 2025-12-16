import numpy as np
import mne

def compute_mu_power(epochs, picks, fmin=8, fmax=13):
    psd = epochs.compute_psd(
        method="welch",
        picks=picks,
        fmin=fmin,
        fmax=fmax,
        n_fft=256
    )
    psd_data = psd.get_data().mean(axis=0)
    mu_power = 10 * np.log10(psd_data).mean(axis=1)
    return mu_power


def get_motor_channels(ch_names):
    return [ch for ch in ch_names if ch.upper() in ["C3", "C4", "C1", "C2"]]


def mu_suppression_analysis(epochs):
    motor_chs = get_motor_channels(epochs.ch_names)
    picks_motor = mne.pick_channels(epochs.ch_names, motor_chs)

    mu_left = compute_mu_power(epochs['left'], picks_motor)
    mu_right = compute_mu_power(epochs['right'], picks_motor)

    return motor_chs, mu_left, mu_right
