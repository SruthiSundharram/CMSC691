import mne
import glob

def load_and_preprocess(
    data_path,
    runs=("R03","R04","R07","R08","R11","R12"),
    l_freq=8,
    h_freq=30,
    tmin=0,
    tmax=2
):
    edf_files = sorted(glob.glob(f"{data_path}/S001R*.edf"))
    motor_files = [f for f in edf_files if any(r in f for r in runs)]

    raws = [mne.io.read_raw_edf(f, preload=True) for f in motor_files]
    raw = mne.concatenate_raws(raws)

    raw.filter(l_freq, h_freq)

    events, event_id = mne.events_from_annotations(raw)

    epochs = mne.Epochs(
        raw,
        events,
        event_id={'left': 1, 'right': 2},
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True
    )

    return epochs
