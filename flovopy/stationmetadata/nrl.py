"""Local Nominal Response Library (NRL) access and NRLv2 keys for the instruments flovopy builds."""
import os

from obspy.clients.nrl import NRL

# Centaur input ranges (peak-to-peak volts) that the NRL has responses for.
#   40 Vpp -> preamp x1  -> 4.0e5 counts/V
#    1 Vpp -> preamp x40 -> 1.6e7 counts/V
CENTAUR_INPUT_RANGES_VPP = (1.0, 40.0)


# Local NRLv2 (RESP format). IRIS took the online NRLv1 down in 2023, so NRL("http://ds.iris.edu/NRL/")
# no longer works: it fails to parse and NRL2inventory used to drop silently to its fallback PAZ.
# Download the full library from https://ds.iris.edu/ds/nrl/ ("Download the full Library as RESP")
# and point FLOVOPY_NRL at its NRL/ folder.
DEFAULT_NRL_PATHS = (
    os.environ.get("FLOVOPY_NRL", ""),
    "/raid/data/station_metadata/NRLv2/NRL",
    "/data/station_metadata/NRLv2/NRL",
)

# infraBSU long-period corner (s) by sensor head; 0.5-inch tubing = 21 s (see infrabsu.py template).
INFRABSU_LP_CORNER = "21 s"


def get_nrl(nrl_path=None):
    """Return an obspy NRL from nrl_path, else the first DEFAULT_NRL_PATHS entry that exists.

    Raises FileNotFoundError rather than falling back to the dead online NRLv1.
    """
    for p in (nrl_path, *DEFAULT_NRL_PATHS):
        if p and os.path.isdir(p):
            return NRL(p)
    raise FileNotFoundError(
        "No local NRL found. Download NRLv2 (RESP) from https://ds.iris.edu/ds/nrl/ and set FLOVOPY_NRL "
        f"or pass nrl_path; looked in {[p for p in (nrl_path, *DEFAULT_NRL_PATHS) if p]}"
    )


def nrl_v2_keys(datalogger, sensor, Vpp, fsamp):
    """NRLv2 (datalogger_keys, sensor_keys) for the instruments NRL2inventory supports."""
    fs = f"{int(fsamp)} Hz"
    if datalogger == 'Centaur':
        if Vpp not in CENTAUR_INPUT_RANGES_VPP:
            raise ValueError(f"Unsupported Vpp: {Vpp}")
        datalogger_keys = ['Nanometrics', 'Centaur', f"{int(Vpp)}Vpp", fs, 'Off', 'Linear']
    elif datalogger == 'RT130':
        datalogger_keys = ['REFTEK', '130-01', '1', fs]
    else:
        raise ValueError(f"Unsupported datalogger: {datalogger}")
    if sensor == 'TCP':
        sensor_keys = ['Nanometrics', 'TrilliumCompact120', '754']
    elif sensor == 'L-22':
        sensor_keys = ['Sercel', 'L-22D', '2 Hz', '2200', '10854', '62.95']
    elif sensor.lower().startswith('chap'):
        sensor_keys = ['Chaparral', '25', '0.4']
    elif sensor.lower() == 'infrabsu':
        sensor_keys = ['JeffreyBJohnson', 'infraBSU', INFRABSU_LP_CORNER, '0.000046']
    else:
        raise ValueError(f"Unsupported sensor: {sensor}")
    return datalogger_keys, sensor_keys


def sensitivity_frequency(fsamp):
    """Frequency for the overall sensitivity: 1 Hz, or 0.2*fsamp for low-rate channels (LH, LDF)."""
    return min(1.0, 0.2 * float(fsamp))


def nrl_response(nrl, sensor_keys, datalogger_keys, fsamp):
    """nrl.get_response plus the repairs an NRLv2 sensor+datalogger chain needs.

    NRLv2 Centaur RESP files start with a preamp stage that carries no units, so evalresp
    rejects the chain ("units mismatch between stages") and obspy leaves the overall
    sensitivity at the datalogger's value (e.g. 4e5 counts/V instead of 3.016e8 counts/(m/s)
    for a Trillium Compact 120 on a 40 Vpp Centaur). Give unitless stages the units of the
    stage before them and recompute the overall sensitivity.
    """
    resp = nrl.get_response(sensor_keys=sensor_keys, datalogger_keys=datalogger_keys)
    prev = None
    for st in resp.response_stages:
        if prev is not None and not st.input_units:
            st.input_units = prev
            if not st.output_units:
                st.output_units = prev
        prev = st.output_units or prev
    resp.recalculate_overall_sensitivity(sensitivity_frequency(fsamp))
    return resp
