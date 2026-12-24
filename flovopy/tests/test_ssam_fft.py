import calendar
import struct

import numpy as np
import pytest

from flovopy.legacy.bob import read_ssam_fft, ssam_to_spectrograms

LIMITS = [(i + .5, i + 1.5) for i in range(10)] + [(.7, 10), (1.5, 3), (3, 4.5), (4.5, 6), (1, 5), (15, 25)]
T0 = calendar.timegm((1991, 5, 28, 17, 0, 21))


def _block(kind, body):
    return struct.pack('<cchii', b'S', b'6', kind, len(body), 0) + body


def _header(names):
    names = (names + ['XXXX'] * 16)[:16]
    return _block(31, struct.pack('<HH', 16, 16) + b''.join(n.encode().ljust(5) for n in names) + bytes(20)
                  + np.array(LIMITS, '<f4').tobytes())


def _record(t, start):
    return _block(32, struct.pack('<HHi', 16, 16, t) + (np.arange(256, dtype='<u2') + start).tobytes())


def test_values_times_names_and_bands(tmp_path):
    path = tmp_path / '91052810.FFT'
    path.write_bytes(_header(['XXXX', 'PIEZ', 'xxxx', 'CABZ']) + _record(T0, 0) + _record(T0 + 61, 1000))
    r = read_ssam_fft(path)
    d = r.data
    assert d.series.tolist() == ['PIEZ', 'CABZ'] * 2 and d.source_line.tolist() == [1, 1, 2, 2]
    assert str(d.recorded_time.iloc[2]) == '1991-05-28 17:01:22' and (d.name_offset_s == -7 * 3600).all()
    assert d.value_01.tolist() == [16, 48, 1016, 1048] and d.value_16.iloc[1] == 63
    assert [(b['low_hz'], b['high_hz']) for b in r.metadata['band_definitions']] == [(float(a), float(b)) for a, b in LIMITS]
    assert r.errors.empty and not d.duplicate_timestamp.any()
    s = ssam_to_spectrograms(r, interval_seconds=61, time_anchor='end')
    assert [x.trace_id for x in s] == ['PIEZ', 'CABZ'] and s[0].values.shape == (16, 2)


def test_channel_list_can_change_inside_a_file(tmp_path):
    (tmp_path / '91052810.FFT').write_bytes(_header(['PIEZ']) + _record(T0, 0) + _header(['UBOZ', 'PIEZ']) + _record(T0 + 61, 0))
    d = read_ssam_fft(tmp_path).data
    assert d.series.tolist() == ['PIEZ', 'UBOZ', 'PIEZ'] and d.value_01.tolist() == [0, 0, 16]


def test_truncated_file_keeps_complete_records(tmp_path):
    (tmp_path / '91052810.FFT').write_bytes((_header(['PIEZ']) + _record(T0, 0) + _record(T0 + 61, 0))[:-100])
    r = read_ssam_fft(tmp_path)
    assert len(r.data) == 1 and len(r.errors) == 1 and 'left' in r.errors.reason[0]
    with pytest.raises(ValueError):
        read_ssam_fft(tmp_path, strict=True)


def test_other_files_are_ignored_and_none_is_an_error(tmp_path):
    (tmp_path / 'README.TXT').write_text('x')
    with pytest.raises(ValueError, match='No .FFT'):
        read_ssam_fft(tmp_path)


def test_plot_trims_uneven_records_and_skips_empty_channels(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from flovopy.processing.spectrograms import plot_band_spectrograms
    (tmp_path / '91052810.FFT').write_bytes(
        _header(['PIEZ', 'CABZ']) + b''.join(_record(T0 + s, 1) for s in (0, 58, 122))
        + _header(['UBOZ']) + _record(T0 + 86400, 1))
    r = ssam_to_spectrograms(read_ssam_fft(tmp_path), interval_seconds=61, time_anchor='end')
    kw = dict(spectral_bands=['BN01', 'BN02'], broad_bands=['BN11'], start='1991-05-28', end='1991-05-29')
    with pytest.raises(ValueError, match='overlap'):
        plot_band_spectrograms(r, **kw)
    fig = plot_band_spectrograms(r, trim_overlaps=True, skip_empty=True, time_label='UTC', **kw)
    axes = fig._flovopy_band_axes
    assert axes.shape == (2, 2) and axes[0, 0].get_xlabel() == 'UTC'
    x = np.array([p.get_extents().intervalx for p in axes[0, 0].collections[0].get_paths()])[::2] * 86400
    assert np.allclose(np.diff(x, axis=1).ravel(), [61, 58, 61], atol=.01)
    assert np.allclose(np.diff(x[:, 1]), [58, 64], atol=.01)      # cells end at the stored times
    plt.close(fig)
