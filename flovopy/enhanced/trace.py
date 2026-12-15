# --- EnhancedTrace ----------------------------------------------------
from obspy import Trace

class EnhancedTrace(Trace):
    """Small helpers on top of ObsPy Trace."""
    def __init__(self, data=None, header=None, **kwargs):
        super().__init__(data=data, header=header, **kwargs)

    def instantaneous_frequency(self, settings=None):
        """Return sample midpoint diagnostics without changing this trace."""
        from flovopy.processing.frequency import instantaneous_frequency

        return instantaneous_frequency(self.data, self.stats.sampling_rate, settings)

    def frequency_track(self, *, band, **kwargs):
        """Return windowed frequency metrics for this trace."""
        from flovopy.processing.frequency import frequency_track

        return frequency_track(self, band=band, **kwargs)

    # convenience accessors
    @property
    def channel(self) -> str:
        return getattr(self.stats, "channel", "") or ""

    @property
    def component(self) -> str:
        return self.channel[-1].upper() if self.channel else ""

    @property
    def band2(self) -> str:
        # e.g., 'HH', 'BH', 'HD', 'BD'...
        return self.channel[:2].upper() if len(self.channel) >= 2 else ""

    def is_infrasound(self) -> bool:
        return len(self.channel) >= 2 and self.channel[1].upper() == "D"

    def is_seismic(self) -> bool:
        return len(self.channel) >= 2 and self.channel[1].upper() in ("H","B","E","S","L")  # adjust to taste

    def station_key(self) -> str:
        # group by NET.STA.LOC (no component)
        n = getattr(self.stats, "network", "")
        s = getattr(self.stats, "station", "")
        l = getattr(self.stats, "location", "")
        return f"{n}.{s}.{l}"

    def ensure_metrics(self):
        if not hasattr(self.stats, "metrics") or self.stats.metrics is None:
            self.stats.metrics = {}
        return self.stats.metrics

    def extract_features(self, noise_trace=None, *, config=None, attach=True):
        """Compute versioned event descriptors without changing waveform data."""
        from flovopy.core.features import extract_trace_features
        return extract_trace_features(self, noise_trace, config=config, attach=attach)
