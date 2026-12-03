"""Old import paths keep working, warn, and give the moved objects."""
import importlib, sys, unittest, warnings


def load(name):
    sys.modules.pop(name, None)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        module = importlib.import_module(name)
    return module, [x for x in w if issubclass(x.category, FutureWarning)]


class ShimTests(unittest.TestCase):
    def test_core_vdap(self):
        from flovopy.legacy import hypo71, suds
        old, w = load('flovopy.core.vdap')
        self.assertTrue(w and 'flovopy.legacy.suds' in str(w[0].message))
        for name in ('read_dmx_file', 'convert_dmx_to_seisan', 'fix_legacy_vdap_id', 'snap_sampling_rate',
                     'detect_pretrigger_window', 'extract_event_id'):
            self.assertIs(getattr(old, name), getattr(suds, name))
        for name in hypo71.__all__:
            self.assertIs(getattr(old, name), getattr(hypo71, name))

    def test_core_winsuds_is_same_module(self):
        from flovopy.legacy.suds import winsuds
        old, w = load('flovopy.core.winsuds')
        self.assertTrue(w); self.assertIs(old, winsuds)

    def test_core_dmx_recovery(self):
        from flovopy.legacy.suds import dmx
        old, w = load('flovopy.core.dmx_recovery')
        self.assertTrue(w)
        for name in ('recover_dmx_prefix', 'inspect_prefix', 'compare_ascii'):
            self.assertIs(getattr(old, name), getattr(dmx, name))


if __name__ == '__main__':
    unittest.main()
