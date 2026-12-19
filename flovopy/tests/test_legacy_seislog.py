"""flovopy.legacy.seislog moved to flovopy.seisanio.seislog; the old names must keep working.
The reader itself is tested in test_seisanio_seislog.py."""
import unittest

from flovopy.seisanio import seislog


class LegacySeislogAliasTests(unittest.TestCase):
    def test_package_reexports_same_objects(self):
        import flovopy.legacy.seislog as legacy
        for name in legacy.__all__:
            self.assertIs(getattr(legacy, name), getattr(seislog, name), name)
        from flovopy.legacy.seislog import MVO_Y2K_YEARS, mvo_dsn_seed_id, read_seislog
        self.assertIs(read_seislog, seislog.read_seislog)
        self.assertIs(MVO_Y2K_YEARS, seislog.MVO_Y2K_YEARS)
        self.assertIs(mvo_dsn_seed_id, seislog.mvo_dsn_seed_id)

    def test_core_module_is_new_module(self):
        import flovopy.legacy.seislog.core as core
        from flovopy.legacy.seislog.core import read_header, HEADER_BYTES
        self.assertIs(core, seislog)
        self.assertIs(read_header, seislog.read_header)
        self.assertEqual(HEADER_BYTES, 1024)


if __name__ == '__main__':
    unittest.main()
