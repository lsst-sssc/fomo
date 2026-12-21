from datetime import datetime
from math import radians

from django.core.exceptions import ValidationError
from django.db import IntegrityError
from django.test import TestCase

# Import models to test
from solsys_code.solsys_code_observatory.models import NEEDS_REVIEW_NAME_PREFIX, Observatory


class TestObservatory(TestCase):
    def setUp(self) -> None:
        self.precision = 6
        return super().setUp()

    def test_creation_nocode(self):
        with self.assertRaises(IntegrityError):
            bad = Observatory.objects.create(name='wrong')  # noqa: F841

    def test_creation_noname(self):
        with self.assertRaises(IntegrityError):
            bad = Observatory.objects.create(obscode='X05')  # noqa: F841

    def test_clean_rejects_reserved_needs_review_name_prefix(self):
        """WR-02 (Phase 22 22-REVIEW.md re-review): a form-validated save (full_clean(), e.g.
        the Django admin change form) must reject a name starting with the reserved
        NEEDS_REVIEW_NAME_PREFIX -- campaign_utils.is_placeholder_observatory()'s marker for
        a tier-3 placeholder -- so a genuine Observatory can never be created/renamed to look
        like one by accident. Calls clean() directly (not full_clean()) to isolate this
        check from the unrelated required-field validation on lat/lon."""
        observatory = Observatory(obscode='X05', name=f'{NEEDS_REVIEW_NAME_PREFIX}Something Real')
        with self.assertRaises(ValidationError) as ctx:
            observatory.clean()
        self.assertIn('name', ctx.exception.message_dict)

    def test_clean_allows_ordinary_name(self):
        """A genuine name never sharing the reserved prefix passes clean() unaffected --
        full_clean() still raises for the unrelated required geodetic fields (lat/lon) left
        at their null default, proving this isn't a false-positive on unrelated fields."""
        observatory = Observatory(obscode='X05', name='Simonyi Survey Telescope, Rubin Observatory')
        try:
            observatory.clean()
        except ValidationError:
            self.fail('clean() must not reject a name without the reserved prefix.')

    def test_tier3_placeholder_create_bypasses_full_clean(self):
        """WR-02: resolve_site()'s tier-3 fallback creates placeholders via a plain
        Observatory.objects.create() (bypassing full_clean()), so this guard never blocks
        the legitimate placeholder-creation path itself."""
        placeholder = Observatory.objects.create(obscode='DCT', name=f'{NEEDS_REVIEW_NAME_PREFIX}DCT', short_name='DCT')
        self.assertEqual(placeholder.name, f'{NEEDS_REVIEW_NAME_PREFIX}DCT')

    def test_creation_X05(self):
        expected_parallax_consts = (0.864981, -0.500958)

        rubin, created = Observatory.objects.get_or_create(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244600455,
            lon=-70.749420000,
            altitude=2683.57596,
        )

        self.assertTrue(created)
        # Test defaults
        self.assertEqual(rubin.observations_type, Observatory.OPTICAL_OBSTYPE)
        self.assertFalse(rubin.uses_two_line_obs)
        self.assertEqual(type(rubin.created), datetime)
        # test parallax constants properties
        self.assertAlmostEqual(expected_parallax_consts[0], rubin.to_parallax_constants[0])
        self.assertAlmostEqual(expected_parallax_consts[1], rubin.to_parallax_constants[1])

    def test_geocentric_X05(self):
        # Values from Bill Gray's parallax.cgi with lat,lon,alt from below
        expected_XYZ = [+1818.93900671, -5208.47103533, -3195.17141534]

        # Use slightly different values than above to match `EarthLocation.of_site('Rubin')`
        rubin, created = Observatory.objects.get_or_create(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244633333333333,
            lon=-70.74941666666666,
            altitude=2662.75,
        )

        xyz = rubin.to_geocentric()
        self.assertAlmostEqual(expected_XYZ[0], xyz[0], self.precision)
        self.assertAlmostEqual(expected_XYZ[1], xyz[1], self.precision)
        self.assertAlmostEqual(expected_XYZ[2], xyz[2], self.precision)

    def test_geodetic_X05(self):
        expected_llh = [radians(-70.74941666666666), radians(-30.244633333333333), 2662.75]

        # Use slightly different values than above to match `EarthLocation.of_site('Rubin')`
        rubin, created = Observatory.objects.get_or_create(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244633333333333,
            lon=-70.74941666666666,
            altitude=2662.75,
        )

        llh = rubin.to_geodetic()
        self.assertAlmostEqual(expected_llh[0], llh[0], self.precision)
        self.assertAlmostEqual(expected_llh[1], llh[1], self.precision)
        self.assertAlmostEqual(expected_llh[2], llh[2], self.precision)

    def test_to_earth_location_ground_site(self):
        """No-regression anchor: a fully-positioned ground site still round-trips through
        to_earth_location() to the same lon/lat/height."""
        rubin, created = Observatory.objects.get_or_create(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244600455,
            lon=-70.749420000,
            altitude=2683.57596,
        )

        earth_location = rubin.to_earth_location()

        self.assertAlmostEqual(earth_location.lon.deg, -70.749420000, places=6)
        self.assertAlmostEqual(earth_location.lat.deg, -30.244600455, places=6)
        self.assertAlmostEqual(earth_location.height.to_value('m'), 2683.57596, places=6)

    def test_earth_location_from_matches_to_earth_location(self):
        """39.1 IN-06: the shared builder gives the same EarthLocation as to_earth_location()."""
        rubin = Observatory(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244600455,
            lon=-70.749420000,
            altitude=2683.57596,
        )
        built = Observatory.earth_location_from(rubin.lon, rubin.lat, rubin.altitude)
        from_model = rubin.to_earth_location()
        self.assertEqual(
            (built.x.to_value('m'), built.y.to_value('m'), built.z.to_value('m')),
            (from_model.x.to_value('m'), from_model.y.to_value('m'), from_model.z.to_value('m')),
        )
        self.assertAlmostEqual(built.lon.deg, -70.749420000, places=6)
        self.assertAlmostEqual(built.lat.deg, -30.244600455, places=6)
        self.assertAlmostEqual(built.height.to_value('m'), 2683.57596, places=6)

    def test_to_earth_location_raises_for_space_based_site(self):
        """A satellite Observatory (no fixed position on Earth) must raise an actionable
        ValueError naming the obscode, not a bare TypeError from None * u.deg."""
        hst = Observatory(
            obscode='250',
            name='Hubble Space Telescope',
            short_name='HST',
            lon=None,
            lat=None,
            altitude=None,
            observations_type=Observatory.SATELLITE_OBSTYPE,
        )

        with self.assertRaisesRegex(ValueError, '250'):
            hst.to_earth_location()

    def test_to_earth_location_raises_when_altitude_missing(self):
        """A row with coordinates present but altitude null (e.g. a Django admin edit --
        altitude is null=True) must also raise ValueError, not TypeError."""
        observatory = Observatory(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244600455,
            lon=-70.749420000,
            altitude=None,
        )

        with self.assertRaises(ValueError):
            observatory.to_earth_location()

    def test_ObservatoryXYZ_X05(self):
        expected_XYZ = [+0.2851834, -0.8166132, -0.5009568]

        # Use slightly different values than above to match `EarthLocation.of_site('Rubin')`
        rubin, created = Observatory.objects.get_or_create(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244633333333333,
            lon=-70.74941666666666,
            altitude=2662.75,
        )

        xyz = rubin.ObservatoryXYZ()
        self.assertAlmostEqual(expected_XYZ[0], xyz[0], self.precision)
        self.assertAlmostEqual(expected_XYZ[1], xyz[1], self.precision)
        self.assertAlmostEqual(expected_XYZ[2], xyz[2], self.precision)
