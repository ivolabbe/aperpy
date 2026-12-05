"""psf_cog must center its apertures on the PSF peak.

make_psfs builds 101 x 101 stamps centered on pixel (nx//2, ny//2). photutils places pixel centers
at integer coordinates, so the old aperture position, shape/2 = (50.5, 50.5), sat half a pixel
off the peak in x and y. That lowers the encircled energy in small apertures and raises the
point-source correction 1/EE that combine_catalogs_kronlike uses as the total-flux floor
(min_corr) and for use_circle sources.

Run under pytest, or print the table for any PSF stamp:

    python tests/test_psf_cog.py                          # synthetic Gaussian PSF
    python tests/test_psf_cog.py path/to/psf.fits F444W   # a real PSF
"""
import logging
import sys
import types
from pathlib import Path

import numpy as np
from astropy.table import Table
from photutils.aperture import CircularAperture, aperture_photometry
from scipy.special import erf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import webb_tools  # noqa: E402

log = logging.getLogger(__name__)

PIXEL_SCALE = 0.04                                   # arcsec per pixel
DIAMETERS = np.array([0.20, 0.32, 0.48, 0.70, 1.00, 1.40])   # arcsec


def config_stub() -> types.ModuleType:
    """Minimal stand-in for config.py with the encircled-energy tables shipped in config/."""
    cfg = types.ModuleType("config")
    cfg.SW_FILTERS = ["F070W", "F090W", "F115W", "F150W", "F200W"]
    cfg.LW_FILTERS = ["F277W", "F356W", "F410M", "F444W"]
    cfg.PATH_SW_ENERGY = str(REPO / "config" / "Encircled_Energy_SW_ETCv2.txt")
    cfg.PATH_LW_ENERGY = str(REPO / "config" / "Encircled_Energy_LW_ETCv2.txt")
    cfg.PATH_NIRISS_ENERGY = str(REPO / "config" / "NIRISS_EEdata.txt")
    cfg.PIXEL_SCALE = PIXEL_SCALE
    cfg.USE_NIRISS = False
    return cfg


def gaussian_psf(n: int = 101, fwhm_pix: float = 4.0) -> np.ndarray:
    """Pixel-integrated circular Gaussian centered on pixel (n//2, n//2), normalized to unit sum."""
    s = fwhm_pix / (2 * np.sqrt(2 * np.log(2)))
    edges = np.arange(n + 1) - 0.5 - n // 2
    p1 = np.diff(0.5 * (1 + erf(edges / (np.sqrt(2) * s))))
    psf = np.outer(p1, p1)
    return psf / psf.sum()


def psf_cog_at(psf: np.ndarray, pos: tuple[float, float], filt: str, nearrad: np.ndarray) -> np.ndarray:
    """psf_cog with its apertures forced to `pos`; pos = shape/2 reproduces the code before this fix."""
    measure = webb_tools.measure_cog
    webb_tools.measure_cog = lambda image, _pos: measure(image, pos)
    try:
        return webb_tools.psf_cog(psf, filt, nearrad=nearrad, pixel_scale=PIXEL_SCALE)
    finally:
        webb_tools.measure_cog = measure


def cog_table(psf: np.ndarray, filt: str) -> Table:
    """Point-source corrections 1/EE(<D/2) at the old (shape/2) and new (peak) aperture centers."""
    ny, nx = psf.shape
    r = DIAMETERS / 2
    ee_old = psf_cog_at(psf, (nx / 2.0, ny / 2.0), filt, r)
    ee_new = webb_tools.psf_cog(psf, filt, nearrad=r, pixel_scale=PIXEL_SCALE)
    tab = Table({"diam_arcsec": DIAMETERS, "ee_old": ee_old, "ee_new": ee_new,
                 "corr_old": 1 / ee_old, "corr_new": 1 / ee_new, "old_over_new": ee_new / ee_old})
    for col in tab.colnames[1:]:
        tab[col].format = ".4f"
    tab["diam_arcsec"].format = ".2f"
    return tab


def test_raw_cog_is_centered_on_peak() -> None:
    """Without the ETC renormalization, psf_cog equals aperture sums centered on the peak pixel."""
    psf = gaussian_psf()
    c = psf.shape[0] // 2
    r_pix = DIAMETERS / 2 / PIXEL_SCALE
    direct = [aperture_photometry(psf, CircularAperture((c, c), r))["aperture_sum"][0] for r in r_pix]
    cog = webb_tools.psf_cog(psf, "F444W", nearrad=DIAMETERS / 2, fix_extrapolation=False,
                             pixel_scale=PIXEL_SCALE)
    np.testing.assert_allclose(cog, direct, rtol=2e-4)


def test_point_source_corrections(monkeypatch) -> None:
    """The fixed psf_cog gives smaller point-source corrections; the change is largest in D020."""
    monkeypatch.setitem(sys.modules, "config", config_stub())
    psf = gaussian_psf()
    tab = cog_table(psf, "F444W")
    log.info("\n%s", tab)
    # the new curve is the peak-centered curve
    c = psf.shape[0] // 2
    peak = psf_cog_at(psf, (c, c), "F444W", DIAMETERS / 2)
    np.testing.assert_allclose(tab["ee_new"], peak, rtol=1e-12)
    # off-center apertures miss about 6% of the D020 light for a 0.16" FWHM PSF, < 1% from D048 on
    assert 1.04 < tab["old_over_new"][0] < 1.07
    assert np.all(np.abs(tab["old_over_new"][2:] - 1) < 0.01)
    # both curves share the ETC normalization at 1 arcsec
    assert abs(tab["old_over_new"][4] - 1) < 2e-3


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    sys.modules["config"] = config_stub()
    if len(sys.argv) > 2:
        from astropy.io import fits
        image, band = fits.getdata(sys.argv[1]).astype(float), sys.argv[2].upper()
        log.info("%s, %s", sys.argv[1], band)
    else:
        image, band = gaussian_psf(), "F444W"
        log.info("Gaussian PSF, FWHM 0.16 arcsec, normalized with the F444W ETC table")
    log.info("%s", cog_table(image, band))
