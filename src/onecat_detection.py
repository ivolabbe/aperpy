"""Detection method 'onecat' (DETECTION_GROUPS[...]['method'] = 'onecat'): onecat detects, aperpy measures. onecat:
https://github.com/ivolabbe/onecat (pip install git+https://github.com/ivolabbe/onecat.git@v0.1.1).

onecat builds its detection image G from the native bands with per-band matched filters (Lang & Hogg 2026, AJ 171,
231), each band's noise and background measured and equalized per exposure overlap region, sets the threshold on G
from the negated data at p_astro 0.8, and runs SEP once on G with this config's DETECTION_PARAMS deblending (minarea,
deblend_nthresh, deblend_cont, clean); its threshold replaces DETECTION_PARAMS['thresh']. It writes, in
DIR_CATALOGS/<DET_NICKNAME>_onecat/:

    <DET_NICKNAME>_onecat.fits[.gz]   G (header DETTHR: the threshold on G), with _meta.json
    _segmap.fits, _objects.fits        the segmentation map (SEP's segments, grown ring by ring while each ring of G is
                                       significant: the neighbor masks) and SEP's object table of the detection
                                       segments (the Kron ellipses)
    _cat.fits                          one row per segment: det_peak, det_snr, det_template, det_flag, use_det

build_detection.py calls `build`; source_extract.py calls `read` in place of its own sep.extract and `add_columns`;
combine_catalogs_kronlike.py keeps COLUMNS. onecat is imported only here and only for this method: the other
detection methods neither need nor change anything in this module.
"""
import os

from astropy.io import fits
from astropy.table import Table

COLUMNS = ('det_peak', 'det_snr', 'det_template', 'det_flag', 'use_det')
PRODUCTS = ('_segmap.fits', '_objects.fits', '_cat.fits')


def base(path_detsci):
    """<...>/<DET_NICKNAME>_onecat of G's path (.fits or .fits.gz)."""
    return path_detsci[:-len('.fits.gz')] if path_detsci.endswith('.gz') else path_detsci[:-len('.fits')]


def build(path_config, det_nickname, outpath, overwrite, is_compressed):
    """onecat's detection products of a detection group (onecat.adapters.aperpy.build), unless they exist and
    overwrite is False: a rebuilt G has a new modification time, so source_extract.py would detect and measure again."""
    stem = os.path.join(outpath, f'{det_nickname}_onecat')
    files = [stem + ('.fits.gz' if is_compressed else '.fits')] + [stem + ext for ext in PRODUCTS]
    if not overwrite and all(os.path.exists(path) for path in files):
        print('onecat detection image already exists, I will not remake.\n'
              'Check OVERWRITE param in config if this is not the desired effect.')
        return
    from onecat.adapters.aperpy import build as onecat_build
    onecat_build(path_config, det_nickname)


def read(path_detsci, dethead):
    """(objects, segmap, filter kernel, threshold) of onecat's detection, for source_extract.py: SEP's object table
    and segmentation map as onecat wrote them, no filter kernel (G is already smoothed) and onecat's threshold on G
    (header DETTHR), which any later SEP call on G (FLAG_CLEANED) then uses too."""
    stem = base(path_detsci)
    objects = Table.read(stem + '_objects.fits')
    segmap = fits.getdata(stem + '_segmap.fits')
    return objects, segmap.astype(segmap.dtype.newbyteorder('=')), None, float(dethead['DETTHR'])


def add_columns(catalog, path_detsci):
    """onecat's detection columns (COLUMNS) into the detection catalog: one row per segment, in the same order."""
    det = Table.read(base(path_detsci) + '_cat.fits')
    if len(det) != len(catalog):
        raise ValueError(f'onecat catalog has {len(det)} rows, the detection catalog {len(catalog)}')
    for coln in COLUMNS:
        catalog[coln] = det[coln]
