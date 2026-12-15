"""Detection method 'onecat' (src/onecat_detection.py): what source_extract.py reads in place of its own SEP call."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
import onecat_detection  # noqa: E402


def write_products(stem, n=3):
    segmap = np.zeros((20, 30), np.int32)
    for i in range(n):
        segmap[2 + 5 * i: 4 + 5 * i, 3:6] = i + 1
    fits.PrimaryHDU(np.zeros((20, 30), np.float32), fits.Header({'DETTHR': 4.25})).writeto(f'{stem}.fits')
    fits.PrimaryHDU(segmap.astype('>i4')).writeto(f'{stem}_segmap.fits')
    Table({'x': np.arange(n, dtype=float), 'y': np.arange(n, dtype=float), 'flag': np.zeros(n, int)}).write(
        f'{stem}_objects.fits')
    Table({c: np.arange(n) for c in onecat_detection.COLUMNS}).write(f'{stem}_cat.fits')
    return segmap


def test_read_and_columns(tmp_path):
    stem = str(tmp_path / 'ALL_onecat')
    segmap = write_products(stem)
    objects, seg, kernel, thresh = onecat_detection.read(stem + '.fits', fits.getheader(stem + '.fits'))
    assert len(objects) == 3 and kernel is None and thresh == 4.25
    assert np.array_equal(seg, segmap) and seg.dtype.byteorder in ('=', '<', '|')
    catalog = Table({'ID': [1, 2, 3]})
    onecat_detection.add_columns(catalog, stem + '.fits')
    assert set(onecat_detection.COLUMNS) <= set(catalog.colnames)
    with pytest.raises(ValueError):
        onecat_detection.add_columns(Table({'ID': [1, 2]}), stem + '.fits')
    assert onecat_detection.base(stem + '.fits.gz') == stem


def test_build_keeps_existing_products(tmp_path, capsys):
    stem = str(tmp_path / 'ALL_onecat')
    write_products(stem)
    onecat_detection.build('unused', 'ALL', str(tmp_path), overwrite=False, is_compressed=False)
    assert 'already exists' in capsys.readouterr().out


def test_other_methods_do_not_import_onecat():
    """aperpy works without onecat: the module imports it only inside build."""
    code = f"import sys; sys.path.insert(0, {str(SRC)!r}); import onecat_detection; print('onecat' in sys.modules)"
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == 'False'
