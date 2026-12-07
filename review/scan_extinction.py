import pathlib

root = pathlib.Path('.')
keys = [b'airmass', b'extinct', b'atmos', b'secz', b'Kasten', b'zenith',
        b'transparen', b'optical depth', b'kappa', b'k_B', b'k_V',
        '消光'.encode(), '大气'.encode(), '天顶'.encode(), '台址'.encode(),
        '海拔'.encode(), '气团'.encode(), '透明度'.encode()]
skip = {'.fits', '.png', '.jpg', '.jpeg', '.pyc'}
for p in sorted(root.rglob('*')):
    if not p.is_file() or p.suffix.lower() in skip:
        continue
    b = p.read_bytes()
    hits = [k.decode('utf-8', 'ignore') for k in keys if k in b]
    if hits:
        print(p, '->', hits)

print('---- FITS header keywords of interest ----')
from astropy.io import fits
for f in ['dsh/stacked_B.fits', 'dsh/stacked_V.fits', 'dsh/stacked_B_satmask.fits',
          'wcs_B.fits', 'wcs_V.fits', 'ping/MasterFlat_B.fits', 'ping/MasterFlat_V.fits']:
    h = fits.getheader(f)
    print('==', f, 'nkeys', len(h))
    for k in h.cards:
        s = str(k).lower()
        if any(t in s for t in ['air', 'mass', 'extinc', 'atmos', 'site', 'geo', 'lat', 'lon',
                                'alt', 'tele', 'obs', 'zen', 'press', 'temp', 'hum', 'instr']):
            print('   ', k)
