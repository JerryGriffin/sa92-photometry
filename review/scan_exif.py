"""穷举扫描所有 JPG 的元数据：EXIF(含 GPS/IFD)、XMP、JPEG COM/APP 段、以及可读字符串。"""
import pathlib
from PIL import Image, ExifTags

root = pathlib.Path('.')
jpgs = sorted([p for p in root.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg'}])
print(f"共 {len(jpgs)} 个 JPG\n")

for p in jpgs:
    print('=' * 70)
    print(p)
    with Image.open(p) as im:
        print('  size', im.size, 'mode', im.mode, 'format', im.format)
        ex = im.getexif()
        if not ex:
            print('  EXIF: <空>')
        else:
            for tag, val in ex.items():
                name = ExifTags.TAGS.get(tag, tag)
                sval = str(val)
                if len(sval) > 120:
                    sval = sval[:120] + '...'
                print(f'  EXIF {tag:>6} {name:<28} = {sval}')
            for ifd_name in ('Exif', 'GPSInfo', 'Interop'):
                ifd = ex.get_ifd(getattr(Image.ExifTags.IFD, ifd_name, -1)) if hasattr(Image, 'ExifTags') else None
                try:
                    ifd = ex.get_ifd({'Exif': 0x8769, 'GPSInfo': 0x8825, 'Interop': 0xA005}[ifd_name])
                except Exception:
                    ifd = None
                if ifd:
                    print(f'  -- IFD {ifd_name}:')
                    for t, v in ifd.items():
                        nm = (ExifTags.GPSTAGS if ifd_name == 'GPSInfo' else ExifTags.TAGS).get(t, t)
                        print(f'     {t:>6} {str(nm):<26} = {v}')
        info = im.info
        for k in ('exif', 'icc_profile', 'xmp', 'comment', 'photoshop', 'adobe', 'dpi'):
            if k in info:
                v = info[k]
                print(f'  info[{k}] = {str(v)[:160]}')

    raw = p.read_bytes()
    for marker, label in ((b'<?xpacket', 'XMP'), (b'<x:xmpmeta', 'XMP'), (b'Photoshop 3.0', 'APP13'),
                          (b'GPS', 'GPS-string'), (b'AirMass', 'AirMass'), (b'airmass', 'airmass'),
                          (b'ExposureTime', 'ExposureTime'), (b'DateTimeOriginal', 'DateTimeOriginal')):
        if marker in raw:
            idx = raw.find(marker)
            print(f'  [raw] 含 {label} @ {idx}: {raw[max(0,idx-20):idx+120]!r}')
