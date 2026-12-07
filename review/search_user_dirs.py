"""在用户目录里搜含消光/airmass 关键词的文本文件（grep 替代，处理多编码）。"""
import os
import pathlib

_home = pathlib.Path.home()
roots = [_home / d for d in ("Downloads", "Desktop", "Documents")]
exts = {'.py', '.m', '.ipynb', '.md', '.txt', '.csv', '.tex', '.json', '.yaml', '.yml',
        '.cfg', '.ini', '.r', '.jl', '.c', '.cpp', '.h', '.html', '.htm'}
keys = ['airmass', 'extinction', '消光', '大气质量', 'kasten', 'zenith', 'secz']
skip_dirs = {'node_modules', '.git', '__pycache__', 'site-packages', 'AppData',
             'Application Data', '.dsh', '.cache', 'venv', '.venv'}

found = []
for root in roots:
    if not root.exists():
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        if pathlib.Path(dirpath).parts.count(os.sep) > 12:
            dirnames[:] = []
        for fn in filenames:
            p = pathlib.Path(dirpath) / fn
            if p.suffix.lower() not in exts:
                continue
            try:
                if p.stat().st_size > 8_000_000:
                    continue
                raw = p.read_bytes()
            except Exception:
                continue
            text = None
            for enc in ('utf-8', 'gbk', 'latin-1'):
                try:
                    text = raw.decode(enc)
                    break
                except Exception:
                    continue
            if text is None:
                continue
            low = text.lower()
            hit = [k for k in keys if k.lower() in low]
            if hit:
                found.append((str(p), hit))

print(f"命中 {len(found)} 个文件")
for p, h in sorted(found):
    print(f"  {p}  -> {h}")
