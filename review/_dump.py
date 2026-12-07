import pathlib
lines = pathlib.Path('sa92_extinction_guide.md').read_text(encoding='utf-8').split('\n')
for i, ln in enumerate(lines[:10], 1):
    print(i, repr(ln))
