import pathlib
import re

p = pathlib.Path('sa92_extinction_guide.md')
t = p.read_text(encoding='utf-8')

# 1) 交叉引用先改（改之前旧编号还在）
t = t.replace('逐行位置见第 9 节', '逐行位置见第 7 节')
t = t.replace('关键词搜索记录见第 7 节', '关键词搜索记录见第 8 节')
t = t.replace('隐式部分要按第 9 节反解', '隐式部分要按第 7 节反解')

# 2) 把"第 9 节"整块移到"第 7 节"之前
m7 = t.index('\n---\n\n## 7. 搜索记录')
m9 = t.index('\n---\n\n## 9. 一次/二次消光')
body, mid, sec9 = t[:m7], t[m7:m9], t[m9:]
t = body + sec9 + mid

# 3) 重新编号
t = t.replace('## 9. 一次/二次消光', '## 7. 一次/二次消光')
t = re.sub(r'### 9\.(\d)', r'### 7.\1', t)
t = t.replace('## 7. 搜索记录', '## 8. 搜索记录')
t = t.replace('## 8. 参考', '## 9. 参考')

p.write_text(t, encoding='utf-8')

heads = [ln for ln in t.split('\n') if ln.startswith('## ') or ln.startswith('### ')]
print('\n'.join(heads))
