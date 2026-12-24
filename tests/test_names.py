"""同じ部品の中で、同じ名前を二度決めない。後から足した数が、前からある数を黙って上書きし、切れ端をまとめる働きが丸ごと止まった事があるため。"""
import ast
from collections import Counter
from pathlib import Path

import zreso


def test_no_name_twice():
    for path in Path(zreso.__file__).parent.glob("*.py"):
        names = Counter()
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names[node.name] += 1
            elif isinstance(node, ast.Assign):
                names.update(n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name))
            elif isinstance(node, ast.ImportFrom):
                names.update(a.asname or a.name for a in node.names)
        twice = [k for k, n in names.items() if n > 1]
        assert not twice, f"{path.name}：{twice}"
