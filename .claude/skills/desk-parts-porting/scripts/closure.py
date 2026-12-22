"""ある関数を持ち出す時、本当に要る関数だけを数える（ファイルごとでなく、関数ごと）。

    python closure.py <部品のフォルダ（anime/）> twopics.compare changeread.read [--json 一覧.json]

実行せずに、書いてある名前だけを読む（ast）。getattr や文字列での呼び出しは見えないので、書き写した後に必ず試験で確かめる。
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path


class Module:
    def __init__(self, path: Path):
        self.path, self.tree = path, ast.parse(path.read_text(encoding="utf-8"))
        self.top, self.names = {}, {}                       # 一番上の名前 -> 節、取り込んだ名前 -> (部品, 名前か None)
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.top[node.name] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for t in ast.walk(node):
                    if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                        self.top.setdefault(t.id, node)
        self.names = self.imports(self.tree.body)

    @staticmethod
    def imports(body) -> dict:
        out = {}
        for node in body:
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for a in node.names:
                    out[a.asname or a.name] = (node.module, a.name) if node.module else (a.name, None)
        return out


def closure(home: Path, wants: list[str]) -> tuple[dict, set]:
    mods, need, lost, todo = {}, {}, set(), [tuple(w.split(".", 1)) for w in wants]
    while todo:
        mod, name = todo.pop()
        if (mod, name) in need:
            continue
        path = home / f"{mod}.py"
        if mod not in mods:
            if not path.is_file():
                lost.add(f"{mod}.{name}")
                continue
            mods[mod] = Module(path)
        m = mods[mod]
        if name not in m.top:
            if name in m.names:                              # ほかの部品から取り込んだ物を、そのまま渡している
                other, what = m.names[name]
                if what:
                    todo.append((other, what))
                continue
            lost.add(f"{mod}.{name}")
            continue
        node = m.top[name]
        need[mod, name] = (node.lineno, node.end_lineno)
        names = {**m.names, **Module.imports([n for n in ast.walk(node) if isinstance(n, ast.ImportFrom)])}
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in names and names[n.value.id][1] is None:
                todo.append((names[n.value.id][0], n.attr))
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                if n.id in names and names[n.id][1]:
                    todo.append(names[n.id])
                elif n.id in m.top and n.id != name:
                    todo.append((mod, n.id))
    return need, lost


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("home", type=Path)
    p.add_argument("wants", nargs="+", help="部品.関数")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    need, lost = closure(a.home, a.wants)
    by: dict = {}
    for (mod, name), (s, e) in sorted(need.items()):
        by.setdefault(mod, {})[name] = [s, e]
    lines = {m: len({i for s, e in v.values() for i in range(s, e + 1)}) for m, v in by.items()}
    whole = sum(len((a.home / f"{m}.py").read_text(encoding="utf-8").splitlines()) for m in by)
    for m, v in by.items():
        print(f"{m:<14}{lines[m]:>6} 行　{'・'.join(n for n in v if not n.isupper())}")
    print(f"計 {sum(lines.values()):,} 行（{len(by)} 部品。ファイルごと持ち出すと {whole:,} 行）")
    if lost:
        print("見つからない：" + "・".join(sorted(lost)))
    if a.json:
        a.json.write_text(json.dumps(by, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if lost else 0


if __name__ == "__main__":
    raise SystemExit(main())
