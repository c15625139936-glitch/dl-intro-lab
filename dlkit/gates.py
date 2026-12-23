# -*- coding: utf-8 -*-
"""dlkit.gates —— 每节一个"闸门"。全部 PASS 才是 0 退出，否则 CI 红。

为什么不用 assert：assert 只给一行 traceback，看不出"差了多少"。
这里每条 gate 都打印实测值与阈值，红了也知道红在哪、差多少。
"""
import sys


class Gates:
    def __init__(self, title):
        self.title = title
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append((name, bool(ok), detail))
        print(f"   gate {name:<34} {'PASS' if ok else 'FAIL'}   {detail}")
        return ok

    def ge(self, name, value, threshold, fmt="{:.4f}", **kw):
        return self.add(name, value >= threshold, f"{fmt.format(value)} ≥ {fmt.format(threshold)}", **kw)

    def le(self, name, value, threshold, fmt="{:.4f}", **kw):
        return self.add(name, value <= threshold, f"{fmt.format(value)} ≤ {fmt.format(threshold)}", **kw)

    def finish(self):
        n = len(self.items)
        ok = sum(1 for _, o, _ in self.items if o)
        print("=" * 70)
        print(f"{self.title}：{ok}/{n} PASS")
        if ok != n:
            print("  红的分支：")
            for name, o, d in self.items:
                if not o:
                    print(f"    - {name}  ({d})")
        return 0 if ok == n else 1

    def exit(self):
        sys.exit(self.finish())
