#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""配置映射静态一致性检查。

不依赖 Umi-OCR 运行时，也不 import 插件模块，只用 ast 解析源码，因此可以在没有
paddleocr / onnxruntime 的环境（如 CI）里运行。

背景：ecc8c12 把界面键名改成 w1_/w2_ 前缀时，漏改 paddleocr_umi.py 里 ExeConfigs
的元组方向，导致设置界面的表格开关完全不生效、server 端 table_mode 恒为 False
（8d6fffd 修复）。这类“改名后漏改引用”的问题靠人工核对很容易漏，这里固定为 4 项检查：

  1. ExeConfigs 的每一项 (server参数名, 界面键名)：参数名必须是 ppocr_v6_server.py
     的命令行参数，界面键名必须是设置界面里定义的选项。
  2. paddleocr_umi.py 里按字符串常量取值的界面键（data["x"] / data.get("x") /
     "x" in data）必须是已定义的选项。
  3. i18n.csv：每行恰好 4 列且都不为空。列数不对会让后面的语言列整体错位
     （曾有一条英文翻译因未转义的逗号被拆成两列，繁体界面显示成半句英文）。
  4. 两个界面源码里每个 tr("...") 的原文都必须是 i18n.csv 的键。Umi-OCR 按原文
     精确匹配，差一个引号就会回退成中文。

退出码：0 全部通过，1 有失败。
"""
import ast
import csv
import os
import sys

_PLUGIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "umi_plugin_v6")
_LANGS = ("en_US", "zh_TW", "ja_JP")


def _parse(fn):
    with open(os.path.join(_PLUGIN_DIR, fn), encoding="utf-8") as f:
        return ast.parse(f.read(), filename=fn)


def _assigned(tree, name):
    """取模块级 `name = <字面量>` 的值节点。"""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node.value
    raise AssertionError("未找到模块级赋值 %s" % name)


def _dict_keys(tree, name):
    """取模块级字典字面量的字符串键。"""
    value = _assigned(tree, name)
    assert isinstance(value, ast.Dict), "%s 不是字典字面量" % name
    return [k.value for k in value.keys if isinstance(k, ast.Constant)]


def _exe_configs(tree):
    """取 ExeConfigs：[(server参数名, 界面键名), ...]。"""
    value = _assigned(tree, "ExeConfigs")
    assert isinstance(value, ast.List), "ExeConfigs 不是列表字面量"
    pairs = []
    for item in value.elts:
        assert isinstance(item, ast.Tuple) and len(item.elts) == 2, "ExeConfigs 的项必须是二元组"
        a, b = item.elts
        assert isinstance(a, ast.Constant) and isinstance(b, ast.Constant), \
            "ExeConfigs 的项必须是字符串常量"
        pairs.append((a.value, b.value))
    return pairs


def _server_args(tree):
    """取 ppocr_v6_server.py 里所有 --参数名。"""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                        and arg.value.startswith("--"):
                    names.add(arg.value[2:])
    return names


# paddleocr_umi.py 中承载界面配置的字典参数名
_CONFIG_DICTS = ("data", "argd", "globalArgd")


def _option_keys_read(tree):
    """paddleocr_umi.py 里从界面配置字典以字符串常量下标、.get 取值、成员判断的键。

    只看 _CONFIG_DICTS 中的字典，避免把 res["code"]、item["box"] 这类普通字典
    的取值误判为界面键。
    """

    def is_config(node):
        return isinstance(node, ast.Name) and node.id in _CONFIG_DICTS

    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and is_config(node.value) \
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            keys.add(node.slice.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "get" and is_config(node.func.value) and node.args \
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            keys.add(node.args[0].value)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 \
                and isinstance(node.ops[0], ast.In) and node.comparators \
                and is_config(node.comparators[0]) \
                and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            keys.add(node.left.value)
    return keys


def _tr_nodes(tree):
    """源码里每个 tr("...") 调用节点（带行号，用于报错定位）。"""
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "tr" and node.args
            and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)]


passed = 0
failed = 0


def check(name, problems):
    global passed, failed
    if problems:
        failed += 1
        print("  FAIL  " + name)
        for p in problems:
            print("        - " + p)
    else:
        passed += 1
        print("  PASS  " + name)


config = _parse("paddleocr_config.py")
umi = _parse("paddleocr_umi.py")
server = _parse("ppocr_v6_server.py")

option_keys = set(_dict_keys(config, "globalOptions")) | set(_dict_keys(config, "localOptions"))
server_args = _server_args(server)
exe_configs = _exe_configs(umi)

# 1. ExeConfigs：(server参数名, 界面键名) 两端都要存在
check("ExeConfigs 的参数名都是 server 命令行参数",
      ["%r 不是 ppocr_v6_server.py 的参数" % a for a, _ in exe_configs if a not in server_args])
check("ExeConfigs 的界面键名都是设置界面的选项",
      ["%r 不在 paddleocr_config.py 的选项里" % b for _, b in exe_configs if b not in option_keys])

# 2. paddleocr_umi.py 里按字符串取值的界面键
check("paddleocr_umi.py 读取的界面键都已定义",
      ["%r 不在 paddleocr_config.py 的选项里" % k
       for k in sorted(_option_keys_read(umi) - option_keys)])

# 3. i18n.csv 列结构
i18n_path = os.path.join(_PLUGIN_DIR, "i18n.csv")
with open(i18n_path, encoding="utf-8-sig", newline="") as f:
    i18n_rows = list(csv.reader(f))
header = i18n_rows[0]
problems = []
if header[1:] != list(_LANGS):
    problems.append("表头应为 key,%s，实际为 %s" % (",".join(_LANGS), ",".join(header)))
for idx, row in enumerate(i18n_rows[1:], start=2):
    if len(row) != len(header):
        problems.append("第 %d 行有 %d 列（应为 %d）：%r" % (idx, len(row), len(header), row[0][:30]))
    elif not all(cell.strip() for cell in row):
        problems.append("第 %d 行有空单元格：%r" % (idx, row[0][:30]))
check("i18n.csv 每行 %d 列且无空单元格" % len(header), problems)

# 4. tr() 原文必须出现在 i18n.csv
i18n_keys = {row[0] for row in i18n_rows[1:]}
for fn, tree in (("paddleocr_config.py", config), ("paddleocr_umi.py", umi)):
    nodes = sorted(_tr_nodes(tree), key=lambda n: n.lineno)
    problems = ["第 %d 行的原文未翻译：%r" % (node.lineno, node.args[0].value[:40])
                for node in nodes if node.args[0].value not in i18n_keys]
    check("%s 的每个 tr() 原文都在 i18n.csv 中（共 %d 条）" % (fn, len(nodes)), problems)


print("\n=== %d/%d passed ===" % (passed, passed + failed))
sys.exit(1 if failed else 0)
