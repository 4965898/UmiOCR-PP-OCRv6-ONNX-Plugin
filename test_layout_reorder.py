#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PP-DocLayoutV4 版面分析 —— mock 单元测试。

不依赖真实 paddleocr / onnxruntime：测试纯函数 _reorder_by_layout / _collect_layout_results，
并用假模型驱动 run_ocr / run_layout 的生命周期与降级逻辑。

覆盖：
  R1~R7 阅读顺序重排：有名次区域、无名次区域（表格等）与区域外文本块的插入位置、
        区域重叠时的归属、同一名次保持原序、输出不残留内部字段、退化框、空区域列表
  L1~L7 开关行为：开启后重排并标注 layout 字段、分析失败时退回原顺序、空闲销毁、
        引擎重建连带销毁、paddlex 版本过旧时的提示与降级、run_layout 结果结构
"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "umi_plugin_v6"))
import ppocr_v6_server as S  # noqa: E402

import numpy as np  # noqa: E402

# ---- 可控时钟 + mock 重依赖 ----
_clock = {"t": 1000.0}
S.time = types.SimpleNamespace(monotonic=lambda: _clock["t"])
S._cleanup_gpu_memory = lambda: None
S.init_ocr = lambda args: None


def region(label, box, order=None):
    return {"label": label, "label_zh": S._LAYOUT_LABELS_ZH[label], "class_id": 0,
            "score": 0.9, "box": list(box), "polygon": None, "order": order}


def block(text, x1, y1, x2, y2, **extra):
    b = {"box": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "text": text, "score": 0.9}
    b.update(extra)
    return b


def texts_of(items):
    return [i["text"] for i in items]


# 版面：顶部文档标题；左右两栏正文；下方一个表格；底部一段正文
REGIONS = [
    region("doc_title", [100, 40, 500, 90], 1),
    region("text", [80, 120, 300, 400], 2),
    region("text", [620, 120, 840, 400], 3),
    region("table", [80, 450, 840, 600]),           # 表格不参与阅读顺序 -> order=None
    region("text", [80, 650, 840, 800], 4),
]


def row_major_blocks():
    """OCR 按几何行序给出的文本块：左右两栏逐行交错，最后是表格块和底部正文。"""
    return [
        block("L1", 90, 130, 290, 160), block("R1", 630, 130, 830, 160),
        block("L2", 90, 200, 290, 230), block("R2", 630, 200, 830, 230),
        block("<table>", 90, 470, 830, 580, is_table=True),
        block("BOTTOM", 90, 670, 830, 700),
    ]


class FakeModel:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0

    def predict(self, data):
        self.calls += 1
        return iter(self.pages)


class FakeImg:
    shape = (600, 800, 3)


class FakePage(dict):
    """模拟 paddlex 结果页：dict 风格 + json 属性（res 中不含 input_img）。"""

    def __init__(self, res):
        super().__init__(input_img=FakeImg())
        self._res = res

    @property
    def json(self):
        return {"res": self._res}


class FakeOcr:
    def __init__(self, texts):
        polys = []
        for i, _ in enumerate(texts):
            x, y = 10 + 100 * i, 20
            polys.append([[x, y], [x + 80, y], [x + 80, y + 30], [x, y + 30]])
        self.page = {"rec_texts": texts, "rec_scores": [0.9] * len(texts),
                    "rec_polys": None, "dt_polys": np.asarray(polys, dtype=np.float32)}

    def predict(self, path):
        return [dict(self.page)]


def reset_state():
    _clock["t"] = 1000.0
    S._ocr = FakeOcr(["A", "B"])
    S._recognizer = None
    S._det = True
    S._table_pipe = None
    S._table_mode = False
    S._layout_model = None
    S._layout_last_used = _clock["t"]
    S._layout_mode = False
    S._page_count = 0
    S._gpu_backend = None
    S._init_args = object()


passed = 0
failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print("  PASS  " + name)
    else:
        failed += 1
        print("  FAIL  " + name)


# ===== R1~R7：_reorder_by_layout =====
items = S._reorder_by_layout(row_major_blocks(), REGIONS)
check("R1 按阅读顺序重排：左栏读完再读右栏，标题/表格/底部正文各归其位",
      texts_of(items) == ["L1", "L2", "R1", "R2", "<table>", "BOTTOM"])
check("R1 文本块标注所属版面类别", items[0].get("layout") == "text"
      and items[4].get("layout") == "table" and items[5].get("layout") == "text")

check("R2 无名次区域（表格）按位置插入到第 2 个有名次区域之后",
      texts_of(S._reorder_by_layout(row_major_blocks(), REGIONS))[4] == "<table>")

outside = [block("X", 400, 440, 500, 470)] + row_major_blocks()
check("R3 区域外的文本块按位置插入（不直接排到末尾）",
      texts_of(S._reorder_by_layout(outside, REGIONS))[4] == "X")

overlap = [region("image", [0, 0, 1000, 1000])] + REGIONS
hit = S._reorder_by_layout([block("L1", 90, 130, 290, 160)], overlap)
check("R4 区域重叠时优先归入有名次的区域", hit[0].get("layout") == "text")

same_rank = S._reorder_by_layout([block("b", 90, 130, 290, 160), block("a", 320, 130, 500, 160)],
                                 [region("text", [80, 120, 840, 400], 1)])
check("R5 同一名次保持原有顺序，且输出不残留 _rank 字段",
      texts_of(same_rank) == ["b", "a"] and not any("_rank" in i for i in same_rank))

degenerate = S._reorder_by_layout(
    [block("bad", 0, 0, 0, 0), {"box": [[0, 0]], "text": "worse", "score": 0.9},
     {"box": None, "text": "none", "score": 0.9}] + row_major_blocks(), REGIONS)
check("R6 结构非法的框不崩溃并排在末尾（四点重合的框仍按位置参与排序）",
      texts_of(degenerate)[:-2] == ["bad", "L1", "L2", "R1", "R2", "<table>", "BOTTOM"]
      and texts_of(degenerate)[-2:] == ["worse", "none"])

check("R7 无版面区域时退回按上到下的顺序",
      texts_of(S._reorder_by_layout(row_major_blocks(), []))
      == ["L1", "R1", "L2", "R2", "<table>", "BOTTOM"])

# ===== L1~L7：开关行为与生命周期 =====
PAGE = FakePage({
    "boxes": [
        {"cls_id": 21, "label": "table", "score": 0.96, "coordinate": [1.4, 2.6, 3.5, 4.4],
         "quad": [[1, 2], [3, 2], [3, 4], [1, 4]], "order": None},
        {"cls_id": 22, "label": "text", "score": 0.97, "coordinate": [10.2, 20.3, 30.4, 40.5],
         "quad": [[10, 20], [30, 20], [30, 40], [10, 40]], "order": 2},
        {"cls_id": 6, "label": "doc_title", "score": 0.75, "coordinate": [5.0, 6.0, 7.0, 8.0],
         "quad": None, "order": 1},
    ],
    "warp_params": [0.1, 0.99, 0.2, 0.0, 0.0],
})
_orig_get = S._get_layout_model
_orig_ver = S._paddlex_version
_orig_regions = S._run_layout_regions
try:
    # L1：开启开关后整页 OCR 一次 + 版面分析一次，输出按阅读顺序。
    # 假模型的版面：左半页区域名次 2、右半页区域名次 1（与几何行序相反），
    # OCR 文本块 A/B 落在左半页、C/D 落在右半页，因此应输出 C D A B。
    layout_page = FakePage({"boxes": [
        {"cls_id": 22, "label": "text", "score": 0.95, "coordinate": [0, 0, 200, 100],
         "quad": None, "order": 2},
        {"cls_id": 22, "label": "text", "score": 0.95, "coordinate": [205, 0, 400, 100],
         "quad": None, "order": 1},
    ], "warp_params": None})
    reset_state()
    S._ocr = FakeOcr(["A", "B", "C", "D"])
    model = FakeModel([layout_page])

    def fake_get_model():  # 模拟懒加载：首次创建并写入全局变量，之后复用
        if S._layout_model is None:
            S._layout_model = model
        return S._layout_model

    S._get_layout_model = fake_get_model
    S._layout_mode = True
    res = S.run_ocr({"image_path": "x.png"})
    check("L1 开启版面阅读顺序后按区域名次重排并标注 layout",
          res.get("code") == 100 and texts_of(res["data"]) == ["C", "D", "A", "B"]
          and all(i.get("layout") == "text" for i in res["data"]))
    res2 = S.run_ocr({"image_path": "x.png"})
    check("L1 每页只做一次版面分析，且复用已加载的模型",
          model.calls == 2 and res2.get("code") == 100 and S._layout_model is model)

    # L2：版面分析失败 -> 保持原有输出顺序
    reset_state()
    S._ocr = FakeOcr(["A", "B"])
    S._layout_mode = True
    S._run_layout_regions = lambda data: None
    res = S.run_ocr({"image_path": "x.png"})
    check("L2 版面分析失败时退回普通识别顺序", res.get("code") == 100
          and texts_of(res["data"]) == ["A", "B"] and "layout" not in res["data"][0])

    # L3：空闲超过 60 秒销毁版面模型；未超过则保留
    reset_state()
    S._layout_model = FakeModel([])
    _clock["t"] = 1050.0
    S.run_ocr({"image_path": "x.png"})
    kept = S._layout_model is not None
    _clock["t"] = 1061.0
    S.run_ocr({"image_path": "x.png"})
    check("L3 版面模型空闲 60 秒后销毁（50 秒时保留）", kept and S._layout_model is None)

    # L4：引擎重建连带销毁版面模型
    reset_state()
    S._layout_model = FakeModel([])
    S._rebuild_ocr()
    check("L4 引擎重建顺带销毁版面模型", S._layout_model is None)

    # L5：paddlex 版本过旧 -> run_layout 给出升级提示；开关模式下静默降级
    S._get_layout_model = _orig_get       # 换回带版本检查的真实加载函数
    S._run_layout_regions = _orig_regions
    S._paddlex_version = lambda: (3, 7)
    res = S.run_layout({"image_path": "x.png"})
    reset_state()
    S._ocr = FakeOcr(["A", "B"])
    S._layout_mode = True
    res2 = S.run_ocr({"image_path": "x.png"})
    check("L5 paddlex 过旧：run_layout 返回 902 并提示升级，开关模式退回普通顺序",
          res.get("code") == 902 and "3.8.0" in res.get("data", "")
          and res2.get("code") == 100 and texts_of(res2["data"]) == ["A", "B"])

    # L6：run_layout 的结果结构
    S._paddlex_version = lambda: (3, 8)
    reset_state()
    S._get_layout_model = lambda: FakeModel([PAGE])
    res = S.run_layout({"image_path": "x.png"})
    data = res.get("data") or {}
    regs = data.get("regions") or []
    check("L6 run_layout 返回阅读顺序 1..N，无名次区域排在末尾",
          res.get("code") == 100 and [r["label"] for r in regs] == ["doc_title", "text", "table"]
          and [r["order"] for r in regs] == [1, 2, None])
    check("L6 区域字段完整：label_zh / class_id / score / box / polygon",
          regs and regs[0]["label_zh"] == "文档标题" and regs[0]["class_id"] == 6
          and regs[0]["box"] == [5, 6, 7, 8] and regs[0]["polygon"] is None
          and regs[1]["polygon"] == [[10.0, 20.0], [30.0, 20.0], [30.0, 40.0], [10.0, 40.0]])
    check("L6 页面尺寸与形变参数", data.get("width") == 800 and data.get("height") == 600
          and data.get("deformation") == [0.1, 0.99, 0.2, 0.0, 0.0])
    check("L6 结果不含图像数据，可直接序列化为 JSON",
          "input_img" not in data and "res" not in data)

    # L7：无区域 / 无输入
    S._get_layout_model = lambda: FakeModel([FakePage({"boxes": []})])
    empty = S.run_layout({"image_path": "x.png"})
    none = S.run_layout({"foo": 1})
    check("L7 未检出区域返回 101，无输入返回 403",
          empty.get("code") == 101 and none.get("code") == 403)
finally:
    S._get_layout_model = _orig_get
    S._paddlex_version = _orig_ver
    S._run_layout_regions = _orig_regions
    reset_state()

print("\n=== %d/%d passed ===" % (passed, passed + failed))
sys.exit(1 if failed else 0)
