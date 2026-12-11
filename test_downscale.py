#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""大页面先缩小再做识别（--max_det_side）—— mock 单元测试。

不依赖 paddleocr / onnxruntime / opencv：需要 cv2 的两处用假模块代替。

覆盖：
  D1 缩小比例的判定（超过上限才缩小，上限为 0 表示不缩小）
  D2 _prepare_image 的缩小尺寸与坐标换算比例
  D3 坐标换算函数（点列表、[x1,y1,x2,y2]；未缩小时原样返回）
  D4 run_ocr 输出的文本块 / 表格块坐标换算回原图
  D5 run_layout 输出的区域坐标与页面尺寸换算回原图
  D6 run_table 输出的单元格坐标换算回原图
  D7 _load_input：读不到尺寸的路径原样交给 paddlex；base64 输入按上限缩小
"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "umi_plugin_v6"))
import ppocr_v6_server as S  # noqa: E402

import numpy as np  # noqa: E402

S._cleanup_gpu_memory = lambda: None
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


def fake_cv2():
    cv2 = types.ModuleType("cv2")
    cv2.INTER_AREA = 3
    cv2.IMREAD_COLOR = 1
    cv2.imread = lambda path, flags: None
    cv2.imdecode = lambda buf, flags: np.zeros((3508, 2480, 3), np.uint8)
    cv2.resize = lambda img, size, interpolation=None: np.zeros((size[1], size[0], 3), img.dtype)
    return cv2


# ---- D1 ----
S._max_det_side = 2400
f = S._downscale_factor(3508, 2480)
check("D1 长边超过上限时按上限 / 长边缩小", abs(f - 2400 / 3508.0) < 1e-9)
check("D1 长边不超过上限（含恰好相等）时不缩小", S._downscale_factor(1754, 1240) == 1.0
      and S._downscale_factor(2400, 100) == 1.0 and S._downscale_factor(100, 2400) == 1.0)
S._max_det_side = 0
check("D1 上限为 0 表示不缩小", S._downscale_factor(3508, 2480) == 1.0)

# ---- D2 / D7（需要 cv2 的路径用假模块）----
S._max_det_side = 2400
_orig_cv2 = sys.modules.get("cv2")
sys.modules["cv2"] = fake_cv2()
try:
    small, scale = S._prepare_image(np.zeros((3508, 2480, 3), np.uint8))
    check("D2 缩小后长边等于上限，换算比例乘回原图尺寸",
          max(small.shape[:2]) == 2400 and abs(small.shape[1] * scale[0] - 2480) < 1e-6
          and abs(small.shape[0] * scale[1] - 3508) < 1e-6)
    same, scale2 = S._prepare_image(np.zeros((1754, 1240, 3), np.uint8))
    check("D2 不超过上限的图片不缩小", same.shape == (1754, 1240, 3) and scale2 == S._NO_SCALE)

    data, desc, scale3 = S._load_input({"image_base64": "AAAA"})
    check("D7 base64 输入的大页面被缩小，并返回换算比例",
          data.shape[0] == 2400 and desc == "image_base64" and scale3 != S._NO_SCALE)
finally:
    if _orig_cv2 is None:
        del sys.modules["cv2"]
    else:
        sys.modules["cv2"] = _orig_cv2
data, desc, scale4 = S._load_input({"image_path": "does-not-exist.png"})
check("D7 读不到尺寸的路径原样交给 paddlex", data == "does-not-exist.png" and scale4 == S._NO_SCALE)

# ---- D3 ----
check("D3 点列表按比例换算并取整；未缩小时原样返回",
      S._scale_points([[10, 20], [30, 40]], (1.5, 2.0)) == [[15, 40], [45, 80]]
      and S._scale_points([[10, 20]], S._NO_SCALE) == [[10, 20]]
      and S._scale_points(None, (2.0, 2.0)) is None)
check("D3 [x1,y1,x2,y2] 按比例换算；结构不符时原样返回",
      S._scale_xyxy([1, 2, 3, 4], (2.0, 3.0)) == [2, 6, 6, 12]
      and S._scale_xyxy([1, 2, 3], (2.0, 2.0)) == [1, 2, 3]
      and S._scale_xyxy([], (2.0, 2.0)) == [])


# ---- D4 ----
class FakeOcr:
    def __init__(self):
        polys = [[[10, 10], [90, 10], [90, 40], [10, 40]], [[10, 60], [90, 60], [90, 90], [10, 90]]]
        self.page = {"rec_texts": ["A", "B"], "rec_scores": [0.9, 0.9], "rec_polys": None,
                     "dt_polys": np.asarray(polys, dtype=np.float32)}

    def predict(self, data):
        return [dict(self.page)]


_orig_load = S._load_input
try:
    S._ocr = FakeOcr()
    S._recognizer = None
    S._det = True
    S._table_pipe = None
    S._table_mode = False
    S._layout_mode = False
    S._layout_model = None
    S._page_count = 0
    S._load_input = lambda cmd: (object(), "x.png", (2.0, 2.0))
    res = S.run_ocr({"image_path": "x.png"})
    boxes = [i["box"] for i in res["data"]]
    check("D4 run_ocr 把缩小后图像上的文本框换算回原图", res.get("code") == 100
          and boxes[0] == [[20, 20], [180, 20], [180, 80], [20, 80]]
          and boxes[1] == [[20, 120], [180, 120], [180, 180], [20, 180]])
    S._page_count = 0
    S._load_input = lambda cmd: (object(), "x.png", S._NO_SCALE)
    res = S.run_ocr({"image_path": "x.png"})
    check("D4 未缩放时坐标保持不变", [i["box"][0] for i in res["data"]] == [[10, 10], [10, 60]])

    # ---- D5 ----
    class FakeImg:
        shape = (600, 800, 3)

    class FakePage(dict):
        def __init__(self, res):
            super().__init__(input_img=FakeImg())
            self._res = res

        @property
        def json(self):
            return {"res": self._res}

    class FakeModel:
        def __init__(self, pages):
            self.pages = pages

        def predict(self, data):
            return iter(self.pages)

    box = {"cls_id": 22, "label": "text", "score": 0.95, "coordinate": [1, 2, 3, 4],
           "quad": [[1, 2], [3, 2], [3, 4], [1, 4]], "order": 1}
    S._load_input = lambda cmd: (object(), "x.png", (2.0, 3.0))
    _orig_layout = S._get_layout_model
    S._get_layout_model = lambda: FakeModel([FakePage({"boxes": [box], "warp_params": None})])
    res = S.run_layout({"image_path": "x.png"})
    reg = res["data"]["regions"][0]
    check("D5 run_layout 把区域坐标与页面尺寸换算回原图",
          reg["box"] == [2, 6, 6, 12] and reg["polygon"] == [[2, 6], [6, 6], [6, 12], [2, 12]]
          and res["data"]["width"] == 1600 and res["data"]["height"] == 1800)

    # ---- D6 ----
    tpage = FakePage({"layout_det_res": {"boxes": []},
                      "table_res_list": [{"pred_html": "<table><tr><td>a</td></tr></table>",
                                          "cell_box_list": [[1, 2, 3, 4]], "table_ocr_pred": {}}]})
    S._table_mode = True
    _orig_table = S._get_table_pipeline
    S._get_table_pipeline = lambda: FakeModel([tpage])
    res = S.run_table({"image_path": "x.png"})
    cells = res["data"]["tables"][0]["cells"]
    check("D6 run_table 把单元格坐标换算回原图", res.get("code") == 100 and cells[0]["box"] == [2, 6, 6, 12])
finally:
    S._load_input = _orig_load
    S._get_layout_model = _orig_layout
    S._get_table_pipeline = _orig_table
    S._max_det_side = 2400
    S._table_mode = False
    S._table_pipe = None
    S._ocr = None

print("\n=== %d/%d passed ===" % (passed, passed + failed))
sys.exit(1 if failed else 0)
