#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""引擎重建失败恢复 + NumPy/OpenCV 内存不足重试 —— mock 状态机测试。

不依赖真实 paddleocr / onnxruntime：mock 掉输入读取、引擎预测和重建副作用，
只驱动 run_ocr 的恢复决策。覆盖懒恢复、失败冷却、周期重建失败、主机内存不足
自动重建重试、显存与系统内存不足的提示区分，以及重建失败日志的诊断前缀。
"""
import contextlib
import io
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "umi_plugin_v6"))
import ppocr_v6_server as S  # noqa: E402

import numpy as np  # noqa: E402

_clock = {"t": 1000.0}
S.time = types.SimpleNamespace(monotonic=lambda: _clock["t"])
S._cleanup_gpu_memory = lambda: None
S._destroy_table_pipeline = lambda *_a, **_k: None
S._destroy_layout_model = lambda *_a, **_k: None
S._load_input = lambda _cmd: ("fake.png", "fake.png", (1.0, 1.0))

_ORIG_REBUILD = S._rebuild_ocr
_ORIG_INIT = S.init_ocr

NUMPY_OOM = "Unable to allocate 125. MiB for an array with shape (8, 219, 18710) and data type float32"
OPENCV_OOM = ("OpenCV(4.10.0) ... alloc.cpp:73: error: (-4:Insufficient memory) "
              "Failed to allocate 20889600 bytes in function 'cv::OutOfMemoryError'")


def page():
    poly = np.asarray([[[1, 1], [9, 1], [9, 9], [1, 9]]], dtype=np.float32)
    return {"rec_texts": ["A"], "rec_scores": [0.9], "rec_polys": None, "dt_polys": poly}


class FakeOcr:
    def __init__(self, fail_times=0, error=""):
        self.fail_times = fail_times
        self.error = error

    def predict(self, _data):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise MemoryError(self.error)
        return [page()]


def reset_state():
    _clock["t"] = 1000.0
    S._ocr = FakeOcr()
    S._recognizer = None
    S._det = True
    S._page_count = 0
    S._gpu_backend = None
    S._init_args = object()
    S._last_rebuild_error = None
    S._engine_recovery_retry_after = 0.0
    S._table_pipe = None
    S._layout_model = None
    S._table_mode = False
    S._table_format = "off"
    S._layout_mode = False
    S._drop_score = 0.5
    S._max_det_side = 0


def install_rebuild(fail=False, rebuilt_fail_times=0, rebuilt_error=""):
    """替换 _rebuild_ocr。rebuilt_fail_times > 0 时，重建出来的引擎仍会失败这么多次。"""
    calls = []
    state = {"fail": fail}

    def fake_rebuild():
        calls.append(1)
        if state["fail"]:
            S._last_rebuild_error = "reload boom"
            S._engine_recovery_retry_after = S.time.monotonic() + 5.0
            return False
        S._ocr = FakeOcr(fail_times=rebuilt_fail_times, error=rebuilt_error)
        S._recognizer = None
        S._page_count = 0
        S._last_rebuild_error = None
        S._engine_recovery_retry_after = 0.0
        return True

    S._rebuild_ocr = fake_rebuild
    return calls, state


def run():
    return S.run_ocr({"image_path": "fake.png"})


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


# M1：引擎为空时懒恢复成功，当前页继续识别。
reset_state()
S._ocr = None
calls, _state = install_rebuild()
res = run()
check("M1 引擎为空时自动恢复并继续当前页", res.get("code") == 100 and len(calls) == 1)

# M2：恢复失败返回真实错误；冷却期内不反复重建，冷却后再次恢复。
reset_state()
S._ocr = None
calls, state = install_rebuild(fail=True)
res1 = run()
res2 = run()
cooldown_ok = res1.get("code") == 902 and "reload boom" in res1.get("data", "") \
    and res2.get("code") == 902 and len(calls) == 1
_clock["t"] += 6.0
state["fail"] = False
res3 = run()
check("M2 恢复失败返回真实原因、冷却后自动重试",
      cooldown_ok and res3.get("code") == 100 and len(calls) == 2)

# M3-M4：NumPy / OpenCV 内存不足首次出现时，重建引擎并重试当前页。
for name, msg in (("M3 NumPy 内存不足自动重建重试", NUMPY_OOM),
                  ("M4 OpenCV 内存不足自动重建重试", OPENCV_OOM)):
    reset_state()
    calls, _state = install_rebuild()
    S._ocr = FakeOcr(fail_times=1, error=msg)
    res = run()
    check(name, res.get("code") == 100 and len(calls) == 1)

# M5：内存不足且重建失败时，返回可操作的设置建议和重建原因。
reset_state()
calls, _state = install_rebuild(fail=True)
S._ocr = FakeOcr(fail_times=1, error=NUMPY_OOM)
res = run()
check("M5 内存不足且重建失败时返回详细建议",
      res.get("code") == 902 and "系统内存不足" in res.get("data", "")
      and "reload boom" in res.get("data", "") and len(calls) == 1)

# M6：周期重建失败时不再继续调用 None.predict，返回周期重建错误。
reset_state()
calls, _state = install_rebuild(fail=True)
S._page_count = S._REBUILD_PAGE_THRESHOLD - 1
res = run()
check("M6 周期重建失败直接返回真实错误",
      res.get("code") == 902 and "周期重建失败" in res.get("data", "")
      and "reload boom" in res.get("data", "") and len(calls) == 1)

# M7：无关异常不触发内存恢复重建。
reset_state()
calls, _state = install_rebuild()
S._ocr = FakeOcr(fail_times=1, error="something unrelated")
res = run()
check("M7 无关异常不触发重建", res.get("code") == 902 and len(calls) == 0)

# M9-M11：提示按错误来源选择；重建成功但重试仍失败时如实说明，不显示“引擎重建失败”。
GPU_OOM = "[ONNXRuntimeError] : 1 : FAIL : CUDNN_STATUS_ALLOC_FAILED : out of memory"
reset_state()
calls, _state = install_rebuild()
S._ocr = FakeOcr(fail_times=1, error=GPU_OOM)
res = run()
check("M9 显存不足同样自动重建重试", res.get("code") == 100 and len(calls) == 1)

reset_state()
calls, _state = install_rebuild(rebuilt_fail_times=1, rebuilt_error=GPU_OOM)
S._ocr = FakeOcr(fail_times=1, error=GPU_OOM)
res = run()
check("M10 显存不足重试仍失败时提示显存而不是系统内存",
      res.get("code") == 902 and "GPU 显存不足" in res.get("data", "")
      and "系统内存不足" not in res.get("data", "") and "仍然失败" in res.get("data", "")
      and len(calls) == 1)

reset_state()
calls, _state = install_rebuild(rebuilt_fail_times=1, rebuilt_error=OPENCV_OOM)
S._ocr = FakeOcr(fail_times=1, error=OPENCV_OOM)
res = run()
check("M11 系统内存不足重试仍失败时如实说明",
      res.get("code") == 902 and "系统内存不足" in res.get("data", "")
      and "仍然失败" in res.get("data", "") and "引擎重建失败" not in res.get("data", "")
      and len(calls) == 1)

# M8：真实 _rebuild_ocr 失败路径记录带插件前缀的日志和最近错误。
reset_state()
S._ocr = FakeOcr()
S._init_args = object()


def fail_init(_args):
    raise RuntimeError("reload boom")


S.init_ocr = fail_init
buf = io.StringIO()
with contextlib.redirect_stderr(buf):
    ok = _ORIG_REBUILD()
check("M8 重建失败写入可镜像日志并保存原因",
      not ok and S._ocr is None and S._last_rebuild_error == "reload boom"
      and "[ppocr_v6] ORT session rebuild failed" in buf.getvalue())
S.init_ocr = _ORIG_INIT
S._rebuild_ocr = _ORIG_REBUILD

print("\n=== %d/%d passed ===" % (passed, passed + failed))
sys.exit(1 if failed else 0)
