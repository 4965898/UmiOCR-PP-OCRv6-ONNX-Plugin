#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DirectML 显卡选择 —— mock 单元测试。

不依赖 paddleocr / onnxruntime / DirectML：用假的 paddleocr 模块和假的 onnxruntime
模块驱动 _select_engine 与 init_ocr。

覆盖：
  D1 DirectML 的 engine_config 默认不指定 device_id（由 ONNX Runtime 自动选显卡）
  D2 只有 DirectML 可用时选用 DirectML 后端，并使用自动选显卡的配置
  D3 自动选显卡创建引擎失败 -> 退回 0 号显卡再创建一次，成功
  D4 退回之后（含周期重建）直接使用 0 号显卡，不再先尝试自动选择
  D5 0 号显卡也创建失败时，抛出错误
  D6 非 DirectML 后端创建引擎失败时原样抛出，不重试
  D7 日志列出显卡：格式、自动选择与固定 0 号的措辞、枚举不到显卡
  D8 本机显卡枚举函数的返回形式（只在 Windows 上实际调用 DXGI）
"""
import contextlib
import gc
import io
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "umi_plugin_v6"))
import ppocr_v6_server as S  # noqa: E402

PROVIDERS = ["DmlExecutionProvider", "CPUExecutionProvider"]
CONSTRUCTIONS = []      # 每次创建假引擎时记录当时 DirectML 的 provider_options
FAIL_AUTO = [0]         # “自动选显卡”的配置还要失败几次
DXCORE_MSG = ("[ONNXRuntimeError] : 1 : FAIL : Failed to load dxcore.dll. "
              "Expected on older Windows version that do not support dxcore.")
FAKE_ADAPTERS = [("Intel(R) Iris(R) Xe Graphics", 128 * 1024 ** 2),
                 ("AMD Radeon RX 6800M", 8 * 1024 ** 3)]


class FakePaddleOCR:
    """假的 PaddleOCR：记录创建时的显卡参数；自动选显卡的配置按 FAIL_AUTO 次数失败。"""

    def __init__(self, **kwargs):
        opts = dict(kwargs["engine_config"]["provider_options"][0])
        CONSTRUCTIONS.append(opts)
        self.device_id = opts.get("device_id")
        if "device_id" not in opts and FAIL_AUTO[0] > 0:
            FAIL_AUTO[0] -= 1
            raise RuntimeError(DXCORE_MSG)

    def predict(self, data):
        return [{"rec_texts": ["A"], "rec_scores": [0.9], "rec_polys": None, "dt_polys": None}]


class FakeTextRecognition(FakePaddleOCR):
    pass


class AlwaysFail(FakePaddleOCR):
    """无论用哪块显卡都创建失败的引擎。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        raise RuntimeError("session creation failed")


ARGS = types.SimpleNamespace(
    config_path="models/config_small.txt", det=True, cls=False, rec_batch_num=6, limit_side_len=960,
    use_gpu=True, cpu_threads=None, shrink_poly_ratio=0.0, drop_score=0.5, table_mode=False,
    table_format="html", layout_mode=False)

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


def reset(providers=None, fail_auto=0):
    PROVIDERS[:] = providers or ["DmlExecutionProvider", "CPUExecutionProvider"]
    S._gpu_backend = None
    S._engine = None
    S._ocr = None
    S._recognizer = None
    S._dml_pin_adapter_zero = False
    CONSTRUCTIONS.clear()
    FAIL_AUTO[0] = fail_auto


def run_init():
    """执行 init_ocr，返回它写到 stderr 的内容。"""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        S.init_ocr(ARGS)
    return err.getvalue()


_orig_list = S._list_dxgi_adapters
_orig_gpu_memory = S._get_gpu_total_memory_gb
_fake_ort = types.ModuleType("onnxruntime")
_fake_ort.get_available_providers = lambda: list(PROVIDERS)
_fake_module = types.ModuleType("paddleocr")
_fake_module.PaddleOCR = FakePaddleOCR
_fake_module.TextRecognition = FakeTextRecognition
sys.modules["onnxruntime"] = _fake_ort
sys.modules["paddleocr"] = _fake_module
try:
    # D1
    cfg = S._directml_engine_config()
    check("D1 DirectML 默认不指定 device_id（由 ONNX Runtime 自动选显卡）",
          cfg["providers"] == ["DmlExecutionProvider", "CPUExecutionProvider"]
          and cfg["provider_options"] == [{}, {}] and cfg["device_type"] == "cpu"
          and cfg["enable_mem_pattern"] is False and cfg["graph_optimization_level"] == 99)
    cfg = S._directml_engine_config(pin_adapter_zero=True)
    check("D1 退回时固定使用 0 号显卡", cfg["provider_options"] == [{"device_id": 0}, {}])

    # D2
    reset()
    engine, cfg = S._select_engine(True)
    check("D2 只有 DirectML 可用时选用 DirectML 后端，并使用自动选显卡的配置",
          engine == "onnxruntime" and S._gpu_backend == "directml"
          and cfg["providers"][0] == "DmlExecutionProvider"
          and "device_id" not in cfg["provider_options"][0])

    # D3：自动选显卡创建失败 -> 退回 0 号再创建一次
    reset(fail_auto=1)
    S._list_dxgi_adapters = lambda: list(FAKE_ADAPTERS)
    err = run_init()
    check("D3 自动选显卡创建引擎失败时退回 0 号显卡，第二次创建成功",
          CONSTRUCTIONS == [{}, {"device_id": 0}] and S._ocr is not None
          and S._ocr.device_id == 0 and S._dml_pin_adapter_zero is True
          and "Falling back to device 0" in err and DXCORE_MSG in err)
    check("D3 日志写明使用 0 号显卡，并列出本机显卡",
          "DirectML adapter: device 0 (the primary display adapter)." in err
          and "[0] Intel(R) Iris(R) Xe Graphics (128 MB dedicated)" in err
          and "[1] AMD Radeon RX 6800M (8192 MB dedicated)" in err)

    # D4：退回之后再次初始化（周期重建）直接用 0 号，不再先尝试自动选择
    FAIL_AUTO[0] = 5
    run_init()
    check("D4 退回之后重建引擎直接使用 0 号显卡，不再尝试自动选择",
          len(CONSTRUCTIONS) == 3 and CONSTRUCTIONS[-1] == {"device_id": 0}
          and S._ocr is not None and S._ocr.device_id == 0)

    # D5：0 号显卡也创建失败 -> 抛出错误
    reset()
    _fake_module.PaddleOCR = AlwaysFail
    try:
        run_init()
        raised = ""
    except RuntimeError as e:
        raised = str(e)
    check("D5 0 号显卡也创建失败时抛出错误",
          raised == "session creation failed" and CONSTRUCTIONS == [{}, {"device_id": 0}])
    _fake_module.PaddleOCR = FakePaddleOCR

    # D6：非 DirectML 后端创建失败时不重试
    reset(providers=["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"])
    S._get_gpu_total_memory_gb = lambda: 8.0
    _fake_module.PaddleOCR = AlwaysFail
    try:
        run_init()
        raised = ""
    except RuntimeError as e:
        raised = str(e)
    check("D6 CUDA 后端创建引擎失败时原样抛出，不重试",
          raised == "session creation failed" and S._gpu_backend == "cuda"
          and len(CONSTRUCTIONS) == 1 and S._dml_pin_adapter_zero is False)
    _fake_module.PaddleOCR = FakePaddleOCR

    # D7：日志文字
    text = S._describe_dxgi_adapters(FAKE_ADAPTERS)
    check("D7 显卡列表按编号列出名称和专用显存",
          text == "[0] Intel(R) Iris(R) Xe Graphics (128 MB dedicated); "
                  "[1] AMD Radeon RX 6800M (8192 MB dedicated)")
    text = S._describe_dxgi_adapters([("A", 0), ("A", 0), ("B", 1024 ** 2)])
    check("D7 名称和显存都相同的相邻显卡合并编号",
          text == "[0-1] A (no dedicated memory); [2] B (1 MB dedicated)")
    check("D7 枚举不到显卡时列表为空字符串", S._describe_dxgi_adapters([]) == "")
    S._list_dxgi_adapters = lambda: list(FAKE_ADAPTERS)
    for pinned, mode in ((False, "automatic (ONNX Runtime picks the highest-performance GPU)"),
                         (True, "device 0 (the primary display adapter)")):
        S._dml_pin_adapter_zero = pinned
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            S._log_dml_adapters()
        check("D7 日志标明显卡选择方式：%s" % mode,
              err.getvalue() == "[ppocr_v6] DirectML adapter: " + mode + "."
              " Adapters by DXGI index: [0] Intel(R) Iris(R) Xe Graphics (128 MB dedicated); "
              "[1] AMD Radeon RX 6800M (8192 MB dedicated)\n")
    S._list_dxgi_adapters = lambda: []
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        S._log_dml_adapters()
    check("D7 枚举不到显卡时日志只写选择方式",
          err.getvalue() == "[ppocr_v6] DirectML adapter: device 0 (the primary display adapter).\n")

    # D8：真实的枚举函数
    S._list_dxgi_adapters = _orig_list
    real = S._list_dxgi_adapters()
    if os.name == "nt":
        check("D8 Windows 上枚举本机显卡，每项为（名称，专用显存字节数）",
              isinstance(real, list) and all(isinstance(a, tuple) and len(a) == 2
                                             and isinstance(a[0], str) and isinstance(a[1], int)
                                             for a in real))
        print("       本机显卡：%s" % S._describe_dxgi_adapters(real))
    else:
        check("D8 非 Windows 系统不枚举显卡，返回空列表", real == [])
finally:
    S._list_dxgi_adapters = _orig_list
    S._get_gpu_total_memory_gb = _orig_gpu_memory
    del sys.modules["onnxruntime"]
    del sys.modules["paddleocr"]
    reset()
    S._use_gpu = False
    gc.unfreeze()   # init_ocr 会 gc.freeze()，测试进程里解冻以免影响后续

print("\n=== %d/%d passed ===" % (passed, passed + failed))
sys.exit(1 if failed else 0)
