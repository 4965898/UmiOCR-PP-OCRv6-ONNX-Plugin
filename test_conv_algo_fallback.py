#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""cuDNN 卷积算法搜索（HEURISTIC）及其失败退回 —— mock 单元测试。

不依赖 paddleocr / onnxruntime：用假的 paddleocr 模块和假的引擎配置驱动 init_ocr 与 run_ocr。

覆盖：
  C1 默认使用 HEURISTIC，并写入 CUDA 的 engine_config；显存上限为总显存的 75%
  C2 预热时出现 cuDNN 错误 -> 自动改用 DEFAULT 重建引擎，重建后预热成功
  C3 识别时出现 cuDNN 错误 -> 退回 DEFAULT、重建引擎并重试当前页，识别成功
  C4 已经是 DEFAULT 时不再切换，返回原有的 cuDNN 错误提示
  C5 非 cuDNN 错误不触发切换
  C6 非 CUDA 后端（DirectML）不触发切换
  C7 预热因其他原因失败时不切换
"""
import gc
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "umi_plugin_v6"))
import ppocr_v6_server as S  # noqa: E402

import numpy as np  # noqa: E402

CUDNN_MSG = ("[ONNXRuntimeError] : 1 : FAIL : The GPU receiving incoming input doesn't match "
             "the GPU used by the model: CUDNN_BACKEND_API_FAILED cuDNN error")
CONSTRUCTIONS = []          # 每次创建假 OCR 引擎时记录当时生效的卷积算法搜索方式
FAIL_PREDICTS = [0]         # 仍需抛出 cuDNN 错误的预测次数


def page(texts=("A", "B")):
    polys = [[[10, 10], [90, 10], [90, 40], [10, 40]], [[10, 60], [90, 60], [90, 90], [10, 90]]][:len(texts)]
    return {"rec_texts": list(texts), "rec_scores": [0.9] * len(texts), "rec_polys": None,
            "dt_polys": np.asarray(polys, dtype=np.float32)}


class FakePaddleOCR:
    """假的 PaddleOCR：记录创建时的算法搜索方式；FAIL_PREDICTS 大于 0 时抛 cuDNN 错误。"""

    def __init__(self, **kwargs):
        opts = kwargs["engine_config"]["provider_options"][0]
        CONSTRUCTIONS.append(opts["cudnn_conv_algo_search"])
        self.mode = opts["cudnn_conv_algo_search"]

    def predict(self, data):
        if FAIL_PREDICTS[0] > 0:
            FAIL_PREDICTS[0] -= 1
            raise RuntimeError(CUDNN_MSG)
        return [dict(page())]


class FakeTextRecognition(FakePaddleOCR):
    pass


def fake_select_engine(*_args, **_kwargs):
    S._gpu_backend = "cuda"
    return "onnxruntime", S._cuda_engine_config()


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


def reset(algo="HEURISTIC", backend="cuda"):
    S._cudnn_conv_algo_search = algo
    S._gpu_backend = backend
    S._engine = "onnxruntime"
    S._ocr = None
    S._recognizer = None
    S._table_pipe = None
    S._layout_model = None
    S._page_count = 0
    CONSTRUCTIONS.clear()
    FAIL_PREDICTS[0] = 0


_orig = {k: getattr(S, k) for k in ("_select_engine", "_get_gpu_total_memory_gb", "_rebuild_ocr",
                                    "_verify_gpu_session")}
_fake_module = types.ModuleType("paddleocr")
_fake_module.PaddleOCR = FakePaddleOCR
_fake_module.TextRecognition = FakeTextRecognition
sys.modules["paddleocr"] = _fake_module
rebuilds = [0]
try:
    # C1
    S._get_gpu_total_memory_gb = lambda: 8.0
    S._cudnn_conv_algo_search = S._CUDNN_CONV_ALGO_SEARCH
    cfg = S._cuda_engine_config()
    opts = cfg["provider_options"][0]
    check("C1 默认使用 HEURISTIC，并写入 CUDA engine_config",
          S._CUDNN_CONV_ALGO_SEARCH == "HEURISTIC" and opts["cudnn_conv_algo_search"] == "HEURISTIC"
          and opts["cudnn_conv_use_max_workspace"] == "1"
          and cfg["providers"][0] == "CUDAExecutionProvider")
    check("C1 显存上限为总显存的 75%（8GB -> 6.00 GiB）",
          opts["gpu_mem_limit"] == int(8.0 * 0.75 * 1024 ** 3))

    # C2：预热阶段抛 cuDNN 错误 -> 用 DEFAULT 重建，重建后的预热成功
    S._select_engine = fake_select_engine
    S._verify_gpu_session = lambda *_a, **_k: None
    reset()
    FAIL_PREDICTS[0] = 1                      # 第一次（HEURISTIC）预热失败
    S.init_ocr(ARGS)
    check("C2 预热出现 cuDNN 错误时改用 DEFAULT 重建引擎，重建后预热成功",
          CONSTRUCTIONS == ["HEURISTIC", "DEFAULT"] and S._cudnn_conv_algo_search == "DEFAULT"
          and S._ocr is not None and S._ocr.mode == "DEFAULT")

    # C3：识别阶段抛 cuDNN 错误 -> 退回 DEFAULT、重建并重试
    def fake_rebuild():
        rebuilds[0] += 1
        S._ocr = FakePaddleOCR(engine_config=S._cuda_engine_config())
        return True

    S._rebuild_ocr = fake_rebuild
    reset()
    S._ocr = FakePaddleOCR(engine_config=S._cuda_engine_config())
    FAIL_PREDICTS[0] = 1
    res = S.run_ocr({"image_path": "x.png"})
    check("C3 识别出现 cuDNN 错误时退回 DEFAULT、重建引擎并重试成功",
          res.get("code") == 100 and [i["text"] for i in res["data"]] == ["A", "B"]
          and S._cudnn_conv_algo_search == "DEFAULT" and rebuilds[0] == 1)

    # C4：已经是 DEFAULT，再出错不切换，返回原有提示
    reset(algo="DEFAULT")
    S._ocr = FakePaddleOCR(engine_config=S._cuda_engine_config())
    FAIL_PREDICTS[0] = 5
    res = S.run_ocr({"image_path": "x.png"})
    check("C4 已是 DEFAULT 时不再切换，返回 cuDNN 错误提示",
          res.get("code") == 902 and "cuDNN" in res.get("data", "") and rebuilds[0] == 1
          and S._cudnn_conv_algo_search == "DEFAULT")

    # C5：非 cuDNN 错误不触发切换
    reset()

    class OtherError(FakePaddleOCR):
        def predict(self, data):
            raise RuntimeError("something unrelated")

    S._ocr = OtherError(engine_config=S._cuda_engine_config())
    res = S.run_ocr({"image_path": "x.png"})
    check("C5 非 cuDNN 错误不触发切换", res.get("code") == 902 and rebuilds[0] == 1
          and S._cudnn_conv_algo_search == "HEURISTIC")

    # C6：DirectML 后端没有 cuDNN，不触发切换
    reset(backend="directml")
    S._ocr = FakePaddleOCR(engine_config=S._cuda_engine_config())
    FAIL_PREDICTS[0] = 5
    res = S.run_ocr({"image_path": "x.png"})
    check("C6 非 CUDA 后端不触发切换", res.get("code") == 902 and rebuilds[0] == 1
          and S._cudnn_conv_algo_search == "HEURISTIC")

    # C7：预热因其他原因失败时不切换
    reset()

    class BoomWarmup(FakePaddleOCR):
        def predict(self, data):
            raise RuntimeError("warmup boom")

    _fake_module.PaddleOCR = BoomWarmup
    S.init_ocr(ARGS)
    check("C7 预热因其他原因失败时不切换算法", CONSTRUCTIONS == ["HEURISTIC"]
          and S._cudnn_conv_algo_search == "HEURISTIC")
finally:
    _fake_module.PaddleOCR = FakePaddleOCR
    for k, v in _orig.items():
        setattr(S, k, v)
    del sys.modules["paddleocr"]
    S._cudnn_conv_algo_search = S._CUDNN_CONV_ALGO_SEARCH
    S._gpu_backend = None
    S._ocr = None
    gc.unfreeze()   # init_ocr 会 gc.freeze()，测试进程里解冻以免影响后续

print("\n=== %d/%d passed ===" % (passed, passed + failed))
sys.exit(1 if failed else 0)
