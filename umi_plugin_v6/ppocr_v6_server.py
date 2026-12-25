"""PP-OCRv6 Python 管道服务端 - 兼容 PaddleOCR-json 协议
用法：python ppocr_v6_server.py --config_path=models/config_simplified_medium.txt

基于 PaddleOCR 3.7.0 API，自动兼容 onnxruntime（优先）与 paddle（回退）两种引擎。
"""
import sys
import os
import json
import argparse
import base64
import gc
import time

# 强制 stdin/stdout 使用 UTF-8 编码，避免 Windows 下中文乱码
sys.stdout.reconfigure(encoding="utf-8")
sys.stdin.reconfigure(encoding="utf-8")

# 关键修复：移除可能包含本地 paddleocr.py 的路径，避免遮蔽系统 paddleocr 包
_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p) != _script_dir and p != '' and p != '.']

# 让 paddleocr 自动下载的模型存放到插件目录（便携），而非用户主目录 ~/.paddlex
# 必须在 import paddleocr/paddlex 之前设置
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(_script_dir, "models"))

_ocr = None  # PaddleOCR 实例（det=True）
_recognizer = None  # TextRecognition 实例（det=False）
_det = True
# det 框内缩比例（抵消 DBNet expand_ratio，让 box 更贴合真实文字，改善 PDF 文本层对齐）
# 0 表示不收缩；典型值 0.08~0.12（各点向重心移动该比例，框宽高约收缩 2 倍该值）
_shrink_ratio = 0.0
# 识别置信度阈值（仅 det 路径）：低于该分数的文本块不输出。
# 对齐官方 PaddleOCR-json 的 drop_score=0.5 行为：det 在（近）空白页检出的噪点框，
# rec 常返回低分垃圾字符（"|"、"。"等），不过滤会污染结果并可能触发 Umi-OCR
# 「多栏-自然段」后处理崩溃（issue #13）。
_drop_score = 0.5

# 表格识别（懒加载）：首次收到表格命令时才创建 paddlex table_recognition 管道
_table_pipe = None
_table_model_size = "small"
_patched_table_deps = False
# 表格识别开关（设置界面）：True 时 run_ocr 自动检测表格并输出格式文本
_table_mode = False
# 表格输出格式：html / tsv
_table_format = "html"

# 表格管道生命周期管理（避免表格模型常驻显存约 0.6GB）：
#   连续 _TABLE_NO_TABLE_LIMIT 页无表格 → 销毁管道（设冷却）；
#   空闲 _TABLE_IDLE_TIMEOUT 秒 → 销毁管道（不设冷却）；
#   销毁后 _TABLE_DESTROY_COOLDOWN 秒冷却期防"销毁-重建"抖动
#   （仅连续无表格销毁才设冷却；空闲销毁/引擎重建不设，下张图可立即重建检测）。
_TABLE_NO_TABLE_LIMIT = 5
_TABLE_IDLE_TIMEOUT = 60.0
_TABLE_DESTROY_COOLDOWN = 30.0
_table_no_table_streak = 0           # 连续无表格页数（检测到表格时重置）
_table_last_used = 0.0               # 上次使用/创建表格管道的时间（time.monotonic）
_table_destroy_cooldown_until = 0.0  # 销毁冷却截止时间

# 版面分析（PP-DocLayoutV4，懒加载）：首次收到版面命令，或开启「版面阅读顺序」后
# 首次识别时才创建模型；空闲 _LAYOUT_IDLE_TIMEOUT 秒即销毁，不常驻占用内存/显存。
_layout_model = None
_layout_last_used = 0.0              # 上次使用/创建版面模型的时间（time.monotonic）
_layout_mode = False                 # 「版面阅读顺序」开关：True 时 run_ocr 按版面重排文本块
# 大页面检测尺寸上限：长边超过该值的页面先等比缩小再做检测，识别后把坐标换算回原图；
# 0 表示不缩小。medium 模型处理 2480x3508（约 300dpi 的 A4）页面时，不缩小的显存增量
# 约 5.4GB，缩小到长边 2400 后约 3.3GB，单页耗时也下降约 10%；代价是很小的文字识别
# 准确率略降（RTX 3070 Ti 实测：22px 文字的字符相似度 0.975 -> 0.973，36px 文字
# 0.9747 -> 0.9737）。长边不超过该值的图片不受影响。
_max_det_side = 2400
_LAYOUT_IDLE_TIMEOUT = 60.0
# PP-DocLayoutV4 自 paddlex 3.8.0 起提供
_LAYOUT_MIN_PADDLEX = (3, 8)
# PP-DocLayoutV4 的 25 个版面类别及中文名（class id 即字典顺序）
_LAYOUT_LABELS_ZH = {
    "abstract": "摘要",
    "algorithm": "算法",
    "aside_text": "旁注",
    "chart": "图表",
    "content": "正文内容",
    "display_formula": "行间公式",
    "doc_title": "文档标题",
    "figure_title": "图题",
    "footer": "页脚",
    "footer_image": "页脚图片",
    "footnote": "脚注",
    "formula_number": "公式编号",
    "header": "页眉",
    "header_image": "页眉图片",
    "image": "图片",
    "inline_formula": "行内公式",
    "number": "数字",
    "paragraph_title": "段落标题",
    "reference": "参考文献",
    "reference_content": "参考内容",
    "seal": "印章",
    "table": "表格",
    "text": "文本",
    "vertical_text": "竖排文本",
    "vision_footnote": "可见脚注",
}


def _setup_nvidia_dlls():
    """把 pip 安装的 nvidia CUDA/cuDNN DLL 路径加入搜索路径（GPU 加速所需）。

    递归扫描 nvidia\\ 下所有子目录，把包含 .dll 文件的目录加入 DLL 搜索路径。
    兼容不同版本 nvidia pip 包的目录结构差异（issue #10 根因）：
      - 正常结构：nvidia\\<sub>\\bin\\*.dll
      - cu13 包结构：nvidia\\cu13\\bin\\x86_64\\*.dll
      - 旧版 cublas：nvidia\\cublas\\*.dll（无 bin 子目录）
    之前版本只扫描 nvidia\\<sub>\\bin\\，导致后两种结构的 DLL 无法被找到，
    ORT 创建 session 时静默回退到 CPU。
    """
    try:
        import sysconfig
        site_dir = sysconfig.get_paths()["purelib"]
        nvidia_base = os.path.join(site_dir, "nvidia")
        if not os.path.isdir(nvidia_base):
            return
        added = set()
        for root, _dirs, files in os.walk(nvidia_base):
            # 只把包含 .dll 文件的目录加入搜索路径（跳过 include/lib 等无 dll 目录）
            if any(f.lower().endswith(".dll") for f in files):
                if root not in added:
                    try:
                        os.add_dll_directory(root)
                    except Exception:
                        pass
                    os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")
                    added.add(root)
    except Exception:
        pass


_use_gpu = False
_engine = None  # 推理引擎名称（"onnxruntime" / "paddle" / None）
_gpu_backend = None  # GPU 后端类型："cuda" / "directml" / None（CPU 或无引擎）
_init_args = None  # 保存 init_ocr 的 args，供周期性重建 ORT session 使用
_last_rebuild_error = None  # 最近一次引擎重建失败原因，供识别接口返回可诊断信息
_engine_recovery_retry_after = 0.0  # 重建失败后的自动恢复冷却截止时间
_page_count = 0  # 已处理页数计数器，达阈值时重建 session 释放 BFC arena 碎片
# 每 N 页重建一次 ORT session，释放 arena 中随输入形状累积的缓冲（CUDA 为 BFC arena，
# CPU 为 ORT CPU arena）。
# v2.2 调整为 50（v1.5 为 50，之后一段时间为 30）。实测重建只能归还“累积但不再使用”
# 的缓冲，改变不了识别时的实际占用：重建后显存回落，再识别 1~3 页即回到原有水平
# （RTX 3070 Ti，CUDA：small 模型整页约 1.3GB，medium 模型处理 2480x3508 的大页面
# 约 5.4GB）；同一进程内重建也不会残留旧会话。内存方面，8 种页面尺寸交替处理 160 页，
# 内存在前 20 页后即趋于稳定（之后系统内存仅增加约 13MB）。一次重建耗时 1.2~1.7 秒，
# 每 50 页一次的开销约为 2%~6%。显存碎片导致的 BFC 分配失败另有“出错后自动重建并
# 重试”兜底（见 run_ocr）。
_REBUILD_PAGE_THRESHOLD = 50
# DirectML 后端周期重建阈值：DmlExecutionProvider 使用 pooled allocator
# 池化 DX12 堆，长任务会持续累积不归还（表现为显存只增不减）。每 30 页重建一次
# session 强制归还；DML 无 BFC arena，只能靠销毁 session 释放。v2.2 调整 CUDA / CPU
# 的阈值时未改动它（该问题只在 DirectML 上出现过，且没有 DirectML 环境复测）。
_REBUILD_PAGE_THRESHOLD_DML = 30
# DirectML 是否已退回固定使用 0 号显卡。正常情况下不指定显卡，由 ONNX Runtime 选用
# 性能最高的那块（见 _directml_engine_config）；这种选法创建引擎失败时置为 True，
# 之后（含周期重建、表格和版面模型）都固定使用 0 号，不再重复尝试。
_dml_pin_adapter_zero = False


def _cleanup_gpu_memory():
    """释放 GPU 显存缓存，防止多页 PDF 识别时显存碎片累积导致 bad allocation"""
    # gc 对长驻子进程始终有用（回收 Python 层循环引用垃圾，如 numpy 结果数组）。
    # CPU 模式下也执行，避免多页 PDF 累积 Python 层垃圾导致内存上涨。
    # ONNX Runtime session 由 Python 引用计数管理，gc 会回收无引用的 session
    # 及其显存。不要尝试手动调用 session.run_options.free()——RunOptions
    # 没有公开的 free() 方法，调用会抛 AttributeError 被静默吞掉，实际无效。
    # 开销控制：init_ocr 预热后已执行 gc.freeze()，paddle/paddlex 导入产生的常驻
    # 对象都在永久代，这里每页的 gc.collect() 只扫描之后新建的对象。
    gc.collect()
    if not _use_gpu:
        return
    # 释放 PyTorch 的 CUDA 缓存（paddleocr 部分模块可能用 torch）
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    # 释放 PaddlePaddle 的 CUDA 缓存（paddleocr 推理时 paddle 会缓存显存，
    # torch.empty_cache 对 paddle 无效，必须调 paddle 自己的释放 API）
    # 注意：当引擎是 onnxruntime 时，paddle 未参与推理，其 CUDA 上下文可能未
    # 完全初始化。此时调 paddle.device.cuda.empty_cache() 会触发 paddle 延迟
    # 初始化 CUDA 上下文，与 ORT 的 CUDAExecutionProvider 上下文冲突，导致
    # CUDA 上下文损坏。后续 ORT session.run() 会因上下文损坏而 native 崩溃
    # （绕过 Python try/except，表现为 rec-only 模式识别两页后进程死亡）。
    # det=True 路径下 PaddleOCR pipeline 会正常初始化 paddle CUDA 上下文，
    # 所以不受影响；仅 onnxruntime 引擎需要跳过。
    if _engine == "onnxruntime":
        return
    try:
        import paddle
        if hasattr(paddle, "device") and hasattr(paddle.device, "cuda"):
            paddle.device.cuda.empty_cache()
    except Exception:
        pass


def _get_gpu_total_memory_gb():
    """获取 GPU 总显存（GB），用于动态计算 gpu_mem_limit。
    检测顺序：paddle → torch → nvidia-smi 命令 → 默认 8GB。
    """
    # 1. paddle
    try:
        import paddle
        if hasattr(paddle, "device") and hasattr(paddle.device, "cuda"):
            props = paddle.device.cuda.get_device_properties(0)
            return props.total_memory / (1024 ** 3)
    except Exception:
        pass
    # 2. torch
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        pass
    # 3. nvidia-smi 命令
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            return int(r.stdout.strip().split("\n")[0]) / 1024
    except Exception:
        pass
    return 8.0  # 默认 8GB


def _rebuild_ocr():
    """重建 ORT session，强制释放 BFC arena 累积的显存碎片。

    ORT 的 BFC arena 设计上持有显存不释放（为下次 run 复用 buffer），
    被 gpu_mem_limit 封顶后，跑几百页 PDF 会被前面页的各种形状分配占满，
    最后几页找不到连续空间就报 BFCArena::AllocateRawInternal 错误
    （FusedMatMul / BiasSoftmax 等大块节点申请失败）。

    _cleanup_gpu_memory() 只能 gc + torch.empty_cache，对 ORT 的 arena
    无效——必须销毁 session 才能让 arena 归还 CUDA。代价是 2~3 秒重新加载模型。

    返回 True 表示重建成功，False 表示失败（调用方应给出错误提示）。
    """
    global _ocr, _recognizer, _page_count, _last_rebuild_error, _engine_recovery_retry_after
    _last_rebuild_error = None
    if _init_args is None:
        _last_rebuild_error = "初始化参数不存在"
        return False
    try:
        # init_ocr 结尾执行过 gc.freeze()：被冻结的对象不参与回收，必须先解冻，
        # 否则下面置空的旧 OCR / 表格管道对象会永久滞留，每次重建泄漏一套模型。
        gc.unfreeze()
        # 顺带销毁表格管道与版面模型（表格管道不设冷却，下张图可立即重建检测），
        # 释放其占用的显存
        _destroy_table_pipeline("engine rebuild", set_cooldown=False)
        _destroy_layout_model("engine rebuild")
        _ocr = None
        _recognizer = None
        gc.collect()
        # ORT session 销毁后其 arena 才真正归还 CUDA，再清 torch 缓存
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        init_ocr(_init_args)
        _page_count = 0
        _engine_recovery_retry_after = 0.0
        return True
    except Exception as e:
        _last_rebuild_error = str(e)
        # 失败后短时间冷却，避免文档后续页面以很高频率反复重建引擎。
        _engine_recovery_retry_after = time.monotonic() + 5.0
        print(f"[ppocr_v6] ORT session rebuild failed: {e}", file=sys.stderr, flush=True)
        return False


# cuDNN 卷积算法的选择方式（仅 CUDA 后端）。
#   HEURISTIC：由 cuDNN 的启发式规则挑选卷积算法。v1.2 为规避 CUDNN_BACKEND_API_FAILED
#   改用了 DEFAULT（不搜索，直接用 cuDNN 默认算法），但默认算法非常慢：在
#   RTX 3070 Ti + onnxruntime-gpu 1.23.2 上实测，DEFAULT 下检测 / 识别模型的卷积耗时
#   是 HEURISTIC 的 5~35 倍，整页识别慢 3~8 倍。v1.4 起 workspace 已统一为最大，
#   small / medium 模型各在 64 组输入尺寸（含几近空白页）上均未复现该错误。
#   个别环境若仍不兼容，预热或识别中出现 cuDNN 错误时会自动退回 DEFAULT 并重建
#   引擎（见 _fallback_conv_algo），之后保持 v2.2 之前的行为。
_CUDNN_CONV_ALGO_SEARCH = "HEURISTIC"
_cudnn_conv_algo_search = _CUDNN_CONV_ALGO_SEARCH


def _cuda_engine_config():
    """CUDA 后端的 engine_config（paddlex 会原样传给 ORT InferenceSession）。

    不依赖 onnxruntime 是否已安装，便于在没有 GPU 的环境里做单元测试。
    """
    # arena_extend_strategy=kSameAsRequested：按实际需求分配显存，避免默认
    #   kNextPowerOfTwo 按2的幂分配导致显存碎片化（多页PDF第2页起报 bad allocation）
    # enable_mem_pattern=False：避免不同页 batch size 变化导致内存模式不匹配
    # cudnn_conv_use_max_workspace="1"：给 cuDNN 充足 workspace 以找到合法卷积算法。
    #   small 模型在几近空白页（仅竖线）上，卷积激活值分布异常，workspace="0" 会让
    #   cuDNN 找不到有效算法而触发 native 崩溃（绕过 Python try/except）。
    # gpu_mem_limit：按显卡总显存动态分配 ORT CUDA arena 上限（字节），
    #   small / medium 模型统一为 75%（v2.2 起；此前 small 50%、medium 65%），
    #   留 25% 给 cuDNN workspace、CUDA context、其他程序等。
    #   8GB 显卡示例：6.0GB；12GB 显卡示例：9.0GB
    #   注意：该上限是每个 ORT session 各自计算的（det、rec、表格与版面模型
    #   各有独立会话），不是整个进程的总额度。
    gpu_mem_limit = int(_get_gpu_total_memory_gb() * 0.75 * 1024 * 1024 * 1024)
    return {
        "device_type": "gpu",
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "provider_options": [
            {
                "device_id": 0,
                "gpu_mem_limit": gpu_mem_limit,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": _cudnn_conv_algo_search,
                "cudnn_conv_use_max_workspace": "1",
            },
            {},
        ],
        "graph_optimization_level": 99,  # ORT_ENABLE_ALL
        "enable_mem_pattern": False,
    }


def _is_cudnn_error(msg):
    """异常信息是否指向 cuDNN / CUDA 执行提供器的卷积执行失败。"""
    low = str(msg).lower()
    return "cudnn" in low or "cudaexecutionprovider" in low or "conv node" in low


def _fallback_conv_algo(reason):
    """HEURISTIC 选出的卷积算法在当前环境不可用时，退回 DEFAULT 并重建引擎。

    返回 True 表示已切换且重建成功（调用方可以重试当前页）；不是 CUDA 后端、
    或者已经处于 DEFAULT 时返回 False。只会从 HEURISTIC 退到 DEFAULT，不会反复切换。
    """
    global _cudnn_conv_algo_search
    if _cudnn_conv_algo_search == "DEFAULT" or _gpu_backend != "cuda" or _engine != "onnxruntime":
        return False
    print(f"[ppocr_v6] WARNING: cuDNN rejected the convolution algorithms chosen by "
          f"cudnn_conv_algo_search=HEURISTIC ({reason}). Falling back to DEFAULT "
          f"(slower) and rebuilding the engine.", file=sys.stderr, flush=True)
    _cudnn_conv_algo_search = "DEFAULT"
    return _rebuild_ocr()


def _directml_engine_config(pin_adapter_zero=False):
    """DirectML 后端的 engine_config（paddlex 会原样传给 ORT InferenceSession）。

    默认不指定 device_id：ONNX Runtime 会自行挑选性能最高的显卡（需要系统的
    dxcore.dll）。指定 device_id 时，这个编号是 DXGI 适配器编号，0 号是主显示
    显卡——在双显卡笔记本上往往是核显而不是独显（v2.2.1 之前固定传 0）。
    pin_adapter_zero=True 时固定使用 0 号，用于自动选择不可用的系统。

    DirectML 显存由 DX12 驱动管理，无 BFC arena / gpu_mem_limit 概念，也不需要
    cuDNN 相关参数。enable_mem_pattern=False：与 CUDA 同理，避免不同页 batch size
    变化导致内存模式不匹配。
    不依赖 onnxruntime 是否已安装，便于在没有 GPU 的环境里做单元测试。
    """
    return {
        "device_type": "cpu",
        "providers": ["DmlExecutionProvider", "CPUExecutionProvider"],
        "provider_options": [
            {"device_id": 0} if pin_adapter_zero else {},
            {},
        ],
        "graph_optimization_level": 99,  # ORT_ENABLE_ALL
        "enable_mem_pattern": False,
    }


def _select_engine(use_gpu, cpu_threads=None, model_size="medium"):
    """自动选择推理引擎。优先 onnxruntime（轻量），未安装则回退 paddle。

    GPU 后端选择顺序：CUDA（NVIDIA，最快）→ DirectML（Intel Arc / AMD 等任意
    DirectX 12 GPU）→ CPU。三者均通过显式 providers 列表指定，paddlex 的
    engine_config 会原样传给 ORT InferenceSession。

    注意：mkldnn（oneDNN）是 paddlepaddle 的 CPU 加速后端，对 onnxruntime 无效。
    onnxruntime CPU 使用自有的 MLAS 优化库；这里通过开启图优化最高级、内存模式
    与显式线程数来提升 CPU 推理速度（无需下载任何额外文件）。
    """
    global _gpu_backend
    _setup_nvidia_dlls()
    try:
        import onnxruntime as ort
    except ImportError:
        _gpu_backend = None
        if use_gpu:
            print("[ppocr_v6] WARNING: use_gpu=True but onnxruntime is not installed. "
                  "GPU acceleration unavailable, falling back to CPU. "
                  "Please run install_gpu.bat (NVIDIA) or install_directml.bat (Intel/AMD).",
                  file=sys.stderr, flush=True)
        return None, None
    providers = ort.get_available_providers()
    if use_gpu and "CUDAExecutionProvider" not in providers and "DmlExecutionProvider" not in providers:
        # 用户请求 GPU 但没有任何 GPU EP 可用——给出醒目警告，避免用户以为
        # GPU 已生效却看不到加速效果（issue #10：用户反馈"打开硬件加速速度也不明显"，
        # 根因是 CUDA/cuDNN 运行库未正确安装，ORT 静默回退到 CPU）。
        print("=" * 70, file=sys.stderr, flush=True)
        print("[ppocr_v6] WARNING: GPU acceleration requested (use_gpu=True) but "
              "NO GPU ExecutionProvider is available!", file=sys.stderr, flush=True)
        print(f"[ppocr_v6] Available providers: {providers}", file=sys.stderr, flush=True)
        print("[ppocr_v6] Falling back to CPU mode. GPU will NOT be used.", file=sys.stderr, flush=True)
        print("[ppocr_v6] To fix this:", file=sys.stderr, flush=True)
        print("[ppocr_v6]   NVIDIA GPU: run install_gpu.bat to install onnxruntime-gpu + CUDA + cuDNN",
              file=sys.stderr, flush=True)
        print("[ppocr_v6]   Intel/AMD GPU: run install_directml.bat to install onnxruntime-directml",
              file=sys.stderr, flush=True)
        print("[ppocr_v6]   Also ensure your GPU driver supports CUDA 12.x (NVIDIA) or DirectX 12 (Intel/AMD)",
              file=sys.stderr, flush=True)
        print("=" * 70, file=sys.stderr, flush=True)
    if use_gpu and "CUDAExecutionProvider" in providers:
        # GPU 模式 —— NVIDIA CUDA 后端
        _gpu_backend = "cuda"
        cfg = _cuda_engine_config()
    elif use_gpu and "DmlExecutionProvider" in providers:
        # GPU 模式 —— DirectML 后端（Intel Arc / AMD 等任意 DirectX 12 GPU）
        # 适用场景：没有 NVIDIA 显卡的用户（如 Intel Core Ultra 集成 Arc 核显、
        # AMD 独显）。需先运行 install_directml.bat 安装 onnxruntime-directml。
        #
        # 关键绕过：paddlex 的 ONNXRuntimeEngine._check_device_support 在
        # device_type="gpu" 时强制要求 CUDAExecutionProvider（DirectML 无该 EP
        # 会被拒）。这里 device_type 设为 "cpu"，使 _check_device_support 提前
        # 返回；真正的执行后端由 providers 列表中的 DmlExecutionProvider 决定。
        # init_ocr 还会向 PaddleOCR 传 device="cpu"，确定性触发该绕过（即使
        # 用户误装了 paddlepaddle-gpu 也能正常工作）。
        # device_type 无论如何都会被 paddlex._apply_device 按 get_default_device()
        # 覆盖为 "cpu"（本插件安装的是 CPU 版 paddlepaddle，is_compiled_with_cuda()
        # 为 False），因此 DirectML 推理不受影响。
        _gpu_backend = "directml"
        cfg = _directml_engine_config(_dml_pin_adapter_zero)
    else:
        # CPU 模式：图优化最高级 + 内存模式（CPU 推理稳定提速，无副作用）
        _gpu_backend = None
        cfg = {
            "device_type": "cpu",
            "providers": ["CPUExecutionProvider"],
            "graph_optimization_level": 99,  # ORT_ENABLE_ALL
            "enable_mem_pattern": True,
            "enable_cpu_mem_arena": True,
        }
    # CPU 线程数：显式设置时生效，否则用 onnxruntime 默认（全部逻辑核）
    # 0=自动。调小可降低内存占用（每线程分配独立工作区缓冲区），不影响精度。
    if cpu_threads and cpu_threads > 0:
        cfg["intra_op_num_threads"] = cpu_threads
        cfg["inter_op_num_threads"] = cpu_threads
    return "onnxruntime", cfg


def _verify_gpu_session(ocr_or_recognizer, det=True):
    """初始化后验证 ORT session 是否真正使用了 GPU ExecutionProvider。

    paddlex 内部的 ONNXRuntimeRunner 会持有 InferenceSession 对象，其
    get_providers() 返回 session 实际使用的 providers（而非全局可用列表）。
    若 CUDA EP 在 import 时可用但 session 创建时静默回退到 CPU（如 DLL
    版本不匹配、驱动过旧），此处会检测到并给出醒目警告。

    访问路径（paddlex 3.7.x 内部结构，best-effort，失败则静默跳过）：
      PaddleOCR.paddlex_pipeline._pipeline.text_det_model._predictor._runner.session
      PaddleOCR.paddlex_pipeline._pipeline.text_rec_model._predictor._runner.session
      TextRecognition.paddlex_pipeline._pipeline.text_rec_model._predictor._runner.session

    issue #10：用户反馈"打开硬件加速速度也不明显"，根因是 CUDA/cuDNN 未正确
    安装，ORT 静默回退到 CPU。此函数让回退变得可见。
    """
    try:
        pipeline = ocr_or_recognizer.paddlex_pipeline
        # _OCRPipeline 才有 text_det_model / text_rec_model；外层包装器可能没有
        inner = getattr(pipeline, "_pipeline", pipeline)
        model_attrs = []
        if det and hasattr(inner, "text_det_model"):
            model_attrs.append(("det", inner.text_det_model))
        if hasattr(inner, "text_rec_model"):
            model_attrs.append(("rec", inner.text_rec_model))
        for label, model in model_attrs:
            pred = getattr(model, "_predictor", None)
            if pred is None:
                continue
            runner = getattr(pred, "_runner", None)
            if runner is None:
                continue
            session = getattr(runner, "session", None)
            if session is None or not hasattr(session, "get_providers"):
                continue
            actual = session.get_providers()
            if _gpu_backend in ("cuda", "directml"):
                expected = ("CUDAExecutionProvider" if _gpu_backend == "cuda"
                            else "DmlExecutionProvider")
                if expected in actual:
                    print(f"[ppocr_v6] GPU verified: {label} model session uses {actual}",
                          file=sys.stderr, flush=True)
                else:
                    print("=" * 70, file=sys.stderr, flush=True)
                    print(f"[ppocr_v6] WARNING: GPU backend={_gpu_backend} was requested, "
                          f"but {label} model session fell back to CPU!", file=sys.stderr, flush=True)
                    print(f"[ppocr_v6] Session providers: {actual}", file=sys.stderr, flush=True)
                    print("[ppocr_v6] This usually means CUDA/cuDNN DLLs failed to load at "
                          "session creation time.", file=sys.stderr, flush=True)
                    print("[ppocr_v6] Please check:", file=sys.stderr, flush=True)
                    print("[ppocr_v6]   1. GPU driver is up-to-date (NVIDIA: supports CUDA 12.x)",
                          file=sys.stderr, flush=True)
                    print("[ppocr_v6]   2. Re-run install_gpu.bat to reinstall CUDA/cuDNN runtime",
                          file=sys.stderr, flush=True)
                    print("=" * 70, file=sys.stderr, flush=True)
    except Exception:
        # 内部结构访问失败时静默跳过——不影响正常推理流程
        pass


def _list_dxgi_adapters():
    """枚举本机的 DirectX 显卡适配器，返回 [(名称, 专用显存字节数)]，按 DXGI 编号排列。

    只用于在 DirectML 模式下向日志列出显卡。通过 ctypes 调用 DXGI，不依赖第三方
    库；非 Windows 或任何一步出错都返回空列表，不影响识别。
    """
    if os.name != "nt":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        class _AdapterDesc(ctypes.Structure):
            # DXGI_ADAPTER_DESC：128 个宽字符的名称、4 个 UINT、3 个 SIZE_T
            _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.DWORD),
                        ("DeviceId", wintypes.DWORD), ("SubSysId", wintypes.DWORD),
                        ("Revision", wintypes.DWORD), ("DedicatedVideoMemory", ctypes.c_size_t),
                        ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t)]

        def _method(obj, index, restype, *argtypes):
            # COM 对象的方法按虚函数表索引调用（IUnknown 的 3 个方法占 0~2 号）：
            # 12 = IDXGIFactory1::EnumAdapters1，8 = IDXGIAdapter::GetDesc，2 = Release
            vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
            return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[index])

        # IDXGIFactory1 的 IID：{770aae78-f26f-4dba-a829-253c83d1b387}
        iid = (ctypes.c_ubyte * 16).from_buffer_copy(
            bytes.fromhex("78ae0a77" "6ff2" "ba4d" "a829253c83d1b387"))
        create_factory = ctypes.WinDLL("dxgi").CreateDXGIFactory1
        create_factory.restype = ctypes.c_long
        factory = ctypes.c_void_p()
        if create_factory(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory.value:
            return []
        try:
            adapters = []
            for index in range(16):
                adapter = ctypes.c_void_p()
                hr = _method(factory, 12, ctypes.c_long, ctypes.c_uint,
                             ctypes.POINTER(ctypes.c_void_p))(factory, index, ctypes.byref(adapter))
                if hr != 0 or not adapter.value:
                    break
                try:
                    # 缓冲区远大于结构体：实测这个调用会写到结构体末尾之后
                    buf = (ctypes.c_ubyte * 1024)()
                    desc = ctypes.cast(ctypes.addressof(buf) + 256, ctypes.POINTER(_AdapterDesc))
                    if _method(adapter, 8, ctypes.c_long, ctypes.c_void_p)(adapter, desc) == 0:
                        adapters.append((desc.contents.Description,
                                         int(desc.contents.DedicatedVideoMemory)))
                finally:
                    _method(adapter, 2, ctypes.c_ulong)(adapter)
            return adapters
        finally:
            _method(factory, 2, ctypes.c_ulong)(factory)
    except Exception:
        return []


def _describe_dxgi_adapters(adapters):
    """把 _list_dxgi_adapters 的结果写成一行，名称和显存都相同的相邻项合并编号。"""
    groups = []
    for index, (name, dedicated) in enumerate(adapters):
        if groups and groups[-1][1] == (name, dedicated):
            groups[-1][0].append(index)
        else:
            groups.append(([index], (name, dedicated)))
    parts = []
    for indexes, (name, dedicated) in groups:
        label = str(indexes[0]) if len(indexes) == 1 else "%d-%d" % (indexes[0], indexes[-1])
        memory = "%d MB dedicated" % (dedicated // (1024 * 1024)) if dedicated else "no dedicated memory"
        parts.append("[%s] %s (%s)" % (label, name, memory))
    return "; ".join(parts)


def _log_dml_adapters():
    """DirectML 模式下，把显卡的选择方式和本机的显卡列表写入日志。"""
    listing = _describe_dxgi_adapters(_list_dxgi_adapters())
    if _dml_pin_adapter_zero:
        mode = "device 0 (the primary display adapter)"
    else:
        mode = "automatic (ONNX Runtime picks the highest-performance GPU)"
    suffix = " Adapters by DXGI index: " + listing if listing else ""
    print("[ppocr_v6] DirectML adapter: " + mode + "." + suffix, file=sys.stderr, flush=True)


def parse_config(args):
    config = {"model_size": "small", "lang": "ch"}
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.config_path:
        config_file = args.config_path
        if not os.path.isabs(config_file):
            config_file = os.path.join(script_dir, config_file)
        if os.path.exists(config_file):
            with open(config_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("#") or not line:
                        continue
                    parts = line.split(None, 1)
                    if len(parts) == 2:
                        key, val = parts[0], parts[1]
                        if key in ("model_size", "lang"):
                            config[key] = val
    return config


def init_ocr(args):
    global _ocr, _recognizer, _det, _use_gpu, _shrink_ratio, _engine, _gpu_backend, _init_args
    global _dml_pin_adapter_zero
    _init_args = args  # 保存以供周期性重建 ORT session 使用
    global _drop_score
    _drop_score = max(0.0, float(getattr(args, "drop_score", 0.5) if getattr(args, "drop_score", None) is not None else 0.5))
    # 必须在 import paddleocr 之前添加 NVIDIA DLL 路径。
    # 否则 paddleocr/paddlex 导入过程会干扰后续 ORT CUDA 加载 cuDNN，
    # 导致 "Invalid handle. Cannot load symbol cudnnCreate" 错误。
    _setup_nvidia_dlls()
    from paddleocr import PaddleOCR, TextRecognition

    config = parse_config(args)
    model_size = config["model_size"]
    lang = config["lang"]
    global _table_model_size
    _table_model_size = model_size
    global _table_mode, _table_format
    _table_mode = bool(getattr(args, "table_mode", False))
    _table_format = str(getattr(args, "table_format", "html") or "html").lower()
    global _layout_mode
    _layout_mode = bool(getattr(args, "layout_mode", False))
    global _max_det_side
    _max_det_side = max(0, int(getattr(args, "max_det_side", 2400) or 0))
    det = args.det if args.det is not None else True
    cls = args.cls if args.cls is not None else False
    rec_batch_num = args.rec_batch_num or 6
    limit_side_len = args.limit_side_len or 960
    use_gpu = bool(args.use_gpu)
    _use_gpu = use_gpu
    # A1: det 框内缩比例（0=关闭，典型 0.08~0.12）
    _shrink_ratio = max(0.0, float(getattr(args, "shrink_poly_ratio", 0.0) or 0.0))

    det_model = f"PP-OCRv6_{model_size}_det"
    rec_model = f"PP-OCRv6_{model_size}_rec"
    engine, engine_config = _select_engine(use_gpu, args.cpu_threads, model_size)
    _engine = engine  # 记录引擎类型，供 _cleanup_gpu_memory 判断是否跳过 paddle 清理
    # _gpu_backend 已在 _select_engine 中设置（"cuda" / "directml" / None）
    # 输出后端信息到 stderr，便于用户确认 GPU 加速是否生效（被 ppocr_pipe 守护线程捕获）
    print(f"[ppocr_v6] engine={engine}, gpu_backend={_gpu_backend}", file=sys.stderr, flush=True)

    engine_kwargs = {}
    if engine:
        engine_kwargs["engine"] = engine
        engine_kwargs["engine_config"] = engine_config

    # DirectML 绕过 paddlex 的 CUDA 强制检查：传 device="cpu" 让 _apply_device 把
    # engine_config 的 device_type 置为 "cpu"，_check_device_support 提前返回；
    # 真正使用 DmlExecutionProvider（由 providers 列表决定）。确定性触发，即使
    # 用户误装 paddlepaddle-gpu 也能正常工作。CUDA/CPU 路径不传 device，保持原行为。
    if _gpu_backend == "directml":
        engine_kwargs["device"] = "cpu"

    # 优先使用本地 ONNX 模型目录（统一管理），不存在则回退自动下载
    script_dir = os.path.dirname(os.path.abspath(__file__))
    det_onnx_dir = os.path.join(script_dir, "models", f"PP-OCRv6_{model_size}_det_onnx")
    rec_onnx_dir = os.path.join(script_dir, "models", f"PP-OCRv6_{model_size}_rec_onnx")
    use_local = os.path.isdir(det_onnx_dir) and os.path.isdir(rec_onnx_dir)

    def _construct():
        # 按当前的 engine_kwargs 创建识别引擎。DirectML 自动选显卡失败时，会换用
        # 0 号显卡再调用一次（见下方）。
        global _ocr, _recognizer
        if det:
            # 完整管道：文本检测 + 识别
            # cls（纠正文本方向）映射到 use_textline_orientation
            ocr_args = {
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": cls,
                "lang": lang,
                "text_det_limit_side_len": limit_side_len,
                "text_recognition_batch_size": rec_batch_num,
            }
            if use_local:
                # 本地目录 + 模型名都要传，否则 paddlex 默认用 medium，与 small 目录不匹配
                ocr_args["text_detection_model_name"] = det_model
                ocr_args["text_detection_model_dir"] = det_onnx_dir
                ocr_args["text_recognition_model_name"] = rec_model
                ocr_args["text_recognition_model_dir"] = rec_onnx_dir
            else:
                ocr_args["text_detection_model_name"] = det_model
                ocr_args["text_recognition_model_name"] = rec_model
            ocr_args.update(engine_kwargs)
            _ocr = PaddleOCR(**ocr_args)
        else:
            # 仅识别：跳过检测，适合单行文本
            # TextRecognition 不接受 text_recognition_batch_size / lang 等参数
            rec_args = {}
            if use_local:
                # 本地目录 + 模型名都要传，否则 paddlex 默认用 medium，与 small 目录不匹配
                rec_args["model_name"] = rec_model
                rec_args["model_dir"] = rec_onnx_dir
            else:
                rec_args["model_name"] = rec_model
            rec_args.update(engine_kwargs)
            _recognizer = TextRecognition(**rec_args)

    _det = det
    try:
        _construct()
    except Exception as e:
        if _gpu_backend != "directml" or _dml_pin_adapter_zero:
            raise
        # 自动选择显卡不可用（如系统缺少 dxcore.dll，或没有能用的 DirectX 12 显卡）：
        # 固定改用 0 号显卡（主显示显卡，即 v2.2.1 之前的行为）再创建一次。这次仍
        # 失败则抛出这一次的错误。
        print("[ppocr_v6] WARNING: DirectML could not create the engine with automatic GPU "
              f"selection ({e}). Falling back to device 0 (the primary display adapter).",
              file=sys.stderr, flush=True)
        _dml_pin_adapter_zero = True
        engine_kwargs["engine_config"] = _directml_engine_config(pin_adapter_zero=True)
        _construct()

    # 验证 ORT session 是否真正使用了 GPU EP（issue #10）。
    # _select_engine 已检查 get_available_providers()，但 session 创建时可能
    # 因 DLL 版本不匹配等原因静默回退到 CPU。此处 best-effort 检查实际 providers，
    # 让用户能从日志确认 GPU 是否真正生效。
    if _engine == "onnxruntime" and _gpu_backend:
        _verify_gpu_session(_ocr if _ocr else _recognizer, det=det)
    if _gpu_backend == "directml":
        _log_dml_adapters()

    # 预热：对刚创建的模型跑一次最简推理，提前完成 ONNX Runtime 的
    # ORT heap arena / CUDA BFC arena 分配与 kernel 编译。否则首次真实识别
    # 会包含这部分开销（冷启动第一张图明显偏慢）。失败仅记日志，不影响使用。
    try:
        import time as _time
        import numpy as _np
        _t0 = _time.time()
        # 640x192 白底 + 几行黑条纹近似文本，足够触发 det + rec 完整推理链
        _warm = _np.full((192, 640, 3), 255, dtype=_np.uint8)
        for _y in (60, 90, 120, 150):
            _warm[_y:_y + 12, 20:620, :] = 0
        if det:
            list(_ocr.predict(_warm))
        else:
            list(_recognizer.predict(_warm))
        print(f"[ppocr_v6] warmup completed in {_time.time() - _t0:.2f}s",
              file=sys.stderr, flush=True)
    except Exception as _e:
        print(f"[ppocr_v6] warmup skipped: {_e}", file=sys.stderr, flush=True)
        if _is_cudnn_error(_e):
            # HEURISTIC 选出的卷积算法在这个 cuDNN / 显卡组合上不可用：退回 DEFAULT
            # 重建引擎（重建时会重新预热）。再次失败则维持“预热跳过”，由识别阶段的
            # 同类处理兜底。
            _fallback_conv_algo("warmup")

    # 预热完成后把当前所有存活对象移入永久代。此后每页的 gc.collect() 不再逐页
    # 扫描 paddle/paddlex 导入和模型初始化产生的数十万常驻对象，只扫描之后新建的
    # 对象。被冻结的对象不再参与回收，所以之后要替换它们之前必须先 gc.unfreeze()
    # （见 _rebuild_ocr），否则被替换下来的旧模型永远无法释放。
    gc.collect()
    gc.freeze()


def _get(page, key, default=None):
    if isinstance(page, dict):
        return page.get(key, default)
    return getattr(page, key, default)


def _shrink_poly(poly, ratio):
    """将 4 点检测框向重心收缩 ratio 比例，抵消 DBNet 后处理的 expand_ratio。

    用于让返回的 box 更贴合真实文字范围，改善 Umi-OCR 生成 layered.pdf 时
    文本层与图像的对齐（det 框默认会比真实文字外扩一圈，导致字号被高估、
    行末字符超出图像文字）。

    ratio=0.1 表示各点向重心移动 10%，框宽高约收缩 20%。
    ratio<=0 时原样返回（整型化）。

    注意：poly 可能是 numpy 数组，不能直接用 `if not poly` 判空
    （会触发 ValueError: ambiguous truth value），须用 len() 或 is None。
    """
    if poly is None or ratio <= 0:
        return [[int(p[0]), int(p[1])] for p in poly] if poly is not None else []
    try:
        import numpy as np
        p = np.asarray(poly, dtype=np.float32)
        if p.ndim != 2 or p.shape[0] < 3:
            return [[int(pt[0]), int(pt[1])] for pt in p]
        cx = float(p[:, 0].mean())
        cy = float(p[:, 1].mean())
        shrunk = p + (np.array([cx, cy], dtype=np.float32) - p) * ratio
        return [[int(round(pt[0])), int(round(pt[1]))] for pt in shrunk]
    except Exception:
        return [[int(p[0]), int(p[1])] for p in poly]


def _ensure_valid_box(box):
    """校验并修复文本块 box，保证交给 Umi-OCR 的框不会是退化框。

    退化框（四点完全重合、零宽或零高，如全零兜底框 [[0,0]]x4、极小 det 噪点框
    经收缩+整数化塌缩）会让 Umi-OCR「多栏-自然段」的 GapTree 间隙树抛
    IndexError（实证见 test_tbpu_compat.py F/F2，issue #13）。

    返回值：
      - 结构合法的框：原样返回（不改变正常框的形状）；
      - 塌缩但坐标合法的框：扩展为同中心的 1x1 以上包围盒；
      - 结构非法（点数/坐标异常）：返回 None，调用方应跳过该块。
    """
    try:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        pts = []
        for p in box:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                return None
            x, y = float(p[0]), float(p[1])
            if x != x or y != y or x in (float("inf"), float("-inf")) \
                    or y in (float("inf"), float("-inf")):
                return None
            pts.append((x, y))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if x1 - x0 < 1 or y1 - y0 < 1:
            # 塌缩框：扩展为 ≥1x1 的包围盒（视觉上仍是原地的一个点，但结构合法）
            if x1 - x0 < 1:
                pad = (1 - (x1 - x0)) / 2.0
                x0, x1 = x0 - pad, x1 + pad
            if y1 - y0 < 1:
                pad = (1 - (y1 - y0)) / 2.0
                y0, y1 = y0 - pad, y1 + pad
            return [[int(round(x0)), int(round(y0))], [int(round(x1)), int(round(y0))],
                    [int(round(x1)), int(round(y1))], [int(round(x0)), int(round(y1))]]
        return box
    except Exception:
        return None


def _validate_rec_polys(rec_polys, dt_polys, texts):
    """校验 rec_polys 是否为原图坐标，决定是否优先使用。

    paddleocr 主流版本中 rec_polys 与 dt_polys 同为原图坐标且数值一致，
    应优先使用 rec_polys（识别阶段对齐后的框，更贴字）。
    但少数版本可能把 rec_polys 输出为裁剪/透视变换后的局部框，此时坐标
    范围与 dt_polys 差异显著，必须回退 dt_polys，否则 box 会指向错误位置。

    校验规则：
      1. 三者长度一致；
      2. rec_polys / dt_polys 形状一致；
      3. 二者整体 bbox 的宽高比在 [0.8, 1.2] 区间（同一坐标系）。

    注意：rec_polys / dt_polys 可能是 numpy 数组，不能直接 `if not rec_polys`
    判空（触发 ValueError: ambiguous truth value），须用 is None / len() 判断。
    """
    if rec_polys is None or dt_polys is None or not texts:
        return False
    if len(rec_polys) == 0 or len(dt_polys) == 0:
        return False
    n = len(texts)
    if len(rec_polys) != n or len(dt_polys) != n:
        return False
    try:
        import numpy as np
        rp = np.asarray(rec_polys, dtype=np.float32)
        dp = np.asarray(dt_polys, dtype=np.float32)
        if rp.shape != dp.shape or rp.ndim != 3 or rp.shape[1:] != (4, 2):
            return False
        r_range = rp.max(axis=(0, 1)) - rp.min(axis=(0, 1))
        d_range = dp.max(axis=(0, 1)) - dp.min(axis=(0, 1))
        if np.any(d_range < 1):  # dt_polys 退化，无法比对
            return False
        scale = r_range / d_range
        if np.any(scale < 0.8) or np.any(scale > 1.2):
            return False
        return True
    except Exception:
        return False


class _NoInput(Exception):
    """识别命令中没有可用的输入（既无 image_path 也无 image_base64）。"""


_NO_SCALE = (1.0, 1.0)  # 坐标换算比例（原图坐标 / 送入识别的图像坐标）为 1，即未缩小


def _downscale_factor(height, width):
    """页面长边超过上限时的等比缩小比例（缩小后 / 原图）；不需要缩小时返回 1.0。"""
    long_side = max(int(height), int(width))
    if _max_det_side and long_side > _max_det_side:
        return float(_max_det_side) / long_side
    return 1.0


def _prepare_image(img):
    """按 _max_det_side 缩小过大的页面，返回 (图像, 坐标换算比例)。

    坐标换算比例为 (sx, sy)，即 原图坐标 = 缩小后图像坐标 * 比例；未缩小时为 (1.0, 1.0)。
    缩小后的页面在全部识别流程（OCR、表格、版面）中使用同一套坐标，输出前再统一换算回原图。
    """
    factor = _downscale_factor(img.shape[0], img.shape[1])
    if factor >= 1.0:
        return img, _NO_SCALE
    import cv2
    size = (max(int(round(img.shape[1] * factor)), 32), max(int(round(img.shape[0] * factor)), 32))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return small, (img.shape[1] / float(small.shape[1]), img.shape[0] / float(small.shape[0]))


def _scale_points(points, scale):
    """把点列表 [[x, y], ...] 从缩小后图像坐标换算回原图坐标并取整；未缩小时原样返回。"""
    if scale == _NO_SCALE or not isinstance(points, (list, tuple)):
        return points
    return [[int(round(p[0] * scale[0])), int(round(p[1] * scale[1]))] for p in points]


def _scale_xyxy(box, scale):
    """把 [x1, y1, x2, y2] 从缩小后图像坐标换算回原图坐标；未缩放或结构不符时原样返回。"""
    if scale == _NO_SCALE or not isinstance(box, (list, tuple)) or len(box) != 4 \
            or not all(isinstance(v, (int, float)) for v in box):
        return box
    return [int(round(box[0] * scale[0])), int(round(box[1] * scale[1])),
            int(round(box[2] * scale[0])), int(round(box[3] * scale[1]))]


def _load_input(cmd):
    """解析识别命令的输入，返回 (input_data, input_desc, scale)。

    - image_path：长边不超过检测尺寸上限时原样返回路径，由 paddlex 读图；超过上限的
      页面在这里读入并缩小，以数组形式交给 paddlex。读不到图片尺寸时（例如不是
      常见的图片格式）也原样返回路径。
    - image_base64：在内存中解码为 BGR 数组后直接交给 paddlex，不写临时文件。
      paddlex 的 ReadImage 对 numpy 数组原样透传；这里用的 IMREAD_COLOR 与它
      按路径读图时的参数相同，所以两种输入的识别结果一致。表格模式下同一条
      命令里的 OCR 与表格管道共用这一个数组，图片只解码一次。
    input_desc 只用于提示文本：路径输入为路径本身，base64 输入为 "image_base64"。
    scale 是坐标换算比例（见 _prepare_image），调用方负责把输出坐标换算回原图。
    """
    if "image_path" in cmd:
        path = cmd["image_path"]
        try:
            from PIL import Image
            with Image.open(path) as im:
                width, height = im.size
        except Exception:
            return path, path, _NO_SCALE
        if _downscale_factor(height, width) >= 1.0:
            return path, path, _NO_SCALE
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return path, path, _NO_SCALE
        img, scale = _prepare_image(img)
        return img, path, scale
    if "image_base64" in cmd:
        import cv2
        import numpy as np
        img_bytes = base64.b64decode(cmd["image_base64"])
        img = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("image_base64 无法解码为图片（格式不受支持或数据已损坏）")
        img, scale = _prepare_image(img)
        return img, "image_base64", scale
    raise _NoInput()


def run_ocr(cmd):
    global _ocr, _recognizer, _page_count, _table_no_table_streak
    if _ocr is None and _recognizer is None:
        if _init_args is None:
            return {"code": 901, "data": "引擎未初始化"}
        # 上一次重建可能因内存不足失败。这里做懒恢复：冷却期内直接返回真实错误，
        # 冷却过后再试一次，避免整篇文档后续页面永久停在 901。
        if time.monotonic() < _engine_recovery_retry_after:
            detail = _last_rebuild_error or "未知错误"
            return {"code": 902, "data": f"OCR 引擎未初始化，自动恢复冷却中。上次重建失败：{detail}"}
        print("[ppocr_v6] OCR engine missing; attempting recovery", file=sys.stderr, flush=True)
        if not _rebuild_ocr():
            detail = _last_rebuild_error or "未知错误"
            return {"code": 902, "data": f"OCR 引擎未初始化，自动恢复失败：{detail}"}

    # 表格管道生命周期管理（顶层检查）：空闲超时销毁。放在顶层即使用户已关闭
    # 表格开关，也能释放残留的表格管道显存（约 0.6GB）。
    if _table_pipe is not None and (time.monotonic() - _table_last_used) >= _TABLE_IDLE_TIMEOUT:
        _destroy_table_pipeline("idle %.0fs" % _TABLE_IDLE_TIMEOUT, set_cooldown=False)
    # 版面模型同理：空闲超时销毁，用户关闭开关后也能释放其占用的内存/显存
    if _layout_model is not None and (time.monotonic() - _layout_last_used) >= _LAYOUT_IDLE_TIMEOUT:
        _destroy_layout_model("idle %.0fs" % _LAYOUT_IDLE_TIMEOUT)

    # 周期性重建 ORT session：按后端选阈值，释放 arena 中随输入形状累积的缓冲。
    # DirectML 每 30 页重建，归还 DmlExecutionProvider pooled allocator 池化的 DX12 堆
    # （解决 DML 下显存持续增大、不回收）；CUDA / CPU 每 50 页重建一次（阈值由来见
    # _REBUILD_PAGE_THRESHOLD 的说明），分别释放 BFC arena / ORT CPU arena。
    _page_count += 1
    _rebuild_threshold = _REBUILD_PAGE_THRESHOLD_DML if _gpu_backend == "directml" else _REBUILD_PAGE_THRESHOLD
    if _page_count >= _rebuild_threshold:
        if not _rebuild_ocr():
            detail = _last_rebuild_error or "未知错误"
            return {"code": 902, "data": f"ORT 引擎周期重建失败：{detail}"}

    # BFC arena 失败时自动重建并重试一次。
    # attempt=1 失败 → 重建 session → attempt=2 重跑；attempt=2 再失败则报错。
    for attempt in (1, 2):
        try:
            input_data, input_desc, scale = _load_input(cmd)

            if _det:
                result = list(_ocr.predict(input_data))
            else:
                result = list(_recognizer.predict(input_data))

            # 解析结果，兼容 det（复数字段）与 rec-only（单数字段）两种输出
            data_list = []
            for page in result:
                if page is None:
                    continue
                texts = _get(page, "rec_texts", None)
                scores = _get(page, "rec_scores", None)
                rec_polys = _get(page, "rec_polys", None)
                dt_polys = _get(page, "dt_polys", None)
                if texts is None:
                    # rec-only 模式：单数标量
                    text = _get(page, "rec_text", None)
                    if text is None:
                        continue
                    texts = [text]
                    scores = [_get(page, "rec_score", 0.0)]
                    polys = None
                else:
                    scores = scores or []
                    # A2: 优先 rec_polys（识别阶段对齐后的框，更贴字），但需校验
                    #     其与 dt_polys 处于同一原图坐标系；不一致则回退 dt_polys，
                    #     防止某些 paddleocr 版本把 rec_polys 输出为局部裁剪框
                    # 注意：rec_polys / dt_polys 可能是 numpy 数组，不能用 `if rec_polys`
                    # 判空（触发 ValueError），须用 is not None + len() 判断
                    if rec_polys is not None and _validate_rec_polys(rec_polys, dt_polys, texts):
                        polys = rec_polys
                    else:
                        polys = dt_polys
                for i, text in enumerate(texts):
                    score = float(scores[i]) if i < len(scores) else 0.0
                    # 过滤空/纯空白文本块：det 在（近）空白页上可能检出框但 rec 返回
                    # 空字符串，原样输出会触发 Umi-OCR「多栏-自然段」后处理崩溃
                    # （linePreprocessing 过滤空文本块后 median 空列表抛 StatisticsError，
                    # issue #13）。过滤后空白页自然落入下方 code 101 分支，
                    # Umi-OCR 对空结果跳过 tbpu 后处理，不再崩溃。
                    if text is None or not str(text).strip():
                        continue
                    # 低分过滤（仅 det 路径）：det 在（近）空白页检出的噪点框，rec 常返回
                    # 低分垃圾字符（"|"、"。"等），对齐官方 PaddleOCR-json 的
                    # drop_score=0.5 行为（issue #13）。rec-only 为用户显式单行识别，不过滤。
                    if _det and score < _drop_score:
                        continue
                    if polys is not None and i < len(polys):
                        poly = polys[i]
                        # A1: 向重心内缩，抵消 DBNet expand_ratio，让 box 更贴字
                        box = _shrink_poly(poly, _shrink_ratio)
                    else:
                        box = [[0, 0], [0, 0], [0, 0], [0, 0]]
                    # 退化框校验/修复：全零兜底框或极小 det 框经收缩+整数化后四点重合，
                    # 会让 Umi-OCR「多栏-自然段」的 GapTree 抛 IndexError（issue #13）。
                    box = _ensure_valid_box(box)
                    if box is None:
                        continue
                    data_list.append({"box": box, "text": text, "score": score})

            # 表格识别开关开启且格式非"关闭"：检测表格，输出格式文本并过滤表格区内重复文本
            if _table_mode and _table_format != "off":
                # 销毁冷却期内跳过自动检测，避免"销毁-重建"抖动（显式 run_table 不受此限）
                if _table_pipe is None and time.monotonic() < _table_destroy_cooldown_until:
                    table_blocks, table_polys = None, None
                else:
                    table_blocks, table_polys = _run_ocr_with_table(input_data)
                if table_blocks:
                    import numpy as _np
                    for item in data_list:
                        if not table_polys:
                            break
                        try:
                            pts = _np.asarray(item.get("box"), dtype=float)
                            if pts.ndim == 2 and pts.shape[0] >= 3:
                                cx = float(pts[:, 0].mean())
                                cy = float(pts[:, 1].mean())
                                if any(_point_in_poly(cx, cy, p) for p in table_polys):
                                    item["_drop"] = True
                        except Exception:
                            pass
                    data_list = [i for i in data_list if not i.get("_drop")]
                    # 表格块按位置插入（按 bbox 中心 y 排序），与普通文本混排
                    data_list.extend(table_blocks)
                    data_list.sort(key=lambda i: _block_center_y(i))
                    _table_no_table_streak = 0  # 检测到表格，重置连续无表格计数
                elif _table_pipe is not None:
                    # 无表格（管道仍存在）：累加连续无表格计数，达阈值则销毁释放显存
                    _table_no_table_streak += 1
                    if _table_no_table_streak >= _TABLE_NO_TABLE_LIMIT:
                        _destroy_table_pipeline(
                            "no-table streak %d" % _TABLE_NO_TABLE_LIMIT, set_cooldown=True)

            # 版面阅读顺序：按 PP-DocLayoutV4 给出的区域名次重排文本块。版面分析失败时
            # 保持原有输出（降级为普通识别），不影响识别本身。
            if _layout_mode and data_list:
                regions = _run_layout_regions(input_data)
                if regions:
                    data_list = _reorder_by_layout(data_list, regions)
                    print(f"[ppocr_v6] layout mode: {len(regions)} region(s), "
                          f"{len(data_list)} block(s) reordered", file=sys.stderr, flush=True)

            if not data_list:
                return {"code": 101, "data": f'No text found in image. Path:"{input_desc}"'}
            # 页面被缩小过时，把所有文本块 / 表格块的坐标换算回原图
            for item in data_list:
                item["box"] = _scale_points(item.get("box"), scale)
            return {"code": 100, "data": data_list}
        except _NoInput:
            return {"code": 403, "data": "No valid tasks."}
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            # BFC arena 显存池碎片化：rec 模型的 MatMul/Softmax 等大块节点
            # 需要连续显存，但 arena 被前面页的 buffer 占满找不到空间。
            # 关键字：BFCArena / AllocateRawInternal / "Available memory of"
            is_bfc = ("bfcarena" in low or "allocaterawinternal" in low
                      or "available memory of" in low)
            if is_bfc:
                if attempt == 1:
                    # 重建 session 释放整个 arena，然后重试当前页
                    if _rebuild_ocr():
                        continue  # 进入 attempt=2 重跑
                    detail = _last_rebuild_error or "未知错误"
                    return {"code": 902,
                            "data": "ORT 显存池碎片化，引擎重建失败。请降低'识别批处理数'后重试。"
                                    f"重建错误：{detail}"}
                return {"code": 902,
                        "data": "ORT 显存池碎片化，已重建引擎仍失败。请降低'识别批处理数'后重试。"}
            # NumPy / OpenCV 的主机内存分配失败不会命中 BFC 关键字，但同样可能通过
            # 销毁并重建引擎释放 ORT arena 后恢复。首次出现时重建并重试当前页一次。
            is_host_oom = ("unable to allocate" in low or "insufficient memory" in low
                           or "outofmemoryerror" in low or "std::bad_alloc" in low)
            is_gpu_oom = "bad allocation" in low or "out of memory" in low
            if is_host_oom or is_gpu_oom:
                if attempt == 1 and _rebuild_ocr():
                    continue
                # 提示按错误的来源选择：命中显存关键字仍提示显存不足，只有主机内存
                # 分配失败（NumPy / OpenCV）才提示系统内存不足
                if is_gpu_oom:
                    data = "GPU 显存不足（bad allocation）。请降低'识别批处理数'后重试。"
                else:
                    data = ("系统内存不足（NumPy/OpenCV 分配失败）。请降低'识别批处理数'和"
                            "'CPU线程数'，或增加 Windows 虚拟内存。")
                if attempt == 1:
                    data += f"引擎重建失败：{_last_rebuild_error or '未知错误'}"
                else:
                    data += "已重建引擎并重试，仍然失败。"
                return {"code": 902, "data": data}
            if _is_cudnn_error(low):
                # cuDNN 执行失败：通常是 cuDNN/CUDA 版本与显卡驱动不兼容，
                # 或 cuDNN 9.x FE 图 API 在特定 GPU 架构上不支持。
                # 仍在使用 HEURISTIC 时，先退回 DEFAULT 并重试当前页一次
                # （见 _fallback_conv_algo）；已退回过则提示用户关闭 GPU 加速或更新驱动。
                if attempt == 1 and _fallback_conv_algo("inference"):
                    continue
                return {
                    "code": 902,
                    "data": "GPU cuDNN 执行失败。请在插件设置中关闭'GPU加速'后重试，"
                    "或更新显卡驱动到最新版。详情：" + e.__class__.__name__,
                }
            return {"code": 902, "data": f"OCR 异常: {e}"}
        finally:
            _cleanup_gpu_memory()


def _patch_table_deps():
    """绕过 paddlex 的 `paddlex[ocr]` 全量 extra 依赖检查（表格识别仅需已在环境中的
    onnxruntime + 官方 ONNX 模型，无需补齐 pip 组件大全家桶）。

    paddlex 的 table_recognition 管道在 __init__ 时执行 require_extra("ocr")，
    要求 EXTRAS['ocr'] 全部 ~20 个包都可用（含 scikit-learn/scipy/lxml/openpyxl 等），
    否则直接抛 DependencyError。这些包与表格识别（PP-DocLayout_plus-L 布局 +
    SLANet_plus 结构识别 + PP-OCRv6 det/rec）的实际推理无关。

    这里仅把 "ocr" 这个 extra 的检查结果豁免为 True，其余 extra（如 "genai"）
    保持原逻辑。仅在 first 表格调用前执行一次，且幂等。
    """
    global _patched_table_deps
    if _patched_table_deps:
        return
    try:
        import paddlex.utils.deps as _deps
        _orig = _deps.is_extra_available.__wrapped__  # 解开 lru_cache 拿到原函数
        def _is_extra_available(extra):
            if extra == "ocr":
                return True
            return _orig(extra)
        _deps.is_extra_available = _is_extra_available
        _patched_table_deps = True
        print("[ppocr_v6] table pipeline: paddlex[ocr] extra check bypassed "
              "(deps verified at import time)", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[ppocr_v6] WARNING: failed to patch paddlex deps check: {e}",
              file=sys.stderr, flush=True)


def _destroy_table_pipeline(reason, set_cooldown=True):
    """销毁表格识别管道，释放其占用的显存（约 0.6GB）。

    set_cooldown=True（连续无表格销毁）时设 30 秒冷却期，期间自动检测路径不重建
    管道，避免"销毁-重建"抖动；set_cooldown=False（空闲销毁 / 引擎重建）不设冷却，
    下一张含表格的图片可立即重建检测。销毁原因输出到 stderr 便于用户确认。
    """
    global _table_pipe, _table_no_table_streak, _table_destroy_cooldown_until
    if _table_pipe is None:
        return
    _table_pipe = None
    _table_no_table_streak = 0
    gc.collect()
    _cleanup_gpu_memory()
    if set_cooldown:
        _table_destroy_cooldown_until = time.monotonic() + _TABLE_DESTROY_COOLDOWN
        print(f"[ppocr_v6] table pipeline destroyed ({reason}), "
              f"cooldown {_TABLE_DESTROY_COOLDOWN:.0f}s", file=sys.stderr, flush=True)
    else:
        print(f"[ppocr_v6] table pipeline destroyed ({reason}), no cooldown",
              file=sys.stderr, flush=True)


def _get_table_pipeline():
    """懒加载 paddlex table_recognition 管道（v1：布局 + SLANet_plus + PP-OCRv6）。

    模型组合（全部为官方 ONNX 包，无额外 pip 依赖）：
      - LayoutDetection:   PP-DocLayout_plus-L（页面布局，含 table 区域检测）
      - TableStructure:    SLANet_plus（表格结构识别 → HTML）
      - GeneralOCR 子管道: PP-OCRv6 det + rec（识别单元格文本，尺寸跟随 OCR 配置）
    关闭 doc_preprocessor（弯曲矫正/方向分类，v1 已确认不实例化其 LCNet 模型），
    与现有的轻量 OCR 路径一致。
    复用 init_ocr 时的 engine_config（CUDA/DirectML/CPU 全兼容）。
    """
    global _table_pipe, _table_last_used
    if _table_pipe is not None:
        _table_last_used = time.monotonic()  # 复用时刷新，驱动空闲超时计数
        return _table_pipe
    _patch_table_deps()
    from paddlex import create_pipeline
    from paddlex.inference import load_pipeline_config

    cfg = load_pipeline_config("table_recognition")
    cfg["use_doc_preprocessor"] = False
    cfg["use_doc_orientation_classify"] = False
    cfg["use_doc_unwarping"] = False
    cfg["SubModules"]["LayoutDetection"]["model_name"] = "PP-DocLayout_plus-L"
    det_model = f"PP-OCRv6_{_table_model_size}_det"
    rec_model = f"PP-OCRv6_{_table_model_size}_rec"
    cfg["SubPipelines"]["GeneralOCR"]["SubModules"]["TextDetection"]["model_name"] = det_model
    cfg["SubPipelines"]["GeneralOCR"]["SubModules"]["TextRecognition"]["model_name"] = rec_model

    # 复用 OCR 路径的引擎配置（onnxruntime + 当前 device/GPU 后端）
    engine, engine_config = _select_engine(_use_gpu, _getattr(_init_args, "cpu_threads", None), _table_model_size)
    kwargs = {"config": cfg, "engine": engine}
    if engine == "onnxruntime":
        # DirectML 场景：_select_engine 已把 device_type 置为 "cpu"，直接复用即可
        kwargs["engine_config"] = engine_config
        kwargs["device"] = "cpu" if _gpu_backend == "directml" else None
    print(f"[ppocr_v6] creating table pipeline (layout+SLANet_plus+{det_model}/{rec_model}, "
          f"engine={engine})...", file=sys.stderr, flush=True)
    _table_pipe = create_pipeline(**kwargs)
    _table_last_used = time.monotonic()  # 创建时记录，作为空闲计时的起点
    print("[ppocr_v6] table pipeline ready.", file=sys.stderr, flush=True)
    return _table_pipe


def _getattr(obj, name, default=None):
    return getattr(obj, name, default) if obj is not None else default


def _collect_table_results(page):
    """把 paddlex page 结果整理为统一 JSON：{code, data:{html, tables}}。

    paddlex 输出结构（SDKResult.json 的 res 字段）：
      layout_det_res:  {boxes: [{label, score, coordinate}]}
      table_res_list:  [{pred_html, cell_box_list, table_ocr_pred}]
    这里输出与 PaddleOCR-json 兼容的外层协议，data 内含：
      html  : 所有表格的 <table>...</table> 片段拼接（不含 <html><body> 包装）
      tables: [{html, box, cells}] 每个表格的原图坐标 box 与单元格文字列表
    """
    res = page.json.get("res", {}) if hasattr(page, "json") else page
    layout = res.get("layout_det_res", {}) or {}
    table_list = res.get("table_res_list", []) or []
    tables = []
    full_html = ""
    for t in table_list:
        pred_html = t.get("pred_html", "")
        # 去掉 paddlex 的 <html><body> 外包装，仅保留表格本体，便于直接嵌入
        body = pred_html
        for _ in range(4):  # <html><body> 最多两层包装，循环剥到不再变化为止
            changed = False
            for tag in ("body", "html"):
                open_tag = f"<{tag}>"
                close_tag = f"</{tag}>"
                if body.lower().startswith(open_tag) and body.lower().endswith(close_tag):
                    body = body[len(open_tag):-len(close_tag)]
                    changed = True
            if not changed:
                break
        cells = []
        cell_boxes = t.get("cell_box_list", []) or []
        ocr_pred = t.get("table_ocr_pred", {}) or {}
        rec_texts = ocr_pred.get("rec_texts", []) if isinstance(ocr_pred, dict) else []
        rec_polys = ocr_pred.get("rec_polys", []) if isinstance(ocr_pred, dict) else []
        # 按空间匹配：把每个 OCR 文本归入其中心点所在的单元格（cell 为 [x1,y1,x2,y2]）
        for cb in cell_boxes:
            cells.append({"box": list(cb), "text": ""})
        if cells and rec_texts:
            import numpy as np
            for i, txt in enumerate(rec_texts):
                poly = rec_polys[i] if i < len(rec_polys) else None
                if poly is None or not len(poly):
                    continue
                pts = np.asarray(poly, dtype=np.float32)
                if pts.ndim != 2 or pts.shape[0] < 2:
                    continue
                cx = float(pts[:, 0].mean())
                cy = float(pts[:, 1].mean())
                for cell in cells:
                    b = cell["box"]
                    if len(b) == 4 and b[0] - 1 <= cx <= b[2] + 1 and b[1] - 1 <= cy <= b[3] + 1:
                        if cell["text"]:
                            cell["text"] += "\n"
                        cell["text"] += txt
                        break
        tables.append({
            "html": body,
            "box": t.get("bbox", []),
            "cells": cells,
        })
        full_html += body
    return {
        "html": full_html,
        "tables": tables,
    }


def _html_to_tsv(html):
    """把 <table> HTML 源码转成 TSV（制表符分隔）文本。

    每行一个 <tr>，行内单元格用制表符分隔；剥离单元格内嵌标签与 HTML 实体。
    供「表格输出格式=TSV」时输出，粘贴到 Excel/WPS 可直接成表。
    """
    import re
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I)
    lines = []
    for row in rows:
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S | re.I)
        line = []
        for c in cells:
            c = re.sub(r"<[^>]+>", "", c)
            for ent, rep in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"),
                             ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'")):
                c = c.replace(ent, rep)
            line.append(c.strip())
        lines.append("\t".join(line))
    return "\n".join(lines)


def _point_in_poly(px, py, poly):
    """射线法判断点是否在多边形内（表格区域过滤用）。"""
    if poly is None or len(poly) < 3:
        return False
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i][0], poly[i][1]
        x2, y2 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        if (y1 > py) != (y2 > py):
            x_cross = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_cross:
                inside = not inside
    return inside


def _block_center_y(item):
    """文本块 bbox 中心 y（按行序混排表格块与普通文本时排序用）。"""
    box = item.get("box") or []
    try:
        if len(box) == 4 and isinstance(box[0], (list, tuple)) and len(box[0]) == 2:
            return sum(p[1] for p in box) / 4.0
    except Exception:
        pass
    return 0.0


def _run_ocr_with_table(input_data):
    """表格识别开关开启时：对图片做表格检测。

    若检测到表格，返回 (表格文本块列表, 表格区域多边形列表)；否则返回 (None, None)。
    表格块 text 为所选格式（html/tsv）拼接文本，box 为该表格区域 4 点坐标。
    调用方负责过滤落在表格区域内的普通 OCR 文本块，避免重复输出。
    """
    global _table_pipe
    try:
        try:
            pipe = _get_table_pipeline()
        except Exception as e:
            print(f"[ppocr_v6] table pipeline init failed: {e}", file=sys.stderr, flush=True)
            return None, None
        t_result = list(pipe.predict(input_data))
        if not t_result:
            return None, None
        data = _collect_table_results(t_result[0])
        tables = data.get("tables", [])
        if not tables:
            return None, None
        # 表格区域坐标来自 layout_det_res（label 含 "table"），table_res_list 本身无 bbox
        page = t_result[0]
        res = page.json.get("res", {}) if hasattr(page, "json") else page
        layout = res.get("layout_det_res", {}) or {}
        table_boxes = [
            b.get("coordinate", []) for b in (layout.get("boxes", []) or [])
            if str(b.get("label", "")).lower().startswith("table")
        ]
        blocks = []
        table_polys = []
        for i, t in enumerate(tables):
            fmt = _table_format
            if fmt == "tsv":
                text = _html_to_tsv(t.get("html", ""))
            else:
                text = t.get("html", "")
            if not text.strip():
                continue
            # 优先 layout 表格区域坐标；转成 4 点多边形供协议输出
            box = t.get("box") or []
            if i < len(table_boxes):
                box = table_boxes[i] or box
            pts = []
            if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                x1, y1, x2, y2 = (float(v) for v in box)
                pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            elif len(box) == 4 and isinstance(box[0], (list, tuple)) and len(box[0]) == 2:
                pts = [[int(p[0]), int(p[1])] for p in box]
            # 校验 box 结构：layout 未给出合法区域时跳过该表格块，
            # 避免空 box 在 Umi-OCR mission_doc 坐标换算时触发 IndexError（issue #13）
            if len(pts) != 4:
                continue
            blocks.append({"box": pts, "text": text, "score": 1.0, "is_table": True})
            if pts:
                table_polys.append(pts)
        if not blocks:
            return None, None
        print(f"[ppocr_v6] table mode: {len(blocks)} table(s) detected, format={_table_format}",
              file=sys.stderr, flush=True)
        return blocks, table_polys
    except Exception as e:
        print(f"[ppocr_v6] table mode skipped: {e}", file=sys.stderr, flush=True)
        return None, None


def run_table(cmd):
    """执行表格识别命令：{"image_path": "...", "table": true}。

    输入与 run_ocr 兼容（image_path / image_base64 二选一），输出：
      {"code": 100, "data": {"html": ..., "tables": [...]}}
    """
    global _table_pipe
    try:
        try:
            pipe = _get_table_pipeline()
        except Exception as e:
            return {"code": 902, "data": f"表格识别初始化失败: {e}"}
        try:
            input_data, input_desc, scale = _load_input(cmd)
            result = list(pipe.predict(input_data))
            if not result:
                return {"code": 101, "data": f'No table found in image. Path:"{input_desc}"'}
            data = _collect_table_results(result[0])
            if not data["html"]:
                return {"code": 101, "data": f'No table found in image. Path:"{input_desc}"'}
            for table in data["tables"]:        # 页面被缩小过时，坐标换算回原图
                table["box"] = _scale_points(table.get("box"), scale)
                for cell in table["cells"]:
                    cell["box"] = _scale_xyxy(cell.get("box"), scale)
            return {"code": 100, "data": data}
        finally:
            _cleanup_gpu_memory()
    except _NoInput:
        return {"code": 403, "data": "No valid tasks."}
    except Exception as e:
        return {"code": 902, "data": f"表格识别异常: {e}"}


def _paddlex_version():
    """已安装的 paddlex 版本 (major, minor)；取不到时返回 (0, 0)。"""
    try:
        import importlib.metadata as _md
        return tuple(int(p) for p in _md.version("paddlex").split(".")[:2])
    except Exception:
        return (0, 0)


def _destroy_layout_model(reason):
    """销毁版面分析模型，释放其占用的内存/显存。"""
    global _layout_model
    if _layout_model is None:
        return
    _layout_model = None
    gc.collect()
    _cleanup_gpu_memory()
    print(f"[ppocr_v6] layout model destroyed ({reason})", file=sys.stderr, flush=True)


def _get_layout_model():
    """懒加载 PP-DocLayoutV4 版面分析模型（与 OCR 共用引擎配置）。

    PP-DocLayoutV4 一次性给出页面上的版面区域（文档标题、段落标题、正文、表格、
    图片等 25 类）、每个区域的四点框和阅读顺序。模型自 paddlex 3.8.0 起提供，
    版本过旧时抛出带升级指引的异常，由调用方转成错误码。
    """
    global _layout_model, _layout_last_used
    if _layout_model is not None:
        _layout_last_used = time.monotonic()  # 复用时刷新，驱动空闲超时计数
        return _layout_model
    ver = _paddlex_version()
    if ver < _LAYOUT_MIN_PADDLEX:
        raise RuntimeError(
            "PP-DocLayoutV4 版面分析需要 paddleocr 3.8.0 及以上（当前 paddlex %d.%d.x），"
            "请重新运行 install.bat 升级后重试" % ver)
    from paddlex import create_model

    # 复用 OCR 路径的引擎配置（onnxruntime + 当前 CPU / GPU 后端）
    engine, engine_config = _select_engine(
        _use_gpu, _getattr(_init_args, "cpu_threads", None), _table_model_size)
    kwargs = {"engine": engine}
    if engine == "onnxruntime":
        # DirectML 场景：_select_engine 已把 device_type 置为 "cpu"，直接复用即可
        kwargs["engine_config"] = engine_config
        if _gpu_backend == "directml":
            kwargs["device"] = "cpu"
    print(f"[ppocr_v6] creating layout model (PP-DocLayoutV4, engine={engine})...",
          file=sys.stderr, flush=True)
    _layout_model = create_model("PP-DocLayoutV4", **kwargs)
    _layout_last_used = time.monotonic()  # 创建时记录，作为空闲计时的起点
    print("[ppocr_v6] layout model ready.", file=sys.stderr, flush=True)
    return _layout_model


def _collect_layout_results(page):
    """把 PP-DocLayoutV4 的单页结果整理为 {width, height, regions, deformation}。

    paddlex 输出结构（page.json 的 res 字段）：
      boxes: [{cls_id, label, score, coordinate: [x1,y1,x2,y2], quad: [[x,y]*4], order}]
      warp_params: [roll_deg, quadrant_conf, shear_deg, kx, ky]（页面形变预测）
    order 是模型给出的阅读顺序名次（从 1 开始）；表格、图片、页眉页脚等不参与阅读
    顺序的类别为 None。这里把有名次的区域排在前面并重新编号为 1..N，其余区域排在
    后面（保持模型给出的相对顺序），与 SimdPaddleOCR、py97 插件的输出约定一致。
    """
    res = page.json.get("res", {}) if hasattr(page, "json") else page
    regions = []
    for b in res.get("boxes", []) or []:
        label = str(b.get("label", ""))
        coord = b.get("coordinate") or []
        quad = b.get("quad")
        regions.append({
            "label": label,
            "label_zh": _LAYOUT_LABELS_ZH.get(label, label),
            "class_id": int(b.get("cls_id", -1)),
            "score": round(float(b.get("score", 0.0)), 4),
            "box": [int(round(float(v))) for v in coord] if len(coord) == 4 else [],
            "polygon": [[float(p[0]), float(p[1])] for p in quad] if quad else None,
            "order": b.get("order"),
        })
    ordered = sorted((r for r in regions if r["order"]), key=lambda r: r["order"])
    unordered = [r for r in regions if not r["order"]]
    for idx, r in enumerate(ordered, 1):
        r["order"] = idx
    width = height = 0
    try:
        img = page.get("input_img")
        height, width = int(img.shape[0]), int(img.shape[1])
    except Exception:
        pass
    warp = res.get("warp_params")
    return {
        "width": width,
        "height": height,
        "regions": ordered + unordered,
        "deformation": [float(v) for v in warp] if isinstance(warp, (list, tuple)) else None,
    }


def _run_layout_regions(input_data):
    """对图片做版面分析，返回按阅读顺序排列的区域列表；失败时返回 None。

    供「版面阅读顺序」开关使用：失败只意味着退回普通识别的输出顺序，不报错。
    """
    global _layout_model
    try:
        try:
            model = _get_layout_model()
        except Exception as e:
            print(f"[ppocr_v6] layout model init failed: {e}", file=sys.stderr, flush=True)
            return None
        result = list(model.predict(input_data))
        if not result:
            return None
        return _collect_layout_results(result[0])["regions"] or None
    except Exception as e:
        print(f"[ppocr_v6] layout analysis skipped: {e}", file=sys.stderr, flush=True)
        return None


def run_layout(cmd):
    """执行版面分析命令：{"image_path" 或 "image_base64", "layout": true}。

    输入与 run_ocr 兼容，输出：
      {"code": 100, "data": {"width", "height", "regions": [...], "deformation"}}
    regions 按阅读顺序排列，每项含 label / label_zh / class_id / score / box /
    polygon / order（见 _collect_layout_results）。
    """
    try:
        try:
            model = _get_layout_model()
        except Exception as e:
            return {"code": 902, "data": f"版面分析初始化失败: {e}"}
        try:
            input_data, input_desc, scale = _load_input(cmd)
            result = list(model.predict(input_data))
            data = _collect_layout_results(result[0]) if result else None
        finally:
            _cleanup_gpu_memory()
        if not data or not data["regions"]:
            return {"code": 101,
                    "data": f'No layout region found in image. Path:"{input_desc}"'}
        if scale != _NO_SCALE:      # 页面被缩小过时，区域坐标与页面尺寸换算回原图
            for region in data["regions"]:
                region["box"] = _scale_xyxy(region.get("box"), scale)
                region["polygon"] = _scale_points(region.get("polygon"), scale)
            data["width"] = int(round(data["width"] * scale[0]))
            data["height"] = int(round(data["height"] * scale[1]))
        print(f"[ppocr_v6] layout: {len(data['regions'])} region(s)", file=sys.stderr, flush=True)
        return {"code": 100, "data": data}
    except _NoInput:
        return {"code": 403, "data": "No valid tasks."}
    except Exception as e:
        return {"code": 902, "data": f"版面分析异常: {e}"}


def _center(box):
    """4 点框的中心点 (x, y)；结构不合法时返回 None。"""
    try:
        if len(box) == 4 and all(len(p) == 2 for p in box):
            return (sum(p[0] for p in box) / 4.0, sum(p[1] for p in box) / 4.0)
    except Exception:
        pass
    return None


def _reorder_by_layout(data_list, regions):
    """按版面阅读顺序重排文本块，并给落入版面区域的文本块标注 "layout" 类别。

    整页只做一次 OCR，再按文本块中心点把它归入所在的版面区域（区域重叠时优先
    归入参与阅读顺序的区域，其次取面积最小的），不逐区域重复识别。

    排序键为 (名次, 中心 y)：
      - 所在区域有名次：直接用该名次；
      - 所在区域无名次（表格、图片、页眉页脚等），或文本块落在所有区域之外：
        取「中心点位于它上方且有名次的区域数」再加 0.5，即插到第 k 个区域之后。
    排序是稳定的，同一名次内保持原有顺序。
    """
    ordered = [r for r in regions if r.get("order") and len(r.get("box") or []) == 4]
    center_ys = [(r["box"][1] + r["box"][3]) / 2.0 for r in ordered]

    def fallback_rank(cy):
        return sum(1 for y in center_ys if y < cy) + 0.5

    for item in data_list:
        c = _center(item.get("box"))
        if c is None:
            item["_rank"] = (float("inf"), 0.0)
            continue
        hits = [r for r in regions
                if len(r.get("box") or []) == 4
                and r["box"][0] <= c[0] <= r["box"][2] and r["box"][1] <= c[1] <= r["box"][3]]
        if hits:
            best = min(hits, key=lambda r: (not r.get("order"),
                                            (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1])))
            item["layout"] = best.get("label")
            rank = best.get("order") or fallback_rank(c[1])
        else:
            rank = fallback_rank(c[1])
        item["_rank"] = (rank, c[1])
    data_list.sort(key=lambda i: i.get("_rank", (float("inf"), 0.0)))
    for item in data_list:
        item.pop("_rank", None)
    return data_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="")
    parser.add_argument("--det", type=lambda x: x.lower() == "true" if isinstance(x, str) else bool(x), default=None)
    parser.add_argument("--cls", type=lambda x: x.lower() == "true" if isinstance(x, str) else bool(x), default=None)
    parser.add_argument("--rec_batch_num", type=int, default=None)
    parser.add_argument("--limit_side_len", type=int, default=None)
    parser.add_argument("--use_gpu", type=lambda x: x.lower() == "true" if isinstance(x, str) else bool(x), default=False)
    parser.add_argument("--enable_mkldnn", default=None)
    parser.add_argument("--cpu_threads", type=int, default=None)
    parser.add_argument("--use_tensorrt", default=None)
    parser.add_argument("--precision", default=None)
    parser.add_argument("--gpu_id", type=int, default=None)
    parser.add_argument("--use_angle_cls", default=None)
    # A1: det 框内缩比例，抵消 DBNet expand_ratio，改善 PDF 文本层对齐。0=关闭
    parser.add_argument("--shrink_poly_ratio", type=float, default=0.0)
    parser.add_argument("--drop_score", type=float, default=0.5,
                        help="识别置信度阈值（仅 det 路径），低于该分数的文本块不输出，0=不过滤")
    # 表格识别（设置界面开关）：0/1 开启后 run_ocr 自动输出表格格式文本
    parser.add_argument("--table_mode", type=lambda x: str(x).lower() in ("1", "true", "yes", "on"), default=False)
    # 表格输出格式：html / tsv / off（off 等效于未开启）
    parser.add_argument("--table_format", type=str, default="html")
    # 版面阅读顺序（设置界面开关）：0/1 开启后 run_ocr 先做 PP-DocLayoutV4 版面分析，
    # 再按阅读顺序重排文本块
    parser.add_argument("--layout_mode", type=lambda x: str(x).lower() in ("1", "true", "yes", "on"), default=False)
    # 大页面检测尺寸上限（设置界面）：长边超过该值的页面先等比缩小再做检测，0=不缩小
    parser.add_argument("--max_det_side", type=int, default=2400)

    args, _ = parser.parse_known_args()

    try:
        init_ocr(args)
    except Exception as e:
        print(f"OCR init fail: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

    print("OCR init completed.", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({"code": 400, "data": "Invalid JSON"}, ensure_ascii=False), flush=True)
            continue
        if cmd.get("layout"):
            result = run_layout(cmd)
        elif cmd.get("table"):
            result = run_table(cmd)
        else:
            result = run_ocr(cmd)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
