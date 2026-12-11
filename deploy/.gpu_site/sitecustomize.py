# Container-only shim: LeRobot 0.7.1 (praxis policy) passes a torch>=2.8 inductor option at import time;
# the container has torch 2.7. Fall back to eager if torch.compile rejects its options.
try:
    import torch
    _orig = torch.compile
    def _safe_compile(*a, **k):
        try:
            return _orig(*a, **k)
        except RuntimeError:
            return a[0] if a else (lambda f: f)
    torch.compile = _safe_compile
except Exception:
    pass

try:  # torch 2.7 lacks FlexKernelOptions (only used for type hints by the unrelated praxis policy)
    import torch.nn.attention.flex_attention as _fa
    if not hasattr(_fa, "FlexKernelOptions"):
        _fa.FlexKernelOptions = dict
except Exception:
    pass
