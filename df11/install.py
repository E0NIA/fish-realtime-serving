"""Adds (or takes out) one hook at the end of vLLM's FlashInfer expert class. It does nothing unless FISH_DF11 is set.
python install.py            python install.py --remove"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "\n\n# >>> fish df11 >>>\n"
HOOK = f"""{MARK}import os as _os
if _os.environ.get("FISH_DF11"):
    import importlib.util as _iu
    _s = _iu.spec_from_file_location("fish_vllm_patch", {os.path.join(HERE, "vllm_patch.py")!r})
    _m = _iu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    _m.install(FlashInferCuteDSLSm90Experts, MoEActivation)
"""
root = os.path.dirname(importlib.util.find_spec("vllm").origin)
path = f"{root}/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_sm90_moe.py"
code = open(path, encoding="utf-8").read().split(MARK)[0]
if "--remove" not in sys.argv:
    code += HOOK
open(path, "w", encoding="utf-8").write(code)
print("removed from" if "--remove" in sys.argv else "installed into", path)
