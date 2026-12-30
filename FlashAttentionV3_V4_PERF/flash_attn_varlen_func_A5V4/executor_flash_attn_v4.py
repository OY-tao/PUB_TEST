#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FA v4 perf DUT for accu-format cases (api_type=function_FlashAttnFuncA5V3).
Adapted from perf1/executor_flash_attn_v4.py to the accu case schema:
inputs q/k/v + cu_seqlens/max_seqlen/layout/softmax_scale/causal/window_size/softcap/deterministic.
init_by_input_data: one fwd via flash_attn_npu_4.flash_attn_varlen_func / flash_attn_func;
__call__: timed region = pure backward."""
import json as _json
import math
import torch
import torch_npu
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


def _as_bool(x, default=False):
    if x is None:
        return default
    if isinstance(x, (bool, int)):
        return bool(x)
    if isinstance(x, str):
        return x.strip().lower() in ("1", "true", "yes", "y")
    return default


def _as_float(x, default=0.0):
    if x is None:
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _as_window_size(ws):
    if ws is None:
        return (-1, -1)
    if isinstance(ws, (list, tuple)) and len(ws) == 2:
        try:
            return (int(ws[0]), int(ws[1]))
        except (TypeError, ValueError):
            return (-1, -1)
    return (-1, -1)


@register("function_FlashAttnFuncA5V3")
class ExecutorFlashAttnV4Perf(BaseApi):
    def __init__(self, task_result):
        super().__init__(task_result)
        self.inputs = None

    def init_by_input_data(self, input_data):
        k = dict(input_data.kwargs)
        if str(self.device) == "cpu":
            self.inputs = k
            return
        meta = _json.loads(self.task_result.case_config.aclnn_name)
        sq, sk = meta["sq"], meta["sk"]
        layout = str(k.get("layout") or meta.get("layout", "TND")).upper()
        cumq, cumk = [0], [0]
        for x in sq:
            cumq.append(cumq[-1] + x)
        for x in sk:
            cumk.append(cumk[-1] + x)
        from flash_attn_npu_4 import flash_attn_func, flash_attn_varlen_func
        q = k["q"].detach().clone().requires_grad_(True)
        key = k["k"].detach().clone().requires_grad_(True)
        v = k["v"].detach().clone().requires_grad_(True)
        scale = _as_float(k.get("softmax_scale"), 0.0) or (1.0 / math.sqrt(q.shape[-1]))
        causal = _as_bool(k.get("causal"), False)
        softcap = _as_float(k.get("softcap"), 0.0)
        det = _as_bool(k.get("deterministic"), False)
        win = _as_window_size(k.get("window_size"))
        if layout == "TND":
            cu_q = torch.tensor(cumq, dtype=torch.int32, device=q.device)
            cu_k = torch.tensor(cumk, dtype=torch.int32, device=q.device)
            out = flash_attn_varlen_func(q, key, v,
                                         cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                                         max_seqlen_q=max(sq), max_seqlen_k=max(sk),
                                         softmax_scale=scale, causal=causal,
                                         window_size=win, softcap=softcap, deterministic=det)
        else:
            out = flash_attn_func(q, key, v, softmax_scale=scale, causal=causal,
                                  window_size=win, softcap=softcap, deterministic=det)
        if isinstance(out, (tuple, list)):
            out = out[0]
        self.out = out
        g = torch.Generator(device="cpu")
        try:
            cid = int(self.task_result.case_config.id)
        except Exception:
            cid = 0
        g.manual_seed(cid)
        self.dy = (2.0 * (torch.rand(out.shape, generator=g) - 0.5)).to(out.dtype).to(out.device)
        self.qkv = (q, key, v)
        self.inputs = k

    def __call__(self, input_data, with_output=False):
        if str(self.device) == "cpu":
            return None
        q, key, v = self.qkv
        q.grad = key.grad = v.grad = None
        torch.autograd.backward(self.out, grad_tensors=self.dy, retain_graph=True)
        if with_output:
            return (q.grad, key.grad, v.grad)
        return None
