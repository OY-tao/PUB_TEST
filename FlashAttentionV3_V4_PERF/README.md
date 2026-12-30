# FlashAttentionV3_V4_PERF

FlashAttention BWD（flash_attn_varlen_func）A5 平台 V3 / V4 性能用例集：

- `flash_attn_varlen_func_A5V3/`：V3 性能用例（executor 脚本、nodes yaml、用例集 JSON、性能报告 xlsx）
- `flash_attn_varlen_func_A5V4/`：V4 性能用例（同上）

## 关于 .partNN 分片

由于公司代理对单次 push 大小的限制（约 >48KB 拒绝），两个用例集 JSON 按每片 24KB 拆分上传，命名规则：`<原文件名>.part01`、`.part02`、…

## 还原

- 方式一（脚本）：在本目录执行 `python reassemble.py`，会在各分片所在目录生成 `<原文件名>.restored`，重命名回原文件名即可。
- 方式二（手动，Windows）：`copy /b all_fa_bwd_larges_v3_Perf.json.part01+all_fa_bwd_larges_v3_Perf.json.part02 all_fa_bwd_larges_v3_Perf.json`
