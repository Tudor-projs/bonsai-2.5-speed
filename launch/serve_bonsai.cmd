@echo off
rem Bonsai 2.5 27B (Q2_0) fast server for an AMD RX 9070 (gfx1201, 16 GB), Windows + ROCm 7.2: DFlash2 helper (block 16) + tree-16 checking.
rem Measured on our card: ~185 tok/s at short context with all switches below. The DAILY4B_* switches are engine options (see the README).
rem History of the speed work, newest first:

rem 11-28 09:1x: serve_b25_fast_q8fa.cmd + DAILY4B_FA_GQA8=20480 (above 20,480 keys the tree-check attention uses one 16-token x 8-head tile:
rem Bonsai's 6 heads per KV head read K/V once instead of twice; new 128-column config + two-pass Q staging, fattn.cu / fattn-mma-f16-d4b16.cuh,
rem backups *.pre_fagqa8_20261128). Engine bin_b25_1128fa8. Decode 16x4 -> 16x8 tile: 24k 184.3 -> 213.7, 32k 85.3 -> 95.9, 45k 74.2 -> 79.6,
rem 60k 80.5 -> 91.7 (7-16k: 16x8 was 1-4% slower -> threshold 20480). 16k-ctx quality vs reference: PPL +0.04% +-0.03%, same top 99.48%.

rem 11-28 00:3x: serve_b25_fast_q8.cmd + DAILY4B_FA_GQA4=4096 (tree-check attention in tiles of 4 query heads above 4096 keys: Bonsai's 6 heads
rem per KV head read K/V 2x instead of 3x). Engine bin_b25_1128fa. Conversation 0/7k/16k/60k 170.9/123.9/116.9/74.6 -> 169.7/132.0/126.9/81.2;
rem prompt reading unchanged. Not bit-exact at >4k context: 16k-context check PPL +0.08% +-0.05%, same top token 99.55% (llama.cpp's own kernel
rem differences: 99.38%). Short prompts (<4096 keys) identical to serve_b25_fast_q8.cmd (md5 0ba0d9ca).

rem 11-28: serve_b25_fast_b16.cmd + 8-bit activations for the 2-bit tree check (DAILY4B_Q8ACT=1, engine bin_b25_1128q8 = bin_b25_1127b +
rem the q8act ggml-hip.dll). 4-prompt spec 168.5 -> 184.5 tok/s (+9.5%, 3 interleaved rounds); conversation 0/7k/16k/60k 160.4/123.0/105.8/67.9 ->
rem 169.8/123.9/116.5/74.7 (stock llama.cpp Vulkan 52.6/50.9/48.4/39.3). NOT bit-exact (text md5 0ba0d9ca vs dbac05e6): perplexity +0.05% +-0.10%,
rem same top token 99.35% (llama.cpp's own big-batch kernels: 99.38%), program test 25/30 vs 24/30. serve_b25_fast_b16.cmd = exact fallback.

rem 11-27 evening: block-16 helper (r16 = refit copy retrained at block 16 from r1) + engine bin_b25_1127b (= bin_b25_1127 + CPU-side DLLs:
rem DAILY4B_TREE_DMAX, DAILY4B_SLOT_TOK) + the live-4B shared-queue package. 4-prompt spec 157.2 (serve_b25_fast_r1) -> 168.8 tok/s (+7.4%),
rem conversation 0/7k/16k/60k 151.7/120.7/103.8/67.2 -> 160.7/124.0/106.6/67.9; text md5 dbac05e6 identical, perplexity 9.8862 identical.
rem Keep DAILY4B_TREE=16 (32 rows: 4.6x slower check and different text). serve_b25_fast_r1.cmd unchanged = fallback.


rem 11-27: same as serve_b25_fast.cmd but the helper refit on Bonsai 2.5's own answers (runs\r1, LoRA merged, Q4_K_M):
rem 4-prompt spec 144.9 -> 154.0 tok/s (+6.3%), texts identical (md5 dbac05e6). Original helper untouched.
rem 11-27 later: engine bin_b25_1127 = bin_cfd + DPP warp reductions (bit-identical, perplexity identical): spec 155.9-156.3 tok/s.

rem Bonsai 2.5 27B fast server (2026-11-26 speed push; engine test copy bin_pqd, live 4B engine untouched). Exact: greedy texts identical.

rem 11-26 late: + faster 2-bit kernel (GGML_CUDA_DQ_CS) + copy fold: 4-prompt spec 128.5 -> ~146 tok/s. Earlier line:

rem 4-prompt spec 128.5 -> ~138.5 tok/s; conversation 0/7k/16k/60k 122.5/99.4/86.4/55.2 -> 129.9/106.2/91.9/57.6 (same-session pair).

set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%

set HIP_VISIBLE_DEVICES=0

set ROCR_VISIBLE_DEVICES=0

set GGML_CUDA_DQ_WMMA=3

set DAILY4B_SCHED_SLOTS=1

set DAILY4B_TREE=16

set DAILY4B_LAZY_LAYER_INP=1

set DAILY4B_TREE_ASYNC=1

set DAILY4B_TREE_CARD_TAKEIN=1

set DAILY4B_TREE_PAD=1

set DAILY4B_TREE_SLOT=1

set DAILY4B_TREE_LEAN=1

set DAILY4B_TREE_BCOMMIT=1

set DAILY4B_FUSE_TREECONV=1

set DAILY4B_FUSE_CONVSTATE=1

set DAILY4B_CONV_FOLD=1

set DAILY4B_TC_REG=1

set DAILY4B_FUSE_GNORM=1

set DAILY4B_COMMIT_W4=1

set DAILY4B_GDN_TREE_REG=1

set DAILY4B_GDN_OCC=1

set DAILY4B_GDN16=1

set DAILY4B_MM_FIRST17=1

set DAILY4B_NO_LOGIT_PAD=1

set DAILY4B_TOPK_THRESH=1

set DAILY4B_SAMPLE_FUSE=1

set DAILY4B_TOPK_FUSE=1

set DAILY4B_TOPK_SORT=1

set DAILY4B_DIST_GROUP=1

set DAILY4B_BIAS_GROUP=1

set GGML_CUDA_DQ_LEAN=1

set DAILY4B_QKV_MERGE=1

set DAILY4B_GATE_FUSE=1

set DAILY4B_ATTN_PREP=1

set DAILY4B_EMBD_SKIP=1

set DAILY4B_TAKEIN_BATCH=1

set DAILY4B_FWHT_SIGNS=1

set DAILY4B_MMVF16=1

set DAILY4B_QKV_Q2=1

set DAILY4B_NORM_FWHT=1

set DAILY4B_NORM_FWHT_V=1

set DAILY4B_TREE_PRE=1

set DAILY4B_TREE_PRE_D2=1

rem 11-27: the two 11-26 night switches were missing here (only the bench runner set them)

set GGML_CUDA_DQ_CS=1

set DAILY4B_CONT_FOLD=1

rem 11-27 evening: helper guess graph in its own slot + one in-order card queue (no wait for the take-in) + pinned tree depth class for block 16

set DAILY4B_SLOT_TOK=1

set DAILY4B_SHARED_QUEUE=1

set DAILY4B_NO_EVENTS=1

set DAILY4B_SQ_OTHER=1

set DAILY4B_EVENT_ONCE=1

set DAILY4B_FLAG_SYNC=1

set DAILY4B_TREE_DMAX=16

rem 11-28: 8-bit activations (int8 matrix units) for the Q2_0 tree check

set DAILY4B_Q8ACT=1

rem 11-28: tree-check attention reads K/V 2x instead of 3x above 4096 keys

set DAILY4B_FA_GQA4=4096

rem 11-28: above 20,480 keys one 16x8 tile reads K/V once

set DAILY4B_FA_GQA8=20480

rem 12-13: with an 8-bit cache (-ctk q8_0 -ctv q8_0, needed for 128k on 16 GB) the tree-check attention reads the cache directly instead of
rem converting all of it to f16 every step: ~41k deep 98 -> 252 tok/s (greedy), texts identical. No effect on the default f16 cache.

set DAILY4B_FA_Q8=1

rem Where the engine binaries and the two model files are (override by setting these before calling this script):
if not defined BONSAI_BIN set BONSAI_BIN=%~dp0..\engine\bin
if not defined BONSAI_MODELS set BONSAI_MODELS=%~dp0..\models

"%BONSAI_BIN%\llama-server.exe" -m "%BONSAI_MODELS%\Ternary-Bonsai-2.5-27B-Q2_0.gguf" -ngl 99 -c 65536 -fa on -np 1 --cache-ram 0 -md "%BONSAI_MODELS%\Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf" -ngld 99 --spec-type draft-dflash --spec-draft-n-max 15 -bs --host 127.0.0.1 --port 8097 %*

