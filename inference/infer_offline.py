"""流式模型的离线整句推理 / 评测。

整段音频按 `--chunk_ms` 逐块喂入，每步先喂一块音频（`<|chunk|>` + audio_pad，源读完再补
`<|src_end|>`），然后采一个决策 token —— `<|wait|>` 就继续喂下一块，`<|W|>` 就采一段译文增量，
用这段增量的 thinker hidden 做 talker 条件、立刻生成语音。整句末尾一次过声码器，结果判定为
塌缩时换 seed 重试。`--chunk_ms` 与 `--write_threshold` 用于对齐训练时的决策块配置与延迟/质量取舍。

实时（麦克风 / WebSocket 推流）推理不在本脚本内，见 `inference.realtime_server`。

与流式模型的训练布局逐 token 一致：

    [instr]
    <|chunk|> <|audio_pad|>×n_0 [<|src_end|>] <|wait|>
    <|chunk|> <|audio_pad|>×n_1                <|W|>  译文增量_1
    ...
    <|W|>  译文增量_K  <eos>

用法（单条 / 批量二选一）：

    # 从 Hugging Face 下载的已合并自包含目录：
    # 声码器（Flow/HiFT）代码默认用仓库自带的 model/third_party vendor 子集，不需要 --cosyvoice_repo
    python -m inference.infer_offline --model_dir <合并后目录> \
        --input_jsonl eval.jsonl --out_dir out

eval.jsonl 每行：`{"id": "...", "audio": "/path/x.wav", "tgt_lang": "en"}`
产出：`out/<id>.wav`（24kHz）、`out/results.jsonl`（逐步时间线）、`out/summary.json`。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.model_si import TalkerStreamState  # noqa: E402

from inference.infer_s2st import add_source_prompt_args, load_wav16  # noqa: E402
from inference.infer_common import (  # noqa: E402
    CHUNK_MS, DEFAULT_MAX_AUDIO_SEC, DEFAULT_MAX_LENGTH, MAX_TAIL_STEPS,
    MAX_TEXT_TOKENS, MS_PER_MEL_FRAME, OUT_SR, StreamContext,
    ThinkerRunner as _ThinkerRunnerBase, _pick, add_common_args, add_generation_args, add_sampling_args,
    append_text, collapse_ok, decode_whole_utterance, feed_audio_chunk, load_rows, log, log_attempt,
    loop_stop_reason, make_result, record_failure, sample_delta, setup_runtime, talker_condition, term_name,
    write_outputs,
)
from inference.source_prompt import load_wav24  # noqa: E402
from inference.output_paths import output_path  # noqa: E402


# ---------------------------------------------------------------------------
# 采样
# ---------------------------------------------------------------------------
class ThinkerRunner(_ThinkerRunnerBase):
    """增量 / 整段 thinker 前向，见 `infer_common.ThinkerRunner`。

    本脚本通过带 fla 预检与录制失败降级的 `thinker_static_runner` 懒建 CUDA Graph runner。
    """

    def __init__(self, model, embeds, use_cache=True, graph=True):
        super().__init__(model, embeds, use_cache, graph, static=lambda: thinker_static_runner(model))


def thinker_static_runner(model, max_len=int(os.environ.get('LIVOICE_THINKER_STATIC_LEN', '2048')),
                          graph_lens=(1, 9, 10)):
    """模型上懒建一个 `Qwen3_5StaticRunner`（首次建时录图）；非 CUDA 或非 Qwen3.5 thinker 返回 None。"""
    th = model.thinker
    if next(th.parameters()).device.type != 'cuda' or not hasattr(th.layers[0], 'layer_type'):
        return None
    # 预检：未装 fla 加速核（fla-core）时，transformers 的纯 torch 版 gated delta rule
    # 内含 CPU 分配 + H2D 拷贝，CUDA Graph 捕获必然失败，而且失败的捕获会把进程的 graph pool
    # 弄脏——之后任何录图（包括 Talker 的）都会报 "Offset increment outside graph capture"。
    # 因此这里直接不进捕获、回退动态缓存 eager；装上 fla-core 后自动恢复录图路径
    # （版本矩阵见 requirements.txt）。
    try:
        from model.qwen3_5_compat import fla_kernels_available
        fla_ok = fla_kernels_available()
    except (ImportError, AttributeError):
        fla_ok = False
    if not fla_ok:
        print('[infer][warn] 未检测到 fla 加速核（fla-core）：Thinker 停用 CUDA Graph，'
              '改用动态缓存 eager（装好 fla-core 后自动恢复，见 requirements.txt）')
        return None
    r = model.__dict__.get('_thinker_static')
    if r is None or r.max_len < max_len:
        from model.qwen3_5_static import Qwen3_5StaticRunner
        r = Qwen3_5StaticRunner(th, max_len=max_len, graph_lens=graph_lens)
        try:
            r.prepare()
        except Exception as e:       # pylint: disable=broad-except  # 录图失败一律降级，不应中断推理
            # 兜底：其他原因导致录图失败时同样降级（不中断推理），并停用本进程后续所有
            # 录图（graph pool 已脏，Talker 再录也会挂）。
            model.__dict__['_si_capture_failed'] = True
            print(f'[infer][warn] Thinker CUDA Graph 录制失败，回退动态缓存 eager（本进程后续停用录图）：{e}')
            return None
        model.__dict__['_thinker_static'] = r
    return r


# ---------------------------------------------------------------------------
# 单条流式推理
# ---------------------------------------------------------------------------
@torch.inference_mode()
def stream_translate(model, tokenizer, ids, mel_fn, wav16, tgt_lang, *,
                     device, chunk_ms=CHUNK_MS, max_length=DEFAULT_MAX_LENGTH,
                     max_speech_tokens=750, talker_top_k=25, talker_top_p=0.8,
                     temperature=1.0, top_p=0.0, speaker=None, ode_steps=5,
                     decode=True, max_text_tokens=MAX_TEXT_TOKENS,
                     cond_mode='step', seed=0, max_tail_steps=MAX_TAIL_STEPS, thinker_cache=True,
                     talker_graph=True, thinker_graph=True, source_prompt=None, write_threshold=None,
                     before_step=None, on_step=None):
    """返回 dict：译文、逐步时间线、speech token、波形。

    `cond_mode`：'step' = 每段只用本步增量的 hidden（默认）；
    'cum' = 用截至本步的全部译文 hidden（对照用）。
    `max_tail_steps`：源读完后、模型还没输出 eos 时最多再走几个 0 帧步（训练布局里
    0 帧步同样带 `<|chunk|>` 与决策）。
    `thinker_cache`：thinker 用增量缓存（默认）；False = 每个 token 整段重算（对照用）。
    `talker_graph`：talker 单 token 步用 StaticCache + CUDA Graph（默认，仅 CUDA）；False = eager。
    `thinker_graph`：thinker 增量前向用定长缓存 + CUDA Graph（默认，仅 CUDA）；False = 动态缓存 eager。
    `source_prompt`：(prompt_tokens, prompt_feat)，源语音编成的 flow 声学前缀（`source_prompt.py`）；
    None = 只用说话人向量。
    `write_threshold`：源读完前，P(WRITE) / (P(WRITE) + P(WAIT)) 达到该值就写出；
    None = 原 argmax 决策。源读完后的收尾决策不受影响。
    """
    t_start = time.perf_counter()              # 计算感知延迟用：每步记 elapsed_sec（墙钟，自本句开始）
    ctx = StreamContext(model, tokenizer, ids, mel_fn, wav16, tgt_lang, device)
    wait_id, write_id, chunk_id, _ = ids
    eos_id, ban_above, tok_emb = ctx.eos_id, ctx.ban_above, ctx.tok_emb
    t_mel, embeds = ctx.t_mel, ctx.embeds

    run = ThinkerRunner(model, embeds, use_cache=thinker_cache, graph=thinker_graph)

    chunk_mel = max(1, int(chunk_ms // MS_PER_MEL_FRAME))
    cur_mel, pos = chunk_mel, 0                  # 当前分块（mel 帧）与已读入的 mel 帧数
    n_steps = max(1, int(np.ceil(t_mel / chunk_mel)))
    # 决定 talker 采样路径（塌缩重试靠它）；放在这里，驱动循环的决策不受影响
    torch.manual_seed(seed)
    state = TalkerStreamState(model.talker, cuda_graph=talker_graph
                              and not model.__dict__.get('_si_capture_failed'))
    vcache = None
    steps, speech_tokens, pieces = [], [], []
    write_hidden, cum_delta = [], []
    n_text, stop = 0, 'max_steps'

    def do_write(step):
        """WRITE 步：逐 token 采一段译文增量（终止符为 <|chunk|> / eos / <|wait|>），再用它合成语音。"""
        nonlocal n_text, speech_tokens
        delta, out, term = sample_delta(
            embeds, run, tok_emb, _pick, chunk_id, eos_id, wait_id,
            ban_above=ban_above, temperature=temperature, top_p=top_p,
            max_tokens=int(max_text_tokens) - n_text)
        n_text += len(delta)
        step['term'] = term_name(term, chunk_id, eos_id, wait_id)
        if not delta:
            return term
        # talker 条件：本步译文增量所在位置的 thinker hidden（末层）；cum_delta 由 talker_condition 原地更新
        cond = talker_condition(model, ctx, out, delta, cond_mode, write_hidden, cum_delta)
        seg = list(model.talker.stream_generate(
            state, cond_chunk=cond, max_speech_tokens=max_speech_tokens,
            top_k=talker_top_k, top_p=talker_top_p))
        speech_tokens += seg
        step.update(text_delta=append_text(ctx, tokenizer, delta, pieces), speech_tokens=len(seg),
                    speech_stop=state.last_stop_reason)
        return term

    def decide(logits, src_done):
        """决策：只允许 <|wait|> / <|W|>；源读完后也允许 eos（训练布局：src_end 后 wait + eos）。

        `write_threshold` 非空且源还没读完时，改按 P(WRITE) / (P(WRITE) + P(WAIT)) 是否达到阈值来决定。
        """
        allow = (wait_id, write_id, eos_id) if src_done else (wait_id, write_id)
        dec = _pick(logits, temperature, top_p, ban_above=ban_above, allow=allow)
        if write_threshold is not None and not src_done:
            p_write = logits[[write_id, wait_id]].float().softmax(-1)[0].item()
            dec = write_id if p_write >= write_threshold else wait_id
        return dec

    i, tail_steps, src_done = 0, 0, False
    while True:
        b = min(t_mel, pos + cur_mel)
        n_frames = (b // 8 - pos // 8) if not src_done else 0
        is_last = b >= t_mel
        step = dict(step=i, source_end_ms=round(b * MS_PER_MEL_FRAME / 1000.0, 3),
                    n_audio_frames=int(n_frames), src_end=bool(is_last and not src_done),
                    tail=bool(src_done), chunk_ms=int(cur_mel * MS_PER_MEL_FRAME))
        # Optional Web transport hooks; absent in the historical CLI path.
        # source_end_ms is a legacy field name whose value is in seconds.
        if before_step is not None:
            before_step(step)

        # ---- 喂一块音频：<|chunk|> + audio_pad×n（+ 源读完的 <|src_end|>，只发一次）----
        vcache, src_done = feed_audio_chunk(model, ctx, vcache, pos, b, n_frames, is_last, src_done)
        logits, _ = run()

        # ---- 决策（见 decide）----
        dec = decide(logits, src_done)
        if dec == eos_id:
            step['decision'] = 'eos'
            step['elapsed_sec'] = round(time.perf_counter() - t_start, 4)
            steps.append(step)
            if on_step is not None:
                on_step(dict(step))
            stop = 'eos'
            break
        embeds.append(tok_emb(dec))
        step['decision'] = 'write' if dec == write_id else 'wait'
        term = None
        pos = b
        if dec == write_id:
            term = do_write(step)
        step['elapsed_sec'] = round(time.perf_counter() - t_start, 4)   # 本步（含本段 speech token）完成时刻
        steps.append(step)
        if on_step is not None:
            on_step(dict(step))
        i += 1

        stop, tail_steps = loop_stop_reason(
            term=term, dec=dec, src_done=src_done, eos_id=eos_id, wait_id=wait_id, tail_steps=tail_steps,
            max_tail_steps=max_tail_steps, n_text=n_text, max_text_tokens=max_text_tokens, i=i, n_steps=n_steps)
        if stop:
            break

    # 尾部 flush：放开 eos
    tail = list(model.talker.stream_generate(
        state, cond_chunk=None, finalize=True, max_speech_tokens=max_speech_tokens,
        top_k=talker_top_k, top_p=talker_top_p))
    speech_tokens += tail
    t_tail = time.perf_counter() - t_start

    res = make_result(pieces=pieces, n_text=n_text, steps=steps, speech_tokens=speech_tokens, state=state,
                      tail=tail, t_tail=t_tail, stop=stop, wav16=wav16, run=run, embeds=embeds,
                      max_length=max_length, extra=dict(write_threshold=write_threshold, chunk_ms=chunk_ms))
    if decode:
        decode_whole_utterance(model, res, speech_tokens, speaker=speaker, source_prompt=source_prompt,
                               ode_steps=ode_steps, wav16=wav16)
    return res


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_text_budget_args(ap):
    """本脚本专属的两个参数（位置在 --max_speech_tokens 与 --cond_mode 之间）。"""
    ap.add_argument('--max_text_tokens', type=int, default=MAX_TEXT_TOKENS,
                    help='每段 WRITE 的译文上限')
    ap.add_argument('--max_tail_steps', type=int, default=MAX_TAIL_STEPS,
                    help='源读完后最多再走几个 0 帧步等模型说完（整句一次读入这类诊断需要调大）')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument('--chunk_ms', type=int, choices=(640, 1280, 1920, 2560), default=CHUNK_MS)
    ap.add_argument('--max_audio_sec', type=float, default=None,
                    help='显式输入裁剪；缺省 30 秒（训练上限），0 = 不裁剪')
    add_generation_args(ap, extra=_add_text_budget_args)
    ap.add_argument('--retry', type=int, default=None,
                    help='塌缩时换 seed 重试的次数，缺省 3；0 = 不重试')
    add_sampling_args(ap)
    ap.add_argument('--write_threshold', type=float, default=None,
                    help='源读完前 P(WRITE) / (P(WRITE) + P(WAIT)) 达到该值就写出；缺省 = 原 argmax 决策。'
                         'input_jsonl 的行可用 write_threshold 字段单独指定（优先于本参数）。'
                         '当前 4B checkpoint 按方向推荐：中文<->英文 0.5，其余方向（中<->日/韩、英<->日/韩）0.2。')
    ap.add_argument('--event_jsonl', help='事件日志，PCM 只记长度与 offset，不保存数组')
    add_source_prompt_args(ap)
    args = ap.parse_args(argv)
    _validate_chunks(ap, args)
    if args.retry is None:
        args.retry = 3
    if args.retry < 0:
        ap.error('retry不能为负数')
    _validate_retry(ap, args)
    _apply_max_audio_sec(ap, args)
    return args


def _validate_chunks(ap, args):
    """分块大小与写阈值的取值。"""
    if args.chunk_ms <= 0 or args.chunk_ms % 80:
        ap.error('chunk必须为正的80ms整数倍')
    if args.write_threshold is not None and not 0 <= args.write_threshold <= 1:
        ap.error('write_threshold必须在[0,1]')


def _validate_retry(ap, args):
    """离线整句驱动不支持 cum 条件（仅 infer_s2st.py 的离线路径可对照）。"""
    if args.cond_mode != 'step':
        ap.error('本脚本仅支持 step 条件；cum 仅供离线对照，请用 inference.infer_s2st')


def _apply_max_audio_sec(ap, args):
    """max_audio_sec 缺省取训练上限（30 秒）。"""
    if args.max_audio_sec is None:
        args.max_audio_sec = DEFAULT_MAX_AUDIO_SEC
    if args.max_audio_sec < 0:
        ap.error('max_audio_sec不能为负数；0表示不裁剪')


def _open_event_log(args):
    """`--event_jsonl`：独占创建（避免重复实验写进同一个文件），进程退出时自动关闭。"""
    if not args.event_jsonl:
        return None
    import atexit
    os.makedirs(os.path.dirname(os.path.abspath(args.event_jsonl)), exist_ok=True)
    event_log = open(args.event_jsonl, 'x', buffering=1)
    atexit.register(event_log.close)
    return event_log


def _run_offline_item(model, tokenizer, ids, mel_fn, args, r, wav16, sp, *, speaker):
    """整句驱动；结果判定为塌缩时换 seed 重试。返回 (res, 最后一次尝试的下标)。"""
    for k in range(max(1, args.retry + 1)):
        torch.manual_seed(args.seed + k)
        res = stream_translate(
            model, tokenizer, ids, mel_fn, wav16, r.get('tgt_lang', 'en'),
            device=args.device, chunk_ms=args.chunk_ms, max_length=args.max_length,
            max_speech_tokens=args.max_speech_tokens, talker_top_k=args.talker_top_k,
            max_text_tokens=args.max_text_tokens,
            talker_top_p=args.talker_top_p, speaker=speaker, ode_steps=args.ode_steps,
            decode=not args.no_vocoder, cond_mode=args.cond_mode, max_tail_steps=args.max_tail_steps,
            seed=args.seed + k, thinker_cache=not args.no_thinker_cache,
            talker_graph=not args.no_talker_graph, thinker_graph=not args.no_thinker_graph,
            source_prompt=sp, write_threshold=r.get('write_threshold', args.write_threshold))
        ok = collapse_ok(res)
        log_attempt(r['id'], args.seed + k, res, ok)
        if ok:
            break
    return res, k


def _run_item(model, tokenizer, ids, mel_fn, args, r, *, speaker, prompter):
    """跑一条样本，返回 (res, 尝试下标)。整句驱动，塌缩时换 seed 重试。"""
    wav16 = load_wav16(r['audio'], max_sec=args.max_audio_sec or None)
    sp = None
    if prompter is not None:
        sp = prompter(wav16, max_sec=args.prompt_sec, position=args.prompt_position,
                      wav24=load_wav24(r['audio'], max_sec=args.max_audio_sec or None))
    return _run_offline_item(model, tokenizer, ids, mel_fn, args, r, wav16, sp, speaker=speaker)


def _write_item_wav(args, rid, res):
    """写出 <out_dir>/<id>.wav，返回实际写入的数组。"""
    import soundfile as sf
    wav_path = output_path(args.out_dir, rid)
    wav_arr = np.asarray(res['wav'], dtype=np.float32)
    sf.write(wav_path, wav_arr, OUT_SR)
    return wav_arr


def _save_item_wav(args, rid, res, t0, event_log):
    """写 WAV 后在 res 里改记路径与时长，并往事件日志补一条「整文件写出」的 PCM 事件。"""
    wav_arr = _write_item_wav(args, rid, res)
    res.pop('wav')
    # 记下路径与时长（与 infer_s2st 的字段一致，评测脚本按 wav / output_sec 取）
    res['wav'] = output_path(args.out_dir, rid)
    res['output_sec'] = round(wav_arr.size / OUT_SR, 2)
    if event_log is not None:
        # The offline file becomes available as one completed chunk.
        # Record that actual observation; do not allocate vocoder time
        # to pretend that earlier chunks had already been emitted.
        event_log.write(json.dumps(dict(id=rid, type='pcm',
            elapsed_sec=time.time() - t0, source_sec=res['source_sec'],
            sample_offset=0, num_samples=int(wav_arr.size), sample_rate=OUT_SR,
            timing_origin='completed_file_write'), ensure_ascii=False) + '\n')


def _log_item(rid, res):
    gap_info = f'，补静音 {res["pcm_arrival_gap_sec"]:.2f}s' if 'pcm_arrival_gap_sec' in res else ''
    log(f'[infer] {rid}: 源 {res["source_sec"]}s → 译音 {res["speech_sec"]}s '
        f'（WRITE {res["n_write"]} / WAIT {res["n_wait"]}，fill {res["fill_rate"]}{gap_info}，'
        f'{res["wall_sec"]}s）| {res["text"][:200]}')


def _set_item_timing(res, t0):
    """单条的墙钟、扣除等待输入后的活跃耗时与对应的 RTF。"""
    res['wall_sec'] = time.time() - t0
    res['io_active_sec'] = max(0, res['wall_sec'] - res.get('input_wait_sec', 0))
    res['io_rtf'] = res['io_active_sec'] / res['source_sec'] if res['source_sec'] else None


def _add_timing(summary, args, results, cold_start):
    """汇总墙钟 / RTF 等耗时指标。"""
    summary['cold_total_wall_sec'] = time.perf_counter() - cold_start
    summary['source_sec'] = sum(r.get('source_sec', 0) for r in results if r.get('status') == 'ok')
    ok_results = [r for r in results if r.get('status') == 'ok']
    summary['warm_io_sec'] = sum(r.get('io_active_sec', r.get('wall_sec', 0)) for r in ok_results)
    summary['compute_sec'] = sum(r.get('compute_sec', 0) for r in results if r.get('status') == 'ok')
    if summary['source_sec']:
        summary['warm_io_rtf'] = summary['warm_io_sec'] / summary['source_sec']
        summary['cold_total_rtf'] = summary['cold_total_wall_sec'] / summary['source_sec']


def main(argv=None):
    cold_start = time.perf_counter()
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    event_log = _open_event_log(args)
    model, tokenizer, ids, mel_fn, speaker, _decode, _, prompter = setup_runtime(args)

    rows = load_rows(args)

    results = []
    summary = dict(model_dir=args.model_dir, chunk_ms=args.chunk_ms,
                   n=len(rows), completed=0, failed=0, stop={}, text_stop={})
    summary['model_load_wall_sec'] = time.perf_counter() - cold_start
    for r in rows:
        t0 = time.time()
        try:
            res, k = _run_item(model, tokenizer, ids, mel_fn, args, r, speaker=speaker, prompter=prompter)
        except Exception as exc:                                   # pylint: disable=broad-except  # 单条失败记为 failed，不中断批量
            record_failure(r, exc, summary, results)
            continue
        res['seed'] = args.seed + k
        res['retried'] = k
        res.update(id=r['id'], status='ok', tgt_lang=r.get('tgt_lang') or args.tgt_lang)
        results.append(res)
        summary['completed'] += 1
        summary['stop'][res['stop']] = summary['stop'].get(res['stop'], 0) + 1
        if res.get('wav') is not None:
            _save_item_wav(args, r['id'], res, t0, event_log)
        _set_item_timing(res, t0)
        _log_item(r['id'], res)

    _add_timing(summary, args, results, cold_start)
    write_outputs(args, results, summary)
    if event_log is not None:
        event_log.close()
    return 1 if summary['failed'] else 0


if __name__ == '__main__':
    sys.exit(main())
