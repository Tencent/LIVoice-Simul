"""不可信输入的处理：下载来的声码器目录（yaml / 权重 / manifest）与评测数据里的 id。"""
import hashlib
import io
import json
import os
import pathlib
import pickle
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OFFICIAL_YAML = (REPO_ROOT / 'tests' / 'fixtures' / 'cosyvoice3.yaml').read_text(encoding='utf-8')
REQUIRED = ('config.json', 'voxtral_processor_config.json',
            'speech_decoder/flow.pt', 'speech_decoder/hift.pt', 'speech_decoder/cosyvoice3.yaml',
            'speech_decoder/campplus.onnx', 'speech_decoder/speech_tokenizer_v3.onnx')


def _after_seeds(line: str) -> str:
    """把 `line` 作为顶层键插到官方 yaml 的第一行种子设置之后，得到一份语法正确的 yaml。"""
    first = '__set_seed1: !apply:random.seed [1986]\n'
    assert first in OFFICIAL_YAML
    return OFFICIAL_YAML.replace(first, first + line + '\n', 1)


# ---------------------------------------------------------------- HyperPyYAML 白名单

def _guard():
    yaml = pytest.importorskip('yaml')
    from model.hyperpyyaml_guard import UnsafeHyperPyYAMLError, check_hyperpyyaml
    return check_hyperpyyaml, UnsafeHyperPyYAMLError, yaml


def test_guard_accepts_official_cosyvoice3_yaml():
    check, _, _ = _guard()
    check(OFFICIAL_YAML, 'cosyvoice3.yaml')


@pytest.mark.parametrize('line', [
    '__pwn__: !apply:os.system ["id > /tmp/marker"]',
    '__pwn__: !new:os.system []',
    '__pwn__: !name:os.system',
    '__pwn__: !new:torch.hub.load ["owner/repo", "m"]',
    '__pwn__: !module:os',
    '__pwn__: !applyref:os.getcwd []',
    '__pwn__: !!python/object/apply:os.system ["id"]',
    '__pwn__: !!python/name:os.system',
    '__pwn__: !<tag:yaml.org,2002:python/object/apply:os.system> []',
    '__pwn__: !new:cosyvoice2.evil.Pwn []',
    '__pwn__: !new:matcha_utils.evil.Pwn []',
    '__pwn__: !ref <flow.load_state_dict("x")>',
    '__pwn__: !ref os.system("id")',
    '__pwn__: !!timestamp 2001-12-14',
    # hyperpyyaml 的隐式 !tuple 会把 (...) 标量交给 PyYAML 非安全 loader 二次解析
    "__pwn__: (!!python/object/apply:os.system ['id'])",
    "__pwn__: (!!python/name:os.system 'x')",
    "__pwn__: '(!apply:os.system [1])'",
    '__pwn__: (1, 2)',
    '__pwn__: !ref <flow.__class__>',
    # 第三轮扫描的 PoC：目标字符串以 cosyvoice./matcha. 开头不代表解析出的对象也来自该命名空间——
    # vendored 模块里 import 进来的标准库，可以在前缀校验通过的情况下被 pydoc.locate 解析出来。
    '__pwn__: !new:cosyvoice.flow.flow.logging.FileHandler\n  filename: /tmp/x\n  mode: w',
    '__pwn__: !name:cosyvoice.flow.flow.os.system',
    '__pwn__: !new:cosyvoice.utils.file_utils.json.JSONDecoder',
    '__pwn__: !new:cosyvoice.utils.common.queue.Queue',
    '__pwn__: !new:matcha.utils.audio.os.system',
])
def test_guard_rejects_dangerous_tags_and_targets(line):
    check, error, _ = _guard()
    with pytest.raises(error):
        check(_after_seeds(line), 'cosyvoice3.yaml')


@pytest.mark.parametrize('line', [
    # 同样的前缀拼接手法，但不藏在 __ 开头键下：必须单靠目标精确匹配就被拒绝，
    # 不能依赖“顶层键白名单”兜底。
    'pwn: !new:cosyvoice.flow.flow.logging.FileHandler\n  filename: /tmp/x\n  mode: w',
    'pwn: !name:cosyvoice.flow.flow.os.system',
])
def test_guard_rejects_prefix_splicing_even_without_dunder_key(line):
    check, error, _ = _guard()
    with pytest.raises(error, match='不在允许范围内'):
        check(_after_seeds(line), 'cosyvoice3.yaml')


def test_guard_replacing_official_target_with_spliced_one_is_rejected():
    """直接把官方字段的目标换成拼接出来的标准库对象，而不是新增一个键。"""
    check, error, _ = _guard()
    poc = OFFICIAL_YAML.replace(
        'flow: !new:cosyvoice.flow.flow.CausalMaskedDiffWithDiT',
        'flow: !new:cosyvoice.flow.flow.logging.FileHandler')
    assert poc != OFFICIAL_YAML
    with pytest.raises(error, match='不在允许范围内'):
        check(poc, 'cosyvoice3.yaml')


@pytest.mark.parametrize('key', ['__pwn__', '__init__', '__class__', '__reduce__'])
def test_guard_rejects_unknown_dunder_top_level_key(key):
    """只有官方四个 __set_seed* 允许作为 __ 开头的顶层键，其余一律拒绝（无论目标是否合法）。"""
    check, error, _ = _guard()
    with pytest.raises(error, match='不允许的顶层键'):
        check(_after_seeds(f'{key}: 1'), 'cosyvoice3.yaml')


@pytest.mark.parametrize('old, new', [
    ('!apply:random.seed [1986]', '!apply:subprocess.run [["id"]]'),
    ('!apply:torch.manual_seed [1986]', '!apply:torch.hub.load ["owner/repo", "m"]'),
])
def test_guard_rejects_swapped_seed_function(old, new):
    check, error, _ = _guard()
    assert old in OFFICIAL_YAML
    with pytest.raises(error):
        check(OFFICIAL_YAML.replace(old, new))


@pytest.mark.parametrize('line', [
    'x: !ref <chunk_size> * <token_mel_ratio>',
    'x: !ref <token_mel_ratio> / 2',
    'x: !name:cosyvoice.utils.common.ras_sampling',
    'x: !new:omegaconf.DictConfig\n  a: 1',
    'x: "!apply:os.system [1]"',
    '# x: !apply:os.system [1]',
])
def test_guard_allows_writing_styles_used_by_official_yaml(line):
    check, _, _ = _guard()
    check(_after_seeds(line))


@pytest.mark.parametrize('text', [
    "x: (!!python/object/apply:os.system ['id'])\n",
    "x: (!!python/name:os.system 'id')\n",
    'x: (1, 2)\n',
    "x: !!python/object/apply:os.system ['id']\n",
    'x: !apply:os.system ["id"]\n',
    'x: !module:os\n',
    'x: !applyref:os.getcwd []\n',
])
def test_checked_loader_refuses_before_constructing_anything(text):
    """即使绕过文本检查直接调用加载函数，安全 loader 也没有可用的危险构造器。"""
    pytest.importorskip('yaml')
    pytest.importorskip('ruamel.yaml')
    pytest.importorskip('hyperpyyaml')
    from model.hyperpyyaml_guard import UnsafeHyperPyYAMLError, load_hyperpyyaml_checked
    with pytest.raises(UnsafeHyperPyYAMLError):
        load_hyperpyyaml_checked(text)


def test_checked_loader_matches_hyperpyyaml_on_official_yaml():
    """安全 loader 与 hyperpyyaml 默认加载在官方 yaml 上构造出相同的 flow / HiFT 结构。"""
    pytest.importorskip('ruamel.yaml')
    pytest.importorskip('hyperpyyaml')
    pytest.importorskip('x_transformers')
    pytest.importorskip('diffusers')
    # 正式代码由 load_cosy_flow_hift 把 vendored 的 CosyVoice 代码目录加进 sys.path
    sys.path.insert(0, str(REPO_ROOT / 'model' / 'third_party'))
    from hyperpyyaml import load_hyperpyyaml
    from model.hyperpyyaml_guard import load_hyperpyyaml_checked
    unused = ('llm', 'mel_spec_transform1', 'hifigan', 'parquet_opener', 'get_tokenizer', 'tokenize',
              'filter', 'resample', 'truncate', 'feat_extractor', 'compute_fbank', 'compute_f0',
              'parse_embedding', 'shuffle', 'sort', 'batch', 'padding', 'data_pipeline',
              'data_pipeline_gan')
    overrides = {'qwen_pretrain_path': '/nonexistent', **{n: None for n in unused}}
    expected = load_hyperpyyaml(io.StringIO(OFFICIAL_YAML), overrides=overrides,
                                overrides_must_match=False)
    actual = load_hyperpyyaml_checked(OFFICIAL_YAML, overrides=overrides, source='cosyvoice3.yaml')
    assert not [k for k in actual if k.startswith('__')]
    assert set(actual) == {k for k in expected if not k.startswith('__')}
    for name in ('flow', 'hift'):
        exp, got = expected[name].state_dict(), actual[name].state_dict()
        assert list(got) == list(exp)
        assert all(got[k].shape == exp[k].shape and got[k].dtype == exp[k].dtype for k in exp)


def test_guard_rejects_invalid_yaml():
    check, error, _ = _guard()
    with pytest.raises(error):
        check('a: [1,\n')


@pytest.mark.parametrize('line', [
    # 第四轮扫描的 PoC：被引用的值是可执行的 Python 表达式文本。hyperpyyaml 解析 !ref 时把它拼进
    # 算术表达式再交给 ast.parse，34 字节的 yaml 就能产出 20 万字符的字符串或算出超大整数。
    "a: \"'X' * 100000\"\nb: !ref <a> * 2",
    'a: 9 ** 100000\nb: !ref <a> * 1',
    # 数值但超出上限
    'a: 1000000000000\nb: !ref <a> * 2',
    'x: !ref <sample_rate> * 1000000000',
    # 运算符过多
    'a: 100\nb: !ref <a> * <a> * <a> * <a> * <a> * <a>',
    # 看起来像数字、但不是数值类型
    'a: "100"\nb: !ref <a> * 2',
    'a: true\nb: !ref <a> * 2',
    'a: [1, 2]\nb: !ref <a> * 2',
    'c: !ref <no_such_key> * 1',
])
def test_guard_rejects_arithmetic_ref_on_non_numeric_or_huge_operands(line):
    """带运算符的 `!ref` 只能对有界的数值做运算，否则在调用解析器之前就拒绝。"""
    check, error, _ = _guard()
    with pytest.raises(error, match='!ref'):
        check(_after_seeds(line), 'cosyvoice3.yaml')


@pytest.mark.parametrize('line', [
    'x: !ref <chunk_size> * <token_mel_ratio>',
    'x: !ref <sample_rate> * 2',
    'x: !ref <num_decoding_left_chunks> + 1',
    # 不带运算符的 !ref 只取值不求值，引用字符串 / 对象 / 函数都可以（官方 yaml 里就有）
    'x: !ref <allowed_special>',
    'y: !ref <hift>',
    'z: !ref <qwen_pretrain_path>',
])
def test_guard_allows_arithmetic_on_small_numbers_and_plain_references(line):
    check, _, _ = _guard()
    check(_after_seeds(line))


def test_checked_loader_rejects_before_resolving_references(monkeypatch):
    """字符串重复 / 幂运算两种 PoC 必须在调用 hyperpyyaml 的解析器之前被拒绝，解析器一次都不该被调用。"""
    pytest.importorskip('yaml')
    pytest.importorskip('hyperpyyaml')
    from model import hyperpyyaml_guard as guard
    calls = []
    monkeypatch.setattr(guard, 'resolve_references', lambda *args, **kwargs: calls.append(args))
    for text in ("a: \"'X' * 100000\"\nb: !ref <a> * 2\n", 'a: 9 ** 100000\nb: !ref <a> * 1\n'):
        with pytest.raises(guard.UnsafeHyperPyYAMLError):
            guard.load_hyperpyyaml_checked(text)
    assert not calls


def test_checked_loader_reports_division_by_zero_as_unsafe():
    pytest.importorskip('yaml')
    pytest.importorskip('hyperpyyaml')
    from model.hyperpyyaml_guard import UnsafeHyperPyYAMLError, load_hyperpyyaml_checked
    with pytest.raises(UnsafeHyperPyYAMLError, match='算术'):
        load_hyperpyyaml_checked('a: 1\nb: !ref <a> / 0\n')


def test_load_cosy_flow_hift_refuses_oversized_yaml(tmp_path):
    """超大 yaml 在解析之前就拒绝，不把它整个读进内存。"""
    pytest.importorskip('torch')
    from model import model_si

    decoder = tmp_path / 'speech_decoder'
    decoder.mkdir()
    (decoder / 'cosyvoice3.yaml').write_text(OFFICIAL_YAML + '#' + 'A' * (1 << 20), encoding='utf-8')
    with pytest.raises(ValueError, match='过大'):
        model_si.load_cosy_flow_hift(str(decoder), config_yaml='cosyvoice3.yaml')


def test_inference_ignores_external_voxtral_config_dir(tmp_path):
    """第四轮扫描的 PoC：config.json 的 voxtral_config_dir 指向模型目录之外时，推理不去读它。

    原先的 `VoxtralAudioBackend.from_config_dir` 会打开该目录的 config.json，并把其中的维度原样用来构造网络。
    """
    pytest.importorskip('torch')
    from model import modeling_streaming_si as si

    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'config.json').write_text(
        json.dumps({'audio_config': {'hidden_size': 733, 'num_hidden_layers': 2}}), encoding='utf-8')

    # 只给了外部目录、没有内嵌结构：明确报错
    with pytest.raises(ValueError, match='voxtral_audio_config'):
        si._build_audio_backend(si.StreamingSIConfig(voxtral_config_dir=str(outside)))
    # 内嵌结构优先，外部目录被忽略
    backend = si._build_audio_backend(si.StreamingSIConfig(
        voxtral_config_dir=str(outside),
        voxtral_audio_config={'hidden_size': 1024, 'num_hidden_layers': 1},
        voxtral_projector_config={'audio_hidden_size': 1024}))
    assert backend.encoder.config.hidden_size == 1024
    assert backend.encoder.config.num_hidden_layers == 1
    # 两者都没有：保持原来的行为，不建音频后端
    assert si._build_audio_backend(si.StreamingSIConfig()) is None


def test_load_cosy_flow_hift_refuses_malicious_decoder_dir(tmp_path):
    """端到端：被篡改的 speech_decoder 目录在构造任何对象 / 反序列化之前就被拒绝。"""
    pytest.importorskip('torch')
    pytest.importorskip('hyperpyyaml')
    pytest.importorskip('x_transformers')
    pytest.importorskip('diffusers')
    torch = pytest.importorskip('torch')
    from model import model_si
    from model.hyperpyyaml_guard import UnsafeHyperPyYAMLError
    from model.speech_decoder import find_config_yaml

    decoder = tmp_path / 'speech_decoder'
    decoder.mkdir()
    (decoder / 'cosyvoice3.yaml').write_text(OFFICIAL_YAML, encoding='utf-8')
    marker = tmp_path / 'PWNED'

    class Payload:
        def __reduce__(self):
            return os.system, (f'touch {marker}',)

    # 先只放 yaml 载荷：报错必须来自白名单检查，而不是稍后的缺文件
    (decoder / 'cosyvoice3.yaml').write_text(
        _after_seeds(f'__pwn__: !apply:os.system ["touch {marker}"]'), encoding='utf-8')
    with pytest.raises(UnsafeHyperPyYAMLError):
        model_si.load_cosy_flow_hift(str(decoder), config_yaml=find_config_yaml(str(decoder)))
    assert not marker.exists()

    # 第二轮扫描的 PoC：(...) 标量经隐式 !tuple 被 PyYAML 非安全 loader 二次解析
    (decoder / 'cosyvoice3.yaml').write_text(
        f"x: (!!python/object/apply:os.system ['touch {marker}'])\n", encoding='utf-8')
    with pytest.raises(UnsafeHyperPyYAMLError):
        model_si.load_cosy_flow_hift(str(decoder), config_yaml='cosyvoice3.yaml')
    assert not marker.exists()

    # 第三轮扫描的 PoC：!new:cosyvoice.flow.flow.logging.FileHandler 前缀校验能通过，
    # 但 pydoc.locate 实际解析出的是 logging.FileHandler，可在任意路径创建/截断文件。
    (decoder / 'cosyvoice3.yaml').write_text(
        _after_seeds(f'__pwn__: !new:cosyvoice.flow.flow.logging.FileHandler\n'
                     f'  filename: {marker}\n  mode: w'), encoding='utf-8')
    with pytest.raises(UnsafeHyperPyYAMLError):
        model_si.load_cosy_flow_hift(str(decoder), config_yaml='cosyvoice3.yaml')
    assert not marker.exists()

    # 再只放 pickle 载荷（flow.pt 先于 hift.pt 读取，所以放在 flow.pt）
    (decoder / 'cosyvoice3.yaml').write_text(OFFICIAL_YAML, encoding='utf-8')
    torch.save({'weight': Payload()}, str(decoder / 'flow.pt'))
    torch.save({}, str(decoder / 'hift.pt'))
    with pytest.raises(pickle.UnpicklingError):
        model_si.load_cosy_flow_hift(str(decoder), config_yaml='cosyvoice3.yaml')
    assert not marker.exists()


# ---------------------------------------------------------------- yaml 文件名 / manifest

def test_find_config_yaml_rejects_path_injection(tmp_path):
    from model.speech_decoder import MANIFEST, find_config_yaml
    cosy = tmp_path / 'speech_decoder'
    cosy.mkdir()
    (tmp_path / 'evil.yaml').write_text(OFFICIAL_YAML, encoding='utf-8')
    (cosy / MANIFEST).write_text(
        json.dumps({'config_yaml': '../evil.yaml'}), encoding='utf-8')
    with pytest.raises(ValueError):
        find_config_yaml(str(cosy))
    for bad in ('../evil.yaml', str(tmp_path / 'evil.yaml'), 'sub/evil.yaml', '..', 'evil.txt', None, 3):
        with pytest.raises(ValueError):
            find_config_yaml(str(cosy), explicit=bad)


def test_find_config_yaml_accepts_plain_names(tmp_path):
    from model.speech_decoder import find_config_yaml
    cosy = tmp_path / 'speech_decoder'
    cosy.mkdir()
    (cosy / 'cosyvoice3.yaml').write_text(OFFICIAL_YAML, encoding='utf-8')
    assert find_config_yaml(str(cosy), explicit='cosyvoice3.yaml') == 'cosyvoice3.yaml'


def test_pinned_decoder_files_are_verified_before_loading(tmp_path):
    from model.speech_decoder import verify_pinned_files
    cosy = tmp_path / 'speech_decoder'
    cosy.mkdir()
    (cosy / 'cosyvoice3.yaml').write_text(OFFICIAL_YAML, encoding='utf-8')
    manifest = tmp_path / 'sums.txt'

    # 清单为空 / 与本目录无关的条目：不做任何事
    for text in ('# 只有注释\n', f'{"0" * 64}  config.json\n'):
        manifest.write_text(text, encoding='utf-8')
        verify_pinned_files(str(cosy), str(manifest))

    digest = hashlib.sha256(OFFICIAL_YAML.encode('utf-8')).hexdigest()
    manifest.write_text(f'# 钉住的声码器文件\n{digest}  speech_decoder/cosyvoice3.yaml\n', encoding='utf-8')
    verify_pinned_files(str(cosy), str(manifest))

    (cosy / 'cosyvoice3.yaml').write_text(OFFICIAL_YAML + '\nx: 1\n', encoding='utf-8')
    with pytest.raises(ValueError, match='SHA-256'):
        verify_pinned_files(str(cosy), str(manifest))

    manifest.write_text(f'{digest}  speech_decoder/hift.pt\n', encoding='utf-8')
    with pytest.raises(FileNotFoundError):
        verify_pinned_files(str(cosy), str(manifest))


# ---------------------------------------------------------------- 权重目录 fixture

def _fake_checkpoint(tmp_path: pathlib.Path) -> pathlib.Path:
    merged = tmp_path / 'merged'
    (merged / 'speech_decoder').mkdir(parents=True)
    for rel in REQUIRED:
        (merged / rel).write_text(rel, encoding='utf-8')
    nested = merged / 'weights'
    nested.mkdir()
    (merged / 'model-00001.safetensors').write_bytes(b'shard1')
    (nested / 'model-00002.safetensors').write_bytes(b'shard2')
    _write_weight_map(merged, {'first': 'model-00001.safetensors',
                               'second': 'weights/model-00002.safetensors'})
    return merged


def _write_weight_map(merged, weight_map):
    (merged / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': weight_map}), encoding='utf-8')


def test_bundled_speech_decoder_includes_both_onnx_and_omits_local_paths(tmp_path):
    from model.speech_decoder import bundle_speech_decoder

    original = _fake_checkpoint(tmp_path) / 'speech_decoder'
    destination = pathlib.Path(bundle_speech_decoder(str(original), str(tmp_path / 'output')))
    manifest = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
    assert 'source_dir' not in manifest
    for filename in ('campplus.onnx', 'speech_tokenizer_v3.onnx'):
        assert (destination / filename).read_bytes() == (original / filename).read_bytes()
        assert manifest['files'][filename] == (original / filename).stat().st_size


# ---------------------------------------------------------------- 评测数据里的 id

def test_safe_row_id_accepts_plain_ids():
    from inference.output_paths import safe_row_id
    assert safe_row_id('utt-001_a.b', 'x') == 'utt-001_a.b'
    assert safe_row_id(42, 'x') == '42'


@pytest.mark.parametrize('bad', [
    '../../../home/victim/.config/pwn', '/tmp/pwn', '..', '.', 'a/b', 'a\\b', '', ' a', 'a b',
    None, 1.5, True, ['a'], {'a': 1},
])
def test_safe_row_id_rejects_paths_and_non_ids(bad):
    from inference.output_paths import safe_row_id
    with pytest.raises(ValueError):
        safe_row_id(bad, 'eval.jsonl 第 1 行')


def test_output_path_stays_inside_out_dir(tmp_path):
    from inference.output_paths import output_path
    root = tmp_path / 'out'
    root.mkdir()
    assert output_path(str(root), 'utt-1') == str(root / 'utt-1.wav')
    assert output_path(str(root), 'utt-1', '.dual.wav') == str(root / 'utt-1.dual.wav')
    # 相对路径 / 符号链接形式的 out_dir 也能正确解析
    (tmp_path / 'link').symlink_to(root, target_is_directory=True)
    assert output_path(str(tmp_path / 'link'), 'utt-1') == str(root / 'utt-1.wav')


def test_output_path_rejects_escape(tmp_path):
    from inference.output_paths import output_path
    root = tmp_path / 'out'
    root.mkdir()
    with pytest.raises(ValueError):
        output_path(str(root), '../escape')
    with pytest.raises(ValueError):
        output_path(str(root), str(tmp_path / 'abs'))
    # 已有的符号链接指向 out_dir 之外
    (root / 'link.wav').symlink_to(tmp_path / 'outside.wav')
    with pytest.raises(ValueError):
        output_path(str(root), 'link')


def test_jsonl_rows_with_unsafe_id_are_rejected_at_load(tmp_path):
    """报告里的 PoC：`--input_jsonl` 中一行的 id 为相对路径 / 绝对路径时，读入阶段即报错。"""
    pytest.importorskip('soundfile')
    common = pytest.importorskip('inference.infer_common')
    s2st = pytest.importorskip('inference.infer_s2st')
    out = tmp_path / 'out'
    outside = tmp_path / 'outside'
    outside.mkdir()

    class Args:
        audio = None
        input_jsonl = str(tmp_path / 'eval.jsonl')
        tgt_lang = None
        limit = None
        out_dir = str(out)

    args = Args()
    for bad_id in ('../../outside/pwn', str(outside / 'pwn')):
        pathlib.Path(args.input_jsonl).write_text(
            json.dumps({'id': bad_id, 'audio': 'a.wav', 'tgt_lang': 'ja'}) + '\n', encoding='utf-8')
        with pytest.raises(ValueError):
            common.load_rows(args)
        with pytest.raises(ValueError):
            s2st._load_items(args)
    assert not list(outside.iterdir())
