# Derived from claude-video (MIT), 03ceb42f7fa2c4439aca01752118044baabffb8f. Modified for video-sense.
#!/usr/bin/env python3
"""Shared configuration: literal dotenv values, explicit precedence, atomic writes."""
from __future__ import annotations

import math
import os
import re
import tempfile
from pathlib import Path

CONFIG_DIR = Path.home() / '.config' / 'video-sense'
CONFIG_FILE = CONFIG_DIR / '.env'


class ConfigError(ValueError):
    """A safe diagnostic that never includes a configuration value."""


def read_env_text(path: Path) -> str:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ''
    except OSError:
        raise ConfigError(f'Cannot read config {path}; check file permissions.') from None
    try:
        text = data.decode('utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
        if '\x00' in text:
            raise UnicodeError()
        return text
    except UnicodeError:
        raise ConfigError(f'Cannot decode config {path}; save it as UTF-8 (or BOM-marked UTF-16).') from None


def parse_env(text: str, path: Path) -> dict[str, str]:
    """Last assignment wins. No expansion or escape interpretation (Windows paths work)."""
    values = {}
    for number, line in enumerate(text.splitlines(), 1):
        raw = line.strip()
        if not raw or raw.startswith('#') or '=' not in raw:
            continue
        key, value = raw.split('=', 1)
        key, value = key.strip(), value.strip()
        if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', key):
            continue
        if value.startswith(('"', "'")):
            close = value.find(value[0], 1)
            if close < 0 or (value[close + 1:].strip() and not value[close + 1:].strip().startswith('#')):
                raise ConfigError(f'Malformed quoted value in {path}, line {number}; fix the quotes.')
            value = value[1:close]
        else:
            value = re.split(r'\s+#', value, maxsplit=1)[0].rstrip()
        values[key] = value
    return values


def read_env_file(path: Path | None = None) -> dict[str, str]:
    path = CONFIG_FILE if path is None else path
    return parse_env(read_env_text(path), path)


def write_settings(values: dict[str, str], path: Path | None = None) -> None:
    """Replace all assignments for these keys, preserving other lines and comments."""
    path = CONFIG_FILE if path is None else path
    text = read_env_text(path)
    parse_env(text, path)  # Never overwrite unreadable or malformed configuration.
    lines = []
    for line in text.splitlines():
        key = line.partition('=')[0].strip()
        if key not in values:
            lines.append(line)
    for key, value in values.items():
        if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', key) or any(c in value for c in '\r\n'):
            raise ConfigError('Invalid configuration assignment.')
        quote = '"' if '"' not in value else "'"
        if quote in value:
            raise ConfigError('Configuration values cannot contain both kinds of quotes.')
        lines.append(f'{key}={quote}{value}{quote}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.video-sense-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write('\n'.join(lines) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


CACHE_ROOT = Path.home() / '.cache' / 'video-sense'
MODELS = {'siglip-b16', 'mobileclip2-s2'}
TRANSCRIPTS = {'auto', 'off'}                     # auto = captions only; audio is never transcribed
OLD_TRANSCRIPTS = {'whisperx', 'groq', 'openai'}  # earlier settings: treated as auto
ACCELERATORS = {'coreml', 'cuda', 'cpu'}
BUDGETS = {'small': 3000, 'medium': 6000, 'large': 12000}      # image-token budget by name
GPU_MODES = {'auto', 'never'}
# Preferences a user can set (name -> setting): `setup.py --set name=value`, and all but persona asked at install by plugin.json's userConfig
PREFERENCES = {'budget': 'VIDEO_SENSE_BUDGET', 'gpu': 'VIDEO_SENSE_GPU', 'keep_media_days': 'VIDEO_SENSE_KEEP_MEDIA_DAYS',
               'persona': 'VIDEO_SENSE_PERSONA'}


def check_preference(name: str, value: str) -> tuple[str, str]:
    """(setting name, value to store), or ConfigError when the value is not allowed."""
    if name not in PREFERENCES:
        raise ConfigError(f"Unknown preference {name!r}; choose from {', '.join(sorted(PREFERENCES))}.")
    value = str(value).strip().lower()
    if name == 'budget' and value not in BUDGETS:
        positive_number(value, 'budget')
    elif name == 'gpu' and value not in GPU_MODES:
        raise ConfigError('gpu must be auto or never.')
    elif name == 'keep_media_days':
        positive_number(value, 'keep_media_days')
    elif name == 'persona':
        from blocks.personas import PERSONAS
        if value not in PERSONAS:
            raise ConfigError(f"persona must be one of {', '.join(PERSONAS)}.")
    return PREFERENCES[name], value


_chosen: str | None = None


def choose_accelerator(duration: float, needs_ocr: bool) -> str:
    """Use the configured GPU only where it pays off: long videos, or OCR. Short videos are faster on the CPU."""
    global _chosen
    _chosen = None                       # forget an earlier choice before reading the setting
    cfg = get_config()
    wanted = cfg['accelerator']
    if wanted != 'cpu' and duration < cfg['gpu_min_seconds'] and not needs_ocr:
        _chosen = 'cpu'
    return _chosen or wanted


def get_config() -> dict:
    file_values = read_env_file()

    def setting(name, default=''):
        return os.environ.get(name, file_values.get(name, default)).strip()

    transcript = setting('VIDEO_SENSE_TRANSCRIPT', 'auto')
    if transcript in OLD_TRANSCRIPTS:
        transcript = 'auto'
    if transcript not in TRANSCRIPTS:
        raise ConfigError('VIDEO_SENSE_TRANSCRIPT must be auto or off.')
    model = setting('VIDEO_SENSE_MODEL', 'siglip-b16')
    if model not in MODELS:
        raise ConfigError('VIDEO_SENSE_MODEL must be siglip-b16 or mobileclip2-s2.')
    accel = setting('VIDEO_SENSE_ACCELERATOR', 'cpu')
    gpu = setting('VIDEO_SENSE_GPU', 'auto').lower()
    if gpu not in GPU_MODES:
        raise ConfigError('VIDEO_SENSE_GPU must be auto or never.')
    if gpu == 'never':
        accel = 'cpu'
    return {
        'config_file': str(CONFIG_FILE),
        'setup_complete': setting('SETUP_COMPLETE', 'false').lower() == 'true',
        'model': model,
        'budget': BUDGETS.get(setting('VIDEO_SENSE_BUDGET', 'small').lower()) or int(positive_number(setting('VIDEO_SENSE_BUDGET'), 'VIDEO_SENSE_BUDGET')),
        'transcript': transcript,
        'accelerator': _chosen or (accel if accel in ACCELERATORS else 'cpu'),
        'gpu': gpu,
        'gpu_min_seconds': float(setting('VIDEO_SENSE_GPU_MIN_SECONDS', '300')),
        'keep_media_days': positive_number(setting('VIDEO_SENSE_KEEP_MEDIA_DAYS', '7'), 'VIDEO_SENSE_KEEP_MEDIA_DAYS'),
        'index_ttl_days': positive_number(setting('VIDEO_SENSE_INDEX_TTL_DAYS', '30'), 'VIDEO_SENSE_INDEX_TTL_DAYS'),
        'model_dir': Path(setting('VIDEO_SENSE_MODEL_DIR') or CACHE_ROOT / 'models').expanduser(),
        'accepted': {k[len('VIDEO_SENSE_ACCEPTED_'):].lower().replace('_', '-'): v.lower() == 'true'
                     for k, v in file_values.items() if k.startswith('VIDEO_SENSE_ACCEPTED_')},
        'sub_lang': setting('VIDEO_SENSE_SUB_LANG', 'auto'),
        'cookies_file': setting('VIDEO_SENSE_COOKIES_FILE'),
        'cookies_from_browser': setting('VIDEO_SENSE_COOKIES_FROM_BROWSER'),
    }


def positive_number(value, name: str) -> float:
    try:
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise ValueError()
        return number
    except (TypeError, ValueError):
        raise ConfigError(f'{name} must be a finite positive number.') from None

