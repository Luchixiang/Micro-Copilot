"""Unified multi-provider LLM and VLM (Vision-Language Model) client for Micro-Copilot.

Supports text and multimodal (text + base64 PNG microscopy overlays/exemplars)
completions across Azure OpenAI, OpenAI-compatible endpoints, and Anthropic Claude.
"""

import base64
import json
import os
from pathlib import Path
from typing import List, Optional, Sequence


DEFAULT_LLM_CONFIG = {
    'provider': os.environ.get('CELLQUANT_LLM_PROVIDER', 'auto'),
    'api_key': (
        os.environ.get('AZURE_OPENAI_API_KEY')
        or os.environ.get('OPENAI_API_KEY')
        or os.environ.get('ANTHROPIC_API_KEY')
        or ''
    ),
    'endpoint': os.environ.get('AZURE_OPENAI_ENDPOINT', os.environ.get('OPENAI_BASE_URL', '')),
    'api_version': os.environ.get('AZURE_OPENAI_API_VERSION', '2024-10-21'),
    'model': os.environ.get('AZURE_OPENAI_MODEL', os.environ.get('OPENAI_MODEL', 'gpt-4o')),
}


class LLMConfigError(RuntimeError):
    pass


def llm_config_path():
    configured_path = os.environ.get('CELLQUANT_LLM_CONFIG')
    if configured_path:
        return Path(configured_path).expanduser()
    return Path.home() / '.cellquant' / 'llm_config.json'


def infer_provider(config):
    provider = str(config.get('provider') or 'auto').strip().lower()
    if provider in ('azure', 'openai', 'anthropic'):
        return provider
    model = str(config.get('model') or '').lower()
    endpoint = str(config.get('endpoint') or '').lower()
    if 'claude' in model or 'anthropic' in endpoint:
        return 'anthropic'
    if 'azure.com' in endpoint or os.environ.get('AZURE_OPENAI_API_KEY'):
        return 'azure'
    if endpoint and 'api.openai.com' not in endpoint and config.get('api_version'):
        return 'azure'
    return 'openai' if not endpoint or 'openai' in endpoint or 'localhost' in endpoint else 'azure'


def load_llm_config():
    config = dict(DEFAULT_LLM_CONFIG)
    path = llm_config_path()
    if path.exists():
        try:
            with open(path, 'r', encoding='utf-8') as f:
                saved_config = json.load(f)
            if isinstance(saved_config, dict):
                config.update({k: v for k, v in saved_config.items() if v is not None})
        except Exception:
            pass
    env_api_key = (
        os.environ.get('AZURE_OPENAI_API_KEY')
        or os.environ.get('OPENAI_API_KEY')
        or os.environ.get('ANTHROPIC_API_KEY')
    )
    if env_api_key:
        config['api_key'] = env_api_key
    return config


def save_llm_config(config):
    path = llm_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = dict(DEFAULT_LLM_CONFIG)
    cleaned.update({k: (v.strip() if isinstance(v, str) else v) for k, v in config.items() if v is not None})
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cleaned, f, indent=2)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def validate_llm_config(config):
    provider = infer_provider(config)
    required = ('api_key', 'endpoint', 'api_version', 'model') if provider == 'azure' else ('api_key', 'model')
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise LLMConfigError(
            f"Missing LLM config field(s) for provider '{provider}': {', '.join(missing)}. "
            "Please fill the LLM settings in the Analysis panel and click Save."
        )
    return config


def require_llm_config():
    return validate_llm_config(load_llm_config())


def encode_image_base64(image_path: str) -> Optional[str]:
    p = Path(image_path)
    if not p.is_file():
        return None
    return base64.b64encode(p.read_bytes()).decode('ascii')


def create_llm_completion(
    prompt: str,
    system_content: str = 'You are an expert computational microscopy agent.',
    config: dict = None,
    messages: list = None,
    image_paths: Optional[Sequence[str]] = None,
):
    """Execute text or multimodal VLM completion across Azure, OpenAI, or Anthropic."""
    cfg = validate_llm_config(config or load_llm_config())
    provider = infer_provider(cfg)

    encoded_imgs: List[tuple] = []
    for img_p in (image_paths or []):
        b64 = encode_image_base64(str(img_p))
        if b64:
            ext = Path(img_p).suffix.lower()
            mime = 'image/jpeg' if ext in ('.jpg', '.jpeg') else 'image/png'
            encoded_imgs.append((mime, b64))

    if provider == 'anthropic':
        import anthropic
        client = anthropic.Anthropic(api_key=cfg['api_key'])
        if messages is not None:
            msg_list = messages
        elif encoded_imgs:
            content_blocks = [{'type': 'image', 'source': {'type': 'base64', 'media_type': m, 'data': d}} for m, d in encoded_imgs]
            content_blocks.append({'type': 'text', 'text': prompt})
            msg_list = [{'role': 'user', 'content': content_blocks}]
        else:
            msg_list = [{'role': 'user', 'content': prompt}]
        resp = client.messages.create(
            model=cfg['model'],
            max_tokens=4096,
            system=system_content,
            messages=msg_list,
        )
        return ''.join(block.text for block in resp.content if hasattr(block, 'text'))

    if provider == 'openai':
        from openai import OpenAI
        kwargs = {'api_key': cfg['api_key']}
        if cfg.get('endpoint'):
            kwargs['base_url'] = cfg['endpoint']
        client = OpenAI(**kwargs)
    else:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=cfg['api_key'],
            azure_endpoint=cfg['endpoint'],
            api_version=cfg['api_version'],
        )

    if messages is not None:
        msg_list = messages
    elif encoded_imgs:
        user_content = [{'type': 'text', 'text': prompt}]
        for mime, b64 in encoded_imgs:
            user_content.append({
                'type': 'image_url',
                'image_url': {'url': f'data:{mime};base64,{b64}'},
            })
        msg_list = [
            {'role': 'system', 'content': system_content},
            {'role': 'user', 'content': user_content},
        ]
    else:
        msg_list = [
            {'role': 'system', 'content': system_content},
            {'role': 'user', 'content': prompt},
        ]

    completion = client.chat.completions.create(
        model=cfg['model'],
        messages=msg_list,
    )
    return completion.choices[0].message.content


def format_llm_exception(error, context='LLM request'):
    return (
        f"{context} failed: {error}. "
        "Please check the LLM API key, endpoint, API version, model name, network connection, "
        "and whether the required client package (openai / anthropic) is installed."
    )
