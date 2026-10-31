"""FunctionGemma messages and rendering through the pinned native tokenizer."""
from copy import deepcopy
import json
import hashlib
from pathlib import Path

from jsonschema import Draft202012Validator

from .corpus import build_model_input


MODEL_ID = 'google/functiongemma-270m-it'
MODEL_REVISION = '39eccb091651513a5dfb56892d3714c1b5b8276c'
DEVELOPER_INSTRUCTION = 'You are a model that can do function calling with the following functions'


def build_messages(record: dict, catalog: list[dict], *, target: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Construct inference turns without accessing the preferred call."""
    visible = build_model_input(record, catalog)
    messages: list[dict] = [{'role': 'developer', 'content': DEVELOPER_INSTRUCTION},
                           {'role': 'user', 'content': json.dumps(visible['incident'], ensure_ascii=False, sort_keys=True)}]
    if target is not None:
        schemas = {e['function']['name']: e['function']['parameters'] for e in visible['tools']}
        if (set(target) != {'tool', 'arguments'} or target['tool'] not in schemas
                or not isinstance(target['arguments'], dict)):
            raise ValueError('supervised target must name an available tool with an argument object')
        schema = schemas[target['tool']]
        errors = list(Draft202012Validator(schema).iter_errors(target['arguments']))
        invalid_integer = any(schema['properties'].get(k, {}).get('type') == 'integer' and type(v) is not int
                              for k, v in target['arguments'].items())
        if errors or invalid_integer:
            raise ValueError('supervised target arguments must satisfy the canonical schema without coercion')
        messages.append({'role': 'assistant', 'tool_calls': [{'type': 'function', 'function': {
            'name': target['tool'], 'arguments': deepcopy(target['arguments'])}}]})
    return messages, visible['tools']


def load_tokenizer(cache_dir: str | Path, *, local_files_only: bool = False):
    """Use existing Hub authentication; never accept model terms automatically."""
    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        snapshot = snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=str(cache_dir),
            local_files_only=local_files_only,
            allow_patterns=['config.json', 'tokenizer*', 'chat_template.jinja', 'special_tokens_map.json'])
        # Transformers 4.57.3 probes Hub metadata for repository-name inputs even
        # in offline mode; a verified local snapshot avoids that unrelated probe.
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                  fix_mistral_regex=False)
    except (OSError, ValueError, ImportError) as exc:
        raise RuntimeError('FunctionGemma assets unavailable. Request/accept access at '
            'https://huggingface.co/google/functiongemma-270m-it, then authenticate locally '
            'with .venv/Scripts/hf.exe auth login. Install requirements-inference.txt. '
            'No native-template verification or inference completed.') from exc
    if not isinstance(tokenizer.chat_template, str) or '<start_function_call>' not in tokenizer.chat_template:
        raise RuntimeError('pinned tokenizer lacks the native FunctionGemma template')
    for token in ('<start_function_call>', '<end_function_call>', '<escape>'):
        if tokenizer.convert_tokens_to_ids(token) == tokenizer.unk_token_id:
            raise RuntimeError(f'pinned tokenizer lacks native token {token}')
    return tokenizer


def render_input(record: dict, catalog: list[dict], tokenizer, *, max_input_tokens: int = 4096,
                 target: dict | None = None) -> dict:
    """Render and tokenize with the actual template, with no silent truncation."""
    messages, tools = build_messages(record, catalog, target=target)
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                         add_generation_prompt=target is None)
    ids = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                        add_generation_prompt=target is None, truncation=False)
    if not ids or len(ids) > max_input_tokens:
        raise ValueError(f'input token overflow: {len(ids)} tokens exceeds limit {max_input_tokens}')
    return dict(messages=messages, tools=tools, text=text, input_ids=ids,
                prompt_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
                template_sha256=hashlib.sha256(tokenizer.chat_template.encode('utf-8')).hexdigest())
