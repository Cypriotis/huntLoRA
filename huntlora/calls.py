"""Structural native-call extraction and typed, independent scoring."""
import json
import re

from jsonschema import Draft202012Validator


class _NativeValues:
    """Read native unquoted-key objects and escape-delimited string values."""
    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def space(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def take(self, token: str) -> bool:
        self.space()
        if self.text.startswith(token, self.pos):
            self.pos += len(token)
            return True
        return False

    def key(self) -> str:
        self.space()
        match = re.match(r'[A-Za-z_][A-Za-z0-9_]*', self.text[self.pos:])
        if match is None:
            raise ValueError('invalid argument key')
        self.pos += len(match[0])
        return match[0]

    def value(self):
        self.space()
        if self.take('<escape>'):
            end = self.text.find('<escape>', self.pos)
            if end == -1:
                raise ValueError('unterminated string')
            value = self.text[self.pos:end]
            self.pos = end + len('<escape>')
            return value
        if self.take('{'):
            obj = {}
            if self.take('}'):
                return obj
            while True:
                key = self.key()
                if key in obj or not self.take(':'):
                    raise ValueError('duplicate argument or missing colon')
                obj[key] = self.value()
                if self.take('}'):
                    return obj
                if not self.take(','):
                    raise ValueError('missing argument separator')
        if self.take('['):
            values = []
            if self.take(']'):
                return values
            while True:
                values.append(self.value())
                if self.take(']'):
                    return values
                if not self.take(','):
                    raise ValueError('missing array separator')
        match = re.match(r'(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)', self.text[self.pos:])
        if match is None:
            raise ValueError('invalid native value')
        self.pos += len(match[0])
        return json.loads(match[0])


def parse_native_call(raw_text: str) -> dict:
    raw_text = raw_text.strip()
    raw_text = re.sub(r'(?:<start_function_response>)?(?:<end_of_turn>|<eos>)?$', '', raw_text).rstrip()
    starts = raw_text.count('<start_function_call>')
    if starts == 0:
        return {'call': None, 'parse_error': 'no_call'}
    if starts > 1:
        return {'call': None, 'parse_error': 'multiple_calls'}
    if '<end_function_call>' not in raw_text:
        return {'call': None, 'parse_error': 'incomplete_call'}
    if not raw_text.startswith('<start_function_call>') or not raw_text.endswith('<end_function_call>'):
        return {'call': None, 'parse_error': 'non_call_prose'}
    match = re.fullmatch(r'<start_function_call>call:(\w+)(\{.*\})<end_function_call>', raw_text, re.DOTALL)
    if match is None:
        return {'call': None, 'parse_error': 'malformed_call'}
    try:
        reader = _NativeValues(match[2])
        arguments = reader.value()
        reader.space()
        if reader.pos != len(match[2]):
            raise ValueError('trailing argument text')
    except (ValueError, RecursionError):
        return {'call': None, 'parse_error': 'malformed_call'}
    return {'call': {'tool': match[1], 'arguments': arguments}, 'parse_error': None}


def score_prediction(raw_text: str, expected: dict, catalog: list[dict], available_tools: list[str]) -> dict:
    """Score exactly one prediction; keep structural calls even on schema errors."""
    parsed = parse_native_call(raw_text)
    call = parsed['call']
    result = dict(parsed, parsing_success=call is not None, schema_valid=False,
                  tool_choice_match=False, argument_exact_match=False,
                  complete_call_match=False, error=parsed['parse_error'], schema_errors=[])
    if call is None:
        return result
    result['argument_exact_match'] = (json.dumps(call['arguments'], sort_keys=True)
                                      == json.dumps(expected['arguments'], sort_keys=True))
    schemas = {e['function']['name']: e['function']['parameters'] for e in catalog}
    tool = call['tool']
    if tool not in schemas:
        result['error'] = 'unknown_tool'
        return result
    if tool not in available_tools:
        result['error'] = 'unavailable_tool'
        return result
    result['tool_choice_match'] = tool == expected['tool']
    errors = argument_schema_errors(call['arguments'], schemas[tool])
    result['schema_errors'] = errors
    result['schema_valid'] = not errors
    result['error'] = 'schema_invalid' if errors else None
    result['complete_call_match'] = result['tool_choice_match'] and result['argument_exact_match'] and result['schema_valid']
    return result


def argument_schema_errors(arguments: dict, schema: dict) -> list[str]:
    """Use the same strict argument policy for targets and predicted calls."""
    errors = [e.message for e in Draft202012Validator(schema).iter_errors(arguments)]
    for key, value in arguments.items():
        kind = schema['properties'].get(key, {}).get('type')
        if kind == 'integer' and type(value) is not int:
            errors.append(f'{key}: expected integer without coercion')
    return errors
