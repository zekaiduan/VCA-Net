





from dataclasses import fields, is_dataclass
import re

SURROGATE = re.compile('[\ud800-\udfff]')
UNITS = re.compile('[\ud800-\udbff][\udc00-\udfff]|[\ud800-\udfff]')


def repair_text(text):
    if not SURROGATE.search(text):
        return text, []
    edits = []

    def replace(match):
        raw = match.group()
        if len(raw) == 2:
            result = chr(0x10000 + ((ord(raw[0]) - 0xD800) << 10) + ord(raw[1]) - 0xDC00)
            action = 'joined_utf16_pair'
        else:
            result = '\ufffd'
            action = 'unrecoverable_code_unit'
        edits.append({'offset': match.start(), 'code_units': [ord(c) for c in raw],
                      'replacement_codepoint': ord(result), 'action': action})
        return result

    return UNITS.sub(replace, text), edits


def repair_document(document):
    pass
    repairs = []

    def walk(value, path):
        if isinstance(value, str):
            clean, edits = repair_text(value)
            if edits:
                repairs.append({'field': path, 'original_escaped': value.encode('unicode_escape').decode('ascii'),
                                'edits': edits})
            return clean
        if is_dataclass(value):
            for field in fields(value):
                if field.name != 'unicode_repairs':
                    setattr(value, field.name, walk(getattr(value, field.name), path + '.' + field.name))
            return value
        if isinstance(value, list):
            return [walk(v, path + f'[{i}]') for i, v in enumerate(value)]
        if isinstance(value, tuple):
            return tuple(walk(v, path + f'[{i}]') for i, v in enumerate(value))
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                clean_key = walk(key, path + '.<key>')
                if clean_key in result:
                    raise ValueError('Unicode repair would merge distinct dictionary keys; inspect the PDF.')
                result[clean_key] = walk(item, path + '.' + str(clean_key))
            return result
        return value

    walk(document, 'document')
    document.meta.unicode_repairs.extend(repairs)
    return document
