from datetime import datetime

MASK = '_logos_storage_v2'
PARTS = '_logos_key_parts_v2'
RESERVED = {MASK, PARTS, '_logos_edge_mask', 'fact', 'fact_embedding'}
KEY_TEMPLATES: frozenset[tuple[str, str, str]] = frozenset()


def _same_time(value, origin):
    return (type(value) is type(origin) and isinstance(value, (str, datetime))
            and bool(value) and repr(value) == repr(origin))


def _key_parts(key, source, target):
    start, end = source.get('uuid'), target.get('uuid')
    if not all(isinstance(item, str) and item for item in (key, start, end)):
        return None
    if start == end or key.count(start) != 1 or key.count(end) != 1:
        return None
    prefix, _, rest = key.partition(start)
    middle, separator, suffix = rest.partition(end)
    parts = (prefix, middle, suffix)
    if separator and parts in KEY_TEMPLATES and len(start + end) > len(PARTS) + 24:
        return list(parts)
    return None


def encode_storage(original, kind, source, target, *, enabled=0):
    if MASK in original or PARTS in original or kind not in ('RELATES_TO', 'MENTIONS'):
        raise ValueError('Invalid storage input')
    data = dict(original)
    mask = 0
    tenant = source.get('group_id')
    if (enabled & 2 and isinstance(tenant, str) and tenant
            and tenant == target.get('group_id') == data.get('group_id')):
        del data['group_id']
        mask |= 2
    if kind == 'RELATES_TO':
        if enabled & 1 and _same_time(data.get('valid_at'), data.get('created_at')):
            del data['valid_at']
            mask |= 1
        if enabled & 8 and (parts := _key_parts(data.get('business_key'), source, target)):
            data[PARTS] = parts
            del data['business_key']
            mask |= 8
    elif enabled & 4 and _same_time(data.get('created_at'), source.get('created_at')):
        del data['created_at']
        mask |= 4
    if mask:
        data[MASK] = mask
    return data


def decode_storage(stored, kind, source, target):
    data = dict(stored)
    if MASK not in data and PARTS not in data:
        return data
    mask = data.pop(MASK, None)
    allowed = {'RELATES_TO': 11, 'MENTIONS': 6}.get(kind, 0)
    if type(mask) is not int or mask <= 0 or mask & ~allowed or bool(mask & 8) != (PARTS in data):
        raise ValueError('Invalid relationship storage flags')
    for bit, field, origin in ((1, 'valid_at', data), (4, 'created_at', source)):
        if mask & bit:
            value = origin.get('created_at')
            if field in data or not _same_time(value, value):
                raise ValueError('Invalid relationship time')
            data[field] = value
    if mask & 2:
        tenant = source.get('group_id')
        if ('group_id' in data or not isinstance(tenant, str) or not tenant
                or tenant != target.get('group_id')):
            raise ValueError('Invalid relationship tenant')
        data['group_id'] = tenant
    if mask & 8:
        parts = data.pop(PARTS)
        if (not isinstance(parts, list) or len(parts) != 3 or 'business_key' in data
                or not all(isinstance(part, str) for part in parts)):
            raise ValueError('Invalid business key parts')
        key = f'{parts[0]}{source.get("uuid")}{parts[1]}{target.get("uuid")}{parts[2]}'
        if _key_parts(key, source, target) != parts:
            raise ValueError('Unrecognized business key')
        data['business_key'] = key
    return data
