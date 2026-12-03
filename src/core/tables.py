"""Arrow tables whose optional scientific fields can first appear on any row."""
import json

import pyarrow as pa


def records_table(rows):
    # from_pylist otherwise takes top-level column names from the first record.
    fields = dict.fromkeys(key for row in rows for key in row)
    return pa.Table.from_pylist([{key: row.get(key) for key in fields} for row in rows])


def _merged_type(types):
    """Common Arrow type, or None when values must be kept as canonical JSON.

    Structs are unified field by field so a column first seen on one model's rows
    can be extended by another model without dropping fields. A leaf whose type
    genuinely differs (for example one protocol records a scalar where another
    records a struct) cannot share an Arrow type, so that column becomes a JSON
    string instead of failing the whole merge.
    """
    defined = [kind for kind in types if kind is not None and not pa.types.is_null(kind)]
    if not defined:
        return pa.null()
    head = defined[0]
    if all(kind.equals(head) for kind in defined[1:]):
        return head
    if all(pa.types.is_struct(kind) for kind in defined):
        fields = []
        for name in dict.fromkeys(field.name for kind in defined for field in kind):
            child = _merged_type([kind.field(name).type for kind in defined if kind.get_field_index(name) != -1])
            if child is None:
                return None
            fields.append(pa.field(name, child))
        return pa.struct(fields)
    if all(pa.types.is_list(kind) or pa.types.is_large_list(kind) for kind in defined):
        child = _merged_type([kind.value_type for kind in defined])
        return None if child is None else pa.list_(child)
    if all(pa.types.is_integer(kind) or pa.types.is_floating(kind) for kind in defined):
        return pa.float64() if any(pa.types.is_floating(kind) for kind in defined) else pa.int64()
    return None


def _coerce(value, kind):
    if value is None:
        return None
    if pa.types.is_struct(kind) and isinstance(value, dict):
        return {field.name: _coerce(value.get(field.name), field.type) for field in kind}
    if (pa.types.is_list(kind) or pa.types.is_large_list(kind)) and isinstance(value, list):
        return [_coerce(item, kind.value_type) for item in value]
    return value


def _field_type(types):
    kind = _merged_type(types)
    if kind is not None:
        return kind
    defined = [item for item in types if not pa.types.is_null(item)]
    structured = (pa.types.is_struct, pa.types.is_list, pa.types.is_large_list)
    if not any(any(check(item) for check in structured) for item in defined):
        raise ValueError("Incompatible scalar column types: " + ", ".join(map(str, defined)))
    return pa.string()


def merged_records_table(rows, tables):
    """One table from heterogeneous source schemas, preserving every field value.

    Columns equal across sources keep their Arrow type with missing nested fields
    filled by null. Columns with irreconcilable types (heterogeneous model
    protocols) are stored as deterministic JSON text so both models can share the
    same long table without either protocol being rewritten or discarded.
    """
    fields = {}
    for table in tables:
        if table is None:
            continue
        for field in table.schema:
            fields.setdefault(field.name, []).append(field.type)
    schema = pa.schema([
        pa.field(name, _field_type(types))
        for name, types in fields.items()
    ])
    columns = []
    for field in schema:
        values = []
        for row in rows:
            value = _coerce(row.get(field.name), field.type)
            if pa.types.is_string(field.type) and isinstance(value, (dict, list)):
                value = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            values.append(value)
        columns.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(columns, schema=schema)
