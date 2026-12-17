"""Human-readable constraints (``'q<1.3'``, ``'6<=H<=7'``, ``'rot_per is defined'``) and their
``field|OPERATOR|value`` form.

Shared by the JPL Small-Body Database query, whose API takes that form as it is, and the alert filters, which
evaluate it against an alert. Kept free of heavy imports so that models can use it.
"""

import re

_CHAIN_PATTERN = re.compile(
    r"""
    ^\s*
    (?P<a>.+?)\s*
    (?P<op1><=|<|>=|>)\s*
    (?P<field>[A-Za-z_][A-Za-z0-9_\.]*)\s*
    (?P<op2><=|<|>=|>)\s*
    (?P<b>.+?)\s*
    $
    """,
    re.VERBOSE,
)


def translate_constraints(constraints):
    """Translate a list of constraint strings into a list of ``field|OPERATOR|value`` strings.

    The operators are LT, LE, GT, GE, EQ and NE with one value, RG (inclusive range) and RE (exclusive range) with
    a minimum and a maximum, and DF (defined) and ND (not defined) with none.

    Raises
    ------
    ValueError
        If a constraint is not in a supported form.
    """
    translated = []

    for c in constraints:
        s = c.strip()
        lower = s.lower()

        if lower.endswith('is defined'):
            field = s[: -len(' is defined')].strip()
            if field == '':
                raise ValueError(f'Invalid "is defined" constraint (missing field): {c}')
            translated.append(f'{field}|DF')
            continue

        if lower.endswith('is not defined'):
            field = s[: -len(' is not defined')].strip()
            if field == '':
                raise ValueError(f'Invalid "is not defined" constraint (missing field): {c}')
            translated.append(f'{field}|ND')
            continue

        # Between 2 values
        m = _CHAIN_PATTERN.match(s)
        if m:
            a = m.group('a').strip()
            op1 = m.group('op1')
            field = m.group('field').strip()
            op2 = m.group('op2')
            b = m.group('b').strip()

            lt_like = {'<', '<='}
            gt_like = {'>', '>='}

            if op1 in lt_like and op2 in lt_like:
                # a (min) op1 field op2 b (max)
                min_val, max_val = a, b
                left_incl = op1 == '<='
                right_incl = op2 == '<='

            elif op1 in gt_like and op2 in gt_like:
                # a (max) op1 field op2 b (min)
                min_val, max_val = b, a
                left_incl = op2 == '>='
                right_incl = op1 == '>='

            else:
                raise ValueError(f'Unsupported chained comparison direction (must both point same way): {c}')

            # Only allow both-inclusive (RG) or both-exclusive (RE)
            if left_incl and right_incl:
                translated.append(f'{field}|RG|{min_val}|{max_val}')
            elif (not left_incl) and (not right_incl):
                translated.append(f'{field}|RE|{min_val}|{max_val}')
            else:
                raise ValueError(f'Mixed inclusive/exclusive ranges not supported (use <=...<= or <...< ): {c}')

            continue

        # Single value
        if '<=' in s:
            field, value = s.split('<=', 1)
            translated.append(f'{field.strip()}|LE|{value.strip()}')
        elif '>=' in s:
            field, value = s.split('>=', 1)
            translated.append(f'{field.strip()}|GE|{value.strip()}')
        elif '<' in s:
            field, value = s.split('<', 1)
            translated.append(f'{field.strip()}|LT|{value.strip()}')
        elif '>' in s:
            field, value = s.split('>', 1)
            translated.append(f'{field.strip()}|GT|{value.strip()}')
        elif '==' in c:
            field, value = c.split('==')
            translated.append(f'{field.strip()}|EQ|{value.strip()}')
        elif '!=' in c:
            field, value = c.split('!=')
            translated.append(f'{field.strip()}|NE|{value.strip()}')
        else:
            raise ValueError(f'Unsupported constraint format: {c}')

    return translated
