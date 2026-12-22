from django import template

register = template.Library()


@register.filter
def thousands(number):
    """Format a count with thousands separators."""
    return f'{number:,}'


@register.filter
def signed(number):
    """Format a change with its sign and thousands separators."""
    return f'{number:+,}' if number else '0'
