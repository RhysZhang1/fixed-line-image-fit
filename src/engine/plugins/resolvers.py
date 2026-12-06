from engine.registry import register_config_resolver
from engine.types import Recipe


@register_config_resolver("fixed")
def fixed_config_resolver(target, weight_map, recipe: Recipe, **kwargs) -> tuple[float, float, int]:
    """Validate and return user-specified (width, alpha, num_lines)."""
    if recipe.width is None or recipe.alpha is None or recipe.num_lines is None:
        raise ValueError(
            "ConfigResolver 'fixed' requires width, alpha, and num_lines to all be specified."
        )
    w = float(recipe.width)
    a = float(recipe.alpha)
    n = int(recipe.num_lines)
    if w <= 0.0 or not (0.0 < a <= 1.0) or n < 0:
        raise ValueError(f"Invalid line config: width={w}, alpha={a}, num_lines={n}")
    return w, a, n
