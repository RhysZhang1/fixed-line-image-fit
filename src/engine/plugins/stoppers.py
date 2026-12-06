from engine.registry import register_stopper


@register_stopper("fixed_n")
def fixed_n_stopper(current_n: int, target_n: int, **kwargs) -> bool:
    """Stop only once current_n reaches target_n."""
    return current_n >= target_n
