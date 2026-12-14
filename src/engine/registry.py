from typing import Callable, TypeVar

T = TypeVar("T")

WEIGHT_MAPS: dict[str, Callable] = {}
BACKGROUNDS: dict[str, Callable] = {}
CONFIG_RESOLVERS: dict[str, Callable] = {}
INITIALIZERS: dict[str, Callable] = {}
STOPPERS: dict[str, Callable] = {}
LOSSES: dict[str, Callable] = {}
REFINERS: dict[str, Callable] = {}


def _make_decorator(reg: dict[str, Callable]):
    def decorator(name: str):
        def wrapper(fn: T) -> T:
            reg[name] = fn
            return fn
        return wrapper
    return decorator


def _get_from(reg: dict[str, Callable], slot: str, name: str) -> Callable:
    if name not in reg:
        raise KeyError(f"Unknown {slot} plugin '{name}'. Available: {sorted(reg.keys())}")
    return reg[name]


register_weight_map = _make_decorator(WEIGHT_MAPS)
register_background = _make_decorator(BACKGROUNDS)
register_config_resolver = _make_decorator(CONFIG_RESOLVERS)
register_initializer = _make_decorator(INITIALIZERS)
register_stopper = _make_decorator(STOPPERS)
register_loss = _make_decorator(LOSSES)
register_refiner = _make_decorator(REFINERS)


def get_weight_map(name: str):
    return _get_from(WEIGHT_MAPS, "weight_map", name)


def get_background(name: str):
    return _get_from(BACKGROUNDS, "background", name)


def get_config_resolver(name: str):
    return _get_from(CONFIG_RESOLVERS, "config_resolver", name)


def get_initializer(name: str):
    return _get_from(INITIALIZERS, "initializer", name)


def get_stopper(name: str):
    return _get_from(STOPPERS, "stopper", name)


def get_loss(name: str):
    return _get_from(LOSSES, "loss", name)


def get_refiner(name: str):
    return _get_from(REFINERS, "refiner", name)
