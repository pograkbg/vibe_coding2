"""시그널 패키지. import 시 각 모듈의 @register 데코레이터가 레지스트리를 채웁니다."""

from src.signals.base import FAMILIES, REGISTRY, Signal, register  # noqa: F401
from src.signals import combo, price, sell, trend, valuation  # noqa: F401  (시그널 등록)
