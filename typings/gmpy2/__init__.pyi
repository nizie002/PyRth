class mpfr:
    @property
    def precision(self) -> int: ...

class context:
    precision: int

def get_context() -> context: ...
