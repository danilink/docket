from docket import saludo


def test_saludo() -> None:
    assert saludo("Nilo") == "Hola, Nilo"
