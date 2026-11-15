from docket import greeting


def test_greeting() -> None:
    assert greeting("Nilo") == "Hola, Nilo"
