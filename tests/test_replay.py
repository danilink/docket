from docket.llm import Rejected
from docket.replay import ReplayedExtractor, parse_recorded


def test_recorded_readings_are_read_from_json_lines() -> None:
    text = '{"id": "text/boxes", "text": "ALBARÁN ALB-1", "reading": "{}"}\n\n'

    [recorded] = parse_recorded(text)

    assert (recorded.id, recorded.text, recorded.reading) == ("text/boxes", "ALBARÁN ALB-1", "{}")


async def test_the_replay_answers_with_the_recorded_reading_or_rejects() -> None:
    replay = ReplayedExtractor({"ALBARÁN ALB-1": '{"reference": "ALB-1", "lines": []}'})

    assert await replay("ALBARÁN ALB-1") == '{"reference": "ALB-1", "lines": []}'
    assert isinstance(await replay("otro albarán"), Rejected)
