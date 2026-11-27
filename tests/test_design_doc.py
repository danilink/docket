from docket.facts import Fact, facts_table, render

FACT = Fact("read exactly (text)", "15/19 (79%, 57%-91%)", "evals/baseline.json", "lfm3")


def test_the_facts_become_table_rows_with_their_source() -> None:
    assert facts_table([FACT]) == (
        "| read exactly (text) | 15/19 (79%, 57%-91%) | `evals/baseline.json` (lfm3) |"
    )


def test_the_template_gets_its_facts_and_a_rounded_share_of_code() -> None:
    template = "{{facts}}\n{{total_lines}} / {{model_lines}} / {{model_share}}"

    document = render(template, [FACT], model_lines=1421, total_lines=10340)

    assert document.splitlines()[0].startswith("| read exactly")
    assert document.splitlines()[1] == "10 300 / 1 400 / 14%"
