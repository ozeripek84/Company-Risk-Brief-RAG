from riskbrief import changes, data


def risks(company, year):
    return changes.risks(data.passages(company, year, "1A"))


def kinds(old, new):
    out = {"new": set(), "removed": set(), "changed": set()}
    for c in changes.compare(old, new):
        out[c.kind].add(tuple(r.title for r in (c.before, c.after) if r))
    return out


def test_new_removed_and_changed_risks_are_found_and_a_new_number_is_no_change(acme):
    found = kinds(risks(acme, 2024), risks(acme, 2025))
    metals = "We rely on suppliers of rare metals."
    assert found == {
        "new": {("New tariffs could raise the price of our imports.",)},
        "removed": {("A pandemic could close our factories.",)},
        "changed": {(metals, metals)},
    }


def test_only_the_added_sentence_counts_as_changed(acme):
    (change,) = (c for c in changes.compare(risks(acme, 2024), risks(acme, 2025)) if c.kind == "changed")
    assert [s for s, _ in change.added] == [
        "In March, one of these suppliers filed for bankruptcy and closed its smelter."
    ]
    assert change.dropped == []


def test_with_the_years_swapped_new_and_removed_swap(acme):
    forward = kinds(risks(acme, 2024), risks(acme, 2025))
    backward = kinds(risks(acme, 2025), risks(acme, 2024))
    assert backward == {
        "new": forward["removed"],
        "removed": forward["new"],
        "changed": {pair[::-1] for pair in forward["changed"]},
    }


def test_a_report_compared_with_itself_has_no_changes(acme):
    assert changes.compare(risks(acme, 2025), risks(acme, 2025)) == []
