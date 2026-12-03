from qdrss.stations import notes, station


def test_publishers_fold_into_their_station():
    assert station("NPR") == "NPR"
    assert station("WNYC Studios and The New Yorker") == "WNYC"
    assert station("Science Friday and WNYC Studios") == "WNYC"
    assert station("KQED and Snap Studios") == "KQED"
    assert station("WHYY | PRX") == "WHYY"  # the member station, not the distributor
    assert station("Snap Judgment and PRX") == "PRX and Radiotopia"
    assert station("David Martin Davies") == "Texas Public Radio"
    assert station("Marketplace Universe") == "Marketplace (APM)"
    assert station("Some New Station") == "Some New Station"


def test_notes_read_each_feeds_comment_in_one_section(tmp_path):
    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        "other:\n- name: a\n  url: https://a.test/f\n  # A — NPR; latest 2026-01-01\n"
        "npr:\n# a section note — not a feed\n- name: b\n  url: https://b.test/f\n  # Fresh Air — NPR; latest 2026-10-07\n"
        "- name: c\n  url: https://c.test/f\n  # The Rundown | Chicago News — WBEZ Chicago\n"
        "- name: d\n  url: https://d.test/f\n")
    assert notes(manifest, "npr") == {"b": ("Fresh Air", "NPR"), "c": ("The Rundown | Chicago News", "WBEZ Chicago")}
