"""
Tests for conference name/year parsing helpers.
"""

from abstracts_explorer.utils.conference_utils import resolve_conference_years


class TestResolveConferenceYears:
    """Tests for resolve_conference_years."""

    def test_four_digit_year(self):
        assert resolve_conference_years("NeurIPS 2025") == ("NeurIPS", [2025])

    def test_multi_word_conference(self):
        assert resolve_conference_years("IEEE VIS 2024") == ("IEEE VIS", [2024])

    def test_apostrophe_two_digit_year(self):
        assert resolve_conference_years("ICLR'26") == ("ICLR", [2026])

    def test_space_two_digit_year(self):
        assert resolve_conference_years("ICLR 26") == ("ICLR", [2026])

    def test_no_year(self):
        assert resolve_conference_years("ICLR") == ("ICLR", None)

    def test_whitespace_is_stripped(self):
        assert resolve_conference_years("  NeurIPS 2025  ") == ("NeurIPS", [2025])

    def test_non_year_trailing_number_is_kept(self):
        assert resolve_conference_years("NeurIPS 123") == ("NeurIPS 123", None)

    def test_empty_string(self):
        assert resolve_conference_years("") == ("", None)

    def test_no_trailing_year_keeps_years(self):
        assert resolve_conference_years("ICLR", [2025, 2026]) == ("ICLR", [2025, 2026])

    def test_trailing_year_added_to_explicit_years(self):
        assert resolve_conference_years("NeurIPS 2025", [2024]) == ("NeurIPS", [2024, 2025])

    def test_trailing_year_already_present(self):
        assert resolve_conference_years("NeurIPS 2025", [2025]) == ("NeurIPS", [2025])

    def test_years_are_copied(self):
        years = [2025]
        _, resolved = resolve_conference_years("NeurIPS 2025", years)
        assert resolved == [2025]
        assert resolved is not years
