"""Draw expanded grouping figures only, from checked saved summaries."""

import json

from twilight_zone_explorer.grouping_paths import SOURCE, design_counts


def main():
    _, _, planned = design_counts()
    audit = json.loads((SOURCE / "audit.json").read_text())
    assert audit["independently_checked_collections"] == planned
    import report_combined_sampling_recovery
    import report_grouping_figures
    import report_separate_group_recovery

    report_grouping_figures.raw_grouping()
    report_separate_group_recovery.main()
    report_combined_sampling_recovery.main()


if __name__ == "__main__":
    main()
