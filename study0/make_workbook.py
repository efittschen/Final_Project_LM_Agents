from pathlib import Path
import csv
import json

from artifact_tool import Workbook, SpreadsheetFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def add_sheet(wb, name, rows, columns=None):
    sheet = wb.worksheets.add(name)
    if not rows:
        return
    if isinstance(rows[0], dict):
        columns = columns or list(rows[0])
        matrix = [columns] + [[r.get(k, '') for k in columns] for r in rows]
    else:
        matrix = rows
        columns = rows[0]
    sheet.get_range_by_indexes(0, 0, len(matrix), len(columns)).values = matrix
    sheet.get_range_by_indexes(0, 0, 1, len(columns)).format = {
        'fill': '#243B53',
        'font': {'bold': True, 'color': '#FFFFFF'},
        'row_height': 26,
    }
    sheet.freeze_panes.freeze_rows(1)
    for i, col in enumerate(columns):
        width = 54 if col in {'query', 'paper_title', 'paper_url'} else 24
        if 'url' in col or 'status' in col or 'section' in col:
            width = 40
        if col in {'query_id', 'paper_id', 'rank_in_candidate_list'}:
            width = 15
        sheet.get_range_by_indexes(0, i, len(matrix), 1).format.column_width = width


def main():
    q = read_csv(DATA / 'llm_multiagent_100_queries.csv')
    surveys = read_csv(DATA / 'llm_multiagent_100_queries_survey_sources.csv')
    seeds = read_csv(DATA / 'llm_multiagent_100_queries_primary_papers.csv')
    summary = json.loads((OUT / 'summary.json').read_text())

    wb = Workbook.create()
    overview = [
        ['Study 0', 'Count', 'Note'],
        ['Queries', summary['query_count'], '70 survey / 30 recent papers'],
        ['Surveys', summary['survey_count'], ''],
        ['Research paper records', summary['paper_catalog_count'], 'Unique URLs; not all links checked'],
        ['Candidate pairs', summary['candidate_pairs'], 'Topic-based screening'],
        ['Top-10 pairs', summary['top10_pairs'], '10 per query'],
        ['Partial section references', summary['partial_section_reference_pairs'], 'Not a complete gold list'],
        ['Gold relevance checked', summary['full_text_gold_checks'], 'Not reviewed'],
        ['Live search tests', summary['live_search_checks'], 'Not run'],
    ]
    add_sheet(wb, 'Overview', overview)
    add_sheet(wb, '100_Queries', q)
    add_sheet(wb, '8_Surveys', surveys)
    add_sheet(wb, '30_Seed_Papers', seeds)
    SpreadsheetFile.export_xlsx(wb).save(str(OUT / 'llm_multiagent_100_queries.xlsx'))

    wb = Workbook.create()
    add_sheet(wb, 'Overview', overview)
    columns = [
        'query_id', 'query', 'source', 'type', 'topic', 'source_id', 'survey_section',
        'screened_bibliographic_candidates', 'survey_section_citation_candidates_extracted',
        'minimum_ten_topic_candidates', 'ten_FULL_TEXT_relevant_papers_verified',
        'gold_reference_list_complete', 'verification_state', 'source_url', 'seed_paper_url',
        'top15_candidate_ids', 'survey_section_cited_ids_PARTIAL',
    ]
    details = read_csv(OUT / 'llm_multiagent_100_queries_EVIDENCE.csv')
    add_sheet(wb, '100_Queries', details, columns + [k for k in details[0] if k not in columns])
    for name, filename in [
        ('Top10_Screened', 'llm_multiagent_top10_paper_candidates.csv'),
        ('Paper_Candidates', 'llm_multiagent_query_paper_candidates.csv'),
        ('Section_Citations_PARTIAL', 'llm_multiagent_survey_citations_PARTIAL.csv'),
        ('Paper_Catalog', 'llm_multiagent_paper_catalog.csv'),
        ('QA_Audit', 'llm_multiagent_validation_audit.csv'),
        ('8_Surveys', 'llm_multiagent_survey_sources_EVIDENCE.csv'),
    ]:
        add_sheet(wb, name, read_csv(OUT / filename))
    SpreadsheetFile.export_xlsx(wb).save(str(OUT / 'llm_multiagent_100_queries_EVIDENCE.xlsx'))
    print('Excel files written to', OUT)


if __name__ == '__main__':
    main()
