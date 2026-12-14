import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)


def load_csv(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def split_tags(text):
    return set(filter(None, text.split(';')))


def section_numbers(query):
    qid = query['query_id']
    # These three labels name a parent section. Use the subsection the query is about.
    if qid in {'Q007', 'Q008', 'Q009'}:
        return {'Q007': ['4.1.4'], 'Q008': ['4.2.1'], 'Q009': ['4.1.3']}[qid]
    label = query['survey_section']
    numbers = re.findall(r'\b\d+(?:\.\d+)+\b', label)
    if numbers:
        return numbers
    m = re.match(r'^\s*(\d+)\b', label)
    return [m.group(1)] if m else []


def matching_sections(query, paper):
    if query['source'] != 'survey':
        return []
    prefixes = section_numbers(query)
    matched = []
    for ref in sorted(paper['section_refs']):
        if ':' not in ref:
            continue
        source, number = ref.split(':', 1)
        if source != query['source_id']:
            continue
        if any(number == n or number.startswith(n + '.') for n in prefixes):
            matched.append(ref)
    return matched


def rank_candidates(query, papers, query_axes):
    axes = query_axes[query['query_id']]
    ranked = []
    for paper in papers:
        if 'survey' in paper['tags']:
            continue
        matched = [axis for axis in axes if axis in paper['tags']]
        is_seed = 'primary_' + query['query_id'] in paper['groups']
        if len(matched) < 2 and not is_seed:
            continue
        section_refs = matching_sections(query, paper)
        score = 10 * len(matched)
        # earlier labels count more: 4, 3, 2, 1
        score += sum(4 - i for i, axis in enumerate(axes) if axis in paper['tags'])
        score += 15 if is_seed else 0
        score += 2 if any(r.startswith(query['source_id'] + ':') for r in paper['section_refs']) else 0
        score += 12 if section_refs else 0
        ranked.append((score, paper, matched, section_refs, is_seed))

    ranked.sort(key=lambda item: (-item[0], item[1]['paper_id']))
    unique = []
    seen = set()
    for item in ranked:
        title = re.sub('[^a-z0-9]+', '', item[1]['title'].lower())
        if title in seen:
            continue
        seen.add(title)
        unique.append(item)
    return unique


def main():
    queries = load_csv('llm_multiagent_100_queries.csv')
    surveys = load_csv('llm_multiagent_100_queries_survey_sources.csv')
    seeds = load_csv('llm_multiagent_100_queries_primary_papers.csv')
    source_papers = load_csv('paper_topics.csv')
    query_axes = {
        row['query_id']: row['axes'].split(';')
        for row in load_csv('query_topics.csv')
    }
    papers = [{
        'paper_id': row['paper_id'],
        'title': row['paper_title'],
        'url': row['paper_url'],
        'tags': split_tags(row['topics']),
        'groups': split_tags(row['source_groups']),
        'section_refs': split_tags(row['survey_section_refs']),
    } for row in source_papers]
    assert len(queries) == 100 and len(surveys) == 8 and len(seeds) == 30
    assert len(query_axes) == 100
    assert all(len(axes) == 4 for axes in query_axes.values())

    survey_urls = {s['source_id']: s['url'] for s in surveys}
    query_rows, candidates, section_citations, audit = [], [], [], []
    missing_sections = []

    for q in queries:
        qid = q['query_id']
        ranked = rank_candidates(q, papers, query_axes)
        if len(ranked) < 10:
            raise ValueError(f'{qid}: only {len(ranked)} candidates')

        cited = [
            (p, matching_sections(q, p))
            for p in papers if matching_sections(q, p)
        ]
        cited.sort(key=lambda item: item[0]['paper_id'])
        if q['source'] == 'survey' and not cited:
            missing_sections.append(qid)

        for p, refs in cited:
            section_citations.append({
                'query_id': qid,
                'source_id': q['source_id'],
                'survey_section': q['survey_section'],
                'reference_section': ';'.join(refs),
                'paper_id': p['paper_id'],
                'paper_title': p['title'],
                'paper_url': p['url'],
                'survey_url': survey_urls.get(q['source_id'], ''),
                'evidence_status': 'survey_section_citation_candidate; not adjudicated for relevance',
                'reference_extraction_completeness': 'partial, not exhaustive',
                'citation_verification_note': 'section match from partial extraction; not independently checked',
            })

        for rank, (score, paper, tags, refs, is_seed) in enumerate(ranked, 1):
            tier = ('survey_section_cited_candidate' if refs else
                    'primary_paper_seed' if is_seed else
                    'bibliographic_topic_screen_candidate')
            candidates.append({
                'query_id': qid,
                'rank_in_candidate_list': rank,
                'paper_id': paper['paper_id'],
                'paper_title': paper['title'],
                'paper_url': paper['url'],
                'evidence_tier': tier,
                'matched_topic_axes': ';'.join(tags),
                'matched_axes_count': len(tags),
                'topical_match_score': score,
                'matched_survey_section': ';'.join(refs),
                'survey_url_if_directly_cited': survey_urls.get(q['source_id'], '') if refs else '',
                'primary_seed_for_this_query': 'yes' if is_seed else 'no',
                'content_relevance_status': 'TITLE_AND_CONTROLLED_TOPIC_SCREEN_ONLY',
                'full_text_read': 'no',
                'live_index_checked': 'no',
                'manual_adjudication': 'not done',
            })

        row = dict(q)
        row.update({
            'topic_axes_used': ';'.join(query_axes[qid]),
            'screened_bibliographic_candidates': len(ranked),
            'top15_candidate_ids': ';'.join(item[1]['paper_id'] for item in ranked[:15]),
            'survey_section_citation_candidates_extracted': len(cited),
            'survey_section_cited_ids_PARTIAL': ';'.join(p['paper_id'] for p, _ in cited),
            'minimum_ten_topic_candidates': 'yes',
            'ten_FULL_TEXT_relevant_papers_verified': 'NO',
            'semantic_scholar_live_retrieval_test': 'NOT_RUN',
            'gold_reference_list_complete': 'NO' if q['source'] == 'survey' else 'N/A',
            'verification_state': 'bibliography+controlled-tag screening; manual review required',
            'gold_list_status': 'PARTIAL source-section citations extracted, NOT a gold list' if q['source'] == 'survey' else 'handwritten, no survey gold list',
            'ten_papers_status': '10+ TOPIC-CANDIDATES, not full-text relevance-verified',
        })
        query_rows.append(row)
        audit.append({
            'query_id': qid,
            'source': q['source'],
            'topic_axes': ','.join(query_axes[qid]),
            'unique_title_topic_screened_n': len(ranked),
            'exported_evidence_rows_n': len(ranked),
            'matched_section_citation_n': len(cited),
            'top15_n': min(len(ranked), 15),
            'meets_10_bibliographic_topic_candidates': 'YES',
            'meets_10_confirmed_fulltext_relevant': 'NOT VERIFIED',
            'survey_section_gold_complete': 'NO' if q['source'] == 'survey' else 'N/A',
            'experimental_recall_ready': 'NO: gold labels and live-index retrieval must be adjudicated',
        })

    paper_catalog = [{
        'paper_id': p['paper_id'],
        'paper_title': p['title'],
        'paper_url': p['url'],
        'controlled_tags': ';'.join(sorted(p['tags'])),
        'section_citations_found_PARTIAL': ';'.join(sorted(p['section_refs'])),
        'paper_url_bulk_resolved': 'no; links not all checked',
        'fulltext_relevance': 'not independently adjudicated',
        'not_a_gold_list': 'yes',
    } for p in papers if 'survey' not in p['tags']]

    survey_rows = []
    for s in surveys:
        refs = [r for r in section_citations if r['source_id'] == s['source_id']]
        row = dict(s)
        row.update({
            'matched_query_count': sum(q['source_id'] == s['source_id'] for q in queries),
            'extracted_query_citation_pairs': len(refs),
            'queries_with_one_or_more_citations': len({r['query_id'] for r in refs}),
            'bibliography_extraction': 'PARTIAL, missing references and papers not in local catalog',
            'gold_adjudication': 'NOT DONE',
        })
        survey_rows.append(row)

    top10 = [r for r in candidates if r['rank_in_candidate_list'] <= 10]
    assert len(top10) == 1000

    for name, rows in [
        ('llm_multiagent_100_queries_EVIDENCE.csv', query_rows),
        ('llm_multiagent_top10_paper_candidates.csv', top10),
        ('llm_multiagent_query_paper_candidates.csv', candidates),
        ('llm_multiagent_survey_citations_PARTIAL.csv', section_citations),
        ('llm_multiagent_paper_catalog.csv', paper_catalog),
        ('llm_multiagent_validation_audit.csv', audit),
        ('llm_multiagent_survey_sources_EVIDENCE.csv', survey_rows),
    ]:
        save_csv(name, rows)

    summary = {
        'query_count': len(query_rows),
        'survey_queries': sum(q['source'] == 'survey' for q in queries),
        'handwritten_queries': sum(q['source'] == 'hand-written' for q in queries),
        'survey_count': len(surveys),
        'seed_primary_count': len(seeds),
        'paper_catalog_count': len(paper_catalog),
        'candidate_pairs': len(candidates),
        'top10_pairs': len(top10),
        'partial_section_reference_pairs': len(section_citations),
        'survey_queries_with_section_references': len({r['query_id'] for r in section_citations}),
        'missing_section_reference_queries': missing_sections,
        'smallest_candidate_list': min(a['unique_title_topic_screened_n'] for a in audit),
        'largest_candidate_list': max(a['unique_title_topic_screened_n'] for a in audit),
        'full_text_gold_checks': 0,
        'live_search_checks': 0,
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (OUT / 'llm_multiagent_100_queries.txt').write_text(
        '\n'.join(q['query'] for q in queries) + '\n', encoding='utf-8'
    )
    with (OUT / 'llm_multiagent_100_queries.jsonl').open('w', encoding='utf-8') as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    # keep a copy of the three input tables next to the results
    for name in [
        'llm_multiagent_100_queries.csv',
        'llm_multiagent_100_queries_survey_sources.csv',
        'llm_multiagent_100_queries_primary_papers.csv',
    ]:
        shutil.copyfile(DATA / name, OUT / name)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
