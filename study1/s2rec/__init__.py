"""Local recreation of Semantic Scholar's snippet search scoring."""
from . import grobid
from .keyword import WordWeights
from .passages import Passage, passages_from_pdf, passages_from_pdfs, passages_from_tei
from .s2api import S2List, fetch_s2_list
from .calibrate import CalibratedQuery, calibrate
from .scorer import Query, fit_weights

__all__ = ["Passage", "passages_from_pdf", "passages_from_pdfs", "passages_from_tei",
           "S2List", "fetch_s2_list", "calibrate", "CalibratedQuery", "WordWeights", "fit_weights", "Query",
           "grobid"]
