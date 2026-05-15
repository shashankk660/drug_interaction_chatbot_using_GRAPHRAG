"""
Cleans DDI passage text.
DDI passages are medical abstracts — mostly clean, but contain
section headers, citation brackets, and whitespace artefacts.
"""
import re
import logging

logger = logging.getLogger(__name__)


class DDICleaner:
    _SECTION_HEADER = re.compile(
        r'\b(CLINICAL PHARMACOLOGY|DRUG[- ]DRUG INTERACTIONS?|DRUG INTERACTIONS?|'
        r'WARNINGS?|PRECAUTIONS?|CONTRAINDICATIONS?|DOSAGE AND ADMINISTRATION|'
        r'ADVERSE REACTIONS?|Drug[/-]Laboratory\s+(?:Test\s+)?Interactions?)\b',
        re.IGNORECASE,
    )
    _CITATION_BRACKETS = re.compile(r'\[\s*\d+(?:,\s*\d+)*\s*\]')   # [1], [1,2]
    _EMPTY_PARENS      = re.compile(r'\(\s*\)')
    _MULTI_DOTS        = re.compile(r'\.{2,}')
    _WHITESPACE        = re.compile(r'[ \t]+')
    _MULTI_NEWLINE     = re.compile(r'\n{2,}')

    def clean(self, text: str, lowercase: bool = False) -> str:
        if not text:
            return ""
        text = self._SECTION_HEADER.sub("", text)
        text = self._CITATION_BRACKETS.sub("", text)
        text = self._EMPTY_PARENS.sub("", text)
        text = self._MULTI_DOTS.sub(".", text)
        text = self._WHITESPACE.sub(" ", text)
        text = self._MULTI_NEWLINE.sub("\n", text)
        text = text.strip()
        if lowercase:
            text = text.lower()
        return text

    def clean_document(self, doc: dict, lowercase: bool = False) -> dict:
        doc = dict(doc)
        doc["passage_text"] = self.clean(doc.get("passage_text", ""), lowercase=lowercase)
        return doc

    def clean_batch(self, docs: list[dict], lowercase: bool = False) -> list[dict]:
        cleaned = [self.clean_document(d, lowercase=lowercase) for d in docs]
        logger.info("Cleaned %d documents", len(cleaned))
        return cleaned
