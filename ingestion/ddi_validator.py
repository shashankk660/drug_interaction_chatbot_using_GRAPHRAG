"""
Validates parsed DDI documents before preprocessing.
"""
import logging

logger = logging.getLogger(__name__)


class DDIValidator:
    def __init__(self, min_text_length: int = 10, require_relations: bool = False):
        self.min_text_length = min_text_length
        self.require_relations = require_relations
        self._stats = {"total": 0, "passed": 0, "failed_text": 0, "failed_relations": 0}

    def is_valid(self, doc: dict) -> tuple[bool, str]:
        text = doc.get("passage_text", "")
        if not text or len(text.strip()) < self.min_text_length:
            return False, "passage_text too short or empty"
        if self.require_relations and not doc.get("relations"):
            return False, "no relations found"
        return True, "ok"

    def validate(self, docs: list[dict]) -> list[dict]:
        self._stats["total"] = len(docs)
        valid = []
        for doc in docs:
            ok, reason = self.is_valid(doc)
            if ok:
                valid.append(doc)
                self._stats["passed"] += 1
            else:
                if "text" in reason:
                    self._stats["failed_text"] += 1
                else:
                    self._stats["failed_relations"] += 1
                logger.debug("Dropped %s: %s", doc.get("doc_id"), reason)
        s = self._stats
        logger.info(
            "Validation — total=%d  passed=%d  dropped_text=%d  dropped_relations=%d",
            s["total"], s["passed"], s["failed_text"], s["failed_relations"],
        )
        return valid

    @property
    def stats(self) -> dict:
        return self._stats
