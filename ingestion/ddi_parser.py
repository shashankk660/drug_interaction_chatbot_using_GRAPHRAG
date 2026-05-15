"""
Parses ddi_corpus_source documents into structured dicts.

Actual source format (confirmed from dataset inspection):
{
  "document_id": str,
  "text":        str,          <- direct string, not nested
  "entities": [
    {"id": str, "text": str, "type": str, "offsets": [start, end]}
  ],
  "relations": [
    {"id": str, "type": str,
     "head": {"ref_id": str, "role": "Arg1"},
     "tail": {"ref_id": str, "role": "Arg2"}}
  ]
}

Types are already uppercase: DRUG, BRAND, GROUP, DRUG_N, MECHANISM, EFFECT, ADVISE, INT
"""
import logging

logger = logging.getLogger(__name__)

VALID_ENTITY_TYPES   = {"DRUG", "BRAND", "GROUP", "DRUG_N"}
VALID_RELATION_TYPES = {"MECHANISM", "EFFECT", "ADVISE", "INT"}


class DDIParser:

    def parse_document(self, raw_doc: dict) -> dict | None:
        doc_id = raw_doc.get("document_id") or raw_doc.get("id", "")

        # text is a direct string field
        passage_text = raw_doc.get("text", "").strip()
        if not passage_text:
            logger.debug("Skipping %s — empty text", doc_id)
            return None

        entities  = self._extract_entities(raw_doc, doc_id)
        relations = self._extract_relations(raw_doc, doc_id, entities)

        return {
            "doc_id":       doc_id,
            "passage_text": passage_text,
            "entities":     entities,
            "relations":    relations,
            "split":        raw_doc.get("_split", "unknown"),
            "embedding":    None,
            "chunks":       [],
        }

    def parse_dataset(self, dataset) -> list[dict]:
        parsed, skipped = [], 0
        for raw_doc in dataset:
            doc = self.parse_document(raw_doc)
            if doc is not None:
                parsed.append(doc)
            else:
                skipped += 1
        logger.info("Parsed %d documents  (skipped %d)", len(parsed), skipped)
        return parsed

    def _extract_entities(self, raw_doc: dict, doc_id: str) -> list[dict]:
        entities = []
        for e in raw_doc.get("entities", []):
            etype = e.get("type", "DRUG")
            if etype not in VALID_ENTITY_TYPES:
                etype = "DRUG"
            offsets = e.get("offsets", [0, 0])
            entities.append({
                "entity_id": f"{doc_id}__{e.get('id', '')}",
                "name":         e.get("text", "").strip(),
                "type":         etype,
                "start_offset": offsets[0] if len(offsets) > 0 else 0,
                "end_offset":   offsets[1] if len(offsets) > 1 else 0,
                "doc_id":       doc_id,
            })
        return entities

    def _extract_relations(self, raw_doc: dict, doc_id: str, entities: list[dict]) -> list[dict]:
        entity_map = {e["entity_id"]: e["name"] for e in entities}
        relations  = []
        for r in raw_doc.get("relations", []):
            rel_type = r.get("type", "")
            if rel_type not in VALID_RELATION_TYPES:
                continue
            arg1_id = f"{doc_id}__{r.get('head', {}).get('ref_id', '')}"
            arg2_id = f"{doc_id}__{r.get('tail', {}).get('ref_id', '')}"
            relations.append({
                "relation_id": r.get("id", ""),
                "arg1_id":     arg1_id,
                "arg2_id":     arg2_id,
                "arg1_name":   entity_map.get(arg1_id, arg1_id),
                "arg2_name":   entity_map.get(arg2_id, arg2_id),
                "type":        rel_type,
                "doc_id":      doc_id,
            })
        return relations
