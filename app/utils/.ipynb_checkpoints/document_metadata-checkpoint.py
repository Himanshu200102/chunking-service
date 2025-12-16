# app/utils/document_metadata.py
import re
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# -----------------------------
# Public API
# -----------------------------
def extract_document_metadata(conv_result, doc_id: str, filename: str) -> Dict[str, Any]:
    """
    Extract comprehensive metadata from a Docling conversion result.

    Adds routing/grouping-friendly fields:
      - category
      - year
      - jurisdiction_id
      - version_num

    Uses safe defaults so grouping NEVER breaks.
    """
    document = conv_result.document

    doc_title = extract_title(document, filename)
    raw_doc_type = infer_doc_type(document, filename)  # existing function
    doc_type = raw_doc_type if raw_doc_type else "other"

    effective_date = extract_effective_date(document)
    published_date = extract_published_date(document)
    version_str = extract_version(document)

    jurisdiction = extract_jurisdiction(document)
    authors = extract_authors(document)
    keywords = extract_keywords(document)
    language = extract_language(document)
    page_count = get_page_count(document)

    # ----- New derived fields for grouping -----
    year = derive_year(effective_date, published_date)
    jurisdiction_id = normalize_jurisdiction_id(jurisdiction)
    version_norm, version_num = normalize_version(version_str)

    category = infer_category(
        doc_type=doc_type,
        title=doc_title,
        filename=filename,
        keywords=keywords,
        sample_text=get_document_text(document)[:2500]
    )

    # Apply “never break” defaults
    if not category:
        category = "misc"
    if not doc_type:
        doc_type = "other"
    if not year:
        year = "unknown_year"
    if not jurisdiction_id:
        jurisdiction_id = "unknown_jurisdiction"
    if not version_norm:
        version_norm = "v1"
        version_num = 1.0

    metadata: Dict[str, Any] = {
        "doc_id": doc_id,
        "doc_title": doc_title,
        "doc_type": doc_type,

        "effective_date": effective_date,
        "published_date": published_date,

        "version": version_norm,
        "version_num": version_num,

        "jurisdiction": jurisdiction,
        "jurisdiction_id": jurisdiction_id,

        "authors": authors,
        "keywords": keywords,
        "language": language,
        "page_count": page_count,

        # grouping fields
        "category": category,
        "year": year,

        "extracted_at": datetime.now().isoformat()
    }

    # Add any additional metadata from Docling
    if hasattr(document, 'metadata') and document.metadata:
        metadata["docling_metadata"] = document.metadata

    return metadata


# -----------------------------
# Existing extractors (your code)
# -----------------------------
def extract_title(document, filename: str) -> str:
    if hasattr(document, 'name') and document.name:
        return document.name.strip()

    try:
        if hasattr(document, 'texts') and document.texts:
            for item in document.texts:
                if hasattr(item, 'label') and 'title' in str(item.label).lower():
                    if hasattr(item, 'text') and item.text:
                        return item.text.strip()

        if hasattr(document, 'main_text') and document.main_text:
            first_line = document.main_text.split('\n')[0].strip()
            if first_line and len(first_line) > 5:
                return first_line[:200]
    except Exception as e:
        logger.warning(f"Error extracting title: {e}")

    return Path(filename).stem


def infer_doc_type(document, filename: str) -> str:
    text_sample = ""
    try:
        if hasattr(document, 'main_text') and document.main_text:
            text_sample = document.main_text[:2000].lower()
        elif hasattr(document, 'export_to_text'):
            text_sample = document.export_to_text()[:2000].lower()
    except Exception as e:
        logger.warning(f"Error getting text sample: {e}")

    filename_lower = filename.lower()

    contract_terms = ['agreement', 'contract', 'addendum', 'amendment', 'terms and conditions']
    if any(term in text_sample or term in filename_lower for term in contract_terms):
        return "contract"

    policy_terms = ['policy', 'procedure', 'guidelines', 'standards']
    if any(term in text_sample or term in filename_lower for term in policy_terms):
        return "policy"

    regulation_terms = ['regulation', 'act', 'law', 'statute', 'ordinance', 'code']
    if any(term in text_sample or term in filename_lower for term in regulation_terms):
        return "regulation"

    report_terms = ['report', 'analysis', 'summary', 'findings']
    if any(term in text_sample or term in filename_lower for term in report_terms):
        return "report"

    tech_terms = ['specification', 'manual', 'documentation', 'guide']
    if any(term in text_sample or term in filename_lower for term in tech_terms):
        return "technical_doc"

    financial_terms = ['financial statement', 'balance sheet', 'income statement', 'invoice']
    if any(term in text_sample or term in filename_lower for term in financial_terms):
        return "financial"

    return "document"


def extract_effective_date(document) -> Optional[str]:
    try:
        text = get_document_text(document)[:5000]
        patterns = [
            r'effective\s+as\s+of\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'made\s+effective\s+as\s+of\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'agreement\s+made\s+effective\s+as\s+of\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'dated\s+as\s+of\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'as\s+of\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'effective\s+date[:\s]+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
            r'effective\s+date[:\s]+(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            r'effective\s+as\s+of[:\s]+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
            r'effective\s+as\s+of[:\s]+(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            r'effective[:\s]+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
            r'entered\s+into\s+as\s+of\s+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
            r'entered\s+into\s+as\s+of\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'dated[:\s]+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
            r'dated\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'dated\s+(?:as\s+of\s+)?([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if not match:
                continue

            groups = match.groups()
            if len(groups) == 3 and groups[1] and groups[2]:
                day, month, year = groups[0], groups[1], groups[2]
                date_str = f"{month} {day}, {year}"
                normalized = normalize_date(date_str)
                if normalized:
                    return normalized
            elif len(groups) >= 1 and groups[0]:
                normalized = normalize_date(groups[0])
                if normalized:
                    return normalized

    except Exception as e:
        logger.warning(f"Error extracting effective date: {e}")
    return None


def extract_published_date(document) -> Optional[str]:
    try:
        if hasattr(document, 'metadata') and document.metadata:
            if hasattr(document.metadata, 'created') and document.metadata.created:
                normalized = normalize_date(str(document.metadata.created))
                if normalized:
                    return normalized
            if hasattr(document.metadata, 'modified') and document.metadata.modified:
                normalized = normalize_date(str(document.metadata.modified))
                if normalized:
                    return normalized

        text = get_document_text(document)[:3000]
        patterns = [
            r'published\s+on\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'published[:\s]+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
            r'date[:\s]+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
            r'created\s+on\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'issued\s+on\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+),?\s+(\d{4})',
            r'published[:\s]+(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            r'date[:\s]+(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if not match:
                continue

            groups = match.groups()
            if len(groups) == 3 and groups[1] and groups[2]:
                day, month, year = groups[0], groups[1], groups[2]
                normalized = normalize_date(f"{month} {day}, {year}")
                if normalized:
                    return normalized
            elif len(groups) >= 1 and groups[0]:
                normalized = normalize_date(groups[0])
                if normalized:
                    return normalized

    except Exception as e:
        logger.warning(f"Error extracting published date: {e}")
    return None


def extract_version(document) -> Optional[str]:
    try:
        text = get_document_text(document)[:2000]
        patterns = [
            r'version[:\s]+([0-9.]+)',
            r'v\.?\s*([0-9.]+)',
            r'revision[:\s]+([0-9.]+)',
            r'rev\.?\s*([0-9.]+)',
            r'draft[:\s]+([0-9.]+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
    except Exception as e:
        logger.warning(f"Error extracting version: {e}")
    return None


def extract_jurisdiction(document) -> Optional[str]:
    try:
        text = get_document_text(document)[:5000]
        us_states = [
            'Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado',
            'Connecticut', 'Delaware', 'Florida', 'Georgia', 'Hawaii', 'Idaho',
            'Illinois', 'Indiana', 'Iowa', 'Kansas', 'Kentucky', 'Louisiana',
            'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota',
            'Mississippi', 'Missouri', 'Montana', 'Nebraska', 'Nevada',
            'New Hampshire', 'New Jersey', 'New Mexico', 'New York',
            'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon',
            'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota',
            'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington',
            'West Virginia', 'Wisconsin', 'Wyoming'
        ]

        jurisdiction_patterns = [
            r'jurisdiction[:\s]+([A-Za-z\s]+?)(?:\.|,|\n)',
            r'governed\s+by\s+the\s+laws\s+of\s+(?:the\s+)?([A-Za-z\s]+?)(?:\.|,|\n)',
            r'state\s+of\s+([A-Za-z\s]+?)(?:\.|,|\n|and)',
            r'commonwealth\s+of\s+([A-Za-z\s]+?)(?:\.|,|\n)',
            r'laws\s+of\s+(?:the\s+)?state\s+of\s+([A-Za-z\s]+?)(?:\.|,|\n)',
            r'in\s+the\s+state\s+of\s+([A-Za-z\s]+?)(?:\.|,|\n)',
            r'under\s+the\s+laws\s+of\s+([A-Za-z\s]+?)(?:\.|,|\n)',
        ]

        for pattern in jurisdiction_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if not match:
                continue

            jurisdiction = match.group(1).strip()
            jurisdiction = re.sub(r'\s+(without|except|excluding|and|or).*$', '', jurisdiction, flags=re.IGNORECASE)

            for state in us_states:
                if state.lower() == jurisdiction.lower() or state.lower() in jurisdiction.lower():
                    return state

            if 2 < len(jurisdiction) < 50:
                return jurisdiction

        countries = ['United States', 'Canada', 'United Kingdom', 'Australia', 'European Union']
        for country in countries:
            if country.lower() in text.lower():
                return country

    except Exception as e:
        logger.warning(f"Error extracting jurisdiction: {e}")

    return None


def extract_authors(document) -> List[str]:
    authors: List[str] = []
    try:
        if hasattr(document, 'metadata') and document.metadata:
            if hasattr(document.metadata, 'authors') and document.metadata.authors:
                return list(document.metadata.authors)
            if hasattr(document.metadata, 'creator') and document.metadata.creator:
                authors.append(document.metadata.creator)

        text = get_document_text(document)[:2000]
        patterns = [
            r'author[s]?[:\s]+([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'by[:\s]+([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'prepared\s+by[:\s]+([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'written\s+by[:\s]+([A-Z][a-z]+\s+[A-Z][a-z]+)',
        ]
        for pattern in patterns:
            authors.extend(re.findall(pattern, text))
    except Exception as e:
        logger.warning(f"Error extracting authors: {e}")

    return list(set(authors))[:10]


def extract_keywords(document) -> List[str]:
    keywords: List[str] = []
    try:
        if hasattr(document, 'metadata') and document.metadata:
            if hasattr(document.metadata, 'keywords') and document.metadata.keywords:
                return list(document.metadata.keywords)
    except Exception as e:
        logger.warning(f"Error extracting keywords: {e}")
    return keywords


def extract_language(document) -> str:
    try:
        if hasattr(document, 'metadata') and document.metadata:
            if hasattr(document.metadata, 'language') and document.metadata.language:
                return document.metadata.language

        text = get_document_text(document)[:1000].lower()
        spanish_indicators = ['el', 'la', 'los', 'las', 'de', 'del', 'que', 'para', 'con', 'por']
        spanish_count = sum(1 for w in spanish_indicators if f' {w} ' in text)
        if spanish_count >= 5:
            return "es"
        return "en"
    except Exception as e:
        logger.warning(f"Error detecting language: {e}")
        return "en"


def get_page_count(document) -> int:
    try:
        if hasattr(document, 'pages') and document.pages:
            return len(document.pages)
        if hasattr(document, 'metadata') and document.metadata:
            if hasattr(document.metadata, 'page_count'):
                return int(document.metadata.page_count)
    except Exception as e:
        logger.warning(f"Error getting page count: {e}")
    return 0


def get_document_text(document) -> str:
    try:
        if hasattr(document, 'main_text') and document.main_text:
            return document.main_text
        elif hasattr(document, 'export_to_text'):
            return document.export_to_text()
        elif hasattr(document, 'text') and document.text:
            return document.text
    except Exception as e:
        logger.warning(f"Error getting document text: {e}")
    return ""


def normalize_date(date_str: str) -> Optional[str]:
    try:
        date_str = re.sub(r'(\d+)(st|nd|rd|th)', r'\1', date_str)
        formats = [
            '%m/%d/%Y', '%m-%d-%Y', '%m/%d/%y', '%m-%d-%y',
            '%B %d, %Y', '%B %d %Y', '%b %d, %Y', '%b %d %Y',
            '%d/%m/%Y', '%d-%m-%Y', '%Y-%m-%d',
            '%d %B %Y', '%d %b %Y',
            '%B %d,%Y', '%d %B, %Y',
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str.strip(), fmt)
                return dt.strftime('%Y-%m-%d')
            except ValueError:
                continue
    except Exception as e:
        logger.warning(f"Error normalizing date '{date_str}': {e}")
    return None


# -----------------------------
# New helpers for dynamic grouping
# -----------------------------
def derive_year(effective_date: Optional[str], published_date: Optional[str]) -> str:
    """
    Return year as string (e.g., "2024") or "unknown_year".
    Prefers effective_date then published_date.
    """
    src = effective_date or published_date
    if not src:
        return "unknown_year"
    m = re.match(r'^(\d{4})-', src)
    if m:
        return m.group(1)
    # if something weird slips in
    m2 = re.search(r'(\d{4})', src)
    return m2.group(1) if m2 else "unknown_year"


def normalize_jurisdiction_id(jurisdiction: Optional[str]) -> str:
    """
    Normalize jurisdiction to a stable id for grouping/filters.
    """
    if not jurisdiction:
        return "unknown_jurisdiction"
    j = jurisdiction.strip().lower()
    j = re.sub(r'[^a-z0-9]+', '_', j).strip('_')
    return j if j else "unknown_jurisdiction"


def normalize_version(version_str: Optional[str]) -> (str, float):
    """
    Normalize version into:
      - version like "v1" / "v2.1"
      - version_num float for clustering
    """
    if not version_str:
        return "v1", 1.0

    v = str(version_str).strip()
    # keep only digits and dots
    v_clean = re.sub(r'[^0-9.]+', '', v)
    if not v_clean:
        return "v1", 1.0

    # version label for filters
    version_norm = f"v{v_clean}"

    # numeric
    try:
        version_num = float(v_clean)
    except Exception:
        # fallback: take first number
        m = re.search(r'\d+(\.\d+)?', v_clean)
        version_num = float(m.group(0)) if m else 1.0

    return version_norm, version_num


def infer_category(doc_type: str, title: str, filename: str, keywords: List[str], sample_text: str) -> str:
    """
    Simple rule-based top-level grouping.
    You can expand later.
    """
    dt = (doc_type or "").lower()
    t = (title or "").lower()
    f = (filename or "").lower()
    k = " ".join(keywords or []).lower()
    s = (sample_text or "").lower()

    blob = " ".join([dt, t, f, k, s])

    # finance
    finance_terms = ["invoice", "balance sheet", "income statement", "p&l", "profit", "loss", "financial"]
    if any(x in blob for x in finance_terms):
        return "finance"

    # legal
    legal_terms = ["agreement", "contract", "addendum", "amendment", "terms and conditions", "regulation", "statute", "ordinance", "governed by", "jurisdiction"]
    if any(x in blob for x in legal_terms) or dt in ["contract", "policy", "regulation"]:
        return "legal"

    # technical
    tech_terms = ["specification", "manual", "documentation", "api", "architecture", "design", "guide"]
    if any(x in blob for x in tech_terms) or dt == "technical_doc":
        return "technical"

    # reports
    if dt == "report" or "report" in blob or "analysis" in blob:
        return "reports"

    return "misc"
