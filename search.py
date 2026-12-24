"""Умный поиск по нормам без ИИ и без векторной базы.

Индекс строится из PDF в docs/: единица поиска — пункт нормы (а не кусок по N символов).
Понимает окончания, опечатки, неполные слова и неверную раскладку клавиатуры.
"""
from __future__ import annotations

import bisect
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from threading import Lock

from config import DOCS_DIR, INDEX_CACHE, ROOT
from kazakh import is_kazakh, translate

WORD_RE = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІіA-Za-z0-9]+")
STOP = set(
    "а без более бы был была были было быть в вам вас весь во вот все всего всех вы где да даже для до "
    "его ее если есть еще же за здесь и из или им их к как какая какие какой каким каких каков какова каковы "
    "когда кто ли либо мне может можно мой мы на над надо нам нас не него нее нет ни них но ну нужен нужна "
    "нужно нужны о об однако он она они оно от очень по под при про с сколько со так также такой там те тем "
    "то того тоже той только том ты у уже хочу хотя чего чей чем что чтобы чье чья эта эти это этой этот я "
    "такое значит означает должен должна должно должны требуется требуются расскажи скажи подскажи".split()
)

# Разговорные слова -> как это называется в нормах
SYNONYMS = {
    "стройка": ["строительство", "стройплощадка"],
    "стройплощадка": ["строительная", "площадка"],
    "туалет": ["уборная", "санузел"],
    "санузел": ["уборная", "туалет"],
    "мусорка": ["мусоропровод", "мусоросборная"],
    "пожарка": ["пожарная"],
    "огонь": ["пожар", "огнестойкость"],
    "забор": ["ограждение", "ограждает"],
    "табличка": ["щит"],
    "вход": ["въезд"],
    "стенд": ["щит"],
    "инвалид": ["маломобильный"],
    "прораб": ["производитель", "работ"],
    "подвал": ["подвальный", "цокольный"],
    "чердак": ["чердачный"],
    "крыша": ["кровля"],
    "кровля": ["крыша"],
    "квартира": ["жилая"],
    "проверка": ["контроль", "надзор"],
    "разрешение": ["лицензия"],
    "техника": ["машины"],
    "безопасность": ["охрана"],
}

# ---------------------------------------------------------------- стеммер (Snowball, русский)
_VOWELS = "аеиоуыэюя"
_PERF = re.compile(r"((ив|ивши|ившись|ыв|ывши|ывшись)|((?<=[ая])(в|вши|вшись)))$")
_REFL = re.compile(r"(с[яь])$")
_ADJ = re.compile(r"(ее|ие|ые|ое|ими|ыми|ей|ий|ый|ой|ем|им|ым|ом|его|ого|ему|ому|их|ых|ую|юю|ая|яя|ою|ею)$")
_PART = re.compile(r"((ивш|ывш|ующ)|((?<=[ая])(ем|нн|вш|ющ|щ)))$")
_VERB = re.compile(
    r"((ила|ыла|ена|ейте|уйте|ите|или|ыли|ей|уй|ил|ыл|им|ым|ен|ило|ыло|ено|ят|ует|уют|ит|ыт|ены|ить|ыть|ишь|ую|ю)"
    r"|((?<=[ая])(ла|на|ете|йте|ли|й|л|ем|н|ло|но|ет|ют|ны|ть|ешь|нно)))$"
)
_NOUN = re.compile(
    r"(а|ев|ов|ие|ье|е|иями|ями|ами|еи|ии|и|ией|ей|ой|ий|й|иям|ям|ием|ем|ам|ом|о|у|ах|иях|ях|ы|ь|ию|ью|ю|ия|ья|я)$"
)
_DERIV = re.compile(r"[^аеиоуыэюя][аеиоуыэюя]+[^аеиоуыэюя]+.*(ост|ость)$")


def normalize(word: str) -> str:
    return word.lower().replace("ё", "е")


def stem(word: str) -> str:
    word = normalize(word)
    m = re.search(f"[{_VOWELS}]", word)
    if not m:
        return word
    pre, rv = word[: m.end()], word[m.end():]
    new = _PERF.sub("", rv, 1)
    if new == rv:
        rv = _REFL.sub("", rv, 1)
        new = _ADJ.sub("", rv, 1)
        if new != rv:
            rv = _PART.sub("", new, 1)
        else:
            new = _VERB.sub("", rv, 1)
            rv = _NOUN.sub("", rv, 1) if new == rv else new
    else:
        rv = new
    rv = re.sub("и$", "", rv)
    if _DERIV.search(pre + rv):
        rv = re.sub("ость?$", "", rv)
    new = re.sub("ь$", "", rv)
    if new == rv:
        rv = re.sub("(ейше|ейш)$", "", rv)
        rv = re.sub("нн$", "н", rv)
    else:
        rv = new
    return pre + rv


SYNONYMS_BY_STEM = {stem(k): v for k, v in SYNONYMS.items()}


# ---------------------------------------------------------------- разбор PDF на пункты
CLAUSE_RE = re.compile(r"^\s*((?:\d{1,3}\.){1,5}(?:\d{1,3})?|\d{1,3}(?:\.\d{1,3}){1,5})\s+(?=[«\"A-ZА-ЯЁ])")
DEF_ITEM_RE = re.compile(r"^\s*\d{1,3}\)\s+[^–—:]{3,80}\s[–—-]\s")  # «30) противопожарный разрыв – ...»
TOC_RE = re.compile(r"\.{5,}|…{3,}")
PAGE_NO_RE = re.compile(r"^\s*\d{1,3}\s*$")
MAX_LEN = 1100


def _split_long(text: str) -> list[str]:
    parts = []
    while len(text) > MAX_LEN:
        cut = max(text.rfind(sep, 300, MAX_LEN) for sep in (". ", "; ", ": "))
        if cut < 0:
            cut = text.rfind(" ", 300, MAX_LEN)
        if cut < 0:
            cut = MAX_LEN - 1
        parts.append(text[: cut + 1].strip())
        text = text[cut + 1:].strip()
    if text:
        parts.append(text)
    return parts


def passages_from_pages(source: str, pages: list[str]) -> list[dict]:
    out: list[dict] = []
    buf: list[str] = []
    state = {"page": 1, "clause": ""}

    def flush():
        text = " ".join(" ".join(buf).split())
        buf.clear()
        if len(text) < 25:
            return
        for part in _split_long(text):
            out.append({"source": source, "page": state["page"], "clause": state["clause"], "text": part})

    for page_no, raw in enumerate(pages, start=1):
        flush()  # пункт не переносим через страницу: ссылка должна вести точно
        state["page"] = page_no
        for line in raw.splitlines():
            if not line.strip() or PAGE_NO_RE.match(line) or TOC_RE.search(line):
                continue
            m = CLAUSE_RE.match(line)
            if m or DEF_ITEM_RE.match(line):
                flush()
                if m:
                    state["clause"] = m.group(1).rstrip(".")
            buf.append(line.strip())
    flush()
    return out


def fix_broken_words(documents_pages: list[list[str]]) -> list[list[str]]:
    """PDF иногда рвёт слова («пе риодического»). Склеиваем, если целое слово встречается в текстах чаще частей."""
    count = Counter(normalize(w) for pages in documents_pages for t in pages for w in WORD_RE.findall(t))
    pair = re.compile(r"(?<![А-Яа-яЁё-])([А-Яа-яЁё]+) (?=([а-яё]+)(?![А-Яа-яЁё-]))")

    def join(m):
        a, b = normalize(m.group(1)), normalize(m.group(2))
        whole = count.get(a + b, 0)
        rare = min((count[x] for x in (a, b) if x not in STOP), default=10**9)
        if whole >= 1 and rare <= 2 and whole >= rare:
            return m.group(1)
        return m.group(0)

    return [[pair.sub(join, t) for t in pages] for pages in documents_pages]


def docs_signature(docs_dir: Path = DOCS_DIR) -> list:
    return [[p.name, p.stat().st_size] for p in sorted(docs_dir.glob("*.pdf"))]


def extract_documents(docs_dir: Path = DOCS_DIR) -> dict:
    from pypdf import PdfReader

    names, texts = [], []
    for path in sorted(docs_dir.glob("*.pdf")):
        try:
            texts.append([p.extract_text() or "" for p in PdfReader(str(path)).pages])
            names.append(path.name)
        except Exception as exc:  # битый файл не должен ронять сайт
            print(f"Не удалось прочитать {path.name}: {exc}")
    documents, passages = [], []
    for name, pages in zip(names, fix_broken_words(texts)):
        found = passages_from_pages(name, pages)
        documents.append({"name": name, "pages": len(pages), "passages": len(found)})
        passages.extend(found)
    return {"signature": docs_signature(docs_dir), "documents": documents, "passages": passages}


def _load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_data() -> dict:
    """Берём готовый кэш, если список PDF не менялся; иначе читаем PDF заново."""
    try:
        with gzip.open(INDEX_CACHE, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("signature") == docs_signature():
            return data
    except (OSError, ValueError):
        pass
    return extract_documents()


# ---------------------------------------------------------------- опечатки
_EN = "qwertyuiop[]asdfghjkl;'zxcvbnm,."
_RU = "йцукенгшщзхъфывапролджэячсмитьбю"
LAYOUT = str.maketrans(_EN, _RU)


def edit_distance(a: str, b: str, limit: int) -> int:
    """Дамерау–Левенштейн (перестановка соседних букв = 1 ошибка)."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def _trigrams(word: str) -> set[str]:
    padded = f" {word} "
    return {padded[i: i + 3] for i in range(len(padded) - 2)}


_SOUND = str.maketrans("дбгвжзоэщ", "тпкфшсаиш")


def sound(word: str) -> str:
    """Грубое «как слышится»: «выхот» и «выход» совпадают."""
    return word.translate(_SOUND).replace("е", "и")


# ---------------------------------------------------------------- индекс
class SearchIndex:
    def __init__(self, data: dict, titles: dict | None = None, questions: list | None = None):
        self.documents = data["documents"]
        self.passages = data["passages"]
        self.titles = titles or {}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        self.vocab: Counter = Counter()
        cache: dict[str, str] = {}

        def st(w):
            if w not in cache:
                cache[w] = stem(w)
            return cache[w]

        self._stem = st
        for i, p in enumerate(self.passages):
            words = [normalize(w) for w in WORD_RE.findall(p["text"])]
            kept = [w for w in words if w not in STOP and len(w) > 1]
            self.vocab.update(w for w in kept if not w.isdigit())
            tf = Counter(st(w) for w in kept)
            self.lengths.append(sum(tf.values()) or 1)
            for s, f in tf.items():
                self.postings[s].append((i, f))
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.sorted_vocab = sorted(self.vocab)
        self.sorted_stems = sorted(self.postings)
        self.grams: dict[str, set[str]] = defaultdict(set)
        # основы тоже участвуют: «кирпч» ближе к основе «кирпич», чем к форме «кирпичной»
        self.fuzzy = Counter(self.vocab)
        for w, c in self.vocab.items():
            if len(st(w)) >= 4:
                self.fuzzy[st(w)] += c
        for w in self.fuzzy:
            if len(w) >= 3:
                for g in _trigrams(w):
                    self.grams[g].add(w)
        self.questions = [(q, {stem(w) for w in WORD_RE.findall(q) if normalize(w) not in STOP})
                          for q in (questions or [])]

    # --- разбор запроса
    @staticmethod
    def _with_prefix(sorted_list: list[str], prefix: str, cap: int = 40) -> list[str]:
        i = bisect.bisect_left(sorted_list, prefix)
        found = []
        while i < len(sorted_list) and sorted_list[i].startswith(prefix) and len(found) < cap:
            found.append(sorted_list[i])
            i += 1
        return found

    def _known(self, word: str) -> bool:
        return (
            word in self.vocab
            or self._stem(word) in self.postings
            or self._stem(word) in SYNONYMS_BY_STEM
            or bool(self._with_prefix(self.sorted_vocab, word, 1))
        )

    def _fix(self, word: str) -> str:
        """Возвращает исправленное слово (или исходное)."""
        if word.isdigit() or self._known(word):
            return word
        swapped = word.translate(LAYOUT)
        if swapped != word and re.fullmatch("[а-я]+", swapped) and len(swapped) >= 3:
            if swapped in STOP or self._known(swapped):
                return swapped
            word = swapped
        if len(word) < 4:
            return word
        limit = 1 if len(word) <= 5 else 2
        grams = _trigrams(word)
        overlap = Counter(c for g in grams for c in self.grams.get(g, ()))
        best = None
        root = self._stem(word)
        for cand, _ in overlap.most_common(250):
            d = edit_distance(word, cand, limit)
            if len(root) >= 6:  # «информацоный»: сравниваем и без окончаний
                d = min(d, edit_distance(root, self._stem(cand), limit))
            if d <= limit:
                key = (d, sound(cand) != sound(word) and sound(self._stem(cand)) != sound(root),
                       cand[0] != word[0], -self.fuzzy[cand])
                if best is None or key < best[0]:
                    best = (key, cand)
        if not best:
            return word
        cand = best[1]
        if cand not in self.vocab:  # нашли основу — показываем человеку целое слово
            forms = self._with_prefix(self.sorted_vocab, cand, 60)
            if forms:
                cand = min(forms, key=lambda w: (edit_distance(word, w, 9), -self.vocab[w]))
        return cand

    def _variants(self, word: str) -> dict[str, float]:
        """Основы слов, которые считаем совпадением с словом запроса, и их вес."""
        out: dict[str, float] = {}

        def add(s, weight):
            if s in self.postings and weight > out.get(s, 0):
                out[s] = weight

        root = self._stem(word)
        add(root, 1.0)
        if len(root) >= 4:  # кирпич -> кирпичный
            for s in self._with_prefix(self.sorted_stems, root):
                if len(s) - len(root) <= 3:
                    add(s, 0.75)
        elif len(root) == 3 and word in self.vocab:  # «щит» -> «щитами», но слабее для «щиток»
            for w in self._with_prefix(self.sorted_vocab, word):
                if len(w) - len(word) <= 3 and not w[len(word):].startswith("к"):
                    add(self._stem(w), 0.85)
        for cut in (1, 2):  # кирпичный -> кирпич
            if len(root) - cut >= 5:
                add(root[:-cut], 0.75)
        if len(word) >= 3 and word not in self.vocab:  # неполное слово: «эвакуац»
            for w in self._with_prefix(self.sorted_vocab, word):
                add(self._stem(w), 0.7)
        elif len(word) == 4:  # «клад» -> «кладка»
            for w in self._with_prefix(self.sorted_vocab, word):
                if len(w) <= 6:
                    add(self._stem(w), 0.55)
        for alt in SYNONYMS_BY_STEM.get(root, []):
            add(self._stem(alt), 0.6)
        return out

    def parse(self, query: str) -> tuple[list[tuple[str, str, dict]], str]:
        words = [normalize(w) for w in WORD_RE.findall(query.lower().replace("ё", "е"))]
        if is_kazakh(words):
            words = [r for r in (translate(w) for w in words) if r]
        # набрано в английской раскладке: «rbhgbx» -> «кирпич»
        if query and not re.search("[а-яё]", query.lower()):
            swapped = query.lower().translate(LAYOUT)
            alt = [normalize(w) for w in WORD_RE.findall(swapped)]
            if sum(map(self._known, alt)) > sum(map(self._known, words)):
                words = alt
        terms, fixed = [], []
        for w in words:
            if w in STOP or (len(w) < 2 and not w.isdigit()):
                fixed.append(w)
                continue
            f = self._fix(w)
            fixed.append(f)
            if f not in STOP:
                terms.append((w, f, self._variants(f)))
        corrected = " ".join(fixed)
        original = " ".join(normalize(w) for w in WORD_RE.findall(query))
        return terms, (corrected if corrected != original else "")

    # --- ранжирование
    def _rank(self, query: str) -> tuple[list[tuple[float, float, int, set]], list, str]:
        terms, corrected = self.parse(query)
        total = len(self.passages)
        scores: dict[int, float] = defaultdict(float)
        covered: dict[int, float] = defaultdict(float)
        matched: dict[int, set] = defaultdict(set)
        weights = []
        for t_index, (_, _, variants) in enumerate(terms):
            df = len({i for s in variants for i, _ in self.postings[s]})
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5)) if df else math.log(1 + total)
            weights.append(idf)
            best: dict[int, tuple[float, float]] = {}
            for s, w in variants.items():
                for i, f in self.postings[s]:
                    tf = f * 2.2 / (f + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg_len))
                    val = idf * tf * w
                    if val > best.get(i, (0, 0))[0]:
                        best[i] = (val, w)
                    matched[i].add(s)
            for i, (val, w) in best.items():
                scores[i] += val
                covered[i] += idf * min(1.0, w + 0.25)
        all_weight = sum(weights) or 1.0

        definition = re.match(r"\s*(что\s+так|что\s+значит|что\s+означает|определение|понятие)", query.lower())
        ranked = []
        for i, score in scores.items():
            coverage = covered[i] / all_weight
            ranked.append((score * (0.25 + coverage ** 2), coverage, i, matched[i]))
        ranked.sort(key=lambda r: (-r[0], r[2]))

        # уточняем верхушку: слова рядом друг с другом и определения
        top = []
        for score, coverage, i, m in ranked[:60]:
            stems = [self._stem(w) for w in map(normalize, WORD_RE.findall(self.passages[i]["text"])) if w not in STOP]
            owner = [next((k for k, t in enumerate(terms) if s in t[2]), None) for s in stems]
            pairs = sum(
                1 for a, b in zip(owner, owner[1:]) if a is not None and b is not None and a != b
            )
            score *= 1 + 0.2 * min(pairs, 3)
            if definition and terms:
                head = self.passages[i]["text"][:400].lower()
                pat = r"\W+".join(re.escape(t[1][: max(4, len(t[1]) - 2)]) + r"\w*" for t in terms)
                if re.search(pat + r"(?:\s*\([^)]*\))?(?::|\s*[–—]|\s+-\s)", head):
                    score *= 2.5
            top.append((score, coverage, i, m))
        top.sort(key=lambda r: (-r[0], r[2]))
        return top, terms, corrected

    def _snippet(self, text: str, matched: set, size: int = 320) -> str:
        if len(text) <= size:
            return text
        hits = [m.start() for m in WORD_RE.finditer(text) if self._stem(normalize(m.group())) in matched]
        if not hits:
            return text[:size].rsplit(" ", 1)[0] + "…"
        found = [(m.start(), self._stem(normalize(m.group()))) for m in WORD_RE.finditer(text)]
        found = [(pos, s) for pos, s in found if s in matched]

        def weight(h):
            inside = {s for pos, s in found if h <= pos < h + size - 60}
            return sum(math.log(1 + len(self.passages) / len(self.postings[s])) for s in inside)

        start = max(hits, key=lambda h: (weight(h), -h))
        dot = max(text.rfind(". ", 0, start), text.rfind("; ", 0, start))
        begin = dot + 2 if 0 <= dot and start - dot < 140 else max(0, start - 60)
        if begin and text[begin - 1] != " ":
            begin = text.find(" ", begin) + 1
        piece = text[begin: begin + size]
        if begin + size < len(text):
            piece = piece.rsplit(" ", 1)[0] + "…"
        return ("…" if begin else "") + piece

    def title(self, source: str) -> str:
        return self.titles.get(source) or re.sub(r"[_-]+", " ", source.rsplit(".", 1)[0]).strip()

    def hits(self, query: str, limit: int = 8) -> tuple[list[dict], list, str]:
        ranked, terms, corrected = self._rank(query)
        results, seen = [], set()
        for score, coverage, i, matched in ranked:
            p = self.passages[i]
            key = (p["source"], p["page"], p["clause"])
            if key in seen:
                continue
            seen.add(key)
            words = sorted({w for w in map(normalize, WORD_RE.findall(p["text"])) if self._stem(w) in matched})
            results.append({
                "source": p["source"], "title": self.title(p["source"]), "page": p["page"],
                "clause": p["clause"], "text": p["text"], "snippet": self._snippet(p["text"], matched),
                "highlight": words, "coverage": round(coverage, 2),
            })
            if len(results) >= limit:
                break
        return results, terms, corrected

    def related_questions(self, query: str, limit: int = 5) -> list[str]:
        terms, _ = self.parse(query)
        if not terms:
            return []
        weights = []
        for _, _, variants in terms:
            df = len({i for s in variants for i, _ in self.postings[s]})
            weights.append(math.log(1 + len(self.passages) / (1 + df)))
        total = sum(weights) or 1.0
        scored = []
        for order, (q, stems) in enumerate(self.questions):
            score = sum(
                idf * max((w for s, w in variants.items() if s in stems), default=0.0)
                for idf, (_, _, variants) in zip(weights, terms)
            )
            if score / total >= 0.45:
                scored.append((-score, order, q))
        return [q for _, _, q in sorted(scored)[:limit]]

    def search(self, query: str, limit: int = 8) -> dict:
        results, terms, corrected = self.hits(query, limit)
        found = [r for r in results if r["coverage"] >= 0.3]
        missing = [t[0] for t in terms if not t[2]]
        if not found:
            status = "none"
        elif found[0]["coverage"] >= 0.85 and not missing:
            status = "good"
        else:
            status = "partial"
        questions = [q for q in self.related_questions(query) if q.lower() != query.strip().lower()]
        if status == "none" and not questions:
            questions = [q for q, _ in self.questions[:4]]
        kazakh = is_kazakh([normalize(w) for w in WORD_RE.findall(query)])
        return {"query": query, "kazakh": kazakh, "corrected": corrected, "status": status,
                "missing": missing, "results": found, "questions": questions[:5]}

    def suggest(self, query: str, limit: int = 8) -> list[dict]:
        if len(query.strip()) < 2:
            return []
        out = [{"text": q, "kind": "question"} for q in self.related_questions(query, 5)]
        words = [normalize(w) for w in WORD_RE.findall(query)]
        if words and len(words[-1]) >= 3:
            last = words[-1]
            if not self._with_prefix(self.sorted_vocab, last, 1):
                last = self._fix(last)
            forms = sorted(self._with_prefix(self.sorted_vocab, last, 60), key=lambda w: -self.vocab[w])
            seen = set()
            for w in forms:
                s = self._stem(w)
                if s not in seen and len(out) < limit:
                    seen.add(s)
                    out.append({"text": " ".join(words[:-1] + [w]), "kind": "term"})
        return out[:limit]


_lock = Lock()
_index: SearchIndex | None = None


def get_index() -> SearchIndex:
    global _index
    with _lock:
        if _index is None:
            _index = SearchIndex(
                load_data(),
                titles=_load_json(ROOT / "titles.json", {}),
                questions=_load_json(ROOT / "questions.json", []),
            )
        return _index
