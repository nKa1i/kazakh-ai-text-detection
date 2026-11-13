"""Automated regression testing sandbox for candidate root induction."""

from typing import List, Tuple

try:
    from .overlay import DynamicFSTOverlay
except (ImportError, ValueError):
    try:
        from auto_fst.overlay import DynamicFSTOverlay
    except ImportError:
        from src.auto_fst.overlay import DynamicFSTOverlay

GOLDEN_SENTENCES: List[str] = [
    "Кеше кешке орталыққа келгенмін және жұмыстарды көргендіктен қайтарды.",
    "Каспиден доставкасы өте тез болды, оплатасын жасадым.",
    "Бұл жазбаларыңыздан AI арқылы жасалғандықтан, оларды тексеру керек.",
    "Балалардың мектептегі оқулықтары өте қызықты.",
    "Тапсырыс берілген тауарлар қоймадан дер кезінде жеткізілді."
]

RESERVED_NATIVE_ROOTS = {
    # Pronouns & Grammatical particles
    "бол", "кел", "кет", "ал", "бер", "бар", "көр", "айт", "жаз", "оқы",
    "мен", "сен", "ол", "біз", "сіз", "олар", "бұл", "сол", "осы", "не", "кім",
    "және", "бірақ", "үшін", "туралы", "арқылы", "дейін", "кейін",
    # Core Native Nouns & Pronouns
    "ойын", "дос", "достар", "бала", "балалар", "адам", "адамдар",
    "өмір", "сөз", "жұмыс", "уақыт", "сағат", "ақша", "баға", "сапа",
    "халық", "қала", "ауыл", "күн", "түн", "үй", "тіл", "қазақ", "орыс",
    "кітап", "дәптер", "қалам", "қол", "аяқ", "бас", "көз", "құлақ",
    "жүрек", "сұрақ", "жауап", "қатты", "өте", "жақсы", "ұл", "қыз",
    "әке", "ана", "әже", "аға", "іні", "әпке", "рахмет", "сәлем", "қат", "ұна",
    "жақ", "жақс", "қалай", "қалайс", "қалайсың", "өз", "өзі", "өзім", "өзің", "өзінің",
    # Extended High-Frequency Native Kazakh Stems
    "ғалым", "ғалымдар", "мемлекет", "құрылыс", "білім", "ғылым", "қоғам",
    "табиғат", "мәдениет", "экономика", "тарих", "әдебиет", "бағдарлама",
    "ел", "елдік", "жер", "су", "өзен", "көл", "тау", "дала", "ауа", "орман",
    "заң", "құқық", "билік", "үкімет", "орталық", "мектеп", "сынып", "мұғалім",
    "оқушы", "студент", "ұстаз", "шешім", "нәтиже", "бағыт", "мақсат", "міндет",
    "құрал", "өнер", "әлем", "жаңалық", "бұлақ", "байлық", "еңбек", "кәсіп",
    "талап", "себеп", "кезек", "дерек", "бөлшек", "келешек", "көлік", "бөлік",
    # Russian-layout un-diacritic equivalents
    "омир", "соз", "жумыс", "уакыт", "сагат", "акша", "бага", "сапа",
    "халык", "кала", "кун", "тун", "уй", "тил", "казак", "китап",
    "кол", "аяк", "коз", "кулак", "журек", "сурак", "катты", "оте",
    "жаксы", "ул", "кыз", "аке", "аже", "ага", "ини", "апке", "кат", "уна",
    "галым", "мемлекет", "курылыс", "билим", "гылым", "когам", "алем", "онер",
    "багдарлама", "адебиет", "тарих", "урпак", "жаналык", "укимет",
    # Proper nouns & unassimilated surface forms protected against false suffix peeling
    "қазақстан", "казакстан", "қазақс", "казакс", "продук", "продукт", "продукты",
    # Standard native/lexicalized roots audited in Sub-Project 1
    "қайнат", "қайна", "жиіркеніш", "жиіркен", "мазақ", "ниет", "қонақ",
    "сөйле", "сөйлеу", "қалдыр", "қал", "кешір", "жағым", "әдей", "тас",
}

_NATIVE_DERIVATION_SUFFIXES = (
    "дыр", "дір", "тыр", "тір",
    "ыс", "іс", "ық", "ік",
    "у", "т",
)


class RegressionGuard:
    def __init__(self):
        self.baseline_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        self.golden_parses = [self.baseline_overlay.analyze_and_segment(s) for s in GOLDEN_SENTENCES]

    def is_inflected_native_variant(self, candidate_root: str) -> bool:
        """Return True if stripping common verbal-noun, causative, or derivational suffixes lands in RESERVED_NATIVE_ROOTS."""
        c_clean = (candidate_root or "").strip().lower()
        if len(c_clean) < 3:
            return False
        for suffix in _NATIVE_DERIVATION_SUFFIXES:
            if c_clean.endswith(suffix) and (len(c_clean) - len(suffix)) >= 2:
                base = c_clean[: -len(suffix)]
                if base in RESERVED_NATIVE_ROOTS:
                    return True
        return False

    def validate_candidate(self, candidate_root: str) -> Tuple[bool, str]:
        c_clean = candidate_root.strip().lower()
        if len(c_clean) < 3:
            return False, f"Candidate '{c_clean}' does not meet minimum length requirement (>= 3 chars)."

        if c_clean in RESERVED_NATIVE_ROOTS or self.is_inflected_native_variant(c_clean):
            return (
                False,
                f"Reserved native root or inflected native variant collision: '{c_clean}' blocked from autonomous lexicon.",
            )

        # Sandbox testing with isolated overlay
        sandbox_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        sandbox_overlay.register_root(c_clean)

        for orig_sentence, expected_parse in zip(GOLDEN_SENTENCES, self.golden_parses):
            sandbox_parse = sandbox_overlay.analyze_and_segment(orig_sentence)
            if sandbox_parse != expected_parse:
                return False, f"Regression detected on sentence '{orig_sentence}': Expected '{expected_parse}', got '{sandbox_parse}'."

        return True, "Validation passed: 100% agreement on golden baseline."
