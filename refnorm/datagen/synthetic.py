"""Генерация синтетического «грязного» справочника с эталонной разметкой.

Из набора эталонных наименований создаются записи-варианты с управляемыми
искажениями, типичными для реальных справочников: изменение регистра, лишние
пробелы и пунктуация, сокращение организационно-правовых форм, подмена
кириллических символов латинскими-омоглифами, перестановка слов, опечатки,
замена «ё»/«е». Каждой записи проставляется эталонный кластер (gold_cluster),
что позволяет обучать модель и измерять качество.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from refnorm.core.models import Record

# Эталонные наименования (организации и виды деятельности, ОКВЭД-подобные).
# Намеренно включены «конфузные» сущности — близкие по словам, но РАЗНЫЕ
# (та же ОПФ, похожие названия, тёзки). Они порождают «трудные» отрицательные
# примеры и приближают синтетику к реальной НСИ, не давая модели опираться на
# тривиальную непохожесть наименований.
BASE_ENTITIES = [
    "Общество с ограниченной ответственностью Ромашка",
    "Общество с ограниченной ответственностью Ромашка Плюс",
    "Общество с ограниченной ответственностью Технопарк Сибири",
    "Общество с ограниченной ответственностью Технопарк Сибирский",
    "Открытое акционерное общество Завод Прогресс",
    "Открытое акционерное общество Завод Прогресс-2",
    "Публичное акционерное общество Энергосбыт Центр",
    "Публичное акционерное общество Энергосбыт Северный",
    "Закрытое акционерное общество Северная Звезда",
    "Индивидуальный предприниматель Иванов Иван Иванович",
    "Индивидуальный предприниматель Иванов Игорь Петрович",
    "Государственное унитарное предприятие Водоканал",
    "Производство хлеба и мучных кондитерских изделий",
    "Производство хлеба и хлебобулочных изделий",
    "Торговля розничная преимущественно пищевыми продуктами",
    "Торговля розничная пищевыми продуктами в специализированных магазинах",
    "Разработка компьютерного программного обеспечения",
    "Деятельность в области информационных технологий",
    "Строительство жилых и нежилых зданий",
    "Строительство нежилых зданий и сооружений",
    "Перевозка грузов автомобильным транспортом",
    "Образование высшее профессиональное",
    "Деятельность ресторанов и услуги по доставке продуктов питания",
    "Производство электрической распределительной аппаратуры",
    "Аренда и управление собственным недвижимым имуществом",
    "Ремонт компьютеров и периферийного компьютерного оборудования",
    "Деятельность по обработке данных и размещению информации",
    "Научные исследования и разработки в области естественных наук",
    "Общество с ограниченной ответственностью Альфа Строй Инвест",
    "Акционерное общество Машиностроительный завод имени Кирова",
    "Муниципальное унитарное предприятие Городские тепловые сети",
    "Деятельность в области связи на базе проводных технологий",
    "Производство молочной продукции и сыров твёрдых сортов",
]

# Сокращение организационно-правовых форм (обратное раскрытию).
CONTRACTIONS = {
    "общество с ограниченной ответственностью": "ООО",
    "открытое акционерное общество": "ОАО",
    "публичное акционерное общество": "ПАО",
    "закрытое акционерное общество": "ЗАО",
    "акционерное общество": "АО",
    "индивидуальный предприниматель": "ИП",
    "государственное унитарное предприятие": "ГУП",
    "муниципальное унитарное предприятие": "МУП",
}

# Кириллица -> латинский омоглиф (для имитации спутанных кодировок).
TO_HOMOGLYPH = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
    "у": "y", "х": "x", "к": "k", "м": "m", "т": "t",
}


@dataclass
class SyntheticConfig:
    """Параметры генерации синтетического набора."""

    n_entities: int = 33
    max_variants: int = 6
    seed: int = 42
    singleton_ratio: float = 0.2  # доля сущностей без дубликатов


def _contract(text: str, rnd: random.Random) -> str:
    low = text.lower()
    for full, abbr in CONTRACTIONS.items():
        if low.startswith(full):
            return abbr + text[len(full):]
    return text


def _homoglyph(text: str, rnd: random.Random) -> str:
    chars = list(text)
    swaps = max(1, len(chars) // 12)
    candidates = [i for i, c in enumerate(chars) if c.lower() in TO_HOMOGLYPH]
    rnd.shuffle(candidates)
    for i in candidates[:swaps]:
        chars[i] = TO_HOMOGLYPH[chars[i].lower()]
    return "".join(chars)


def _typo(text: str, rnd: random.Random) -> str:
    if len(text) < 4:
        return text
    i = rnd.randint(1, len(text) - 2)
    mode = rnd.choice(["swap", "drop", "dup"])
    if mode == "swap":
        lst = list(text)
        lst[i], lst[i + 1] = lst[i + 1], lst[i]
        return "".join(lst)
    if mode == "drop":
        return text[:i] + text[i + 1:]
    return text[:i] + text[i] + text[i:]


def _reorder(text: str, rnd: random.Random) -> str:
    tokens = text.split()
    if len(tokens) < 3:
        return text
    rnd.shuffle(tokens)
    return " ".join(tokens)


def _spaces_punct(text: str, rnd: random.Random) -> str:
    text = text.replace(" ", "  " if rnd.random() < 0.5 else " ")
    if rnd.random() < 0.5:
        text = f'"{text}"'
    if rnd.random() < 0.5:
        text = text + "."
    return text


def _corrupt(text: str, rnd: random.Random) -> str:
    """Применить случайный набор искажений к эталонному наименованию."""
    result = text
    if rnd.random() < 0.6:
        result = _contract(result, rnd)
    if rnd.random() < 0.5:
        result = result.lower() if rnd.random() < 0.5 else result.upper()
    if rnd.random() < 0.4:
        result = _reorder(result, rnd)
    if rnd.random() < 0.4:
        result = _homoglyph(result, rnd)
    if rnd.random() < 0.5:
        result = _typo(result, rnd)
    if rnd.random() < 0.3:
        result = result.replace("е", "ё", 1)
    if rnd.random() < 0.6:
        result = _spaces_punct(result, rnd)
    return result


def generate_dataset(config: SyntheticConfig) -> list[Record]:
    """Сгенерировать список записей с эталонной разметкой кластеров."""
    rnd = random.Random(config.seed)  # nosec B311 — генерация синтетики, не криптография
    bases = BASE_ENTITIES[: config.n_entities]
    records: list[Record] = []
    rec_id = 0

    for cluster_id, base in enumerate(bases):
        if rnd.random() < config.singleton_ratio:
            n_variants = 1
        else:
            n_variants = rnd.randint(2, config.max_variants)
        for k in range(n_variants):
            # Первый вариант оставляем эталонным, остальные искажаем.
            value = base if k == 0 else _corrupt(base, rnd)
            records.append(Record(id=rec_id, value=value, gold_cluster=cluster_id))
            rec_id += 1

    rnd.shuffle(records)
    return records
