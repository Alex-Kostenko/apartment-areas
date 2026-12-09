"""Localized messages for plan analysis."""
from __future__ import annotations

CATALOGS = {
    "en": {
        "scale_line": "Scale: {px_per_m:g} px/m ({source}).",
        "warn_no_ocr": "No text was recognized on the plan.",
        "warn_no_apartments": "No apartments were found.",
        "warn_scale_assumed": "The scale was estimated.",
        "warn_open_contour": "An open room boundary was detected.",
        "warn_stairs_found": "Stairs were detected.",
        "warn_few_labels": "Only a few rooms have recognizable labels.",
        "note_no_kitchen": "No kitchen was recognized in this apartment.",
        "note_many_kitchens": "The room group was split because it contained multiple kitchens.",
        "note_unlabeled_rooms_joined": "Adjacent rooms without labels were included.",
        "note_size_outlier": "The measured area differs from the printed area.",
        "note_room_area_discrepancy": "Room {room}: measured {measured:.2f} m², printed {printed:.2f} m²; the measured area is used.",
        "exclude_outdoor": "Outdoor area",
        "exclude_common_area": "Common area",
        "exclude_outside_building": "Outside the building",
        "exclude_tiny_group": "Room group is too small",
    },
    "he": {
        "scale_line": "קנה מידה: {px_per_m:g} פיקסלים למטר ({source}).",
        "warn_no_ocr": "לא זוהה טקסט בתוכנית.",
        "warn_no_apartments": "לא נמצאו דירות.",
        "warn_scale_assumed": "קנה המידה נקבע לפי אומדן.",
        "warn_open_contour": "זוהה חדר שקווי המתאר שלו אינם סגורים.",
        "warn_stairs_found": "זוהו מדרגות.",
        "warn_few_labels": "זוהו כיתובים רק בחדרים מעטים.",
        "note_no_kitchen": "לא זוהה מטבח בדירה זו.",
        "note_many_kitchens": "קבוצת החדרים פוצלה משום שזוהה בה יותר ממטבח אחד.",
        "note_unlabeled_rooms_joined": "נכללו גם חדרים סמוכים ללא כיתוב.",
        "note_size_outlier": "השטח שנמדד שונה מהשטח הרשום בתוכנית.",
        "note_room_area_discrepancy": "חדר {room}: נמדד {measured:.2f} מ״ר, רשום {printed:.2f} מ״ר; נעשה שימוש בשטח שנמדד.",
        "exclude_outdoor": "שטח חיצוני",
        "exclude_common_area": "שטח משותף",
        "exclude_outside_building": "מחוץ למבנה",
        "exclude_tiny_group": "קבוצת החדרים קטנה מדי",
    },
    "uk": {
        "scale_line": "Масштаб: {px_per_m:g} пікс./м ({source}).",
        "warn_no_ocr": "Не вдалося розпізнати текст на плані.",
        "warn_no_apartments": "Квартир не знайдено.",
        "warn_scale_assumed": "Масштаб визначено приблизно.",
        "warn_open_contour": "Виявлено приміщення з незамкненим контуром.",
        "warn_stairs_found": "Виявлено сходи.",
        "warn_few_labels": "Вдалося розпізнати підписи лише в кількох приміщеннях.",
        "note_no_kitchen": "У цій квартирі не розпізнано кухню.",
        "note_many_kitchens": "Групу приміщень розділено, бо в ній виявлено кілька кухонь.",
        "note_unlabeled_rooms_joined": "Додано суміжні приміщення без підписів.",
        "note_size_outlier": "Виміряна площа відрізняється від площі, зазначеної на плані.",
        "note_room_area_discrepancy": "Приміщення {room}: виміряно {measured:.2f} м², на плані {printed:.2f} м²; використано виміряну площу.",
        "exclude_outdoor": "Відкритий простір",
        "exclude_common_area": "Місце спільного користування",
        "exclude_outside_building": "За межами будівлі",
        "exclude_tiny_group": "Замала група приміщень",
    },
}


def msg(locale: str, key: str, **params: object) -> str:
    """Format a message, using English when the locale is unsupported."""
    return CATALOGS.get(locale, CATALOGS["en"])[key].format(**params)
