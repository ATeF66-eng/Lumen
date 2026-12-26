"""The words of a report in English and Arabic. Stored values never change, only what is shown for them."""

from __future__ import annotations

from typing import Literal

Language = Literal["en", "ar"]

#: key: (English, Arabic)
WORDS: dict[str, tuple[str, str]] = {
    "title": ("Safety observations", "ملاحظات السلامة"),
    "shift": ("Shift", "وردية"), "daily": ("Day", "يوم"), "weekly": ("Week", "أسبوع"), "monthly": ("Month", "شهر"),
    "custom": ("Period", "فترة"),
    "period": ("Period", "الفترة"), "clock": ("Clock", "التوقيت"), "cutoff": ("Data until", "البيانات حتى"),
    "cameras": ("Cameras", "الكاميرات"), "no_cameras": ("none with recordings", "لا توجد كاميرات لها تسجيلات"),
    "not_finished_period": ("This period is not over yet. The numbers will still change.",
                            "هذه الفترة لم تنته بعد، والأرقام ستتغير."),
    "clock_changes": ("The clock changed in this period, so it has {hours} hours.",
                      "تغيّرت الساعة خلال هذه الفترة، فمدتها {hours} ساعة."),
    "summary": ("Summary", "الملخص"), "measure": ("Measure", "المقياس"), "now": ("This period", "هذه الفترة"),
    "before": ("Period before", "الفترة السابقة"),
    "observations": ("Observations", "الملاحظات"), "confirmed": ("Confirmed", "مؤكدة"),
    "dismissed": ("Dismissed", "مرفوضة"), "pending": ("Waiting for review", "بانتظار المراجعة"),
    "uncertain": ("Uncertain", "غير محسومة"), "precision": ("Review precision", "دقة المراجعة"),
    "decided_share": ("Decided", "نسبة المحسوم"), "elapsed_hours": ("Hours of the period", "ساعات الفترة"),
    "camera_hours": ("Recorded camera-hours", "ساعات التسجيل لكل الكاميرات"),
    "recordings": ("Recordings", "التسجيلات"), "per_camera_hour": ("Observations per camera-hour", "ملاحظات لكل ساعة كاميرا"),
    "decisions_made": ("Decisions made in this period", "قرارات اتخذت خلال الفترة"),
    "decided_again": ("Decided more than once", "أعيد البت فيها"),
    "by_type": ("By kind", "حسب النوع"), "by_camera": ("By camera", "حسب الكاميرا"), "by_place": ("By place", "حسب المكان"),
    "kind": ("Kind", "النوع"), "camera": ("Camera", "الكاميرا"), "place": ("Zone or workstation", "المنطقة أو محطة العمل"),
    "no_place": ("No zone", "بدون منطقة"), "watched_hours": ("Rule watched, hours", "ساعات عمل القاعدة"),
    "judged_share": ("Rule could judge", "نسبة ما أمكن الحكم عليه"), "hours": ("Hours", "الساعات"),
    "details": ("Observations", "الملاحظات بالتفصيل"), "start": ("Start", "البداية"), "seconds": ("Seconds", "الثواني"),
    "status": ("Review", "المراجعة"), "dismissal": ("Reason for dismissal", "سبب الرفض"),
    "decided_at": ("Decided", "وقت القرار"), "event_id": ("Observation ID", "رقم الملاحظة"),
    "start_utc": ("Start (UTC)", "البداية (UTC)"),
    "details_note": ("Single observations are in the Excel file.", "الملاحظات بالتفصيل في ملف Excel."),
    "not_listed": ("{count} more observations are counted but not listed.", "{count} ملاحظة أخرى محسوبة وغير مدرجة."),
    "unavailable": ("Not available", "غير متاح"), "subject": ("Of", "البند"), "value": ("Value", "القيمة"),
    "more": ("Other measurements", "قياسات أخرى"), "excluded": ("Not in the numbers", "خارج الأرقام"),
    "reason": ("Reason", "السبب"), "definitions": ("How it is counted", "طريقة العد"), "definition": ("Meaning", "المعنى"),
    "nothing_excluded": ("Nothing was left out.", "لم يستبعد شيء."), "page": ("Page", "صفحة"),
    "fingerprint": ("Fingerprint", "البصمة"), "none": ("None", "لا يوجد"), "installed": ("Installed rules", "القواعد الأصلية"),
    # Kinds
    "zone_entry": ("Zone entry", "دخول منطقة"), "restricted_zone_entry": ("Restricted zone entry", "دخول منطقة محظورة"),
    "possible_phone_use": ("Possible phone use", "احتمال استخدام هاتف"),
    "possible_missing_ppe": ("Possible missing helmet or vest", "احتمال غياب خوذة أو سترة"),
    "unexpected_absence": ("Unexpected absence", "غياب غير متوقع"),
    "inactivity_candidate": ("Possible inactivity", "احتمال عدم حركة"),
    # Reasons for dismissal
    "tablet": ("A tablet", "جهاز لوحي"), "other_object": ("Another object", "شيء آخر"),
    "nothing_there": ("Nothing there", "لا يوجد شيء"), "phone_not_used": ("Phone not used", "هاتف غير مستخدم"),
    "phone_of_someone_else": ("Phone of somebody else", "هاتف شخص آخر"), "ppe_worn": ("It was worn", "كان مرتديًا"),
    "ppe_not_required": ("Not required there", "غير مطلوب هناك"), "person_missed": ("Person missed", "شخص لم يكتشف"),
    "not_a_person": ("Not a person", "ليس شخصًا"), "rule_setting": ("Rule setting", "إعداد القاعدة"),
    "other": ("Other", "سبب آخر"),
    # Sections
    "availability": ("Camera availability", "توفر الكاميرات"), "presence": ("People in the picture", "الأشخاص في الصورة"),
    "models": ("Models on test images", "النماذج على صور الاختبار"), "drift": ("Changes since the reference", "التغير عن الفترة المرجعية"),
    "rules": ("Rule releases", "إصدارات القواعد"), "compliance": ("PPE compliance", "نسبة الالتزام بمعدات الوقاية"),
    "actions": ("Corrective actions", "الإجراءات التصحيحية"),
    "watched": ("Watched hours", "ساعات المراقبة"), "with_pictures": ("With pictures", "وصلت صور"),
    "observed": ("Observed hours", "ساعات الرصد"), "people": ("Person-hours", "ساعات الأشخاص"),
    "test_precision": ("Precision", "الدقة"), "test_recall": ("Recall", "الاستدعاء"), "test_images": ("Images", "الصور"),
    "finding": ("Finding", "النتيجة"), "open_warnings": ("Open warnings", "تحذيرات مفتوحة"), "release": ("Release", "الإصدار"),
    "finding_camera": ("Check camera or coverage", "افحص الكاميرا أو التغطية"), "finding_quality": ("Check the model", "افحص النموذج"),
    "finding_predictions": ("Look at examples", "راجع أمثلة"), "finding_steady": ("No clear change", "لا تغير واضح"),
    "finding_not_enough": ("Not enough data", "بيانات غير كافية"),
    "finding_new_reference_needed": ("New reference needed", "مطلوب فترة مرجعية جديدة"),
    # Reasons
    "not_industrial": ("Tests, demonstrations, or recordings of unknown origin", "اختبارات أو عروض أو تسجيلات مجهولة المصدر"),
    "not_finished": ("The analysis did not finish", "التحليل لم يكتمل"),
    "no_real_time": ("The recording has no known real time, so it belongs to no day", "التسجيل بلا وقت حقيقي معروف، فلا يخص يومًا"),
    "analyzed_twice": ("The same time of the camera was analyzed twice", "نفس وقت الكاميرا تم تحليله مرتين"),
    "not_watched": ("No camera was watched in this period", "لم تراقب أي كاميرا في هذه الفترة"),
    "not_started": ("The period has not started", "الفترة لم تبدأ"), "no_recordings": ("There are no recordings", "لا توجد تسجيلات"),
    "too_many_recordings": ("Too many recordings for one report", "تسجيلات كثيرة جدًا لتقرير واحد"),
    "not_measured": ("Nobody measured a model yet", "لم يقس أي نموذج بعد"), "no_reference": ("No reference period was chosen", "لم تحدد فترة مرجعية"),
    "not_for_this_account": ("This account may not see it", "غير مسموح لهذا الحساب"),
    "could_not_be_read": ("It could not be read", "تعذرت قراءته"),
    "no_independent_checks": (
        "Lumen counts what a model judged in single pictures. Nobody checked independently who wore what, so there is no "
        "compliance rate. Few observations do not prove compliance.",
        "يحسب Lumen ما حكم به النموذج في صور منفردة، ولم يتحقق أحد بشكل مستقل مما ارتداه كل شخص، فلا توجد نسبة التزام. وقلة "
        "الملاحظات لا تثبت الالتزام."),
    "no_source": ("Lumen does not record corrective actions", "لا يسجل Lumen الإجراءات التصحيحية"),
    "period_not_over": ("This period is not over, so compare rates and not counts",
                        "هذه الفترة لم تنته، فقارن المعدلات لا الأعداد"),
    "no_recordings_before": ("The period before has no recordings", "الفترة السابقة بلا تسجيلات"),
    "no_recordings_now": ("This period has no recordings", "هذه الفترة بلا تسجيلات"),
    "other_settings": ("The two periods were recorded with different settings", "سجلت الفترتان بإعدادات مختلفة"),
    "camera_moved": ("The camera moved", "تحركت الكاميرا"),
    "other_reason": ("Another reason", "سبب آخر"),
    # Definitions
    "def_observations": (
        "An observation counts in the period in which it began, also when it lasted longer. It is a candidate for review and "
        "not a proven violation.",
        "تحسب الملاحظة في الفترة التي بدأت فيها حتى لو استمرت بعدها. وهي حالة مرشحة للمراجعة وليست مخالفة مثبتة."),
    "def_precision": (
        "Confirmed divided by confirmed and dismissed. It says nothing about what was missed, and a dismissal is not always a "
        "mistake of the model.",
        "المؤكدة مقسومة على المؤكدة والمرفوضة. لا تقول شيئًا عما فات النظام، والرفض ليس دائمًا خطأ من النموذج."),
    "def_decided_share": ("Confirmed and dismissed divided by all observations.", "المؤكدة والمرفوضة مقسومة على كل الملاحظات."),
    "def_decisions_made": (
        "Observations of any day whose newest decision was made in this period.",
        "ملاحظات من أي يوم اتخذ آخر قرار فيها خلال هذه الفترة."),
    "def_decided_again": (
        "The newest decision until the data limit counts. Later corrections appear in later reports.",
        "يحسب آخر قرار حتى وقت البيانات، والتصحيحات اللاحقة تظهر في التقارير اللاحقة."),
    "def_elapsed_hours": ("Real hours that passed at the site until the data limit.", "الساعات الفعلية التي مرت في الموقع حتى وقت البيانات."),
    "def_camera_hours": (
        "Recorded time of all cameras together. Overlapping recordings of one camera count once.",
        "وقت التسجيل لكل الكاميرات معًا. التسجيلات المتداخلة لنفس الكاميرا تحسب مرة واحدة."),
    "def_watched_hours": (
        "Recorded time in which the rule was ready. 0 means that nobody watched for it, so no observations prove nothing.",
        "وقت التسجيل الذي كانت فيه القاعدة جاهزة. الصفر يعني أن أحدًا لم يراقبها، فغياب الملاحظات لا يثبت شيئًا."),
}


def word(key: str, language: Language, **values: object) -> str:
    """Return a text. A missing one shows its key in plain form, so nothing fails and a test can find it."""
    found = WORDS.get(key)
    text = found[1 if language == "ar" else 0] if found else key.replace("_", " ").capitalize()
    return text.format(**values) if values else text


def reason(code: str, language: Language) -> str:
    return word(code if code in WORDS else "other_reason", language)
