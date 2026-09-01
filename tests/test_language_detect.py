from api.language_detect import detect_language

# (text, expected_label, category). expected_label is what this project
# actually needs (en/ar only, no "mixed" bucket) - for code-switched input
# it's whichever language should reasonably win. See language-detection.md
# for the full accuracy breakdown this test set produces.
TEST_CASES = [
    ("How do I open an Orange Money wallet?", "en", "pure English"),
    ("What is the fee for international transfers?", "en", "pure English"),
    ("My internet is not working, can you help?", "en", "pure English"),
    ("short codes", "en", "pure English"),
    ("bills payment methods", "en", "pure English"),
    ("How can I check my remaining data balance?", "en", "pure English"),
    ("roaming charges", "en", "pure English"),
    ("Is fiber available in my area?", "en", "pure English"),
    ("كيف أفتح محفظة أورنج موني؟", "ar", "pure Arabic (MSA)"),
    ("ما هي رسوم التحويل الدولي؟", "ar", "pure Arabic (MSA)"),
    ("لا يعمل الإنترنت لدي، هل يمكنكم المساعدة؟", "ar", "pure Arabic (MSA)"),
    ("ما هي طرق دفع الفواتير؟", "ar", "pure Arabic (MSA)"),
    ("هل تتوفر خدمة الفايبر في منطقتي؟", "ar", "pure Arabic (MSA)"),
    ("كيف بقدر افتح محفظة اورنج موني؟", "ar", "Arabic (Levantine dialect)"),
    ("شو رسوم الحوالة الدولية؟", "ar", "Arabic (Levantine dialect)"),
    ("النت مش شغال عندي، ممكن تساعدوني؟", "ar", "Arabic (Levantine dialect)"),
    ("شو طرق دفع الفاتورة؟", "ar", "Arabic (Levantine dialect)"),
    ("كيف بقدر اعرف رصيدي المتبقي؟", "ar", "Arabic (Levantine dialect)"),
    ("Orange Money شو الرسوم؟", "ar", "mixed (majority Arabic)"),
    ("كيف أستخدم QR code للدفع؟", "ar", "mixed (majority Arabic)"),
    ("What's the fee for Orange Money transfer محفظتي؟", "en", "mixed (majority English)"),
    ("عندي مشكلة بال WiFi", "ar", "mixed (majority Arabic)"),
    ("Can I pay بالفلوس نقدا at an Orange shop?", "en", "mixed (majority English)"),
    ("kif ba2dar aftah mahfazet Orange Money?", "ar", "Arabizi"),
    ("shu rasoum el ta7weel?", "ar", "Arabizi"),
    ("el internet mesh sh8al 3andi", "ar", "Arabizi"),
    ("kifa a3raf rasidi?", "ar", "Arabizi"),
    ("*949#", "en", "short code only, no letters"),
    ("Orange", "en", "single English word"),
    ("موني", "ar", "single Arabic word"),
]


def test_overall_accuracy_matches_documented_number():
    # Was 25/30 (83.3%) before Task 6 added Arabizi detection to
    # api/language_detect.py; now 29/30 (96.7%) - the only remaining miss is
    # the pre-existing "mixed (majority English)" edge case documented in
    # language-detection.md, unrelated to Arabizi and unchanged by this fix.
    correct = sum(detect_language(text) == expected for text, expected, _ in TEST_CASES)
    accuracy = correct / len(TEST_CASES)
    assert accuracy == 29 / 30, (
        f"accuracy changed to {accuracy:.1%} - update language-detection.md if this is an intentional change"
    )


def test_pure_and_dialect_language_is_always_correct():
    for text, expected, category in TEST_CASES:
        if category in ("pure English", "pure Arabic (MSA)", "Arabic (Levantine dialect)"):
            assert detect_language(text) == expected, f"{category}: {text!r}"


def test_arabizi_is_now_detected_as_arabic():
    # Task 6 added looks_like_arabizi() (embedded digit-letters + a common
    # Levantine-Arabizi word list) specifically to close this gap - all 4
    # Arabizi cases in this set are now caught, where none were before.
    arabizi_cases = [(t, e) for t, e, c in TEST_CASES if c == "Arabizi"]
    assert all(detect_language(t) == "ar" for t, _ in arabizi_cases)
